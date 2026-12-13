'''
RAE with AION-1 (rae.py), both stages, on the galaxy images

--stage 1: train the ViT decoder from the frozen AION encoder's normalized tokens, with RAE's stage-1 recipe:
    L1 reconstruction (here in the normalized griz space) + LPIPS + an adaptive-weight GAN with RAE's DINO
    discriminator (disc/), the last two on the Legacy Survey RGB renderings (the only images LPIPS and a DINO
    discriminator understand). RAE's schedule in epochs of ImageNet, in fractions of --max_steps here: LPIPS from
    the start, discriminator updates from 6/16, GAN loss from 8/16; AdamW 2e-4 (0.9, 0.95), cosine to 2e-5 after a
    1/16 warmup, EMA 0.9978. Ends by computing the latent statistics stage 2 standardizes with (RAE's
    calculate_stat.py: per position and channel, over training images in all 8 orientations)
    -> weights/<name>/stage1.pt
--stage 2: train DiT^DH on the standardized latents (RAE's stage-2 recipe: linear path, velocity, logit-normal t
    with the shift sqrt(C*H*W/4096), AdamW 2e-4 (0.9, 0.95), linear decay to 2e-5, grad clip 1, EMA 0.9995)
    -> weights/<name>/ckpt.pt, ema_<step>.pt

both resume after a requeue. usage:
    sbatch runpygpu_chip_heavy.sh train_rae.py --stage 1 --name rae_aion
    sbatch runpygpu_chip_heavy.sh train_rae.py --stage 2 --name rae_aion --cond class
'''
import os
import copy
import math
import time
import argparse
import numpy as np
import torch
import torch.nn.functional as F
from experiment_helpers.gpu_details import print_details
from data import GalaxyData,train_loader,dihedral
from render import flux_to_rgb
from rae import AIONRAE,build_ditdh,make_transport,sample_ditdh,RAE_SRC
from models import null_condition

parser=argparse.ArgumentParser()
parser.add_argument("--stage",type=int,required=True,choices=[1,2])
parser.add_argument("--data",type=str,default="data/galaxy10_ls.h5")
parser.add_argument("--cond",type=str,default="class",choices=["class","class10","redshift","none"])
parser.add_argument("--encoder",type=str,default="aion")
parser.add_argument("--decoder",type=str,default="ViTB",choices=["ViTB","ViTL","ViTXL"])
parser.add_argument("--noise_tau",type=float,default=0.8)
parser.add_argument("--model",type=str,default="DiTDH-B",help="stage 2: DiTDH-S|B|L|XL")
parser.add_argument("--stage1",type=str,default="",help="stage 2: the stage-1 file (default weights/<name>/stage1.pt); one decoder serves every conditioning")
parser.add_argument("--batch_size",type=int,default=128)
parser.add_argument("--grad_accum",type=int,default=1,help="stage 2: split each batch into this many chunks (same batch, less memory)")
parser.add_argument("--lr",type=float,default=2e-4)
parser.add_argument("--final_lr",type=float,default=2e-5)
parser.add_argument("--max_steps",type=int,default=0,help="0: 50k for stage 1, 200k for stage 2")
parser.add_argument("--warmup_steps",type=int,default=0,help="0: 1/16 of stage 1; 5000 for stage 2")
parser.add_argument("--ema_decay",type=float,default=0.0,help="0: RAE's (0.9978 stage 1, 0.9995 stage 2)")
parser.add_argument("--perceptual_weight",type=float,default=1.0)
parser.add_argument("--disc_weight",type=float,default=0.75)
parser.add_argument("--max_d_weight",type=float,default=1e4)
parser.add_argument("--no_gan",action="store_true")
parser.add_argument("--disc_ckpt",type=str,default="",help="DINO ViT-S/8 for the discriminator; default: downloaded from nyu-visionx/RAE-collections")
parser.add_argument("--cfg_prob",type=float,default=0.1)
parser.add_argument("--clip_grad",type=float,default=1.0)
parser.add_argument("--stat_images",type=int,default=4096)
parser.add_argument("--save_every",type=int,default=5000)
parser.add_argument("--snapshot_every",type=int,default=25000)
parser.add_argument("--log_every",type=int,default=100)
parser.add_argument("--mixed_precision",type=str,default="auto",choices=["auto","no","fp16","bf16"])
parser.add_argument("--name",type=str,required=True)
parser.add_argument("--save_dir",type=str,default="weights")
parser.add_argument("--project_name",type=str,default="space")
parser.add_argument("--no_wandb",action="store_true")
parser.add_argument("--no_augment",action="store_true")
parser.add_argument("--limit",type=int,default=-1)
parser.add_argument("--seed",type=int,default=0)
parser.add_argument("--overwrite",action="store_true")


def resolve_precision(choice):
    if choice!="auto":
        return choice
    if torch.cuda.is_available():
        return "bf16" if torch.cuda.is_bf16_supported() else "fp16"
    return "no"


def ema_update(ema,model,decay):
    with torch.no_grad():
        for (n,p_ema),(_,p) in zip(ema.named_parameters(),model.named_parameters()):
            p_ema.mul_(decay).add_(p.detach(),alpha=1-decay)


def adaptive_weight(recon_loss,gan_loss,layer,max_d_weight):
    # RAE train_stage1.calculate_adaptive_weight (VQGAN's): ||grad recon|| / ||grad gan|| at the last layer
    recon_grads=torch.autograd.grad(recon_loss,layer,retain_graph=True)[0]
    gan_grads=torch.autograd.grad(gan_loss,layer,retain_graph=True)[0]
    w=torch.norm(recon_grads)/(torch.norm(gan_grads)+1e-6)
    return torch.clamp(w,0.0,max_d_weight).detach()


def make_logger(args):
    if args.no_wandb:
        return lambda d,step:None
    import wandb
    wandb.init(project=args.project_name,name=f"{args.name}_stage{args.stage}",config=vars(args),resume="allow",
               id=f"{args.name}_stage{args.stage}".replace("/","_"))
    return lambda d,step:wandb.log(d,step=step)


def lr_lambda_cosine(warmup,total,base,final):
    def f(step):
        if step<warmup:
            return (step+1)/warmup
        p=min(1.0,(step-warmup)/max(1,total-warmup))
        return (final+(base-final)*0.5*(1+math.cos(math.pi*p)))/base
    return f


def lr_lambda_linear(warmup,total,base,final):
    def f(step):
        if step<warmup:
            return (step+1)/warmup
        p=min(1.0,(step-warmup)/max(1,total-warmup))
        return (base+(final-base)*p)/base
    return f


def data_range(data,T,device):
    # per-band min/max of the normalized training images: reconstructions are clamped to it before rendering to RGB
    y=T.forward(data.flux[:2048].to(device))
    return y.amin(dim=(0,2,3)).view(1,-1,1,1),y.amax(dim=(0,2,3)).view(1,-1,1,1)


@torch.no_grad()
def latent_stats(rae,data,device,n,batch=64,augment=True):
    # RAE calculate_stat.py: mean and (population) variance over images, per channel and position
    total=0
    s=s2=None
    for i in range(0,min(n,len(data)),batch):
        flux=data.flux[i:i+batch].to(device)
        views=[dihedral(flux,torch.full((flux.shape[0],),k,device=device)) for k in (range(8) if augment else [0])]
        for v in views:
            z=rae.encode(v).double()
            s=z.sum(0) if s is None else s+z.sum(0)
            s2=(z**2).sum(0) if s2 is None else s2+(z**2).sum(0)
            total+=z.shape[0]
    mean=s/total
    var=(s2/total-mean**2).clamp(min=0)
    return mean.float(),var.float()


def stage1(args,device,dtype):
    from disc import LPIPS,build_discriminator,hinge_d_loss,vanilla_g_loss
    import disc.dinodisc as dinodisc
    # their discriminator's attention materializes the (785 x 785) score matrices of every block for the backward pass,
    # which runs out of memory once the generator trains through it (GAN phase); the fused kernel computes the same
    # softmax(q k^T * scale) v without storing them
    dinodisc.slow_attn=lambda query,key,value,scale,attn_mask=None,dropout_p=0.0: F.scaled_dot_product_attention(
        query,key,value,attn_mask=attn_mask,dropout_p=dropout_p,scale=scale)
    max_steps=args.max_steps or 50000
    warmup=args.warmup_steps or max_steps//16
    ema_decay=args.ema_decay or 0.9978
    save_subdir=os.path.join(args.save_dir,args.name)
    os.makedirs(save_subdir,exist_ok=True)
    ckpt_path=os.path.join(save_subdir,"stage1_train.pt")
    final_path=os.path.join(save_subdir,"stage1.pt")
    recon_path=os.path.join(save_subdir,"stage1_recon.json")
    if os.path.exists(final_path) and not args.overwrite:
        if not os.path.exists(recon_path):
            write_recon(load_stage1(final_path,device,args.encoder),args,device,recon_path)
        print(f"{final_path} exists; nothing to do")
        return
    data=GalaxyData(args.data,"train","none",args.limit)
    T=data.transform
    rae=AIONRAE(args.encoder,args.decoder,args.noise_tau,device).to(device)
    ema=copy.deepcopy(rae.decoder).requires_grad_(False).eval()
    lo,hi=data_range(data,T,device)
    lpips=LPIPS().to(device).eval()
    opt=torch.optim.AdamW(rae.decoder.parameters(),lr=args.lr,betas=(0.9,0.95),weight_decay=0.0)
    sched=torch.optim.lr_scheduler.LambdaLR(opt,lr_lambda_cosine(warmup,max_steps,args.lr,args.final_lr))
    use_gan=not args.no_gan
    if use_gan:
        disc_ckpt=args.disc_ckpt
        if not disc_ckpt:
            from huggingface_hub import hf_hub_download
            disc_ckpt=hf_hub_download("nyu-visionx/RAE-collections","discs/dino_vit_small_patch8_224.pth")
        disc,disc_aug=build_discriminator({"arch":{"dino_ckpt_path":disc_ckpt,"ks":9,"norm_type":"bn","using_spec_norm":True,
                                                    "recipe":"S_8"},"augment":{"prob":1.0,"cutout":0.0}},device)
        d_opt=torch.optim.AdamW([p for p in disc.parameters() if p.requires_grad],lr=args.lr,betas=(0.9,0.95),weight_decay=0.0)
        d_sched=torch.optim.lr_scheduler.LambdaLR(d_opt,lr_lambda_cosine(warmup,max_steps,args.lr,args.final_lr))
    disc_update_step=int(max_steps*6/16)
    gan_start_step=int(max_steps*8/16)
    step=0
    if os.path.exists(ckpt_path) and not args.overwrite:
        st=torch.load(ckpt_path,map_location="cpu",weights_only=False)
        rae.decoder.load_state_dict(st["decoder"])
        ema.load_state_dict(st["ema"])
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        if use_gan:
            disc.load_state_dict(st["disc"])
            d_opt.load_state_dict(st["d_opt"])
            d_sched.load_state_dict(st["d_sched"])
        step=st["step"]
        print(f"resuming stage 1 from step {step}")
    log=make_logger(args)
    # one loss scaler per optimizer (fp16 only; bf16 and fp32 need none)
    scaler=torch.amp.GradScaler(enabled=dtype==torch.float16)
    d_scaler=torch.amp.GradScaler(enabled=dtype==torch.float16)

    def to_rgb_pm1(y):
        # normalized image -> RGB rendering in [-1,1]
        return flux_to_rgb(T.inverse(torch.maximum(torch.minimum(y.float(),hi),lo)))*2-1

    def save(step):
        st={"decoder":rae.decoder.state_dict(),"ema":ema.state_dict(),"opt":opt.state_dict(),"sched":sched.state_dict(),"step":step}
        if use_gan:
            st.update({"disc":disc.state_dict(),"d_opt":d_opt.state_dict(),"d_sched":d_sched.state_dict()})
        torch.save(st,ckpt_path+".tmp")
        os.replace(ckpt_path+".tmp",ckpt_path)
        print(f"saved stage 1 step {step}")

    last_layer=rae.decoder.decoder_pred.weight
    loader=train_loader(data,args.batch_size,args.seed,start_step=step)
    start=time.time()
    buf={}
    rae.decoder.train()
    while step<max_steps:
        flux,_,_=next(loader)
        flux=flux.to(device)
        if not args.no_augment:
            flux=dihedral(flux,torch.randint(0,8,(flux.shape[0],),device=device))
        y=T.forward(flux)
        z=rae.encode(flux,noise=True)
        with torch.autocast(device_type=device.type,dtype=dtype,enabled=dtype!=torch.float32):
            rec=rae.decode(z)
            rec_loss=(rec.float()-y).abs().mean()
            real_rgb=to_rgb_pm1(y)
            rec_rgb=to_rgb_pm1(rec)
            lp=lpips(real_rgb,rec_rgb) if args.perceptual_weight>0 else rec_loss.new_zeros(())
            recon_total=rec_loss+args.perceptual_weight*lp
            train_gan=use_gan and step>=gan_start_step
            if train_gan:
                logits_fake,_=disc(disc_aug.aug(rec_rgb),None)
                gan_loss=vanilla_g_loss(logits_fake)
        if train_gan:
            w=adaptive_weight(recon_total,gan_loss,last_layer,args.max_d_weight)
            total=recon_total+args.disc_weight*w*gan_loss
        else:
            w=torch.zeros(());gan_loss=torch.zeros(())
            total=recon_total
        opt.zero_grad(set_to_none=True)
        scaler.scale(total).backward()
        scaler.unscale_(opt)
        if args.clip_grad>0:
            torch.nn.utils.clip_grad_norm_(rae.decoder.parameters(),args.clip_grad)
        scaler.step(opt)
        scaler.update()
        sched.step()
        ema_update(ema,rae.decoder,ema_decay)
        logs={"recon_l1":rec_loss.item(),"lpips":float(lp),"gan":float(gan_loss),"gan_weight":float(w)}
        if use_gan and step>=disc_update_step:
            # RAE: a fresh reconstruction, quantized to 8-bit levels, against the real rendering
            rae.decoder.eval()
            with torch.no_grad(),torch.autocast(device_type=device.type,dtype=dtype,enabled=dtype!=torch.float32):
                fake=to_rgb_pm1(rae.decode(z)).clamp(-1,1)
                fake=torch.round((fake+1.0)*127.5)/127.5-1.0
            d_opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type,dtype=dtype,enabled=dtype!=torch.float32):
                lf,lr_=disc(disc_aug.aug(fake),disc_aug.aug(real_rgb.detach()))
                d_loss=hinge_d_loss(lr_,lf)
            d_scaler.scale(d_loss).backward()
            d_scaler.step(d_opt)
            d_scaler.update()
            d_sched.step()
            rae.decoder.train()
            logs.update({"disc_loss":d_loss.item(),"disc_acc":(lr_>lf).float().mean().item()})
        step+=1
        for k,v in logs.items():
            buf.setdefault(k,[]).append(v)
        if step%args.log_every==0:
            m={k:float(np.mean(v)) for k,v in buf.items()}
            print(f"\t stage1 step {step} "+" ".join(f"{k} {v:.4f}" for k,v in m.items())+f" elapsed {time.time()-start:.0f}s",flush=True)
            log({**m,"lr":sched.get_last_lr()[0]},step)
            buf={}
        if step%args.save_every==0 or step==max_steps:
            save(step)
    # latent statistics with the EMA decoder's encoder (the encoder is frozen, so they don't depend on the decoder)
    rae.decoder.load_state_dict(ema.state_dict())
    mean,var=latent_stats(rae,data,device,args.stat_images,augment=not args.no_augment)
    torch.save({"decoder":ema.state_dict(),"latent_mean":mean.cpu(),"latent_var":var.cpu(),"args":vars(args),
                "transform":{"a":T.a.tolist(),"mean":T.mean.tolist(),"std":T.std.tolist()}},final_path)
    print(f"wrote {final_path}; latent mean |{mean.abs().mean():.4f}|, var {var.mean():.4f}")
    rae.decoder.eval()
    write_recon(rae,args,device,recon_path)


def write_recon(rae,args,device,path):
    import json
    # reconstruction quality doesn't depend on the stage-2 standardization (decode undoes it)
    m=reconstruction_metrics(rae,args.data,device,limit=args.limit)
    with open(path,"w") as f:
        json.dump(m,f,indent=2)
    print(f"stage-1 reconstruction on the test split: {m}")


@torch.no_grad()
def reconstruction_metrics(rae,data_path,device,batch=32,limit=-1)->dict:
    '''
    RAE's stage-1 evaluation on the test split: rFID (Inception on the RGB renderings), PSNR and SSIM (normalized
    griz, data range = the test images' max - min), plus the error of the reconstructed aperture magnitudes
    '''
    from torchmetrics.functional.image import structural_similarity_index_measure as ssim_fn
    import metrics as M
    import astro_metrics as A
    test=GalaxyData(data_path,"test","none",limit)
    T=test.transform
    y=T.forward(test.flux)
    R=float(y.max()-y.min())
    recs=[]
    for i in range(0,len(y),batch):
        flux=test.flux[i:i+batch].to(device)
        recs.append(rae.decode(rae.encode(flux)).float().cpu())
    rec=torch.cat(recs)
    mse=((rec-y)**2).mean(dim=(1,2,3))
    out={"psnr":float((10*torch.log10(R**2/mse)).mean()),
         "ssim":float(ssim_fn(rec,y,data_range=R)),
         "l1":float((rec-y).abs().mean())}
    inc=M.InceptionFeatures(device)
    f_real=M.batched(inc,test.flux,batch)["pool"]
    f_rec=M.batched(inc,T.inverse(rec),batch)["pool"]
    out["rfid"]=M.frechet_distance(f_real,f_rec)
    fr,fx=test.flux.double().numpy(),T.inverse(rec.double()).numpy()
    for j,b in enumerate(A.BANDS):
        dm=np.array([A.to_magnitude(A.aperture_flux(fx[i,j]))-A.to_magnitude(A.aperture_flux(fr[i,j])) for i in range(len(fr))])
        dm=dm[np.isfinite(dm)]
        out[f"aperture_mag_mae_{b}"]=float(np.abs(dm).mean()) if len(dm) else float("nan")
    out["n"]=len(y)
    return out


def load_stage1(path,device,encoder="aion"):
    st=torch.load(path,map_location="cpu",weights_only=False)
    a=st["args"]
    rae=AIONRAE(a.get("encoder",encoder),a["decoder"],0.0,device).to(device)
    rae.decoder.load_state_dict(st["decoder"])
    rae.set_stats(st["latent_mean"].to(device),st["latent_var"].to(device))
    rae.decoder.eval().requires_grad_(False)
    return rae


def stage2(args,device,dtype):
    max_steps=args.max_steps or 200000
    warmup=args.warmup_steps or 5000
    ema_decay=args.ema_decay or 0.9995
    save_subdir=os.path.join(args.save_dir,args.name)
    ckpt_path=os.path.join(save_subdir,"ckpt.pt")
    if os.path.exists(ckpt_path) and not args.overwrite:
        if torch.load(ckpt_path,map_location="cpu",weights_only=False)["step"]>=max_steps:
            print(f"{ckpt_path} already at --max_steps; nothing to do")
            return
    stage1_path=args.stage1 or os.path.join(save_subdir,"stage1.pt")
    os.makedirs(save_subdir,exist_ok=True)
    rae=load_stage1(stage1_path,device)
    data=GalaxyData(args.data,"train",args.cond,args.limit)
    T=data.transform
    latent_shape=(rae.latent_dim,rae.grid,rae.grid)
    net=build_ditdh(args.model,rae.latent_dim,rae.grid,data.num_classes,args.cond,args.cfg_prob).to(device)
    print(f"{sum(p.numel() for p in net.parameters())/1e6:.1f}M parameters ({args.model}), latent {latent_shape}")
    ema=copy.deepcopy(net).requires_grad_(False).eval()
    transport,sampler=make_transport(latent_shape)
    opt=torch.optim.AdamW(net.parameters(),lr=args.lr,betas=(0.9,0.95),weight_decay=0.0)
    sched=torch.optim.lr_scheduler.LambdaLR(opt,lr_lambda_linear(warmup,max_steps,args.lr,args.final_lr))
    step=0
    if os.path.exists(ckpt_path) and not args.overwrite:
        st=torch.load(ckpt_path,map_location="cpu",weights_only=False)
        net.load_state_dict(st["model"]);ema.load_state_dict(st["ema"]);opt.load_state_dict(st["opt"]);sched.load_state_dict(st["sched"])
        step=st["step"]
        print(f"resuming stage 2 from step {step}")
    meta={"args":vars(args),"num_classes":data.num_classes,"cond":args.cond,"method":"rae","model":args.model,
          "latent_shape":list(latent_shape),"stage1":stage1_path,"transform":{"a":T.a.tolist(),"mean":T.mean.tolist(),"std":T.std.tolist()}}
    log=make_logger(args)
    scaler=torch.amp.GradScaler(enabled=dtype==torch.float16)

    def save(step):
        torch.save({"model":net.state_dict(),"ema":ema.state_dict(),"opt":opt.state_dict(),"sched":sched.state_dict(),
                    "step":step,"meta":meta},ckpt_path+".tmp")
        os.replace(ckpt_path+".tmp",ckpt_path)
        print(f"saved stage 2 step {step}")

    loader=train_loader(data,args.batch_size,args.seed,start_step=step)
    start=time.time()
    buf=[]
    net.train()
    while step<max_steps:
        flux,y,_=next(loader)
        flux=flux.to(device);y=y.to(device)
        if not args.no_augment:
            flux=dihedral(flux,torch.randint(0,8,(flux.shape[0],),device=device))
        z=rae.encode(flux)
        opt.zero_grad(set_to_none=True)
        loss=0.0
        for zc,yc in zip(z.chunk(args.grad_accum),y.chunk(args.grad_accum)):
            with torch.autocast(device_type=device.type,dtype=dtype,enabled=dtype!=torch.float32):
                # each chunk's mean, weighted by its share of the batch: the gradient of the full batch's mean
                lc=transport.training_losses(net,zc,dict(y=yc))["loss"].mean()*(zc.shape[0]/z.shape[0])
            scaler.scale(lc).backward()
            loss=loss+lc.detach()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(net.parameters(),args.clip_grad)
        scaler.step(opt)
        scaler.update()
        sched.step()
        ema_update(ema,net,ema_decay)
        step+=1
        buf.append(loss.item())
        if step%args.log_every==0:
            print(f"\t stage2 step {step} loss {np.mean(buf):.4f} elapsed {time.time()-start:.0f}s",flush=True)
            log({"loss":float(np.mean(buf)),"lr":sched.get_last_lr()[0]},step)
            buf=[]
        if step%args.save_every==0 or step==max_steps:
            save(step)
        if step%args.snapshot_every==0 or step==max_steps:
            torch.save({"ema":ema.state_dict(),"step":step,"meta":meta},os.path.join(save_subdir,f"ema_{step:07d}.pt"))
    open(os.path.join(save_subdir,"DONE"),"w").write(f"{step}\n")


def main(args):
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    precision=resolve_precision(args.mixed_precision)
    dtype={"no":torch.float32,"fp16":torch.float16,"bf16":torch.bfloat16}[precision]
    (stage1 if args.stage==1 else stage2)(args,device,dtype)


if __name__=="__main__":
    print_details()
    start=time.time()
    args=parser.parse_args()
    print(args)
    main(args)
    seconds=time.time()-start
    print(f"successful generating:) time elapsed: {seconds} seconds = {seconds/3600} hours")
    print("all done!")

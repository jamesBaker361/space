'''
train a pixel-space SiT on the galaxy images (normalized griz, 4x96x96), plain or with a frozen foundation model:

    --method plain   the denoising loss only (the control)
    --method repa    + proj_coeff * REPA's alignment: the negative cosine similarity, per token, between an MLP of
                     block `encoder_depth`'s hidden states and the encoder's patch features of the clean image
                     (Yu et al. 2025)
    --method reg     + REG (Wu et al. 2025): the encoder's global token is noised with the same t and noise level as
                     the image, prepended as a token, denoised by its own head (cls_coeff * its velocity loss),
                     and aligned together with the patches ([global, patches] against [token 0, patch tokens])
    --encoder aion | dinov2 (foundation.py)

the losses are a line-for-line port of REPA/loss.py SILoss and REG/loss.py SILoss (test_train_sit.py checks they
give the same numbers); the port exists because REPA's SILoss divides by len(zs) and so can't run --method plain

linear path, velocity prediction, uniform t (REPA's defaults); AdamW 1e-4, no weight decay, grad clip 1, EMA 0.9999;
random rotations/flips of the galaxies (dihedral group), applied before the encoder sees them. Resumable: a
requeued job continues from weights/<name>/ckpt.pt (same data order); EMA snapshots are kept at every
--snapshot_every steps for convergence curves (sample.py --step)

usage: sbatch runpygpu_chip_heavy.sh train_sit.py --method repa --encoder aion --name repa_aion_class
'''
import os
import copy
import json
import time
import argparse
import numpy as np
import torch
import torch.nn.functional as F
from accelerate import Accelerator
from experiment_helpers.gpu_details import print_details
from data import GalaxyData,train_loader,dihedral
from models import build_sit,sit_forward,null_condition
from foundation import load_encoder
from render import flux_to_rgb

parser=argparse.ArgumentParser()
parser.add_argument("--data",type=str,default="data/galaxy10_ls.h5")
parser.add_argument("--cond",type=str,default="class",choices=["class","class10","redshift","none"])
parser.add_argument("--method",type=str,default="repa",choices=["plain","repa","reg"])
parser.add_argument("--encoder",type=str,default="aion",help="aion | dinov2 (optionally aion:<hf id>, dinov2:<arch>)")
parser.add_argument("--model",type=str,default="SiT-B/4")
parser.add_argument("--encoder_depth",type=int,default=4,help="block whose output is aligned (REPA/REG use 4 for SiT-B, 8 for L/XL)")
parser.add_argument("--projector_dim",type=int,default=2048)
parser.add_argument("--proj_coeff",type=float,default=0.5)
parser.add_argument("--cls_coeff",type=float,default=0.03,help="REG's --cls: weight of the class-token denoising loss")
parser.add_argument("--cls_norm",type=str,default="none",choices=["none","standardize"],
                    help="REG: standardize the global token per dimension with training-set statistics before noising it")
parser.add_argument("--path_type",type=str,default="linear",choices=["linear","cosine"])
parser.add_argument("--weighting",type=str,default="uniform",choices=["uniform","lognormal"])
parser.add_argument("--cfg_prob",type=float,default=0.1)
parser.add_argument("--batch_size",type=int,default=128)
parser.add_argument("--lr",type=float,default=1e-4)
parser.add_argument("--adam_beta1",type=float,default=0.9)
parser.add_argument("--adam_beta2",type=float,default=0.999)
parser.add_argument("--max_grad_norm",type=float,default=1.0)
parser.add_argument("--max_steps",type=int,default=200000)
parser.add_argument("--ema_decay",type=float,default=0.9999)
parser.add_argument("--no_augment",action="store_true")
parser.add_argument("--save_every",type=int,default=5000,help="overwrite the resumable checkpoint")
parser.add_argument("--snapshot_every",type=int,default=25000,help="keep an EMA copy (ema_<step>.pt)")
parser.add_argument("--log_every",type=int,default=100)
parser.add_argument("--sample_every",type=int,default=10000,help="log a grid of EMA samples (ODE, 50 steps)")
parser.add_argument("--mixed_precision",type=str,default="auto",choices=["auto","no","fp16","bf16"])
parser.add_argument("--encoder_precision",type=str,default="auto",choices=["auto","fp32","bf16"])
parser.add_argument("--name",type=str,required=True)
parser.add_argument("--save_dir",type=str,default="weights")
parser.add_argument("--project_name",type=str,default="space")
parser.add_argument("--no_wandb",action="store_true")
parser.add_argument("--limit",type=int,default=-1)
parser.add_argument("--seed",type=int,default=0)
parser.add_argument("--overwrite",action="store_true")


def mean_flat(x):
    return torch.mean(x,dim=list(range(1,x.dim())))


def interpolant(t,path_type):
    if path_type=="linear":
        return 1-t,t,-1,1
    return torch.cos(t*np.pi/2),torch.sin(t*np.pi/2),-np.pi/2*torch.sin(t*np.pi/2),np.pi/2*torch.cos(t*np.pi/2)


def sample_time(n,weighting,path_type,device,dtype):
    if weighting=="uniform":
        t=torch.rand((n,1,1,1))
    else:
        sigma=torch.randn((n,1,1,1)).exp()
        t=sigma/(1+sigma) if path_type=="linear" else 2/np.pi*torch.atan(sigma)
    return t.to(device=device,dtype=dtype)


def sit_loss(net,images,y,zs,cls_token=None,path_type="linear",weighting="uniform"):
    '''
    REPA SILoss (cls_token None) / REG SILoss: returns (denoising (B,), projection (scalar), cls denoising (B,) or None)
    zs: list of (B, T, D) targets (REG: [global, patches] concatenated, T = 1 + patches), [] for plain
    '''
    time_input=sample_time(images.shape[0],weighting,path_type,images.device,images.dtype)
    noises=torch.randn_like(images)
    alpha_t,sigma_t,d_alpha_t,d_sigma_t=interpolant(time_input,path_type)
    model_input=alpha_t*images+sigma_t*noises
    model_target=d_alpha_t*images+d_sigma_t*noises
    cls_input=cls_target=None
    if cls_token is not None:
        noises_cls=torch.randn_like(cls_token)
        a,s=alpha_t.squeeze(-1).squeeze(-1),sigma_t.squeeze(-1).squeeze(-1)
        da=d_alpha_t.squeeze(-1).squeeze(-1) if torch.is_tensor(d_alpha_t) else d_alpha_t
        ds=d_sigma_t.squeeze(-1).squeeze(-1) if torch.is_tensor(d_sigma_t) else d_sigma_t
        cls_input=a*cls_token+s*noises_cls
        cls_target=da*cls_token+ds*noises_cls
    out,zs_tilde,cls_out=sit_forward(net,model_input,time_input.flatten(),y,cls_input)
    denoising=mean_flat((out-model_target)**2)
    proj=torch.zeros((),device=images.device)
    if len(zs)>0:
        bsz=zs[0].shape[0]
        for z,z_tilde in zip(zs,zs_tilde):
            for z_j,z_tilde_j in zip(z,z_tilde):
                z_tilde_j=F.normalize(z_tilde_j,dim=-1)
                z_j=F.normalize(z_j,dim=-1)
                proj=proj+mean_flat(-(z_j*z_tilde_j).sum(dim=-1))
        proj=proj/(len(zs)*bsz)
    cls_loss=mean_flat((cls_out-cls_target)**2) if cls_token is not None else None
    return denoising,proj,cls_loss


def resolve_precision(choice:str)->str:
    if choice!="auto":
        return choice
    if torch.cuda.is_available():
        return "bf16" if torch.cuda.is_bf16_supported() else "fp16"
    return "no"


@torch.no_grad()
def global_token_stats(encoder,data,device,n:int=2048,batch:int=64):
    # per-dimension mean/std of the encoder's global token over (unaugmented) training images
    feats=[]
    for i in range(0,min(n,len(data)),batch):
        feats.append(encoder(data.flux[i:i+batch].to(device))["global"].float())
    feats=torch.cat(feats)
    return feats.mean(0),feats.std(0).clamp(min=1e-6)


def main(args):
    save_subdir=os.path.join(args.save_dir,args.name)
    ckpt_path=os.path.join(save_subdir,"ckpt.pt")
    if not args.overwrite and os.path.exists(ckpt_path):
        done=torch.load(ckpt_path,map_location="cpu",weights_only=False)["step"]
        if done>=args.max_steps:
            print(f"{save_subdir} already trained to step {done} >= --max_steps {args.max_steps}; nothing to do")
            return
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    precision=resolve_precision(args.mixed_precision)
    accelerator=Accelerator(mixed_precision=precision,log_with=None if args.no_wandb else "wandb")
    device=accelerator.device
    torch.manual_seed(args.seed)
    if not args.no_wandb:
        accelerator.init_trackers(project_name=args.project_name,config=vars(args),init_kwargs={"wandb":{"name":args.name,"id":args.name.replace("/","_"),"resume":"allow"}})

    data=GalaxyData(args.data,"train",args.cond,args.limit)
    T=data.transform
    print(f"{len(data)} training galaxies, cond {args.cond} ({data.num_classes} classes), precision {precision}")

    encoder=None
    z_dim=768
    cls_mean=cls_std=None
    if args.method!="plain":
        encoder=load_encoder(args.encoder,device,precision=args.encoder_precision)
        z_dim=encoder.dim
        probe=encoder(data.flux[:8].to(device))
        assert probe["patch"].shape[1:]==(576,z_dim),f"{args.encoder} patch features {tuple(probe['patch'].shape)} don't match the 24x24 grid"
        if args.method=="reg":
            g_mean,g_std=global_token_stats(encoder,data,device)
            print(f"global token: |mean| {g_mean.abs().mean():.4f}, mean per-dim std {g_std.mean():.4f}, rms {(g_mean**2+g_std**2).mean().sqrt():.4f}")
            if args.cls_norm=="standardize":
                cls_mean,cls_std=g_mean,g_std

    net=build_sit(args.method,args.model,args.cond,data.num_classes,z_dim=z_dim,encoder_depth=args.encoder_depth,
                  projector_dim=args.projector_dim,class_dropout_prob=args.cfg_prob)
    assert net.x_embedder.num_patches==576 or args.method=="plain",\
        f"{args.model} makes {net.x_embedder.num_patches} tokens; alignment needs the 24x24 grid (use a */4 model)"
    print(f"{sum(p.numel() for p in net.parameters())/1e6:.1f}M parameters ({args.model}, {args.method})")
    ema=copy.deepcopy(net).requires_grad_(False)
    optimizer=torch.optim.AdamW(net.parameters(),lr=args.lr,betas=(args.adam_beta1,args.adam_beta2),weight_decay=0.,eps=1e-8)

    step=0
    os.makedirs(save_subdir,exist_ok=True)
    if not args.overwrite and os.path.exists(ckpt_path):
        state=torch.load(ckpt_path,map_location="cpu",weights_only=False)
        net.load_state_dict(state["model"])
        ema.load_state_dict(state["ema"])
        optimizer.load_state_dict(state["opt"])
        step=state["step"]
        if state.get("cls_mean") is not None:
            cls_mean,cls_std=state["cls_mean"],state["cls_std"]
        print(f"resuming {save_subdir} from step {step}")
    net,optimizer=accelerator.prepare(net,optimizer)
    ema=ema.to(device).eval()
    if cls_mean is not None:
        cls_mean,cls_std=cls_mean.to(device),cls_std.to(device)
    meta={"args":vars(args),"num_classes":data.num_classes,"z_dim":z_dim,"cond":args.cond,"method":args.method,
          "model":args.model,"transform":{"a":T.a.tolist(),"mean":T.mean.tolist(),"std":T.std.tolist()}}

    def save(step:int):
        if not accelerator.is_main_process:
            return
        state={"model":accelerator.unwrap_model(net).state_dict(),"ema":ema.state_dict(),"opt":optimizer.state_dict(),
               "step":step,"meta":meta,"cls_mean":cls_mean,"cls_std":cls_std}
        torch.save(state,ckpt_path+".tmp")
        os.replace(ckpt_path+".tmp",ckpt_path)
        print(f"saved step {step}")

    def snapshot(step:int):
        if accelerator.is_main_process:
            torch.save({"ema":ema.state_dict(),"step":step,"meta":meta,"cls_mean":cls_mean,"cls_std":cls_std},
                       os.path.join(save_subdir,f"ema_{step:07d}.pt"))

    from samplers import sample_sit
    n_vis=min(16,len(data))
    vis_cond=data.condition(torch.arange(n_vis)).to(device)
    vis_noise_seed=0

    def log_samples(step):
        ema.eval()
        with torch.no_grad(),accelerator.autocast():
            x,_=sample_sit(ema,n_vis,vis_cond,null_condition(args.cond,data.num_classes,n_vis,device),(4,96,96),device,
                           mode="ode",num_steps=50,cls_dim=z_dim,generator=torch.Generator(device=device).manual_seed(vis_noise_seed))
        rgb=flux_to_rgb(T.inverse(x.float()).float())
        import wandb
        import torchvision
        grid=torchvision.utils.make_grid(rgb,nrow=4)
        accelerator.log({"samples":wandb.Image(grid.permute(1,2,0).cpu().numpy())},step=step)

    loader=train_loader(data,args.batch_size,args.seed,start_step=step)
    net.train()
    start=time.time()
    buf={"loss":[],"denoise":[],"proj":[],"cls":[]}
    while step<args.max_steps:
        flux,y,_=next(loader)
        flux=flux.to(device)
        y=y.to(device)
        if not args.no_augment:
            flux=dihedral(flux,torch.randint(0,8,(flux.shape[0],),device=device))
        x=T.forward(flux)
        zs=[]
        cls_token=None
        if encoder is not None:
            with torch.no_grad():
                feats=encoder(flux)
            patch=feats["patch"]
            if args.method=="reg":
                cls_token=feats["global"]
                if cls_mean is not None:
                    cls_token=(cls_token-cls_mean)/cls_std
                # REG aligns [class token, patches]; its SiT's token 0 is the class token
                patch=torch.cat([cls_token.unsqueeze(1),patch],dim=1)
            zs=[patch]
        with accelerator.autocast():
            denoise,proj,cls_loss=sit_loss(net,x,y,zs,cls_token,args.path_type,args.weighting)
            loss=denoise.mean()+args.proj_coeff*proj
            if cls_loss is not None:
                loss=loss+args.cls_coeff*cls_loss.mean()
        accelerator.backward(loss)
        if accelerator.sync_gradients:
            accelerator.clip_grad_norm_(net.parameters(),args.max_grad_norm)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        with torch.no_grad():
            for p_ema,p in zip(ema.parameters(),accelerator.unwrap_model(net).parameters()):
                p_ema.mul_(args.ema_decay).add_(p.detach(),alpha=1-args.ema_decay)
        step+=1
        buf["loss"].append(loss.item())
        buf["denoise"].append(denoise.mean().item())
        buf["proj"].append(float(proj.detach()) if torch.is_tensor(proj) else float(proj))
        if cls_loss is not None:
            buf["cls"].append(cls_loss.mean().item())
        if step%args.log_every==0:
            logs={k:float(np.mean(v)) for k,v in buf.items() if v}
            accelerator.print(f"\t step {step} "+" ".join(f"{k} {v:.4f}" for k,v in logs.items())+f" elapsed {time.time()-start:.0f}s")
            accelerator.log(logs,step=step)
            buf={k:[] for k in buf}
        if step%args.save_every==0 or step==args.max_steps:
            save(step)
        if step%args.snapshot_every==0 or step==args.max_steps:
            snapshot(step)
        if not args.no_wandb and args.sample_every>0 and step%args.sample_every==0:
            log_samples(step)
            net.train()
    if accelerator.is_main_process:
        # what scripts/ checks before sampling
        open(os.path.join(save_subdir,"DONE"),"w").write(f"{step}\n")
    accelerator.end_training()


if __name__=="__main__":
    print_details()
    start=time.time()
    args=parser.parse_args()
    print(args)
    main(args)
    seconds=time.time()-start
    print(f"successful generating:) time elapsed: {seconds} seconds = {seconds/3600} hours")
    print("all done!")

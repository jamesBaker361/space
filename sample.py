'''
generate the evaluation samples of a trained run (any kind: SiT plain/REPA/REG, RAE, astroddpm, GalCatDiff; AstroGen
samples come from astrogen_run.py in the same format)

one sample per test galaxy (x --n_rep), conditioned on that galaxy's class or redshift, so every sample has a matched
real galaxy (GalCatDiff evaluates on as many samples as test images; AstroGen's BCD needs matched pairs).
Unconditional models (astroddpm) draw the same number of samples; their pairing is arbitrary.

defaults are each method's evaluation sampler: SiT models REPA/REG's Euler-Maruyama SDE with 250 steps, RAE its
Euler ODE with 50 steps, the DDPM baselines their full 1000-step ancestral chains. Guidance is off by default
(--cfg_scale 1) for all of them; scripts/ also runs each method's published guided setting

-> outputs/<run>/samples_<tag>.npz: y (N,4,96,96) normalized images (data.FluxTransform), ref (index into the test
   set), row (dataset row), label (class), redshift, cond, meta (json)
usage: sbatch runpygpu_chip.sh sample.py --run repa_aion_class [--step 100000]
'''
import os
import json
import time
import argparse
import numpy as np
import torch
from experiment_helpers.gpu_details import print_details
from data import GalaxyData

parser=argparse.ArgumentParser()
parser.add_argument("--run",type=str,required=True,help="run name (weights/<run>)")
parser.add_argument("--step",type=int,default=0,help="EMA snapshot ema_<step>.pt; 0: the final checkpoint")
parser.add_argument("--data",type=str,default="data/galaxy10_ls.h5")
parser.add_argument("--eval_cond",type=str,default="",help="test set / conditioning to sample: class|class10|redshift (default: the run's)")
parser.add_argument("--n_rep",type=int,default=1)
parser.add_argument("--batch_size",type=int,default=64)
parser.add_argument("--mode",type=str,default="sde",choices=["sde","ode"],help="SiT sampler")
parser.add_argument("--num_steps",type=int,default=0,help="0: 250 (SiT SDE) / 50 (SiT ODE, RAE)")
parser.add_argument("--heun",action="store_true")
parser.add_argument("--cfg_scale",type=float,default=1.0)
parser.add_argument("--guidance_low",type=float,default=0.0)
parser.add_argument("--guidance_high",type=float,default=1.0)
parser.add_argument("--cls_cfg_scale",type=float,default=0.0,help="REG: guidance on the class token")
parser.add_argument("--tag",type=str,default="",help="output suffix (e.g. guided)")
parser.add_argument("--save_dir",type=str,default="weights")
parser.add_argument("--output_dir",type=str,default="outputs")
parser.add_argument("--limit",type=int,default=-1,help="only the first N test galaxies (testing)")
parser.add_argument("--seed",type=int,default=0)
parser.add_argument("--overwrite",action="store_true")


def save_samples(out_dir:str,tag:str,y:torch.Tensor,test:GalaxyData,ref:np.ndarray,meta:dict):
    os.makedirs(out_dir,exist_ok=True)
    path=os.path.join(out_dir,f"samples_{tag}.npz")
    ref=np.asarray(ref)
    r=torch.as_tensor(ref)
    np.savez(path+".tmp.npz",y=y.float().cpu().numpy(),ref=ref,row=test.index[ref],
             label=test.class_labels(r).numpy() if test.cond!="redshift" else test.label6[r].numpy(),
             label10=test.label10[r].numpy(),redshift=test.redshift[r].numpy(),cond=test.cond,
             meta=json.dumps(meta,default=str))
    os.replace(path+".tmp.npz",path)
    print(f"wrote {path}: {tuple(y.shape)}")
    return path


def checkpoint_path(args):
    d=os.path.join(args.save_dir,args.run)
    return os.path.join(d,f"ema_{args.step:07d}.pt") if args.step else os.path.join(d,"ckpt.pt")


def load_generator(args,device):
    '''
    -> (meta, fn(cond_batch, generator) -> normalized images (B,4,96,96))
    '''
    st=torch.load(checkpoint_path(args),map_location="cpu",weights_only=False)
    meta=st["meta"]
    method=meta["method"]
    num_classes=meta["num_classes"]
    cond=meta["cond"]
    from models import null_condition
    if method in ("plain","repa","reg"):
        from models import build_sit
        from samplers import sample_sit
        a=meta["args"]
        net=build_sit(method,meta["model"],cond,num_classes,z_dim=meta["z_dim"],encoder_depth=a["encoder_depth"],
                      projector_dim=a["projector_dim"],class_dropout_prob=a["cfg_prob"]).to(device)
        net.load_state_dict(st["ema"])
        net.eval()
        steps=args.num_steps or (250 if args.mode=="sde" else 50)

        def gen(c,g):
            x,_=sample_sit(net,len(c),c,null_condition(cond,num_classes,len(c),device),(4,96,96),device,mode=args.mode,
                           num_steps=steps,cfg_scale=args.cfg_scale,guidance_low=args.guidance_low,
                           guidance_high=args.guidance_high,cls_dim=meta["z_dim"],cls_cfg_scale=args.cls_cfg_scale,
                           heun=args.heun,generator=g)
            return x.float()
        return meta,gen,{"sampler":args.mode,"num_steps":steps}
    if method=="rae":
        from rae import build_ditdh,make_transport,sample_ditdh
        from train_rae import load_stage1
        rae=load_stage1(meta["stage1"],device)
        shape=tuple(meta["latent_shape"])
        a=meta["args"]
        net=build_ditdh(meta["model"],shape[0],shape[1],num_classes,cond,a["cfg_prob"]).to(device)
        net.load_state_dict(st["ema"])
        net.eval()
        _,sampler=make_transport(shape)
        steps=args.num_steps or 50

        def gen(c,g):
            z=sample_ditdh(net,sampler,len(c),c,null_condition(cond,num_classes,len(c),device),shape,device,num_steps=steps,
                           cfg_scale=args.cfg_scale,cfg_interval=(args.guidance_low,args.guidance_high),generator=g)
            with torch.no_grad():
                return rae.decode(z).float()
        return meta,gen,{"sampler":"ode_euler","num_steps":steps}
    if method in ("astroddpm","galcatdiff"):
        from baselines import build,sample,BoundedTransform
        diffusion=build(method,num_classes).to(device)
        diffusion.load_state_dict(st["ema"])
        diffusion.eval()
        B=BoundedTransform(meta["bounded"]["lo"],meta["bounded"]["hi"])

        def gen(c,g):
            # the repos' samplers draw from the global RNG: seed it per batch instead
            torch.manual_seed(int(torch.randint(0,2**31-1,(1,),generator=g,device=g.device).item()))
            return B.inverse(sample(method,diffusion,c,cond_scale=args.cfg_scale).float())
        return meta,gen,{"sampler":"ancestral","num_steps":1000}
    raise ValueError(f"unknown method {method}")


def main(args):
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    st_meta=torch.load(checkpoint_path(args),map_location="cpu",weights_only=False)["meta"]
    model_cond=st_meta["cond"]
    eval_cond=args.eval_cond or model_cond
    assert eval_cond in ("class","class10","redshift"),"unconditional runs need --eval_cond (the test set to match)"
    if model_cond!="none":
        assert model_cond==eval_cond,f"run conditioned on {model_cond}, asked to sample {eval_cond}"
    tag=(str(args.step) if args.step else "final")+(f"_{args.tag}" if args.tag else "")
    # an unconditional run is sampled once per test set: outputs/<run>_<eval_cond>
    out_dir=os.path.join(args.output_dir,args.run if model_cond!="none" else f"{args.run}_{eval_cond}")
    path=os.path.join(out_dir,f"samples_{tag}.npz")
    if os.path.exists(path) and not args.overwrite:
        print(f"{path} exists; nothing to do")
        return
    test=GalaxyData(args.data,"test",eval_cond,args.limit)
    meta,gen,info=load_generator(args,device)
    ref=np.repeat(np.arange(len(test)),args.n_rep)
    ys=[]
    start=time.time()
    for b,i in enumerate(range(0,len(ref),args.batch_size)):
        r=torch.as_tensor(ref[i:i+args.batch_size])
        c=test.condition(r) if model_cond!="none" else torch.zeros(len(r),dtype=torch.long)
        g=torch.Generator(device=device).manual_seed(args.seed*1000003+b)
        ys.append(gen(c.to(device),g).cpu())
        print(f"\t{i+len(r)}/{len(ref)} elapsed {time.time()-start:.0f}s",flush=True)
    y=torch.cat(ys)
    finite=torch.isfinite(y).all(dim=(1,2,3))
    if not finite.all():
        print(f"warning: {int((~finite).sum())} samples have non-finite pixels")
    save_samples(out_dir,tag,y,test,ref,{**{k:v for k,v in meta.items() if k!="transform"},**info,"step":args.step,
                                          "cfg_scale":args.cfg_scale,"guidance":[args.guidance_low,args.guidance_high],
                                          "cls_cfg_scale":args.cls_cfg_scale,"eval_cond":eval_cond,"n_rep":args.n_rep})


if __name__=="__main__":
    print_details()
    start=time.time()
    args=parser.parse_args()
    print(args)
    main(args)
    seconds=time.time()-start
    print(f"successful generating:) time elapsed: {seconds} seconds = {seconds/3600} hours")
    print("all done!")

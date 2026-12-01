'''
the PyTorch baselines, retrained on our data with their own networks, diffusion code and recipes (imported from the
submodules), in this repo's data pipeline (same images, split and dihedral augmentation as every other model):

    astroddpm   Smith et al. 2022: astroddpm/denoising_diffusion_pytorch.py Unet(dim 64, mults 1,2,4,8) +
                GaussianDiffusion (cosine schedule, 1000 steps, L1 noise loss); Adam 2e-5, batch 56 x 2 accumulation,
                EMA 0.995 every 10 steps from step 2000; unconditional (as published), 1000-step ancestral sampling
    galcatdiff  Fan et al. 2025: GalCatDiff/models.py class-conditional Unet (dim 64, mults 1,2,4, Astro-RAB, CFG
                dropout 0.1) + GaussianDiffusion (cosine, 1000 steps, epsilon prediction, MSE); Adam 1e-4, batch 32,
                EMA 0.995 every 10 steps from 2000, 100k steps (their recipe; best FID at 80k); ancestral sampling,
                guidance scale 1 by default (their infer.py default; their training previews use 6)

both expect images in [-1, 1] and clamp x0 to it while sampling, so they see our normalized images min-max scaled
per band to [-1, 1] with the training set's extremes (BoundedTransform: no training pixel is clipped)

usage: sbatch runpygpu_chip_heavy.sh baselines.py --baseline galcatdiff --name galcatdiff_class
'''
import os
import copy
import time
import argparse
import numpy as np
import torch
from experiment_helpers.gpu_details import print_details
from data import GalaxyData,train_loader,dihedral
from models import load_module

RECIPES={
    "astroddpm":dict(lr=2e-5,batch_size=56,grad_accum=2,ema_decay=0.995,ema_every=10,ema_start=2000,max_steps=200000),
    "galcatdiff":dict(lr=1e-4,batch_size=32,grad_accum=1,ema_decay=0.995,ema_every=10,ema_start=2000,max_steps=100000),
}


class BoundedTransform:
    '''
    normalized image y <-> [-1, 1] per band, with the training set's min/max of y
    '''
    def __init__(self,lo,hi):
        self.lo=torch.as_tensor(lo,dtype=torch.float32).view(-1,1,1)
        self.hi=torch.as_tensor(hi,dtype=torch.float32).view(-1,1,1)

    @classmethod
    def fit(cls,y:torch.Tensor):
        return cls(y.amin(dim=(0,2,3)),y.amax(dim=(0,2,3)))

    def forward(self,y):
        lo,hi=self.lo.to(y.device),self.hi.to(y.device)
        return (2*(y-lo)/(hi-lo)-1).clamp(-1,1)

    def inverse(self,b):
        lo,hi=self.lo.to(b.device),self.hi.to(b.device)
        return (b.clamp(-1,1)+1)/2*(hi-lo)+lo

    def state(self):
        return {"lo":self.lo.flatten().tolist(),"hi":self.hi.flatten().tolist()}


def astroddpm_module():
    return load_module("astroddpm_ddpm","astroddpm/denoising_diffusion_pytorch.py")


def galcatdiff_module():
    return load_module("galcatdiff_models","GalCatDiff/models.py")


def build(baseline:str,num_classes:int,image_size:int=96,channels:int=4):
    if baseline=="astroddpm":
        m=astroddpm_module()
        unet=m.Unet(dim=64,dim_mults=(1,2,4,8),channels=channels)
        return m.GaussianDiffusion(unet,image_size=image_size,channels=channels,timesteps=1000,loss_type="l1")
    if baseline=="galcatdiff":
        m=galcatdiff_module()
        unet=m.Unet(dim=64,num_classes=num_classes,dim_mults=(1,2,4),channels=channels,cond_drop_prob=0.1)
        return m.GaussianDiffusion(unet,image_size=image_size,timesteps=1000,sampling_timesteps=None,objective="pred_noise",
                                   beta_schedule="cosine",ddim_sampling_eta=1.0)
    raise ValueError(baseline)


def loss_fn(baseline,diffusion,x,y):
    if baseline=="astroddpm":
        return diffusion(x)
    return diffusion(x,classes=y)


@torch.no_grad()
def sample(baseline,diffusion,cond,cond_scale:float=1.0,rescaled_phi:float=0.0):
    '''
    -> (n, C, H, W) in [-1, 1], the repos' own samplers (full ancestral chains)
    '''
    if baseline=="astroddpm":
        return diffusion.sample(diffusion.image_size,batch_size=len(cond))
    # GalCatDiff returns [0, 1]
    return diffusion.sample(cond,cond_scale=cond_scale,rescaled_phi=rescaled_phi)*2-1


parser=argparse.ArgumentParser()
parser.add_argument("--baseline",type=str,required=True,choices=list(RECIPES))
parser.add_argument("--data",type=str,default="data/galaxy10_ls.h5")
parser.add_argument("--cond",type=str,default="class",choices=["class","class10","none"])
parser.add_argument("--max_steps",type=int,default=0,help="0: the recipe's")
parser.add_argument("--batch_size",type=int,default=0,help="0: the recipe's")
parser.add_argument("--save_every",type=int,default=5000)
parser.add_argument("--snapshot_every",type=int,default=25000)
parser.add_argument("--log_every",type=int,default=100)
parser.add_argument("--name",type=str,required=True)
parser.add_argument("--save_dir",type=str,default="weights")
parser.add_argument("--project_name",type=str,default="space")
parser.add_argument("--no_wandb",action="store_true")
parser.add_argument("--no_augment",action="store_true")
parser.add_argument("--limit",type=int,default=-1)
parser.add_argument("--seed",type=int,default=0)
parser.add_argument("--overwrite",action="store_true")


def main(args):
    r=dict(RECIPES[args.baseline])
    if args.max_steps:
        r["max_steps"]=args.max_steps
    if args.batch_size:
        r["batch_size"]=args.batch_size
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    save_subdir=os.path.join(args.save_dir,args.name)
    ckpt_path=os.path.join(save_subdir,"ckpt.pt")
    if os.path.exists(ckpt_path) and not args.overwrite:
        if torch.load(ckpt_path,map_location="cpu",weights_only=False)["step"]>=r["max_steps"]:
            print(f"{ckpt_path} already at max_steps; nothing to do")
            return
    os.makedirs(save_subdir,exist_ok=True)
    cond=args.cond if args.baseline=="galcatdiff" else "none"
    data=GalaxyData(args.data,"train",cond,args.limit)
    T=data.transform
    B=BoundedTransform.fit(T.forward(data.flux))
    diffusion=build(args.baseline,data.num_classes).to(device)
    ema=copy.deepcopy(diffusion).requires_grad_(False).eval()
    opt=torch.optim.Adam(diffusion.parameters(),lr=r["lr"])
    print(f"{args.baseline}: {sum(p.numel() for p in diffusion.parameters())/1e6:.1f}M parameters, recipe {r}")
    meta={"args":vars(args),"recipe":r,"method":args.baseline,"cond":cond,"num_classes":data.num_classes,
          "bounded":B.state(),"transform":{"a":T.a.tolist(),"mean":T.mean.tolist(),"std":T.std.tolist()}}
    step=0
    if os.path.exists(ckpt_path) and not args.overwrite:
        st=torch.load(ckpt_path,map_location="cpu",weights_only=False)
        diffusion.load_state_dict(st["model"]);ema.load_state_dict(st["ema"]);opt.load_state_dict(st["opt"])
        step=st["step"]
        print(f"resuming from step {step}")
    log=lambda d,s:None
    if not args.no_wandb:
        import wandb
        wandb.init(project=args.project_name,name=args.name,config=meta,id=args.name.replace("/","_"),resume="allow")
        log=lambda d,s:wandb.log(d,step=s)

    def save(step):
        torch.save({"model":diffusion.state_dict(),"ema":ema.state_dict(),"opt":opt.state_dict(),"step":step,"meta":meta},ckpt_path+".tmp")
        os.replace(ckpt_path+".tmp",ckpt_path)
        print(f"saved step {step}")

    # one loader batch per accumulation micro-step: the loader's position is step * grad_accum batches
    loader=train_loader(data,r["batch_size"],args.seed,start_step=step*r["grad_accum"])
    diffusion.train()
    start=time.time()
    buf=[]
    while step<r["max_steps"]:
        total=0.0
        for _ in range(r["grad_accum"]):
            flux,y,_=next(loader)
            flux=flux.to(device);y=y.to(device)
            if not args.no_augment:
                flux=dihedral(flux,torch.randint(0,8,(flux.shape[0],),device=device))
            x=B.forward(T.forward(flux))
            loss=loss_fn(args.baseline,diffusion,x,y)
            (loss/r["grad_accum"]).backward()
            total+=loss.item()/r["grad_accum"]
        opt.step()
        opt.zero_grad(set_to_none=True)
        # the repos' EMA: copy the weights until ema_start, then decay every ema_every steps
        if step%r["ema_every"]==0:
            with torch.no_grad():
                if step<r["ema_start"]:
                    ema.load_state_dict(diffusion.state_dict())
                else:
                    for p_ema,p in zip(ema.parameters(),diffusion.parameters()):
                        p_ema.mul_(r["ema_decay"]).add_(p.detach(),alpha=1-r["ema_decay"])
        step+=1
        buf.append(total)
        if step%args.log_every==0:
            print(f"\t step {step} loss {np.mean(buf):.4f} elapsed {time.time()-start:.0f}s",flush=True)
            log({"loss":float(np.mean(buf))},step)
            buf=[]
        if step%args.save_every==0 or step==r["max_steps"]:
            save(step)
        if step%args.snapshot_every==0 or step==r["max_steps"]:
            torch.save({"ema":ema.state_dict(),"step":step,"meta":meta},os.path.join(save_subdir,f"ema_{step:07d}.pt"))
    open(os.path.join(save_subdir,"DONE"),"w").write(f"{step}\n")


if __name__=="__main__":
    print_details()
    start=time.time()
    args=parser.parse_args()
    print(args)
    main(args)
    seconds=time.time()-start
    print(f"successful generating:) time elapsed: {seconds} seconds = {seconds/3600} hours")
    print("all done!")

'''
AstroGen (Yang et al. 2026) on our data: their JAX/Flax code, configs and trainer (AstroGen/astrogen), run in a
separate conda env (scripts/setup_astrogen_env.sh; JAX and PyTorch-CUDA don't share an env well). Redshift-
conditioned only, as published: their networks take one continuous label.

    --model ddpm   their DDPM baseline (Lizarraga et al. UNet, beta 1e-4..0.02, 1000 steps, Huber loss; their
                   inference sampler choices: ddpm (1000 steps), ddim (60), dpm++ (30), deis (30))
    --model pmf    their one-step pixel MeanFlow (DDPM-style UNet, 1 NFE, omega 7, t in [0.1, 0.7])

what changes from their configs: the data (our normalized griz 4x96x96 instead of HSC 5x64x64), so in/out channels
4 and image_resolution 96; their samplers hardcode (64, 64, 5) noise, which is replaced by this shape (patched in
their modules' namespace, nothing in the submodule is edited); the training set is exported with all 8 dihedral
copies of every image (their loader has no augmentation; every other model here sees random dihedral transforms)
and max_epochs is divided by 8 to keep their number of gradient steps per epoch of real data; a 5% slice of the
training split is their validation set (they monitor val_loss for checkpointing). Their "soft" normalization (one
global mean/scale) is applied on top of ours and undone by their infer().

stages:
    python astrogen_run.py export --name astrogen_ddpm     (any env with h5py: writes the hdf5 files)
    python astrogen_run.py train  --name astrogen_ddpm --model ddpm
    python astrogen_run.py sample --name astrogen_ddpm --model ddpm --sampler ddpm
the sample stage writes outputs/<name>/samples_final[_<sampler>].npz in sample.py's format, one sample per test
galaxy conditioned on its redshift (the matched pairs their BCD metric needs)

--zero_pad (pmf): their pMF UNet pads every convolution circularly and has no positional embedding, so the network is
translation-equivariant on a torus and a one-step sample from i.i.d. noise can only be a stationary texture: at 96x96
it tiles galaxy-like blobs 2-3 times per image (FID ~185 at every omega, scripts/grid.py). --zero_pad swaps circular
for zero ("SAME") padding in every flax Conv, as their ddpm UNet does at its input, so the borders give the network
position (parameter shapes unchanged). train writes weights/<name>/ZERO_PAD and sample turns the patch on from it.
'''
import os
import sys
import argparse
import numpy as np

ROOT=os.path.dirname(os.path.abspath(__file__))
SHAPE=(96,96,4)

parser=argparse.ArgumentParser()
parser.add_argument("stage",choices=["export","train","sample"])
parser.add_argument("--name",type=str,required=True)
parser.add_argument("--model",type=str,default="ddpm",choices=["ddpm","pmf"])
parser.add_argument("--data",type=str,default="data/galaxy10_ls.h5")
parser.add_argument("--export_dir",type=str,default="data/astrogen")
parser.add_argument("--save_dir",type=str,default="weights")
parser.add_argument("--output_dir",type=str,default="outputs")
parser.add_argument("--max_epochs",type=int,default=0,help="0: theirs (600 ddpm, 170 pmf) divided by 8")
parser.add_argument("--batch_size",type=int,default=0,help="0: theirs (512)")
parser.add_argument("--sampler",type=str,default="",help="ddpm: ddpm|ddim|dpm++|deis (default ddpm, their best)")
parser.add_argument("--infer_batch",type=int,default=128)
parser.add_argument("--n_rep",type=int,default=1)
parser.add_argument("--omega",type=float,default=7.,help="pmf: CFG scale (theirs 7)")
parser.add_argument("--t_min",type=float,default=0.1,help="pmf: CFG interval (theirs [0.1, 0.7])")
parser.add_argument("--t_max",type=float,default=0.7)
parser.add_argument("--tag",type=str,default="",help="output suffix: samples_final_<tag>.npz (diagnostic sweeps)")
parser.add_argument("--zero_pad",action="store_true",help="zero instead of circular conv padding (see above)")
parser.add_argument("--seed",type=int,default=0)
parser.add_argument("--overwrite",action="store_true")


def patch_padding():
    # every AstroGen module looks up nnx.Conv at construction time: replace it with a subclass that maps circular
    # padding to zero padding. Applied on import when ASTROGEN_ZERO_PAD is set, so spawned workers get it too.
    from flax import nnx
    if getattr(nnx.Conv,"_zero_pad",False):
        return
    base=nnx.Conv

    class ZeroPadConv(base):
        _zero_pad=True

        def __init__(self,*a,padding="SAME",**kw):
            if isinstance(padding,str) and padding.upper()=="CIRCULAR":
                padding="SAME"
            super().__init__(*a,padding=padding,**kw)
    nnx.Conv=ZeroPadConv
    print("zero padding: circular convolutions in AstroGen use SAME padding",flush=True)


if os.environ.get("ASTROGEN_ZERO_PAD")=="1":
    patch_padding()


def zero_pad(args)->bool:
    # train: from the flag (recorded in weights/<name>/ZERO_PAD); sample: from the record, so the two can't disagree
    marker=os.path.join(args.save_dir,args.name,"ZERO_PAD")
    if args.stage=="train":
        if os.path.exists(os.path.join(args.save_dir,args.name,"DONE")) and args.zero_pad!=os.path.exists(marker):
            raise SystemExit(f"--zero_pad={args.zero_pad} but {args.name} was trained with the other padding")
        os.makedirs(os.path.dirname(marker),exist_ok=True)
        if args.zero_pad:
            open(marker,"w").write("zero padding\n")
        elif os.path.exists(marker):
            os.remove(marker)
        return args.zero_pad
    on=os.path.exists(marker)
    if args.zero_pad and not on:
        raise SystemExit(f"--zero_pad given but {marker} is missing: {args.name} was trained with circular padding")
    return on


def export(args):
    import h5py
    import torch
    sys.path.insert(0,ROOT)
    from data import GalaxyData,dihedral
    os.makedirs(args.export_dir,exist_ok=True)
    train=GalaxyData(args.data,"train","redshift")
    rng=np.random.default_rng(args.seed)
    perm=rng.permutation(len(train))
    n_val=max(1,int(0.05*len(train)))
    parts={"validation":perm[:n_val],"training":perm[n_val:]}
    for name,idx in parts.items():
        path=os.path.join(args.export_dir,f"4x96x96_{name}.hdf5")
        if os.path.exists(path) and not args.overwrite:
            print(f"{path} exists")
            continue
        flux=train.flux[torch.as_tensor(np.sort(idx))]
        z=train.redshift[torch.as_tensor(np.sort(idx))].numpy().astype(np.float32)
        y=train.transform.forward(flux)
        if name=="training":
            # all 8 orientations of every image (their loader has no augmentation)
            y=torch.cat([dihedral(y,torch.full((y.shape[0],),k)) for k in range(8)])
            z=np.concatenate([z]*8)
        with h5py.File(path+".tmp","w") as f:
            f.create_dataset("image",data=y.numpy().astype(np.float32))
            f.create_dataset("specz_redshift",data=z)
        os.replace(path+".tmp",path)
        print(f"wrote {path}: {y.shape}")


def patch_shapes():
    # their samplers draw (num_samples, 64, 64, 5) noise; draw our shape instead
    import jax
    from astrogen.models import ddpm_mngr,pmf_mngr

    class _Random:
        def __getattr__(self,k):
            return getattr(jax.random,k)

        @staticmethod
        def normal(key,shape=(),dtype=None,**kw):
            shape=tuple(shape)
            if len(shape)==4 and shape[1:]==(64,64,5):
                shape=(shape[0],)+SHAPE
            return jax.random.normal(key,shape,dtype=dtype,**kw) if dtype is not None else jax.random.normal(key,shape,**kw)

    for m in (ddpm_mngr,pmf_mngr):
        if hasattr(m,"random"):
            m.random=_Random()


def config(args):
    sys.path.insert(0,os.path.join(ROOT,"AstroGen"))
    os.environ.setdefault("DATA_DIR",os.path.abspath(args.export_dir)+"/")
    os.environ.setdefault("CKPT_DIR",os.path.abspath(os.path.join(args.save_dir,args.name))+"/")
    if args.model=="ddpm":
        from astrogen.base_configs.ddpm_config import base_config
    else:
        from astrogen.base_configs.pmf_config import base_config
    from astrogen.base_configs.host_config import host_config
    cfg=base_config()
    h=host_config()
    d=os.path.abspath(args.export_dir)
    cfg.data.train_data_dir=os.path.join(d,"4x96x96_training.hdf5")
    cfg.data.val_data_dir=os.path.join(d,"4x96x96_validation.hdf5")
    cfg.data.stats_dir=os.path.join(os.path.abspath(os.path.join(args.save_dir,args.name)),"norm_stats.npz")
    cfg.ckpt.ckpt_dir=os.path.abspath(os.path.join(args.save_dir,args.name,f"{args.model}_log"))
    if args.batch_size:
        cfg.data.global_batch_size=args.batch_size
    cfg.max_epochs=args.max_epochs or max(1,cfg.max_epochs//8)
    which=cfg.model.which
    cfg.model[which].in_channels=SHAPE[2]
    cfg.model[which].out_channels=SHAPE[2]
    if "image_resolution" in cfg.model[which]:
        cfg.model[which].image_resolution=SHAPE[0]
    # no mlflow server on the compute nodes
    h.mlflow.enable=False
    return cfg,h


def train(args):
    cfg,h=config(args)
    patch_shapes()
    from astrogen.interface import FlaxInterface
    done=os.path.join(args.save_dir,args.name,"DONE")
    if os.path.exists(done) and not args.overwrite:
        print(f"{done} exists; nothing to do")
        return
    if os.path.exists(cfg.ckpt.ckpt_dir):
        # an unfinished (requeued) run: their trainer can't resume mid-run, so start clean rather than mix steps
        import shutil
        print(f"removing the unfinished run in {cfg.ckpt.ckpt_dir}")
        shutil.rmtree(cfg.ckpt.ckpt_dir)
    os.makedirs(os.path.join(args.save_dir,args.name),exist_ok=True)
    print(cfg)
    FlaxInterface(cfg,h).fit()
    open(done,"w").write("trained\n")


def sample(args):
    import torch
    cfg,h=config(args)
    patch_shapes()
    sys.path.insert(0,ROOT)
    from data import GalaxyData
    from astrogen.interface import FlaxInterface
    from astrogen.utils.load_yaml import load_config_from_yaml
    test=GalaxyData(args.data,"test","redshift")
    z=np.repeat(test.redshift.numpy().astype(np.float32),args.n_rep)
    ref=np.repeat(np.arange(len(test)),args.n_rep)
    saved=load_config_from_yaml(os.path.join(cfg.ckpt.ckpt_dir,"config.yaml"))
    h.num_devices=1
    interface=FlaxInterface(saved,h)
    interface.load_inference_model(cfg.ckpt.ckpt_dir,use_ema=True)
    if args.model=="ddpm":
        sampler=args.sampler or "ddpm"
        sc={"ddpm":{"guidance_scale":0.,"sampler":"ddpm"},
            "ddim":{"guidance_scale":0.,"sampler":"ddim","num_sampling_steps":60,"ddim_eta":0.},
            "dpm++":{"guidance_scale":0.,"sampler":"dpm++","num_sampling_steps":30},
            "deis":{"guidance_scale":0.,"sampler":"deis","num_sampling_steps":30}}[sampler]
    else:
        sampler="pmf"
        sc={"omega":args.omega,"t_min":args.t_min,"t_max":args.t_max}
    # their infer() builds a fresh model manager on every call, seeded from the frozen cfg["random_seed"]: every
    # batch would start from (and the ddpm sampler step through) the same noise, so 1661 samples would be ~128
    # noise draws that differ only in their redshift label (recall ~0). Give each batch its own seed.
    import astrogen.interface.flax_interface as flax_interface
    from ml_collections import ConfigDict,FrozenConfigDict
    make_mngr=flax_interface.get_model_mngr
    batch_seed=[0]

    def seeded_mngr(cfg_,*a,**kw):
        c=ConfigDict(cfg_.as_configdict() if hasattr(cfg_,"as_configdict") else cfg_)
        c.random_seed=batch_seed[0]
        return make_mngr(FrozenConfigDict(c),*a,**kw)
    flax_interface.get_model_mngr=seeded_mngr
    out=np.zeros((len(z),)+SHAPE,np.float32)
    for s in range(0,len(z),args.infer_batch):
        e=min(s+args.infer_batch,len(z))
        batch_seed[0]=args.seed*1_000_003+s
        out[s:e]=interface.infer(num_samples=e-s,sample_config=sc,labels=z[s:e],denormalization_mode="soft",
                                 load_stats_dir=cfg.data.stats_dir,save_output=None,verbose=False)
        print(f"\t{e}/{len(z)}",flush=True)
    y=torch.from_numpy(out).permute(0,3,1,2).contiguous()
    # pixel statistics against the real test images in the same (normalized) space: a quick sanity check
    real=test.transform.forward(test.flux)
    for b in range(y.shape[1]):
        q=lambda t:np.percentile(t[:,b].numpy(),[1,50,99]).round(3).tolist()
        print(f"\tband {b}: samples mean {y[:,b].mean():.3f} std {y[:,b].std():.3f} p1/50/99 {q(y)} | "
              f"real mean {real[:,b].mean():.3f} std {real[:,b].std():.3f} p1/50/99 {q(real)}",flush=True)
    from sample import save_samples
    suffix="" if sampler in ("ddpm","pmf") else f"_{sampler}"
    suffix+=f"_{args.tag}" if args.tag else ""
    save_samples(os.path.join(args.output_dir,args.name),f"final{suffix}",y,test,ref,
                 {"method":f"astrogen_{args.model}","sampler":sampler,"cond":"redshift","num_classes":0,
                  "zero_pad":os.environ.get("ASTROGEN_ZERO_PAD")=="1",
                  **({"omega":args.omega,"t_min":args.t_min,"t_max":args.t_max} if args.model=="pmf" else {})})


if __name__=="__main__":
    # their trainer requires the spawn start method (AstroGen/main.py sets it the same way)
    import multiprocessing as mp
    mp.set_start_method("spawn",force=True)
    args=parser.parse_args()
    print(args)
    if args.stage!="export" and zero_pad(args):
        os.environ["ASTROGEN_ZERO_PAD"]="1"
        patch_padding()
    {"export":export,"train":train,"sample":sample}[args.stage](args)
    print("all done!")

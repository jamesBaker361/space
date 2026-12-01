'''
CPU half of the evaluation: the astrophysical statistics of astro_metrics.py on every generated and every real test
galaxy, and their distribution distances (SGD / WSGD / colour and size W1 and Cohen's d, AstroGen JSD and redshift-
binned BCD, HSM size/ellipticity, statmorph Gini/M20/MID/CAS/Sersic, Minuet power spectra)

    sbatch runpycpu_chip.sh evaluate_astro.py --samples outputs/repa_aion_class/samples_final.npz
        -> outputs/repa_aion_class/astro_final.json (+ astro_final_stats.npz, the per-image values)
the test set's statistics are computed once per conditioning and cached in outputs/reference/<cond>/astro_test.npz
'''
import os
import json
import time
import argparse
import multiprocessing as mp
import numpy as np
import torch
from data import GalaxyData,FluxTransform
import astro_metrics as A

parser=argparse.ArgumentParser()
parser.add_argument("--samples",type=str,required=True)
parser.add_argument("--data",type=str,default="data/galaxy10_ls.h5")
parser.add_argument("--reference_dir",type=str,default="outputs/reference")
parser.add_argument("--workers",type=int,default=int(os.environ.get("SLURM_CPUS_PER_TASK",1)))
parser.add_argument("--no_isophotes",action="store_true",help="skip AstroGen's photutils isophote fit (their Sersic proxy's failure filter)")
parser.add_argument("--no_morphology",action="store_true",help="skip statmorph")
parser.add_argument("--nboot",type=int,default=1000)
parser.add_argument("--overwrite",action="store_true")


def _one(args):
    flux,fit,morph=args
    return A.per_image_stats(flux,fit_isophotes=fit,morphology=morph)


def measure(flux:np.ndarray,workers:int,fit:bool,morph:bool)->dict:
    jobs=((f,fit,morph) for f in flux)
    t0=time.time()
    if workers>1:
        with mp.Pool(workers) as pool:
            stats=list(pool.imap(_one,jobs,chunksize=8))
    else:
        stats=[]
        for i,j in enumerate(jobs):
            stats.append(_one(j))
            if (i+1)%250==0:
                print(f"\t{i+1}/{len(flux)} in {time.time()-t0:.0f}s",flush=True)
    return A.stack_stats(stats)


def main(args):
    out_path=args.samples.replace("samples_","astro_").replace(".npz",".json")
    if os.path.exists(out_path) and not args.overwrite:
        print(f"{out_path} exists; nothing to do")
        return
    s=np.load(args.samples)
    cond=str(s["cond"])
    T=FluxTransform.from_file(args.data)
    y=s["y"].astype(np.float64)
    y=np.where(np.isfinite(y),y,0.0)
    flux=T.inverse(y)
    fit,morph=not args.no_isophotes,not args.no_morphology
    ref_path=os.path.join(args.reference_dir,cond,f"astro_test{'_noiso' if not fit else ''}{'_nomorph' if not morph else ''}.npz")
    if os.path.exists(ref_path):
        real=dict(np.load(ref_path))
    else:
        test=GalaxyData(args.data,"test",cond)
        print(f"measuring {len(test)} real test galaxies")
        real=measure(test.flux.numpy().astype(np.float64),args.workers,fit,morph)
        os.makedirs(os.path.dirname(ref_path),exist_ok=True)
        tmp=ref_path.replace(".npz",f".{os.getpid()}.tmp.npz")
        np.savez(tmp,**real)
        os.replace(tmp,ref_path)
    print(f"measuring {len(flux)} samples")
    fake=measure(flux,args.workers,fit,morph)
    ref=s["ref"]
    matched_real=matched_z=None
    if cond=="redshift":
        matched_real={k:v[ref] for k,v in real.items() if k!="psd"}
        matched_z=s["redshift"]
    out=A.distribution_metrics(real,fake,matched_z=matched_z,matched_real=matched_real,nboot=args.nboot)
    out["n_samples"]=len(flux)
    out["cond"]=cond
    np.savez(out_path.replace(".json","_stats.npz"),**fake)
    with open(out_path+".tmp","w") as f:
        json.dump(out,f,indent=2,default=float)
    os.replace(out_path+".tmp",out_path)
    print(json.dumps(out,indent=2,default=float))
    print(f"wrote {out_path}")


if __name__=="__main__":
    start=time.time()
    args=parser.parse_args()
    print(args)
    main(args)
    seconds=time.time()-start
    print(f"successful generating:) time elapsed: {seconds} seconds = {seconds/3600} hours")
    print("all done!")

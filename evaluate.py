'''
GPU half of the evaluation (metrics.py): Inception FID/sFID/IS/KID/precision/recall, FD_DINOv2, FD_AION, GalaxySD
realism/diversity/consistency, kNN conditioning accuracy, memorization, per-class FID. The CPU half (astrophysical
statistics) is evaluate_astro.py.

    sbatch runpygpu_chip.sh evaluate.py --samples outputs/repa_aion_class/samples_final.npz
        -> outputs/repa_aion_class/metrics_final.json
    sbatch runpygpu_chip.sh evaluate.py --real class
        -> outputs/real_class/samples_final.npz and its metrics: real training galaxies matched to the test set
           (same class, or nearest redshift) scored like a model, i.e. what a perfect model would get at this N
           (astroddpm's "SDSS" row); its memorization metrics are 1 by construction

reference sets: the test split (the main comparison) and the training split ("_train" keys; much better train than
test scores mean the model copies). Real features are cached in outputs/reference/<cond>/.
'''
import os
import json
import time
import argparse
import numpy as np
import torch
from experiment_helpers.gpu_details import print_details
from data import GalaxyData,FluxTransform
import metrics as M

parser=argparse.ArgumentParser()
parser.add_argument("--samples",type=str,default="")
parser.add_argument("--real",type=str,default="",help="class|class10|redshift: build and score the real-data ceiling")
parser.add_argument("--data",type=str,default="data/galaxy10_ls.h5")
parser.add_argument("--reference_dir",type=str,default="outputs/reference")
parser.add_argument("--output_dir",type=str,default="outputs",help="--real: where real_<cond>/ goes")
parser.add_argument("--classifier_dir",type=str,default="weights")
parser.add_argument("--batch_size",type=int,default=128)
parser.add_argument("--kid_subset",type=int,default=1000)
parser.add_argument("--copy_percentile",type=float,default=5.0)
parser.add_argument("--dino_copy_threshold",type=float,default=0.95)
parser.add_argument("--skip",type=str,default="",help="comma list of: inception,dinov2,aion,classifier,memorization")
parser.add_argument("--fd_dino_arch",type=str,default="vitl14",help="DINOv2 for FD_DINOv2/realism/kNN (Stein et al. use ViT-L/14)")
parser.add_argument("--seed",type=int,default=0)
parser.add_argument("--overwrite",action="store_true")


def real_baseline(cond:str,data_path:str,out_root:str="outputs",seed:int=0)->str:
    from sample import save_samples
    test=GalaxyData(data_path,"test",cond)
    train=GalaxyData(data_path,"train",cond)
    rng=np.random.default_rng(seed)
    pick=np.zeros(len(test),np.int64)
    if cond=="redshift":
        order=np.argsort(train.redshift.numpy())
        zs=train.redshift.numpy()[order]
        pos=np.clip(np.searchsorted(zs,test.redshift.numpy()),0,len(zs)-1)
        pick=order[pos]
    else:
        tl,ql=train.class_labels(torch.arange(len(train))).numpy(),test.class_labels(torch.arange(len(test))).numpy()
        for c in np.unique(ql):
            pool=np.flatnonzero(tl==c)
            m=ql==c
            pick[m]=rng.choice(pool,m.sum(),replace=len(pool)<m.sum())
    y=train.transform.forward(train.flux[torch.as_tensor(pick)])
    return save_samples(os.path.join(out_root,f"real_{cond}"),"final",y,test,np.arange(len(test)),
                        {"method":"real","cond":cond,"num_classes":train.num_classes,"train_rows":train.index[pick].tolist()})


def feature_sets(device,skip,dino_arch="vitl14"):
    nets={}
    if "inception" not in skip:
        nets["inception"]=M.InceptionFeatures(device)
    if "dinov2" not in skip:
        nets["dinov2"]=M.DinoFeatures(device,dino_arch)
    if "aion" not in skip:
        nets["aion"]=M.AionFeatures(device)
    return nets


def compute_feats(nets,flux,batch):
    out={}
    for name,net in nets.items():
        f=M.batched(net,flux,batch)
        if isinstance(f,dict):
            out.update({f"{name}_{k}":v for k,v in f.items()})
        else:
            out[name]=f
    return out


def reference(cond,split,data_path,ref_dir,nets,batch,tag=""):
    path=os.path.join(ref_dir,cond,f"{split}_feats{tag}.pt")
    have=torch.load(path,weights_only=False) if os.path.exists(path) else {}
    missing={k:v for k,v in nets.items() if not any(key==k or key.startswith(k+"_") for key in have)}
    data=GalaxyData(data_path,split,cond)
    if missing:
        print(f"computing {split} reference features: {list(missing)}")
        have.update(compute_feats(missing,data.flux,batch))
        os.makedirs(os.path.dirname(path),exist_ok=True)
        # atomic: concurrent jobs never read a half-written file
        torch.save(have,path+f".{os.getpid()}.tmp")
        os.replace(path+f".{os.getpid()}.tmp",path)
    return have,data


def main(args):
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.real:
        args.samples=real_baseline(args.real,args.data,out_root=args.output_dir,seed=args.seed)
    out_path=args.samples.replace("samples_","metrics_").replace(".npz",".json")
    if os.path.exists(out_path) and not args.overwrite:
        print(f"{out_path} exists; nothing to do")
        return
    s=np.load(args.samples,allow_pickle=False)
    meta=json.loads(str(s["meta"]))
    cond=str(s["cond"])
    T=FluxTransform.from_file(args.data)
    y=torch.from_numpy(s["y"]).float()
    finite=torch.isfinite(y).all(dim=(1,2,3))
    # non-finite samples (a diverged sampler) are scored as black images, and counted
    y=torch.where(torch.isfinite(y),y,torch.zeros_like(y))
    flux=T.inverse(y)
    labels=s["label"]
    z_cond=s["redshift"]
    skip=set(filter(None,args.skip.split(",")))
    nets=feature_sets(device,skip,args.fd_dino_arch)
    out={"n_samples":len(y),"nonfinite_frac":float((~finite).float().mean()),"meta":meta,"cond":cond}
    t0=time.time()
    fake=compute_feats(nets,flux,args.batch_size)
    print(f"sample features in {time.time()-t0:.0f}s")
    ref={}
    for split in ("test","train"):
        ref[split]=reference(cond,split,args.data,args.reference_dir,nets,args.batch_size,tag=f"_dino-{args.fd_dino_arch}")
    test_feats,test=ref["test"]
    train_feats,train=ref["train"]

    if "inception" in nets:
        for split,(rf,_) in ref.items():
            out[f"fid_{split}"]=M.frechet_distance(rf["inception_pool"],fake["inception_pool"])
            out[f"sfid_{split}"]=M.frechet_distance(rf["inception_spatial"],fake["inception_spatial"])
            out[f"kid_{split}"],out[f"kid_{split}_std"]=M.kid(rf["inception_pool"],fake["inception_pool"],args.kid_subset,seed=args.seed)
            out[f"precision_{split}"],out[f"recall_{split}"]=M.precision_recall(rf["inception_pool"].to(device),fake["inception_pool"].to(device))
        out["fid_test_std"]=M.bootstrap_fd_std(test_feats["inception_pool"],fake["inception_pool"],seed=args.seed)
        out["inception_score"],out["inception_score_std"]=M.inception_score(fake["inception_logits"])
        if cond!="redshift":
            # GalCatDiff's per-class FID: samples of a class against the test images of that class
            tl=test.class_labels(torch.arange(len(test))).numpy()
            for c in np.unique(labels):
                m,mt=labels==c,tl==c
                if m.sum()>2 and mt.sum()>2:
                    out[f"fid_class_{int(c)}"]=M.frechet_distance(test_feats["inception_pool"][torch.as_tensor(mt)],fake["inception_pool"][torch.as_tensor(m)])
    for emb in ("dinov2","aion"):
        if emb not in nets:
            continue
        for split,(rf,_) in ref.items():
            out[f"fd_{emb}_{split}"]=M.frechet_distance(rf[emb],fake[emb])
        if cond!="redshift":
            tl=test.class_labels(torch.arange(len(test))).numpy()
            out[f"realism_{emb}"],out[f"diversity_{emb}"]=M.realism_diversity(test_feats[emb],fake[emb],tl,labels)
            trl=train.class_labels(torch.arange(len(train))).numpy()
            pred=M.knn_predict(train_feats[emb],trl,fake[emb],classify=True)
            out[f"knn_class_acc_{emb}"]=float((pred==labels).mean())
            pred_real=M.knn_predict(train_feats[emb],trl,test_feats[emb],classify=True)
            out[f"knn_class_acc_{emb}_real"]=float((pred_real==tl).mean())
        else:
            pred=M.knn_predict(train_feats[emb],train.redshift.numpy(),fake[emb],classify=False)
            err=pred-z_cond
            out[f"knn_z_mae_{emb}"]=float(np.abs(err).mean())
            out[f"knn_z_bias_{emb}"]=float(err.mean())
            out[f"knn_z_r2_{emb}"]=float(1-np.sum(err**2)/np.sum((z_cond-z_cond.mean())**2))
            pred_real=M.knn_predict(train_feats[emb],train.redshift.numpy(),test_feats[emb],classify=False)
            zt=test.redshift.numpy()
            out[f"knn_z_mae_{emb}_real"]=float(np.abs(pred_real-zt).mean())

    if "classifier" not in skip and cond!="redshift":
        from train_classifier import load_classifier,predict
        cpath=os.path.join(args.classifier_dir,f"classifier_{cond}","model.pt")
        if os.path.exists(cpath):
            clf=load_classifier(cpath,device)
            pred=predict(clf,y,device)
            per=[float((pred[labels==c]==c).mean()) for c in np.unique(labels)]
            out["consistency"]=float(np.mean(per))
            out["classifier_acc"]=float((pred==labels).mean())
            tl=test.class_labels(torch.arange(len(test))).numpy()
            pr=predict(clf,test.transform.forward(test.flux),device)
            out["consistency_real"]=float(np.mean([(pr[tl==c]==c).mean() for c in np.unique(tl)]))
        else:
            print(f"no classifier at {cpath}: skipping consistency (train_classifier.py --cond {cond})")

    if "memorization" not in skip:
        ytr=train.transform.forward(train.flux)
        yte=test.transform.forward(test.flux)
        d_fake,_=M.nearest_neighbors(y,ytr,device=device)
        d_test,_=M.nearest_neighbors(yte,ytr,device=device)
        out["nn_dist_train"]=float(d_fake.mean())
        out["nn_dist_train_real_test"]=float(d_test.mean())
        # the main copy metric: nearest / second-nearest training image < 1/3
        out["copy_rate"]=M.ratio_copy_rate(y,ytr,device=device)
        out["copy_rate_real_test"]=M.ratio_copy_rate(yte,ytr,device=device)
        # an absolute threshold (closer than 5% of real held-out galaxies are to their nearest training image);
        # pixel noise dominates these distances, so smooth samples pass it without copying: read with copy_rate
        thr=float(np.percentile(d_test.numpy(),args.copy_percentile))
        out["copy_threshold_abs"]=thr
        out["copy_rate_abs"]=float((d_fake<thr).float().mean())
        if "dinov2" in nets:
            cos=M.max_cosine(fake["dinov2"],train_feats["dinov2"])
            out["dino_nn_sim"]=float(cos.mean())
            out["dino_copy_rate"]=float((cos>args.dino_copy_threshold).float().mean())
            out["dino_copy_rate_real_test"]=float((M.max_cosine(test_feats["dinov2"],train_feats["dinov2"])>args.dino_copy_threshold).float().mean())

    with open(out_path+".tmp","w") as f:
        json.dump(out,f,indent=2,default=float)
    os.replace(out_path+".tmp",out_path)
    print(json.dumps({k:v for k,v in out.items() if k!="meta"},indent=2,default=float))
    print(f"wrote {out_path}")


if __name__=="__main__":
    print_details()
    start=time.time()
    args=parser.parse_args()
    print(args)
    main(args)
    seconds=time.time()-start
    print(f"successful generating:) time elapsed: {seconds} seconds = {seconds/3600} hours")
    print("all done!")

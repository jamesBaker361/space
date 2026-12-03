'''
the dataset every model here is trained and evaluated on: Legacy Survey DR10 griz flux cutouts (96x96 at the
survey's native 0.262"/px, nanomaggies), the input AION-1 was trained on, for the 17,736 Galaxy10 DECaLS galaxies,
which come with Galaxy Zoo morphology classes and redshifts

build (CPU node; downloads the Galaxy10 catalog, then one cutout per galaxy, resumable):
    sbatch runpycpu_chip.sh data.py --out data/galaxy10_ls.h5

labels
    label10: the original Galaxy10 DECaLS classes (0 disturbed ... 9 edge-on with bulge)
    label6:  the GalCatDiff "Galaxy6" classes (Fan et al. 2025): disturbed (0) and merging (1) are dropped (-1),
             cigar-shaped smooth (4) is merged into in-between round smooth, and the two unbarred spirals (6, 7)
             are merged. GalCatDiff also removed 311 images by visual inspection, which can't be reproduced.
split: 80/20 train/test, stratified by label10 (so every label6 class is stratified too), seeded

normalization (fit on the train split only, stored in the file's attrs so every script uses the same numbers):
    y_b = (asinh(flux_b / a_b) - mean_b) / std_b
a_b is the band's median background noise (MAD over the image border), so the stretch is linear in the noise and
logarithmic in bright cores; it is exactly invertible, so samples go back to nanomaggies for the astro metrics
'''
import os
import io
import time
import argparse
import concurrent.futures as cf
import numpy as np
import h5py
import torch

BANDS=["g","r","i","z"]
AION_BANDS=["DES-G","DES-R","DES-I","DES-Z"]
PIXSCALE=0.262
SIZE=96
GALAXY10_URLS=[
    "https://zenodo.org/records/10845026/files/Galaxy10_DECals.h5",
    "https://www.astro.utoronto.ca/~hleung/shared/Galaxy10/Galaxy10_DECals.h5",
]
CUTOUT_URL="https://www.legacysurvey.org/viewer/cutout.fits?ra={ra:.7f}&dec={dec:.7f}&layer=ls-dr10&pixscale=0.262&bands=griz&size=96"
LABEL10_NAMES=["disturbed","merging","round smooth","in-between round smooth","cigar-shaped smooth","barred spiral",
               "unbarred tight spiral","unbarred loose spiral","edge-on without bulge","edge-on with bulge"]
# Galaxy10 class -> GalCatDiff Galaxy6 class (-1: dropped)
LABEL10_TO_6=np.array([-1,-1,0,1,1,2,3,3,4,5])
LABEL6_NAMES=["round smooth","in-between round smooth","barred spiral","unbarred spiral","edge-on without bulge",
              "edge-on with bulge"]
# a band counts as missing when more than this fraction of its pixels are exactly 0 (no coverage) or not finite
MISSING_FRACTION=0.05


def download(url:str,path:str,timeout:float=600):
    import urllib.request
    tmp=path+".part"
    req=urllib.request.Request(url,headers={"User-Agent":"python-urllib (research data download)"})
    with urllib.request.urlopen(req,timeout=timeout) as r,open(tmp,"wb") as f:
        while True:
            chunk=r.read(1<<22)
            if not chunk:
                break
            f.write(chunk)
    os.replace(tmp,path)


def galaxy10_catalog(raw_dir:str)->dict:
    path=os.path.join(raw_dir,"Galaxy10_DECals.h5")
    if not os.path.exists(path):
        for url in GALAXY10_URLS:
            try:
                print(f"downloading {url}")
                download(url,path)
                break
            except Exception as e:
                print(f"failed: {e}")
        else:
            raise RuntimeError("could not download Galaxy10_DECals.h5; place it in "+raw_dir)
    with h5py.File(path,"r") as f:
        print("Galaxy10 keys:",list(f.keys()))
        cat={k:np.array(f[k]) for k in ["ans","ra","dec","redshift"]}
    cat["ans"]=cat["ans"].astype(np.int64)
    return cat


def fetch_cutout(ra:float,dec:float,path:str,retries:int=6,max_throttle:int=30)->str:
    # one cutout -> path (.npy, float32 (4,96,96)); returns a status string. HTTP 429 (the cutout server's rate
    # limit) waits Retry-After (or a jittered 30-300 s) and does not use up the error retries
    from astropy.io import fits
    import urllib.request,urllib.error,random
    if os.path.exists(path):
        return "cached"
    url=CUTOUT_URL.format(ra=ra,dec=dec)
    attempt,throttled,err=0,0,None
    while attempt<retries and throttled<max_throttle:
        try:
            req=urllib.request.Request(url,headers={"User-Agent":"python-urllib (research data download)"})
            with urllib.request.urlopen(req,timeout=120) as r:
                data=r.read()
            with fits.open(io.BytesIO(data)) as hdul:
                im=np.array(hdul[0].data,dtype=np.float32)
            assert im.shape==(4,SIZE,SIZE),f"unexpected cutout shape {im.shape}"
            np.save(path+".tmp.npy",im)
            os.replace(path+".tmp.npy",path)
            return "ok"
        except urllib.error.HTTPError as e:
            err=e
            if e.code in (429,503):
                throttled+=1
                ra_hdr=e.headers.get("Retry-After") if e.headers else None
                wait=float(ra_hdr) if ra_hdr and ra_hdr.strip().isdigit() else random.uniform(30,300)
                time.sleep(wait)
            else:
                attempt+=1
                time.sleep(min(60,2**attempt)*random.uniform(0.5,1.5))
        except Exception as e:
            err=e
            attempt+=1
            time.sleep(min(60,2**attempt)*random.uniform(0.5,1.5))
    return f"failed: {err}"


def border_noise(flux:np.ndarray,width:int=10)->np.ndarray:
    # (N,4,H,W) -> (N,4) robust std (1.4826 MAD) of the image border, where the central galaxy isn't
    m=np.ones(flux.shape[-2:],bool)
    m[width:-width,width:-width]=False
    border=flux[...,m]
    med=np.median(border,axis=-1,keepdims=True)
    return 1.4826*np.median(np.abs(border-med),axis=-1)


class FluxTransform:
    '''
    flux (nanomaggies) <-> normalized: y = (asinh(flux/a) - mean)/std per band; torch or numpy, any leading dims
    with the band axis at -3
    '''
    def __init__(self,asinh_scale,mean,std):
        self.a=np.asarray(asinh_scale,np.float64)
        self.mean=np.asarray(mean,np.float64)
        self.std=np.asarray(std,np.float64)

    @classmethod
    def from_file(cls,path:str):
        with h5py.File(path,"r") as f:
            return cls(f.attrs["asinh_scale"],f.attrs["norm_mean"],f.attrs["norm_std"])

    def _shape(self,v,x):
        v=v.reshape(-1,1,1)
        if isinstance(x,torch.Tensor):
            return torch.as_tensor(v,dtype=x.dtype,device=x.device)
        return v.astype(x.dtype)

    def forward(self,flux):
        if isinstance(flux,torch.Tensor):
            return (torch.asinh(flux/self._shape(self.a,flux))-self._shape(self.mean,flux))/self._shape(self.std,flux)
        return (np.arcsinh(flux/self._shape(self.a,flux))-self._shape(self.mean,flux))/self._shape(self.std,flux)

    def inverse(self,y):
        # computed in float64: sinh of a large generated value overflows float32 long before float64
        if isinstance(y,torch.Tensor):
            y64=y.double()
            out=torch.sinh(y64*self._shape(self.std,y64)+self._shape(self.mean,y64))*self._shape(self.a,y64)
            return out.to(y.dtype) if y.dtype!=torch.float64 else out
        y64=y.astype(np.float64)
        out=np.sinh(y64*self._shape(self.std,y64)+self._shape(self.mean,y64))*self._shape(self.a,y64)
        return out.astype(y.dtype) if y.dtype!=np.float64 else out


def fit_transform(flux:np.ndarray)->FluxTransform:
    a=np.median(border_noise(flux),axis=0)
    a=np.maximum(a,1e-6)
    y=np.arcsinh(flux/a.reshape(1,-1,1,1))
    return FluxTransform(a,y.mean(axis=(0,2,3)),y.std(axis=(0,2,3)))


def stratified_split(labels:np.ndarray,test_fraction:float,seed:int)->np.ndarray:
    # 0 train / 1 test, per class
    rng=np.random.default_rng(seed)
    split=np.zeros(len(labels),np.int8)
    for c in np.unique(labels):
        idx=np.flatnonzero(labels==c)
        rng.shuffle(idx)
        split[idx[:int(round(test_fraction*len(idx)))]]=1
    return split


def build(args):
    os.makedirs(args.raw_dir,exist_ok=True)
    cut_dir=os.path.join(args.raw_dir,"cutouts")
    os.makedirs(cut_dir,exist_ok=True)
    cat=galaxy10_catalog(args.raw_dir)
    n=len(cat["ra"]) if args.limit<=0 else min(args.limit,len(cat["ra"]))
    print(f"{n} galaxies; fetching cutouts with {args.workers} threads into {cut_dir}")
    paths=[os.path.join(cut_dir,f"{i:06d}.npy") for i in range(n)]
    status={}
    with cf.ThreadPoolExecutor(args.workers) as ex:
        futs={ex.submit(fetch_cutout,float(cat["ra"][i]),float(cat["dec"][i]),paths[i]):i for i in range(n)}
        for k,fut in enumerate(cf.as_completed(futs)):
            status[futs[fut]]=fut.result()
            if (k+1)%500==0:
                print(f"\t{k+1}/{n}",flush=True)
    failed=[i for i,s in status.items() if s.startswith("failed")]
    if failed:
        # last pass one at a time, so the rate limit is not hit by our own parallel requests
        print(f"{len(failed)} cutouts failed in parallel; retrying them one at a time",flush=True)
        for i in failed:
            status[i]=fetch_cutout(float(cat["ra"][i]),float(cat["dec"][i]),paths[i])
        failed=[i for i,s in status.items() if s.startswith("failed")]
    if failed:
        print(f"{len(failed)} cutouts failed (rerun to retry them), e.g. {failed[0]}: {status[failed[0]]}")
        if not args.allow_missing:
            raise SystemExit("not building the file with missing cutouts (--allow_missing to build anyway)")

    flux=np.zeros((n,4,SIZE,SIZE),np.float32)
    have=np.zeros(n,bool)
    for i in range(n):
        if os.path.exists(paths[i]):
            flux[i]=np.load(paths[i])
            have[i]=True
    bad=~np.isfinite(flux)|(flux==0)
    band_missing_frac=bad.mean(axis=(2,3))
    write_dataset(args.out,flux,cat["ans"][:n],cat["redshift"][:n],cat["ra"][:n],cat["dec"][:n],band_missing_frac,
                  have,args.test_fraction,args.seed)


def write_dataset(out,flux,label10,redshift,ra,dec,band_missing_frac,have,test_fraction=0.2,seed=0):
    '''
    the dataset file from cutouts and catalog columns: validity, labels, split, and the normalization fit on the
    valid training images
    '''
    out=str(out)
    n=len(flux)
    flux=np.nan_to_num(np.asarray(flux,np.float32),nan=0.0,posinf=0.0,neginf=0.0)
    valid=np.asarray(have,bool)&(band_missing_frac<=MISSING_FRACTION).all(axis=1)
    label10=np.asarray(label10,np.int64)
    label6=LABEL10_TO_6[label10]
    split=stratified_split(label10,test_fraction,seed)
    redshift=np.asarray(redshift,np.float64)
    print(f"valid (all four bands covered): {valid.sum()}/{n}; per-band missing: "
          +", ".join(f"{b} {int((band_missing_frac[:,j]>MISSING_FRACTION).sum())}" for j,b in enumerate(BANDS)))
    print(f"finite positive redshifts among valid: {int((valid&np.isfinite(redshift)&(redshift>0)).sum())}")
    train=valid&(split==0)
    T=fit_transform(flux[train])
    print(f"asinh scale {T.a}, mean {T.mean}, std {T.std}")
    os.makedirs(os.path.dirname(os.path.abspath(out)),exist_ok=True)
    tmp=out+".tmp"
    with h5py.File(tmp,"w") as f:
        f.create_dataset("flux",data=flux,chunks=(min(64,n),4,SIZE,SIZE))
        for k,v in {"label10":label10,"label6":label6,"split":split,"valid":valid,"redshift":redshift,
                    "ra":np.asarray(ra),"dec":np.asarray(dec),"band_missing_frac":band_missing_frac}.items():
            f.create_dataset(k,data=v)
        f.attrs.update({"bands":BANDS,"aion_bands":AION_BANDS,"pixscale":PIXSCALE,"seed":seed,
                        "test_fraction":test_fraction,"asinh_scale":T.a,"norm_mean":T.mean,"norm_std":T.std,
                        "label10_names":LABEL10_NAMES,"label6_names":LABEL6_NAMES})
    os.replace(tmp,out)
    print(f"wrote {out}")


class GalaxyData:
    '''
    the selected rows of the dataset file, loaded once into memory (17.7k x 4 x 96 x 96 float32 = 2.6GB)
    cond: "class" (label6, the GalCatDiff classes), "class10" (all Galaxy10 classes), "redshift", or "none"
    rows are valid (all bands covered), in the split, have the condition's label, and (redshift) a finite z > 0
    '''
    def __init__(self,path:str,split:str,cond:str="class",limit:int=-1):
        assert split in ("train","test","all")
        assert cond in ("class","class10","redshift","none")
        with h5py.File(path,"r") as f:
            keep=np.array(f["valid"])
            if split!="all":
                keep&=np.array(f["split"])==(0 if split=="train" else 1)
            label6=np.array(f["label6"])
            label10=np.array(f["label10"])
            redshift=np.array(f["redshift"])
            if cond=="class":
                keep&=label6>=0
            if cond=="redshift":
                keep&=np.isfinite(redshift)&(redshift>0)
            self.index=np.flatnonzero(keep)
            if limit>0:
                self.index=self.index[:limit]
            # h5py fancy indexing needs increasing indices, which flatnonzero gives
            self.flux=torch.from_numpy(np.array(f["flux"][self.index]) if len(self.index) else np.zeros((0,4,SIZE,SIZE),np.float32))
            self.label6=torch.from_numpy(label6[self.index])
            self.label10=torch.from_numpy(label10[self.index])
            self.redshift=torch.from_numpy(redshift[self.index]).float()
            self.transform=FluxTransform(f.attrs["asinh_scale"],f.attrs["norm_mean"],f.attrs["norm_std"])
        self.cond=cond
        # label-embedding table size (without the CFG null row); "none" is a single class, "redshift" has no table
        self.num_classes={"class":6,"class10":10,"redshift":0,"none":1}[cond]

    def __len__(self):
        return len(self.index)

    def condition(self,idx)->torch.Tensor:
        # long class ids, float redshifts, or zeros (unconditional: the model sees one class)
        if self.cond=="class":
            return self.label6[idx]
        if self.cond=="class10":
            return self.label10[idx]
        if self.cond=="redshift":
            return self.redshift[idx]
        return torch.zeros(len(idx) if hasattr(idx,"__len__") else 1,dtype=torch.long)

    def class_labels(self,idx)->torch.Tensor:
        # the label every class-wise metric uses, whatever the conditioning
        return self.label10[idx] if self.cond=="class10" else self.label6[idx]


def dihedral(x:torch.Tensor,k:torch.Tensor)->torch.Tensor:
    '''
    one of the 8 rotations/flips per image (k in 0..7): galaxies have no preferred orientation on the sky, so this
    is a symmetry of the data (as in Stein et al. 2022 and Minuet)
    '''
    out=torch.empty_like(x)
    for j in range(8):
        m=k==j
        if m.any():
            y=x[m]
            if j>=4:
                y=torch.flip(y,dims=[-1])
            out[m]=torch.rot90(y,j%4,dims=(-2,-1))
    return out


def train_loader(data:GalaxyData,batch_size:int,seed:int=0,start_step:int=0):
    '''
    endless iterator of (flux, cond, idx) batches in reshuffled epochs (incomplete last batch dropped); data lives in
    memory, so this is just index shuffling (no workers). Each epoch's order depends only on (seed, epoch), so
    start_step resumes exactly where a run with the same seed and batch size left off
    '''
    n=len(data)
    per_epoch=n//batch_size
    assert per_epoch>0,f"batch size {batch_size} > {n} training images"
    epoch,offset=divmod(start_step,per_epoch)
    while True:
        g=torch.Generator().manual_seed(seed*100003+epoch)
        perm=torch.randperm(n,generator=g)
        for i in range(offset*batch_size,per_epoch*batch_size,batch_size):
            idx=perm[i:i+batch_size]
            yield data.flux[idx],data.condition(idx),idx
        offset=0
        epoch+=1


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=str,default="data/galaxy10_ls.h5")
    parser.add_argument("--raw_dir",type=str,default="data/raw")
    parser.add_argument("--workers",type=int,default=8)
    parser.add_argument("--limit",type=int,default=-1,help="only the first N galaxies (testing)")
    parser.add_argument("--test_fraction",type=float,default=0.2)
    parser.add_argument("--seed",type=int,default=0)
    parser.add_argument("--allow_missing",action="store_true")
    args=parser.parse_args()
    print(args)
    build(args)

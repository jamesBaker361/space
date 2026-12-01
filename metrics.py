'''
feature-space metrics of generated galaxies against real ones (all on (N,4,96,96) flux in nanomaggies)

Inception-V3 (torch-fidelity's port of the TF FID network) on the Legacy Survey RGB renderings, the metrics REPA,
REG and RAE report (ADM evaluation suite) and GalCatDiff/astroddpm use:
    fid            Frechet distance of pool3 features (Heusel et al. 2017); biased upward at small N, so only compare
                   runs with the same N; fid_std is its bootstrap std over resampled generated sets
    sfid           Frechet distance of spatial features, as ADM's evaluator: the first 7 channels of TF Inception's
                   mixed_6/conv (= Mixed_6d.branch1x1) at 17x17, flattened (2023-d); a port, not bit-identical to TF
    inception_score   exp E KL(p(y|x) || p(y)) over 10 splits (on galaxies this mostly measures ImageNet-class
                   confidence; reported because the REPA/REG/RAE tables do)
    kid            unbiased MMD^2 with the cubic polynomial kernel over random subsets (Binkowski et al. 2018)
    precision, recall   improved precision/recall, k=3 nearest-neighbour balls (Kynkaanniemi et al. 2019)
other embeddings, same Frechet distance:
    fd_dinov2      DINOv2 ViT-L/14 class token at 224 px (Stein et al. 2023 recommend it over Inception)
    fd_aion        AION-1 mean-pooled embedding of the flux itself (no RGB step): the astronomy-native feature
                   space. Circular for models aligned to AION (as fd_dinov2 is for DINOv2-aligned ones) - read both
GalaxySD (Ma et al. 2025) realism / diversity / consistency, per condition and then averaged over conditions:
    realism_<emb>      mean over generated images of the max cosine similarity to a real image of the same class
    diversity_<emb>    mean cosine similarity over all (real, generated) pairs of the class (lower = more diverse)
    consistency        fraction of generated images a classifier trained on real images (train_classifier.py)
                       puts in their conditioning class; consistency_real is the same for real test images (the
                       classifier's ceiling)
                   GalaxySD's SimCLR encoder isn't public: <emb> is aion and dinov2
conditioning accuracy in embedding space (kNN fit on real training images):
    knn_class_acc_<emb>     (class runs) fraction of samples whose 10-NN majority class is their conditioning class
    knn_z_mae_<emb>, knn_z_bias_<emb>, knn_z_r2_<emb>   (redshift runs) kNN redshift of samples vs the z they were
                            conditioned on
memorization (normalized pixels; _real_test: the same for real held-out galaxies, the no-copying reference):
    nn_dist_train   mean distance from each sample to its nearest training image
    copy_rate       fraction whose nearest training image is < 1/3 the distance of the second nearest (ratio test)
    copy_rate_abs   fraction closer to a training image than the 5th percentile of test-to-train distances; pixel
                    noise dominates these distances, so noise-free samples pass it without copying anything
    dino_copy_rate  fraction with DINOv2 cosine > 0.95 to some training image
'''
import numpy as np
import torch
import torch.nn.functional as F
from render import flux_to_uint8,flux_to_rgb


# ---------------------------------------------------------------------------------------------- statistics
def gaussian_stats(feats:torch.Tensor):
    f=feats.double()
    mu=f.mean(0)
    c=f-mu
    return mu,c.T@c/(f.shape[0]-1)


def _sqrtm_psd(c):
    w,v=torch.linalg.eigh(c)
    return (v*w.clamp(min=0).sqrt())@v.T


def frechet_distance(feats1:torch.Tensor,feats2:torch.Tensor)->float:
    '''
    ||mu1-mu2||^2 + tr(C1) + tr(C2) - 2 tr((C1 C2)^1/2), with tr((C1 C2)^1/2) = sum sqrt(eig(C1^1/2 C2 C1^1/2))
    (a symmetric PSD matrix, so eigh is stable); float64 on the CPU
    '''
    mu1,c1=gaussian_stats(feats1.cpu())
    mu2,c2=gaussian_stats(feats2.cpu())
    s1=_sqrtm_psd(c1)
    m=s1@c2@s1
    tr_sqrt=torch.linalg.eigvalsh((m+m.T)/2).clamp(min=0).sqrt().sum()
    return float(((mu1-mu2)**2).sum()+torch.trace(c1)+torch.trace(c2)-2*tr_sqrt)


def bootstrap_fd_std(real:torch.Tensor,fake:torch.Tensor,n_boot:int=10,seed:int=0)->float:
    g=torch.Generator().manual_seed(seed)
    vals=[frechet_distance(real,fake[torch.randint(0,len(fake),(len(fake),),generator=g)]) for _ in range(n_boot)]
    return float(np.std(vals))


def kid(real:torch.Tensor,fake:torch.Tensor,subset_size:int=1000,n_subsets:int=100,seed:int=0):
    '''
    unbiased MMD^2 with k(x,y) = (x.y/d + 1)^3, mean and std over random subsets (torch-fidelity's definition)
    '''
    real,fake=real.double().cpu(),fake.double().cpu()
    d=real.shape[1]
    m=min(subset_size,len(real),len(fake))
    rng=np.random.default_rng(seed)
    vals=[]
    for _ in range(n_subsets):
        x=real[rng.choice(len(real),m,replace=False)]
        y=fake[rng.choice(len(fake),m,replace=False)]
        kxx=(x@x.T/d+1)**3
        kyy=(y@y.T/d+1)**3
        kxy=(x@y.T/d+1)**3
        mmd=(kxx.sum()-kxx.diagonal().sum())/(m*(m-1))+(kyy.sum()-kyy.diagonal().sum())/(m*(m-1))-2*kxy.mean()
        vals.append(float(mmd))
    return float(np.mean(vals)),float(np.std(vals))


def precision_recall(real:torch.Tensor,fake:torch.Tensor,k:int=3,chunk:int=2048):
    '''
    a generated point is precise if it lies inside some real point's k-NN ball; a real point is recalled if it lies
    inside some generated point's ball
    '''
    real,fake=real.float(),fake.float()

    def radii(x):
        r=[]
        for i in range(0,len(x),chunk):
            r.append(torch.cdist(x[i:i+chunk],x).kthvalue(k+1,dim=1).values)
        return torch.cat(r)

    def covered(a,b,rb):
        out=[]
        for i in range(0,len(a),chunk):
            out.append((torch.cdist(a[i:i+chunk],b)<=rb[None]).any(1))
        return torch.cat(out).float().mean().item()

    r_real,r_fake=radii(real),radii(fake)
    return covered(fake,real,r_real),covered(real,fake,r_fake)


def inception_score(logits:torch.Tensor,splits:int=10)->tuple:
    p=F.softmax(logits.double(),dim=1)
    scores=[]
    for part in p.chunk(splits):
        py=part.mean(0,keepdim=True)
        kl=(part*(torch.log(part+1e-12)-torch.log(py+1e-12))).sum(1).mean()
        scores.append(float(torch.exp(kl)))
    return float(np.mean(scores)),float(np.std(scores))


# ---------------------------------------------------------------------------------------------- feature nets
class InceptionFeatures:
    '''
    torch-fidelity's TF-compatible Inception-V3 on uint8 RGB renderings -> pool3 (2048), unbiased logits (1008) and
    ADM's spatial features (Mixed_6d branch1x1, first 7 channels, 17x17, flattened)
    '''
    def __init__(self,device):
        from torch_fidelity.feature_extractor_inceptionv3 import FeatureExtractorInceptionV3
        self.net=FeatureExtractorInceptionV3("inception-v3-compat",["2048","logits_unbiased"]).to(device).eval()
        self.device=device
        self._spatial=None
        self.net.Mixed_6d.branch1x1.register_forward_hook(lambda m,i,o:setattr(self,"_spatial",o))

    @torch.no_grad()
    def __call__(self,flux:torch.Tensor)->dict:
        x=flux_to_uint8(flux.to(self.device))
        pool,logits=self.net(x)
        spatial=self._spatial[:,:7].flatten(1).float()
        return {"pool":pool.float().cpu(),"logits":logits.float().cpu(),"spatial":spatial.cpu()}


class DinoFeatures:
    # DINOv2 ViT-L/14 class token (FD_DINOv2), on the RGB rendering at 224 px
    def __init__(self,device,arch:str="vitl14"):
        self.net=torch.hub.load("facebookresearch/dinov2",f"dinov2_{arch}").to(device).eval()
        self.device=device
        self.mean=torch.tensor([0.485,0.456,0.406],device=device).view(1,3,1,1)
        self.std=torch.tensor([0.229,0.224,0.225],device=device).view(1,3,1,1)

    @torch.no_grad()
    def __call__(self,flux)->torch.Tensor:
        x=flux_to_rgb(flux.to(self.device))
        x=F.interpolate(x,size=(224,224),mode="bicubic",align_corners=False)
        return self.net((x-self.mean)/self.std).float().cpu()


class AionFeatures:
    def __init__(self,device):
        from foundation import AIONEncoder
        self.enc=AIONEncoder(device=device)

    @torch.no_grad()
    def __call__(self,flux)->torch.Tensor:
        return self.enc(flux.to(self.enc.device))["global"].float().cpu()


def batched(fn,flux:torch.Tensor,batch:int=128):
    outs=[fn(flux[i:i+batch]) for i in range(0,len(flux),batch)]
    if isinstance(outs[0],dict):
        return {k:torch.cat([o[k] for o in outs]) for k in outs[0]}
    return torch.cat(outs)


# ---------------------------------------------------------------------------------------------- GalaxySD + conditioning
def realism_diversity(real:torch.Tensor,fake:torch.Tensor,real_cls,fake_cls):
    '''
    GalaxySD eqs. 5-8 with cosine similarity, per class, averaged over classes present in both sets
    '''
    r=F.normalize(real.float(),dim=1)
    f=F.normalize(fake.float(),dim=1)
    R,D=[],[]
    for c in np.unique(fake_cls):
        rc,fc=r[torch.as_tensor(real_cls==c)],f[torch.as_tensor(fake_cls==c)]
        if len(rc)==0 or len(fc)==0:
            continue
        s=fc@rc.T
        R.append(s.max(dim=1).values.mean().item())
        D.append(s.mean().item())
    return float(np.mean(R)),float(np.mean(D))


def knn_predict(train_feats,train_targets,query,k:int=10,classify:bool=True,chunk:int=1024):
    tf=F.normalize(train_feats.float(),dim=1)
    q=F.normalize(query.float(),dim=1)
    targets=torch.as_tensor(train_targets)
    out=[]
    for i in range(0,len(q),chunk):
        idx=(q[i:i+chunk]@tf.T).topk(k,dim=1).indices
        t=targets[idx]
        out.append(torch.mode(t,dim=1).values if classify else t.float().mean(1))
    return torch.cat(out).numpy()


def nearest_neighbors(query:torch.Tensor,ref:torch.Tensor,chunk:int=512,device="cpu",k:int=1):
    '''
    Euclidean distances and indices of each query row's k nearest rows of ref (flattened) -> (N,) or (N,k) each
    '''
    q=query.flatten(1).float()
    r=ref.flatten(1).float().to(device)
    d_all,i_all=[],[]
    for i in range(0,len(q),chunk):
        d=torch.cdist(q[i:i+chunk].to(device),r)
        v,j=d.topk(k,dim=1,largest=False)
        d_all.append(v.cpu());i_all.append(j.cpu())
    d,i=torch.cat(d_all),torch.cat(i_all)
    return (d[:,0],i[:,0]) if k==1 else (d,i)


def ratio_copy_rate(query,ref,ratio:float=1/3,device="cpu")->float:
    '''
    fraction of samples whose nearest training image is closer than `ratio` times the second nearest (Yoon et al.
    2023; Gu et al. 2023): a copy is much closer to one training image than to any other. Unlike an absolute
    distance threshold, smooth (noise-free) samples, which are uniformly close to everything in noise-dominated
    pixel space, don't count
    '''
    d,_=nearest_neighbors(query,ref,device=device,k=2)
    return float((d[:,0]<ratio*d[:,1]).float().mean())


def max_cosine(query:torch.Tensor,ref:torch.Tensor,chunk:int=2048):
    q=F.normalize(query.float(),dim=1)
    r=F.normalize(ref.float(),dim=1)
    return torch.cat([(q[i:i+chunk]@r.T).max(dim=1).values for i in range(0,len(q),chunk)])

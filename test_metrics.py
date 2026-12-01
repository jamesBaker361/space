import numpy as np
import scipy.linalg
import torch
import metrics as M


def fid_scipy(a,b):
    # the textbook formula (pytorch-fid)
    a,b=a.double().numpy(),b.double().numpy()
    mu1,mu2=a.mean(0),b.mean(0)
    s1,s2=np.cov(a,rowvar=False),np.cov(b,rowvar=False)
    covmean=scipy.linalg.sqrtm(s1@s2).real
    return float(((mu1-mu2)**2).sum()+np.trace(s1)+np.trace(s2)-2*np.trace(covmean))


def test_frechet_matches_scipy():
    g=torch.Generator().manual_seed(0)
    a=torch.randn(500,20,generator=g)
    b=torch.randn(400,20,generator=g)*1.3+0.2
    assert abs(M.frechet_distance(a,b)-fid_scipy(a,b))<1e-6*max(1,fid_scipy(a,b))
    assert M.frechet_distance(a,a)<1e-8


def test_kid_and_pr():
    g=torch.Generator().manual_seed(1)
    a=torch.randn(600,16,generator=g)
    b=torch.randn(600,16,generator=g)
    c=torch.randn(600,16,generator=g)+3
    k_same,_=M.kid(a,b,subset_size=200,n_subsets=20)
    k_diff,_=M.kid(a,c,subset_size=200,n_subsets=20)
    assert abs(k_same)<0.05 and k_diff>1.0
    p,r=M.precision_recall(a,a)
    assert p==1.0 and r==1.0
    p,r=M.precision_recall(a,c)
    assert p<0.1 and r<0.1


def test_inception_score_bounds():
    # identical confident predictions: IS = 1; uniform over 10 confident classes: IS = 10
    same=torch.full((100,10),-20.0)
    same[:,0]=20
    assert abs(M.inception_score(same,splits=2)[0]-1)<1e-6
    spread=torch.full((100,10),-20.0)
    spread[torch.arange(100),torch.arange(100)%10]=20
    assert abs(M.inception_score(spread,splits=2)[0]-10)<1e-3


def test_realism_diversity_and_knn():
    real=torch.tensor([[1.,0],[0,1]])
    fake=torch.tensor([[1.,0],[0.,1]])
    R,D=M.realism_diversity(real,fake,np.array([0,1]),np.array([0,1]))
    assert abs(R-1)<1e-6 and abs(D-1)<1e-6
    pred=M.knn_predict(torch.eye(3).repeat(4,1),np.tile([0,1,2],4),torch.eye(3),k=3)
    assert pred.tolist()==[0,1,2]
    zpred=M.knn_predict(torch.eye(2).repeat(3,1),np.tile([0.1,0.2],3),torch.eye(2),k=3,classify=False)
    assert np.allclose(zpred,[0.1,0.2])


def test_ratio_copy_rate():
    g=torch.Generator().manual_seed(4)
    train=torch.randn(40,4,6,6,generator=g)
    copies=train[:5]+0.01*torch.randn(5,4,6,6,generator=g)
    # averages of two training images, and a smooth (all-zero) image: close to many, a copy of none
    blends=(train[5:10]+train[10:15])/2
    smooth=torch.zeros(1,4,6,6)
    assert M.ratio_copy_rate(copies,train)==1.0
    assert M.ratio_copy_rate(torch.cat([blends,smooth]),train)==0.0


def test_nearest_neighbors():
    ref=torch.randn(50,4,3,3)
    d,i=M.nearest_neighbors(ref[[3,7]]+0.0,ref)
    # cdist's matmul path leaves ~1e-3 on exact matches; real NN distances are O(10) and up
    assert torch.allclose(d,torch.zeros(2),atol=2e-2) and i.tolist()==[3,7]

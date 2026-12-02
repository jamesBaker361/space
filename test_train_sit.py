'''
the SiT pieces against the original repos: the loss port (train_sit.sit_loss) against REPA/loss.py and REG/loss.py
SILoss, and the samplers (samplers.py) against REPA's and REG's, on the same random draws. With num_classes=1000
their hardcoded CFG null label (1000) is the right one, so the outputs must agree exactly.
'''
import types
import torch
import pytest
from models import build_sit,load_module,sit_forward,RedshiftEmbedder,null_condition
from train_sit import sit_loss
import samplers as S

@pytest.fixture(autouse=True)
def no_grad():
    # scoped to this module's tests (a module-level set_grad_enabled(False) leaks into every other test file)
    with torch.no_grad():
        yield


def tiny(method,num_classes=6,cond="class",z_dim=16):
    # SiT-S/4 shrunk: same code paths, CPU-sized
    torch.manual_seed(0)
    net=build_sit(method,"SiT-B/4",cond,num_classes,z_dim=z_dim,input_size=16,encoder_depth=2,projector_dim=32)
    return net.eval()


def test_shapes():
    x=torch.randn(2,4,16,16)
    t=torch.rand(2)
    y=torch.tensor([0,3])
    v,zs,c=sit_forward(tiny("plain"),x,t,y)
    assert v.shape==x.shape and zs==[] and c is None
    v,zs,c=sit_forward(tiny("repa"),x,t,y)
    assert zs[0].shape==(2,16,16) and c is None
    v,zs,c=sit_forward(tiny("reg"),x,t,y,torch.randn(2,16))
    assert v.shape==x.shape and zs[0].shape==(2,17,16) and c.shape==(2,16)


@pytest.mark.parametrize("method",["repa","reg"])
def test_loss_matches_repo(method):
    net=tiny(method)
    x=torch.randn(3,4,16,16)
    y=torch.tensor([1,2,5])
    cls=torch.randn(3,16) if method=="reg" else None
    zs=[torch.randn(3,17 if method=="reg" else 16,16)]
    torch.manual_seed(123)
    ours=sit_loss(net,x,y,zs,cls)
    repo=load_module(f"{method}_loss",f"{method.upper()}/loss.py")
    loss=repo.SILoss(prediction="v",path_type="linear",weighting="uniform")
    torch.manual_seed(123)
    if method=="repa":
        d,p=loss(net,x,dict(y=y),zs=zs)
        assert torch.allclose(ours[0],d) and torch.allclose(ours[1],torch.as_tensor(p))
    else:
        # REG's SiT returns three outputs, which its SILoss expects
        d,p,_,_,c=loss(net,x,dict(y=y),zs=zs,cls_token=cls)
        assert torch.allclose(ours[0],d) and torch.allclose(ours[1],torch.as_tensor(p)) and torch.allclose(ours[2],c)


def test_plain_loss_runs():
    net=tiny("plain")
    d,p,c=sit_loss(net,torch.randn(2,4,16,16),torch.tensor([0,1]),[],None)
    assert d.shape==(2,) and float(p)==0 and c is None


def test_ode_sampler_matches_repa():
    net=tiny("repa",num_classes=1000)
    repo=load_module("repa_samplers","REPA/samplers.py")
    lat=torch.randn(2,4,16,16)
    y=torch.tensor([3,7])
    ours,_=S.euler_sampler(net,lat,y,null_condition("class",1000,2,"cpu"),num_steps=5,heun=True,cfg_scale=1.5,guidance_high=0.7)
    theirs=repo.euler_sampler(net,lat,y,num_steps=5,heun=True,cfg_scale=1.5,guidance_high=0.7)
    assert torch.allclose(ours,theirs)


def test_sde_sampler_matches_repa():
    net=tiny("repa",num_classes=1000)
    repo=load_module("repa_samplers","REPA/samplers.py")
    lat=torch.randn(2,4,16,16)
    y=torch.tensor([3,7])
    torch.manual_seed(5)
    ours,_=S.euler_maruyama_sampler(net,lat,y,null_condition("class",1000,2,"cpu"),num_steps=6,cfg_scale=1.8,guidance_high=0.7)
    torch.manual_seed(5)
    theirs=repo.euler_maruyama_sampler(net,lat,y,num_steps=6,cfg_scale=1.8,guidance_high=0.7)
    assert torch.allclose(ours,theirs)


def test_sde_sampler_matches_reg():
    net=tiny("reg",num_classes=1000)
    repo=load_module("reg_samplers","REG/samplers.py")
    lat=torch.randn(2,4,16,16)
    cls=torch.randn(2,16)
    y=torch.tensor([3,7])
    # REG draws the image noise then the class-token noise each step; so do we
    torch.manual_seed(5)
    ours,_=S.euler_maruyama_sampler(net,lat,y,null_condition("class",1000,2,"cpu"),num_steps=6,cfg_scale=2.3,
                                    guidance_high=0.85,cls_latents=cls,cls_cfg_scale=2.3)
    torch.manual_seed(5)
    theirs=repo.euler_maruyama_sampler(net,lat,y,num_steps=6,cfg_scale=2.3,guidance_high=0.85,cls_latents=cls,
                                       args=types.SimpleNamespace(cls_cfg_scale=2.3))
    assert torch.allclose(ours,theirs)


def test_redshift_embedder():
    e=RedshiftEmbedder(32,0.1)
    z=torch.tensor([0.05,0.1,-1.0])
    out=e(z,train=False)
    assert out.shape==(3,32)
    assert torch.allclose(out[2],e.null)
    assert not torch.allclose(out[0],out[1])
    net=tiny("repa",cond="redshift",num_classes=0)
    v,_,_=sit_forward(net,torch.randn(3,4,16,16),torch.rand(3),z)
    assert v.shape==(3,4,16,16)

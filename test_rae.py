'''
RAE with AION-1: the decoder maps 768 x 24 x 24 back to 4 x 96 x 96, stage-2 DiT^DH trains and samples on the latents
with RAE's transport (downloads AION-1 base on first run)
'''
import torch
import pytest
from rae import AIONRAE,build_ditdh,make_transport,sample_ditdh,time_shift
from models import null_condition


@pytest.fixture(scope="module")
def rae():
    torch.manual_seed(0)
    return AIONRAE("aion","ViTB",noise_tau=0.8,device="cpu")


def test_roundtrip_shapes(rae):
    flux=torch.rand(2,4,96,96)*0.1
    z=rae.encode(flux,noise=True)
    assert z.shape==(2,768,24,24)
    x=rae.decode(z)
    assert x.shape==(2,4,96,96)
    # the frozen encoder is not part of the trainable module
    assert all(not k.startswith("encoder") for k in rae.state_dict())
    assert sum(p.numel() for p in rae.parameters())==sum(p.numel() for p in rae.decoder.parameters())


def test_normalization(rae):
    flux=torch.rand(3,4,96,96)*0.1
    z=rae.encode(flux)
    mean,var=z.mean(0),z.var(0,unbiased=False)+0.5
    rae.set_stats(mean,var)
    zn=rae.encode(flux)
    assert torch.allclose(zn.mean(0),torch.zeros_like(mean),atol=1e-4)
    # decode undoes the standardization before the decoder
    with torch.no_grad():
        from_normalized=rae.decode(zn)
        rae.set_stats(None,None)
        from_raw=rae.decode(z)
    assert torch.allclose(from_normalized,from_raw,atol=1e-4)


def test_stage2_tiny():
    shape=(768,24,24)
    assert abs(time_shift(shape)-(576*768/4096)**0.5)<1e-9
    net=build_ditdh("DiTDH-S",768,24,6,"class")
    transport,sampler=make_transport(shape)
    z=torch.randn(2,*shape)
    loss=transport.training_losses(net,z,dict(y=torch.tensor([0,5])))["loss"]
    assert loss.shape==(2,) and torch.isfinite(loss).all()
    net.eval()
    with torch.no_grad():
        out=sample_ditdh(net,sampler,2,torch.tensor([1,2]),null_condition("class",6,2,"cpu"),shape,"cpu",num_steps=2,cfg_scale=1.5)
    assert out.shape==(2,*shape)


def test_stage2_redshift():
    net=build_ditdh("DiTDH-S",768,24,0,"redshift")
    out=net(torch.randn(2,768,24,24),torch.rand(2),torch.tensor([0.1,-1.0]))
    assert out.shape==(2,768,24,24)

import numpy as np
import torch
import h5py
from data import FluxTransform,GalaxyData,dihedral,train_loader,stratified_split,LABEL10_TO_6,border_noise


def test_transform_roundtrip(dataset):
    T=FluxTransform.from_file(dataset)
    with h5py.File(dataset) as f:
        flux=np.array(f["flux"][:8])
    y=T.forward(torch.from_numpy(flux))
    assert torch.allclose(T.inverse(y),torch.from_numpy(flux),atol=1e-5,rtol=1e-4)
    yn=T.forward(flux.astype(np.float64))
    assert np.allclose(T.inverse(yn),flux,atol=1e-6)
    assert np.allclose(yn,y.numpy(),atol=1e-4)


def test_transform_standardizes_train(dataset):
    d=GalaxyData(dataset,"train","none")
    y=d.transform.forward(d.flux)
    assert torch.allclose(y.mean(dim=(0,2,3)),torch.zeros(4),atol=1e-3)
    assert torch.allclose(y.std(dim=(0,2,3)),torch.ones(4),atol=1e-2)


def test_border_noise():
    rng=np.random.default_rng(0)
    x=rng.normal(0,0.01,(3,4,96,96))
    assert np.allclose(border_noise(x),0.01,rtol=0.1)


def test_dihedral_group():
    x=torch.randn(8,2,5,5)
    outs=dihedral(x[:1].repeat(8,1,1,1),torch.arange(8))
    # 8 distinct images, each a rotation/flip that preserves the multiset of pixels
    flat=outs.flatten(1)
    assert len({tuple(f.tolist()) for f in flat})==8
    assert torch.allclose(outs.sum(dim=(2,3)),x[:1].sum(dim=(2,3)).expand(8,-1))
    assert torch.equal(dihedral(x,torch.zeros(8,dtype=torch.long)),x)


def test_labels_and_split(dataset):
    assert LABEL10_TO_6.tolist()==[-1,-1,0,1,1,2,3,3,4,5]
    labels=np.repeat(np.arange(5),20)
    s=stratified_split(labels,0.2,0)
    assert all((s[labels==c]==1).sum()==4 for c in range(5))
    tr=GalaxyData(dataset,"train","class")
    te=GalaxyData(dataset,"test","class")
    assert len(set(tr.index)&set(te.index))==0
    assert (tr.label6>=0).all() and tr.num_classes==6
    assert set(tr.condition(torch.arange(len(tr))).tolist())<=set(range(6))
    z=GalaxyData(dataset,"test","redshift")
    assert z.condition(torch.arange(len(z))).dtype==torch.float32


def test_loader_resume(dataset):
    d=GalaxyData(dataset,"train","class")
    full=train_loader(d,8,seed=3)
    batches=[next(full)[2] for _ in range(20)]
    resumed=train_loader(d,8,seed=3,start_step=13)
    for k in range(13,20):
        assert torch.equal(next(resumed)[2],batches[k])

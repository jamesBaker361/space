'''
the frozen encoders (downloads AION-1 base from Hugging Face and DINOv2 from torch hub on first run)
'''
import numpy as np
import torch
import pytest
from testing_utils import sersic_galaxy

@pytest.fixture(autouse=True)
def no_grad():
    # scoped to this module's tests (a module-level set_grad_enabled(False) leaks into every other test file)
    with torch.no_grad():
        yield


@pytest.fixture(scope="module")
def aion():
    from foundation import AIONEncoder
    return AIONEncoder(device="cpu")


def galaxy(seed=0):
    rng=np.random.default_rng(seed)
    return torch.from_numpy((sersic_galaxy(rng,flux=30.0)+rng.normal(0,0.005,(4,96,96))).astype(np.float32))[None]


def test_aion_shapes(aion):
    out=aion(galaxy().repeat(2,1,1,1))
    assert out["patch"].shape==(2,576,768) and out["global"].shape==(2,768)
    assert torch.allclose(out["global"],out["patch"].mean(1))
    assert torch.isfinite(out["patch"]).all()


def test_aion_raster_order(aion):
    '''
    a bright source added at pixel (r, c) changes the codec tokens around grid cell (r//4, c//4): token i is cell
    (i // 24, i % 24), the order SiT's patch embedding uses
    '''
    base=galaxy(1)
    t0=aion.tokenize(base)[0]
    for r,c in [(10,70),(70,10),(84,84)]:
        x=base.clone()
        x[0,:,r-1:r+2,c-1:c+2]+=2.0
        changed=(aion.tokenize(x)[0]!=t0).nonzero().flatten()
        rows,cols=changed//24,changed%24
        assert len(changed)>0
        # the centroid of the changed tokens sits on the source's cell (receptive fields spread it a few cells)
        assert abs(rows.float().mean()-r//4)<=3 and abs(cols.float().mean()-c//4)<=3,(r,c,rows.tolist(),cols.tolist())


def test_aion_does_not_mutate_input(aion):
    x=galaxy(2)*50
    before=x.clone()
    aion(x)
    assert torch.equal(x,before)


def test_aion_normalized_patch():
    from foundation import AIONEncoder
    enc=AIONEncoder(device="cpu",normalize_patch=True)
    p=enc(galaxy())["patch"]
    assert torch.allclose(p.mean(-1),torch.zeros(1,576),atol=1e-4)
    assert torch.allclose(p.var(-1,unbiased=False),torch.ones(1,576),atol=1e-2)


def test_dinov2_grid():
    from foundation import DINOv2Encoder
    try:
        enc=DINOv2Encoder("vits14",device="cpu")
    except Exception as e:
        pytest.skip(f"torch hub unavailable: {e}")
    out=enc(galaxy())
    assert out["patch"].shape==(1,576,enc.dim) and out["global"].shape==(1,enc.dim)

'''
the baselines' own networks build and train at our shape (4 x 96 x 96), and BoundedTransform covers the data
'''
import torch
from baselines import build,loss_fn,BoundedTransform,galcatdiff_module,astroddpm_module


def test_bounded_transform():
    y=torch.randn(20,4,8,8)*3
    B=BoundedTransform.fit(y)
    b=B.forward(y)
    assert b.min()>=-1 and b.max()<=1
    assert torch.allclose(b.amin(dim=(0,2,3)),-torch.ones(4)) and torch.allclose(b.amax(dim=(0,2,3)),torch.ones(4))
    assert torch.allclose(B.inverse(b),y,atol=1e-5)


def test_astroddpm_shape():
    torch.manual_seed(0)
    d=build("astroddpm",1)
    x=torch.rand(2,4,96,96)*2-1
    loss=loss_fn("astroddpm",d,x,None)
    loss.backward()
    assert loss.ndim==0
    with torch.no_grad():
        out=d.denoise_fn(x,torch.tensor([10,500]))
    assert out.shape==x.shape


def test_galcatdiff_shape_and_sample():
    torch.manual_seed(0)
    d=build("galcatdiff",6)
    x=torch.rand(2,4,96,96)*2-1
    y=torch.tensor([0,5])
    loss=loss_fn("galcatdiff",d,x,y)
    loss.backward()
    # a short chain with the same sampler code: the 1000-step chain is the same loop
    m=galcatdiff_module()
    short=m.GaussianDiffusion(d.model,image_size=96,timesteps=3,objective="pred_noise",beta_schedule="cosine")
    with torch.no_grad():
        s=short.sample(y,cond_scale=1.0,rescaled_phi=0.0)
    assert s.shape==(2,4,96,96) and s.min()>=0 and s.max()<=1

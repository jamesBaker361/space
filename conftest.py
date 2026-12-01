'''
shared test fixtures: a small synthetic dataset file in data.py's format (Sersic-profile galaxies of random size,
ellipticity, angle and colour, plus Legacy-Survey-like pixel noise) written by data.write_dataset
'''
import numpy as np
import pytest


def sersic_galaxy(rng,size=96,flux=None):
    n=rng.uniform(0.7,4.0)
    re=rng.uniform(2.0,10.0)
    q=rng.uniform(0.3,1.0)
    theta=rng.uniform(0,np.pi)
    y,x=np.mgrid[:size,:size]-size/2+0.5
    xr=x*np.cos(theta)+y*np.sin(theta)
    yr=-x*np.sin(theta)+y*np.cos(theta)
    r=np.sqrt(xr**2+(yr/q)**2)
    bn=2*n-1/3
    prof=np.exp(-bn*((r/re)**(1/n)-1))
    total=flux if flux is not None else 10**rng.uniform(0,1.5)
    prof=prof/prof.sum()*total
    colors=np.array([0.5,1.0,1.4,1.8])*rng.uniform(0.7,1.3,4)
    return prof[None]*colors[:,None,None]


def make_dataset(path,n=96,seed=0,noise=0.005):
    from data import write_dataset
    rng=np.random.default_rng(seed)
    flux=np.stack([sersic_galaxy(rng) for _ in range(n)]).astype(np.float32)
    flux+=rng.normal(0,noise,flux.shape).astype(np.float32)
    # every Galaxy10 class, z in (0.01, 0.3)
    label10=np.arange(n)%10
    z=rng.uniform(0.01,0.3,n)
    write_dataset(path,flux,label10,z,rng.uniform(0,360,n),rng.uniform(-30,30,n),np.zeros((n,4)),np.ones(n,bool),
                  test_fraction=0.25,seed=seed)
    return path


@pytest.fixture(scope="session")
def dataset(tmp_path_factory):
    return str(make_dataset(tmp_path_factory.mktemp("data")/"fake.h5"))

import numpy as np
import astro_metrics as A
from testing_utils import sersic_galaxy


def gaussian(size=96,sigma=4.0,q=1.0,theta=0.0,total=10.0):
    y,x=np.mgrid[:size,:size]-size//2
    xr=x*np.cos(theta)+y*np.sin(theta)
    yr=-x*np.sin(theta)+y*np.cos(theta)
    img=np.exp(-(xr**2+(yr/q)**2)/(2*sigma**2))
    return img/img.sum()*total


def test_aperture_magnitude():
    # a point-like source of 10 nmgy inside the 6 px aperture: 22.5 - 2.5 log10(10) = 20
    img=gaussian(sigma=1.0,total=10.0)
    assert abs(A.to_magnitude(A.aperture_flux(img))-20.0)<1e-3


def test_half_light_radius():
    # annulus version on a Gaussian: the profile falls to half its centre median near sigma*sqrt(2 ln 2) = 1.18 sigma
    for s in (3.0,6.0):
        re=A.half_light_radius(gaussian(sigma=s),annulus=True)/A.PIXSCALE
        assert abs(re-1.18*s)<1.5
    # the published (disc) version grows with size too
    assert A.half_light_radius(gaussian(sigma=6))>A.half_light_radius(gaussian(sigma=3))


def test_astrogen_ellipticity():
    rng=np.random.default_rng(0)
    img=gaussian(sigma=5,q=0.5,total=200.0)+rng.normal(0,0.002,(96,96))
    out=A.astrogen_stats(np.stack([img]*4))
    assert abs(out["ag_ellipticity"]-0.5)<0.1
    e=out["ag_ellipticity"]
    assert abs(out["ag_sersic_index"]-np.log(2)/np.log((1+e)/(1-e)))<1e-9


def test_hsm_and_statmorph():
    rng=np.random.default_rng(1)
    img=gaussian(sigma=4,q=0.6,total=200.0)+rng.normal(0,0.002,(96,96))
    h=A.hsm_stats(np.stack([img]*4))
    assert abs(h["hsm_sigma"]/A.PIXSCALE-4*0.6**0.5)<0.5
    # |g| of an axis ratio q: (1-q)/(1+q)
    assert abs(h["hsm_g"]-(1-0.6)/(1+0.6))<0.05
    s=A.statmorph_stats(np.stack([img]*4))
    assert 0<s["sm_gini"]<1 and s["sm_m20"]<0 and np.isfinite(s["sm_sersic_n"])
    # a Gaussian is a Sersic n=0.5 profile
    assert abs(s["sm_sersic_n"]-0.5)<0.2


def test_psd_and_per_image():
    rng=np.random.default_rng(2)
    flux=sersic_galaxy(rng)+rng.normal(0,0.005,(4,96,96))
    out=A.per_image_stats(flux)
    assert out["psd"].shape==(4,48)
    assert np.isfinite(out["sgd_mag_g"]) and np.isfinite(out["sgd_re"])


def test_distances():
    rng=np.random.default_rng(3)
    a=rng.normal(size=2000)
    assert A.jsd_hist(a,a)==0.0
    assert A.jsd_hist(a,a+5)>0.9
    assert A.cohen_d(a,a+1)>0.9
    z=rng.uniform(0,0.3,500)
    q=rng.uniform(1,2,500)
    edges=np.linspace(0,0.3,9)
    assert A.bcd(z,q,q,edges)==0.0
    assert abs(A.bcd(z,q,q*1.1,edges)-0.1*sum(q[(np.searchsorted(edges,z,side='right')-1)==k].mean() for k in range(8))/q.mean())<1e-9
    # their fixed [0,4] bins put z < 0.5 in one bin
    assert abs(A.bcd(z,q,q*1.1,np.linspace(0,4,9))-0.1)<1e-9
    real={k:rng.normal(size=300) for k in A.SCALARS}
    real["psd"]=rng.uniform(size=(300,4,48))
    m=A.distribution_metrics(real,real)
    assert m["sgd"]==0.0 and m["wsgd"]==0.0 and m["psd_l1"]==0.0

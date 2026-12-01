'''
astrophysical metrics: physical quantities measured on each image (flux in nanomaggies, griz, 0.262"/px), then
distances between the generated and the real distributions. Everything here is CPU (numpy/sep/photutils/galsim/
statmorph); per_image_stats() measures one image, distribution_metrics() compares two sets.

per image
  sgd_*        Smith et al. 2022 (astroddpm) synthetic-galaxy-distance code (github.com/Smith42/synthetic-galaxy-
               distance, reimplemented): aperture magnitudes 22.5 - 2.5 log10(sum within radius 6 px, minus the
               median of the four 20x20 corners times the aperture area) in g, r, z (and i), and their R_e: the
               g-band image min-max normalized, the median within 2 px as the centre value, then the first radius
               whose "crust" median drops to half of it. Their crust is mask(r) AND mask(r-1), i.e. the disc of
               radius r-1, not an annulus; kept as published (sgd_re) and also computed with the annulus it was
               meant to be (sgd_re_annulus, not part of SGD)
  ag_*         AstroGen (Yang et al. 2026) analyze_image_with_sep on band 0 (g, as their channel=0): Gaussian
               smoothing (1.5 px), SEP background, SNR cut 0.5, extraction at 1.5 sigma, the largest object's
               semi-major axis, ellipticity 1 - b/a and isophotal area (npix); their "Sersic index" is
               log 2 / log((1+e)/(1-e)), a function of ellipticity (not a profile fit), and is NaN when their
               photutils isophote fit fails (kept as a filter, as in their code)
  hsm_*        Lanusse et al. 2021: GalSim HSM adaptive moments (r band): determinant radius sigma (arcsec) and
               |g|, the distortion-type ellipticity from the moments
  sm_*         statmorph (Rodriguez-Gomez et al. 2019) on the r band, the central source of a photutils
               segmentation (Lanusse et al.'s Gini, M20 and MID multimode/intensity/deviation; GalaxySD's CAS
               concentration/asymmetry/smoothness; a real Sersic index sm_sersic_n and r50)
  psd_*        Minuet (Gagliano et al. 2025): radially averaged power spectrum per band (one bin per pixel radius
               up to min(cx,cy)), each normalized to [0,1]
distributions (generated vs reference)
  w1_<stat>     Wasserstein-1 distance (scipy) for every scalar statistic
  cohen_d_<stat> (mu_g - mu_r) / sqrt((s_g^2 + s_r^2)/2) (astroddpm's effect size)
  jsd_<stat>    Jensen-Shannon divergence in bits (AstroGen appendix B.2) of histograms with 50 shared bins over the
               reference's 1st-99th percentile range (their bins aren't published)
  sgd           astroddpm: W1(g)+W1(r)+W1(z)+W1(R_e)+W1(g-r)+W1(r-z)
  color_wd, hlr_wd, wsgd   GalCatDiff: W1 of g, r, z, g-r, r-z summed; W1 of R_e; their mean
  bcd_<stat>    AstroGen appendix B.1 normalized bin-centre difference over redshift bins of matched (z, real,
               generated) triples, with nboot bootstrap std; their bins (8 over [0,4]) put every Galaxy10 galaxy
               (z < 0.3) in one bin, so bcd_* uses 8 equal bins over the test set's z range and bcd4_* their bins
  psd_l1_<band> mean |mean normalized spectrum of generated - of real| over radii
'''
import numpy as np
import scipy.ndimage as ndimage
from scipy.stats import wasserstein_distance

PIXSCALE=0.262
BANDS=["g","r","i","z"]


# ------------------------------------------------------------------------------------------ Smith et al. (SGD)
def circular_mask(h,w,radius,center=None):
    if center is None:
        center=(int(w/2),int(h/2))
    Y,X=np.ogrid[:h,:w]
    return np.sqrt((X-center[0])**2+(Y-center[1])**2)<=radius


def aperture_flux(x,radius=6):
    bck=np.median(np.stack((x[:20,:20],x[:20,-20:],x[-20:,:20],x[-20:,-20:])))
    mask=circular_mask(x.shape[0],x.shape[1],radius)
    return np.sum(x[mask])-bck*np.sum(mask)


def to_magnitude(flux):
    with np.errstate(divide="ignore",invalid="ignore"):
        return 22.5-2.5*np.log10(flux)


def half_light_radius(gal,annulus=False,arcsec_per_pixel=PIXSCALE):
    rng=np.max(gal)-np.min(gal)
    if not np.isfinite(rng) or rng<=0:
        return np.nan
    gal=(gal-np.min(gal))/rng
    h,w=gal.shape
    initial=np.median(gal[circular_mask(h,w,2)])
    for step in range(3,h//2):
        new=circular_mask(h,w,step)
        prev=circular_mask(h,w,step-1)
        crust=np.logical_and(new,~prev) if annulus else np.logical_and(new,prev)
        if np.median(gal[crust])<=initial*0.5:
            return (step-1)*arcsec_per_pixel
    return np.nan


def sgd_stats(flux):
    out={}
    for j,b in enumerate(BANDS):
        out[f"sgd_mag_{b}"]=float(to_magnitude(aperture_flux(flux[j])))
    out["sgd_re"]=half_light_radius(flux[0])
    out["sgd_re_annulus"]=half_light_radius(flux[0],annulus=True)
    out["sgd_g_r"]=out["sgd_mag_g"]-out["sgd_mag_r"]
    out["sgd_r_z"]=out["sgd_mag_r"]-out["sgd_mag_z"]
    out["sgd_r_i"]=out["sgd_mag_r"]-out["sgd_mag_i"]
    out["sgd_i_z"]=out["sgd_mag_i"]-out["sgd_mag_z"]
    return out


# ------------------------------------------------------------------------------------------ AstroGen (sep)
AG_KEYS=["semi_major_axis","ellipticity","isophotal_area","sersic_index"]


def astrogen_stats(image,channel=0,apply_smoothing=True,sigma=1.5,noise_threshold=0.5,detection_threshold=1.5,
                   fit_isophotes=True):
    import sep
    res={f"ag_{k}":np.nan for k in AG_KEYS}
    img=np.asarray(image[channel],dtype=np.float32)
    finite=np.isfinite(img)
    if img.size==0 or not finite.any():
        return res
    if not finite.all():
        img=np.where(finite,img,np.nanmedian(img[finite]))
    if apply_smoothing:
        img=ndimage.gaussian_filter(img,sigma=sigma)
    img=np.ascontiguousarray(img,dtype=np.float32)
    try:
        bkg=sep.Background(img)
        sub=img-bkg.back()
        rms=float(bkg.globalrms)
    except Exception:
        return res
    if not np.isfinite(rms) or rms<=0:
        return res
    snr=np.nanmean(sub/rms)
    if not np.isfinite(snr) or snr<noise_threshold:
        return res
    try:
        objects=sep.extract(sub,detection_threshold,err=rms)
    except Exception:
        return res
    if len(objects)==0:
        return res
    obj=objects[np.argmax(objects["npix"])]
    a,b=float(obj["a"]),float(obj["b"])
    if a<=0:
        return res
    e=1.0-b/a
    res.update({"ag_semi_major_axis":a,"ag_ellipticity":e,"ag_isophotal_area":float(obj["npix"])})
    if 0<=e<1:
        try:
            if fit_isophotes:
                from photutils.isophote import Ellipse,EllipseGeometry
                geom=EllipseGeometry(x0=float(obj["x"]),y0=float(obj["y"]),sma=a,eps=e,pa=float(obj["theta"]))
                Ellipse(sub,geometry=geom).fit_image()
            if 0<e<1:
                denom=np.log((1+e)/(1-e))
                res["ag_sersic_index"]=float(np.log(2)/denom) if np.isfinite(denom) and abs(denom)>1e-12 else np.nan
        except Exception:
            res["ag_sersic_index"]=np.nan
    return res


# ------------------------------------------------------------------------------------------ HSM moments
def hsm_stats(image,band=1):
    import galsim
    out={"hsm_sigma":np.nan,"hsm_g":np.nan}
    try:
        img=galsim.Image(np.ascontiguousarray(image[band],dtype=np.float64),scale=PIXSCALE)
        m=galsim.hsm.FindAdaptiveMom(img,strict=False)
        if m.moments_status==0:
            out["hsm_sigma"]=float(m.moments_sigma*PIXSCALE)
            out["hsm_g"]=float(m.observed_shape.g)
    except Exception:
        pass
    return out


# ------------------------------------------------------------------------------------------ statmorph
SM_KEYS=["gini","m20","multimode","intensity","deviation","concentration","asymmetry","smoothness","sersic_n","r50"]


def statmorph_stats(image,band=1,nsigma=1.5,npixels=10):
    import statmorph
    from photutils.segmentation import detect_sources
    from photutils.background import Background2D,MedianBackground
    out={f"sm_{k}":np.nan for k in SM_KEYS}
    img=np.ascontiguousarray(image[band],dtype=np.float64)
    try:
        bkg=Background2D(img,(24,24),filter_size=(3,3),bkg_estimator=MedianBackground())
        sub=img-bkg.background
        rms=float(np.median(bkg.background_rms))
        # positional: the keyword is npixels before photutils 3.0 and n_pixels after
        seg=detect_sources(sub,nsigma*rms,npixels)
        if seg is None:
            return out
        h,w=img.shape
        label=seg.data[h//2,w//2]
        if label==0:
            # the segment nearest the centre
            ys,xs=np.nonzero(seg.data)
            k=np.argmin((ys-h//2)**2+(xs-w//2)**2)
            label=seg.data[ys[k],xs[k]]
        segmap=(seg.data==label).astype(int)
        m=statmorph.source_morphology(sub,segmap,weightmap=np.full_like(sub,max(rms,1e-12)))[0]
        if m.flag>1:
            return out
        for k in SM_KEYS:
            v=getattr(m,k,np.nan)
            out[f"sm_{k}"]=float(v) if v is not None and np.isfinite(v) else np.nan
    except Exception:
        pass
    return out


# ------------------------------------------------------------------------------------------ power spectrum
def radial_psd(image):
    '''
    Minuet eqs. 1-5 per band: |FFT|^2 (centred), mean over integer-radius annuli 0..min(cx,cy)-1, normalized to [0,1]
    -> (bands, n_bins)
    '''
    out=[]
    for band in image:
        ny,nx=band.shape
        P=np.abs(np.fft.fftshift(np.fft.fft2(band)))**2
        cy,cx=ny//2,nx//2
        v,u=np.indices(P.shape)
        rho=np.sqrt((u-cx)**2+(v-cy)**2)
        rmax=min(cx,cy)
        S=np.array([P[(rho>=r)&(rho<r+1)].mean() for r in range(rmax)])
        lo,hi=S.min(),S.max()
        out.append((S-lo)/(hi-lo) if hi>lo else np.zeros_like(S))
    return np.stack(out)


# ------------------------------------------------------------------------------------------ per image
def per_image_stats(flux,fit_isophotes=True,morphology=True)->dict:
    '''
    flux: (4,H,W) nanomaggies -> dict of scalars, plus "psd" (4, n_bins)
    '''
    flux=np.nan_to_num(np.asarray(flux,dtype=np.float64),nan=0.0,posinf=0.0,neginf=0.0)
    out=sgd_stats(flux)
    out.update(astrogen_stats(flux,fit_isophotes=fit_isophotes))
    out.update(hsm_stats(flux))
    if morphology:
        out.update(statmorph_stats(flux))
    out["psd"]=radial_psd(flux)
    return out


# ------------------------------------------------------------------------------------------ distributions
def jsd_bits(p,q,eps=0.0):
    p=np.asarray(p,np.float64)+eps
    q=np.asarray(q,np.float64)+eps
    if p.sum()<=0 or q.sum()<=0:
        return np.nan
    p,q=p/p.sum(),q/q.sum()
    m=0.5*(p+q)

    def kl(a,b):
        nz=a>0
        return float(np.sum(a[nz]*np.log2(a[nz]/b[nz])))
    return 0.5*kl(p,m)+0.5*kl(q,m)


def jsd_hist(real,fake,bins=50):
    real,fake=real[np.isfinite(real)],fake[np.isfinite(fake)]
    if len(real)<2 or len(fake)<2:
        return np.nan
    lo,hi=np.percentile(real,[1,99])
    if not hi>lo:
        return np.nan
    edges=np.linspace(lo,hi,bins+1)
    return jsd_bits(np.histogram(np.clip(real,lo,hi),edges)[0],np.histogram(np.clip(fake,lo,hi),edges)[0])


def cohen_d(real,fake):
    real,fake=real[np.isfinite(real)],fake[np.isfinite(fake)]
    if len(real)<2 or len(fake)<2:
        return np.nan
    s=np.sqrt((real.var(ddof=1)+fake.var(ddof=1))/2)
    return float((fake.mean()-real.mean())/s) if s>0 else np.nan


def w1(real,fake):
    real,fake=real[np.isfinite(real)],fake[np.isfinite(fake)]
    if len(real)==0 or len(fake)==0:
        return np.nan
    return float(wasserstein_distance(real,fake))


def bcd(z,q_ref,q_gen,edges):
    '''
    AstroGen eq. 17-19: sum over z bins of |mean generated - mean reference| / global reference mean, over valid
    matched triples (finite, non-negative values)
    '''
    z,q_ref,q_gen=map(np.asarray,(z,q_ref,q_gen))
    valid=np.isfinite(z)&np.isfinite(q_ref)&np.isfinite(q_gen)&(q_ref>=0)&(q_gen>=0)
    z,q_ref,q_gen=z[valid],q_ref[valid],q_gen[valid]
    if len(z)==0:
        return np.nan
    bins=np.clip(np.searchsorted(edges,z,side="right")-1,0,len(edges)-2)
    total=0.0
    for k in range(len(edges)-1):
        m=bins==k
        if m.any():
            total+=abs(q_gen[m].mean()-q_ref[m].mean())
    qbar=q_ref.mean()
    return float(total/qbar) if np.isfinite(qbar) and qbar!=0 else np.nan


def bcd_boot(z,q_ref,q_gen,edges,nboot=1000,seed=0):
    rng=np.random.default_rng(seed)
    n=len(z)
    vals=[bcd(z[i],q_ref[i],q_gen[i],edges) for i in (rng.integers(0,n,n) for _ in range(nboot))]
    return float(np.nanmean(vals)),float(np.nanstd(vals))


SCALARS=[f"sgd_mag_{b}" for b in BANDS]+["sgd_re","sgd_re_annulus","sgd_g_r","sgd_r_z","sgd_r_i","sgd_i_z"]+\
        [f"ag_{k}" for k in AG_KEYS]+["hsm_sigma","hsm_g"]+[f"sm_{k}" for k in SM_KEYS]


def distribution_metrics(real:dict,fake:dict,matched_z=None,matched_real=None,z_edges=None,nboot=1000)->dict:
    '''
    real, fake: {stat: (N,) array} from stack_stats; matched_real: the real stats of the reference galaxy each
    generated sample was conditioned on (same order as fake), with matched_z its redshift, for BCD
    '''
    out={}
    for k in SCALARS:
        if k in real and k in fake:
            r,f=np.asarray(real[k],float),np.asarray(fake[k],float)
            out[f"w1_{k}"]=w1(r,f)
            out[f"cohen_d_{k}"]=cohen_d(r,f)
            out[f"jsd_{k}"]=jsd_hist(r,f)
            out[f"valid_frac_{k}"]=float(np.isfinite(f).mean())
    g=["sgd_mag_g","sgd_mag_r","sgd_mag_z","sgd_g_r","sgd_r_z"]
    if all(f"w1_{k}" in out for k in g+["sgd_re"]):
        out["sgd"]=sum(out[f"w1_{k}"] for k in g)+out["w1_sgd_re"]
        out["color_wd"]=sum(out[f"w1_{k}"] for k in g)
        out["hlr_wd"]=out["w1_sgd_re"]
        out["wsgd"]=(out["color_wd"]+out["hlr_wd"])/2
    if "psd" in real and "psd" in fake:
        pr,pf=np.nanmean(real["psd"],axis=0),np.nanmean(fake["psd"],axis=0)
        for j,b in enumerate(BANDS):
            out[f"psd_l1_{b}"]=float(np.mean(np.abs(pr[j]-pf[j])))
        out["psd_l1"]=float(np.mean(np.abs(pr-pf)))
    if matched_z is not None and matched_real is not None:
        z=np.asarray(matched_z,float)
        edge_sets={"bcd":z_edges if z_edges is not None else np.linspace(0,np.nanmax(z)*(1+1e-9),9),
                   "bcd4":np.linspace(0,4,9)}
        for prefix,edges in edge_sets.items():
            for k in AG_KEYS:
                key=f"ag_{k}"
                obs=bcd(z,matched_real[key],fake[key],edges)
                mean,std=bcd_boot(z,np.asarray(matched_real[key],float),np.asarray(fake[key],float),edges,nboot)
                out[f"{prefix}_{k}"]=obs
                out[f"{prefix}_{k}_boot_mean"]=mean
                out[f"{prefix}_{k}_boot_std"]=std
    return out


def stack_stats(stats:list)->dict:
    keys=[k for k in stats[0] if k!="psd"]
    out={k:np.array([s[k] for s in stats],dtype=np.float64) for k in keys}
    out["psd"]=np.stack([s["psd"] for s in stats])
    return out

'''
griz flux (nanomaggies) -> RGB in [0,1], for everything that only understands RGB images: Inception (FID/KID/IS/
precision-recall), DINOv2 (the REPA/REG control encoder and FD_DINOv2), LPIPS and the RAE discriminator

the Legacy Survey viewer's rendering (legacypipe's sdss_rgb, a Lupton et al. 2004-style asinh stretch of the
summed intensity, applied to g, r, z as blue, green, red), with the viewer's DR9/DR10 band scales; Galaxy10 DECaLS
images were made the same way. Pure torch, so it's differentiable (RAE's LPIPS/GAN losses go through it).
'''
import numpy as np
import torch

# band index in our griz arrays -> (RGB plane, scale)
RGB_BANDS={0:(2,6.0),1:(1,3.4),3:(0,2.2)}  # g -> blue, r -> green, z -> red
M=0.03
Q=20.0


def flux_to_rgb(flux:torch.Tensor,m:float=M,Q:float=Q)->torch.Tensor:
    '''
    flux: (B,4,H,W) griz nanomaggies -> (B,3,H,W) in [0,1]
    '''
    single=flux.dim()==3
    if single:
        flux=flux[None]
    flux=flux.float()
    scaled={b:flux[:,b]*s+m for b,(p,s) in RGB_BANDS.items()}
    I=sum(torch.clamp(v,min=0) for v in scaled.values())/len(scaled)
    fI=torch.asinh(Q*I)/np.sqrt(Q)
    I=I+(I==0).float()*1e-6
    rgb=torch.zeros(flux.shape[0],3,*flux.shape[-2:],dtype=flux.dtype,device=flux.device)
    for b,(p,s) in RGB_BANDS.items():
        rgb[:,p]=scaled[b]*fI/I
    rgb=rgb.clamp(0,1)
    return rgb[0] if single else rgb


def flux_to_uint8(flux:torch.Tensor)->torch.Tensor:
    return (flux_to_rgb(flux)*255).round().to(torch.uint8)

'''
samplers for the SiT models (linear path x_t = (1-t) x + t eps, velocity prediction; t=1 is noise), ported from
REPA/samplers.py (euler_sampler: ODE, optionally Heun; euler_maruyama_sampler: SDE) and REG/samplers.py (the same SDE
with REG's class token denoised jointly). Two changes from the originals, neither of which alters the math:
  - the CFG null label is passed in (y_null), not hardcoded to ImageNet's 1000
  - REG's class-token CFG scale is an argument (their --cls-cfg-scale; 0 = no guidance on the class token)
'''
import numpy as np
import torch
from models import sit_forward


def expand_t_like_x(t,x):
    return t.view(t.size(0),*([1]*(x.dim()-1)))


def get_score_from_velocity(vt,xt,t,path_type="linear"):
    t=expand_t_like_x(t,xt)
    if path_type=="linear":
        alpha_t,d_alpha_t=1-t,torch.ones_like(xt)*-1
        sigma_t,d_sigma_t=t,torch.ones_like(xt)
    elif path_type=="cosine":
        alpha_t=torch.cos(t*np.pi/2)
        sigma_t=torch.sin(t*np.pi/2)
        d_alpha_t=-np.pi/2*torch.sin(t*np.pi/2)
        d_sigma_t=np.pi/2*torch.cos(t*np.pi/2)
    else:
        raise NotImplementedError
    mean=xt
    reverse_alpha_ratio=alpha_t/d_alpha_t
    var=sigma_t**2-reverse_alpha_ratio*d_sigma_t*sigma_t
    return (reverse_alpha_ratio*vt-mean)/var


def compute_diffusion(t_cur):
    return 2*t_cur


def _velocity(net,x,cls,t_cur,y,y_null,cfg_scale,cls_cfg_scale,guidance_low,guidance_high,dtype):
    '''
    the model's (guided) velocity for x and, for REG, for the class token; float64 out
    '''
    guide=cfg_scale>1.0 and guidance_low<=t_cur<=guidance_high
    if guide:
        x_in=torch.cat([x,x],0)
        cls_in=torch.cat([cls,cls],0) if cls is not None else None
        y_in=torch.cat([y,y_null],0)
    else:
        x_in,cls_in,y_in=x,cls,y
    t_in=torch.ones(x_in.size(0),device=x.device,dtype=torch.float64)*t_cur
    v,_,cls_v=sit_forward(net,x_in.to(dtype),t_in.to(dtype),y_in,cls_in.to(dtype) if cls_in is not None else None)
    v=v.to(torch.float64)
    cls_v=cls_v.to(torch.float64) if cls_v is not None else None
    return v,cls_v,x_in,cls_in,t_in,guide


@torch.no_grad()
def euler_sampler(net,latents,y,y_null,num_steps=50,heun=False,cfg_scale=1.0,guidance_low=0.0,guidance_high=1.0,
                  cls_latents=None,cls_cfg_scale=0.0,path_type="linear"):
    '''
    probability-flow ODE from t=1 to 0 (REPA's euler_sampler); with cls_latents (REG), the class token is
    integrated with the same steps
    '''
    dtype=latents.dtype
    t_steps=torch.linspace(1,0,num_steps+1,dtype=torch.float64)
    x_next=latents.to(torch.float64)
    cls_next=cls_latents.to(torch.float64) if cls_latents is not None else None

    def guided(x,cls,t):
        v,cls_v,_,_,_,guide=_velocity(net,x,cls,t,y,y_null,cfg_scale,cls_cfg_scale,guidance_low,guidance_high,dtype)
        if guide:
            vc,vu=v.chunk(2)
            v=vu+cfg_scale*(vc-vu)
            if cls_v is not None:
                cc,cu=cls_v.chunk(2)
                cls_v=cu+cls_cfg_scale*(cc-cu) if cls_cfg_scale>0 else cc
        return v,cls_v

    for i,(t_cur,t_next) in enumerate(zip(t_steps[:-1],t_steps[1:])):
        x_cur,cls_cur=x_next,cls_next
        d_cur,cls_d=guided(x_cur,cls_cur,t_cur)
        x_next=x_cur+(t_next-t_cur)*d_cur
        if cls_cur is not None:
            cls_next=cls_cur+(t_next-t_cur)*cls_d
        if heun and i<num_steps-1:
            d_prime,cls_dp=guided(x_next,cls_next,t_next)
            x_next=x_cur+(t_next-t_cur)*(0.5*d_cur+0.5*d_prime)
            if cls_cur is not None:
                cls_next=cls_cur+(t_next-t_cur)*(0.5*cls_d+0.5*cls_dp)
    return x_next,cls_next


@torch.no_grad()
def euler_maruyama_sampler(net,latents,y,y_null,num_steps=250,cfg_scale=1.0,guidance_low=0.0,guidance_high=1.0,
                           cls_latents=None,cls_cfg_scale=0.0,path_type="linear"):
    '''
    the reverse SDE from t=1 to 0.04 in num_steps-1 Euler-Maruyama steps and a last deterministic step to 0
    (REPA's and REG's euler_maruyama_sampler; REG's evaluation default with 250 steps)
    '''
    dtype=latents.dtype
    t_steps=torch.linspace(1.,0.04,num_steps,dtype=torch.float64)
    t_steps=torch.cat([t_steps,torch.tensor([0.],dtype=torch.float64)])
    x_next=latents.to(torch.float64)
    cls_next=cls_latents.to(torch.float64) if cls_latents is not None else None

    def drift(x,cls,t_cur):
        v,cls_v,x_in,cls_in,t_in,guide=_velocity(net,x,cls,t_cur,y,y_null,cfg_scale,cls_cfg_scale,guidance_low,
                                                 guidance_high,dtype)
        diffusion=compute_diffusion(t_cur)
        s=get_score_from_velocity(v,x_in,t_in,path_type=path_type)
        d=v-0.5*diffusion*s
        cls_d=None
        if cls_v is not None:
            cls_s=get_score_from_velocity(cls_v,cls_in,t_in,path_type=path_type)
            cls_d=cls_v-0.5*diffusion*cls_s
        if guide:
            dc,du=d.chunk(2)
            d=du+cfg_scale*(dc-du)
            if cls_d is not None:
                cc,cu=cls_d.chunk(2)
                cls_d=cu+cls_cfg_scale*(cc-cu) if cls_cfg_scale>0 else cc
        return d,cls_d

    for t_cur,t_next in zip(t_steps[:-2],t_steps[1:-1]):
        dt=t_next-t_cur
        x_cur,cls_cur=x_next,cls_next
        diffusion=compute_diffusion(t_cur)
        deps=torch.randn_like(x_cur)*torch.sqrt(torch.abs(dt))
        d_cur,cls_d=drift(x_cur,cls_cur,t_cur)
        x_next=x_cur+d_cur*dt+torch.sqrt(diffusion)*deps
        if cls_cur is not None:
            cls_deps=torch.randn_like(cls_cur)*torch.sqrt(torch.abs(dt))
            cls_next=cls_cur+cls_d*dt+torch.sqrt(diffusion)*cls_deps
    # last step: the mean, no noise
    t_cur,t_next=t_steps[-2],t_steps[-1]
    dt=t_next-t_cur
    d_cur,cls_d=drift(x_next,cls_next,t_cur)
    mean_x=x_next+dt*d_cur
    mean_cls=cls_next+dt*cls_d if cls_next is not None else None
    return mean_x,mean_cls


def sample_sit(net,n,cond,y_null,shape,device,mode="sde",num_steps=250,cfg_scale=1.0,guidance_low=0.0,guidance_high=1.0,
               cls_dim=0,cls_cfg_scale=0.0,heun=False,generator=None):
    '''
    n samples (normalized space); cond is the (n,) condition tensor; REG nets also start their class token
    (cls_dim) from noise. Returns (x, cls)
    '''
    latents=torch.randn((n,*shape),device=device,generator=generator)
    cls_latents=torch.randn((n,cls_dim),device=device,generator=generator) if net.sit_method=="reg" else None
    kw=dict(cfg_scale=cfg_scale,guidance_low=guidance_low,guidance_high=guidance_high,cls_latents=cls_latents,
            cls_cfg_scale=cls_cfg_scale)
    if mode=="sde":
        return euler_maruyama_sampler(net,latents,cond,y_null,num_steps=num_steps,**kw)
    return euler_sampler(net,latents,cond,y_null,num_steps=num_steps,heun=heun,**kw)

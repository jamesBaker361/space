'''
RAE (Zheng et al. 2025, Diffusion Transformers with Representation Autoencoders) with AION-1 as the frozen
representation encoder, built from the RAE submodule's own pieces (RAE/src on sys.path):

stage 1  AIONRAE: the frozen encoder (codec + AION transformer, last layer through a LayerNorm without affine, like
         RAE's Dinov2withNorm) gives 768 x 24 x 24; RAE's ViT decoder (GeneralDecoder, configs/decoder/ViT{B,L,XL},
         here with 4x4 patches and 4 output bands at 96x96) maps it back to the normalized griz image. Training adds
         Gaussian noise of std ~ U(0, noise_tau) to the latents (RAE's noise-augmented decoding, tau 0.8)
stage 2  RAE's DiT^DH (stage2/models/DDT.py DiTwDDTHead) on the latents, standardized with per-position statistics
         over training images (RAE's calculate_stat.py), with RAE's transport (linear path, velocity, logit-normal
         t, the dimension-dependent shift sqrt(C*H*W/4096)) and ODE sampler
'''
import os
import sys
import math
import torch
import torch.nn as nn
from foundation import load_encoder

ROOT=os.path.dirname(os.path.abspath(__file__))
sys.dont_write_bytecode=True  # no __pycache__ inside the RAE submodule
RAE_SRC=os.path.join(ROOT,"RAE","src")
if RAE_SRC not in sys.path:
    sys.path.insert(0,RAE_SRC)

DECODERS={"ViTB":"RAE/configs/decoder/ViTB","ViTL":"RAE/configs/decoder/ViTL","ViTXL":"RAE/configs/decoder/ViTXL"}
# DiT^DH sizes: (hidden [encoder, head], depth [encoder, head], heads [encoder, head]); S and XL are RAE's configs
DITDH={
    "DiTDH-S":([384,2048],[12,2],[6,16]),
    "DiTDH-B":([768,2048],[12,2],[12,16]),
    "DiTDH-L":([1024,2048],[24,2],[16,16]),
    "DiTDH-XL":([1152,2048],[28,2],[16,16]),
}


class AIONRAE(nn.Module):
    def __init__(self,encoder:str="aion",decoder:str="ViTB",noise_tau:float=0.8,device="cuda",grid:int=24,
                 image_size:int=96,channels:int=4,encoder_precision:str="auto"):
        super().__init__()
        import json
        from stage1.decoders import GeneralDecoder
        from stage1.decoders.utils import ViTMAEConfig
        # not an nn.Module attribute: the frozen encoder stays out of state_dict and parameters()
        self.__dict__["encoder"]=load_encoder(encoder,device,normalize_patch=True,precision=encoder_precision)
        self.latent_dim=self.encoder.dim
        self.grid=grid
        self.base_patches=grid*grid
        # RAE.__init__ loads this json with AutoConfig and then overrides these fields; building RAE's own ViTMAEConfig
        # from the overridden dict is the same config without AutoConfig (newer transformers reject the json's
        # placeholder patch_size)
        with open(os.path.join(ROOT,DECODERS[decoder],"config.json")) as f:
            d=json.load(f)
        for k in ("_name_or_path","architectures","model_type","torch_dtype","transformers_version"):
            d.pop(k,None)
        d.update(hidden_size=self.latent_dim,patch_size=image_size//grid,image_size=image_size,num_channels=channels)
        self.decoder=GeneralDecoder(ViTMAEConfig(**d),num_patches=self.base_patches)
        # their decoder defaults to eager attention, which stores every (577 x 577) score matrix for the backward pass
        # and runs out of memory; their SDPA subclass is the same math with the same parameters (so checkpoints load)
        from stage1.decoders.decoder import ViTMAESelfAttention,ViTMAESdpaSelfAttention
        for m in self.decoder.modules():
            if type(m) is ViTMAESelfAttention:
                m.__class__=ViTMAESdpaSelfAttention
                m.attention_probs_dropout_prob=m.dropout.p
        self.noise_tau=noise_tau
        self.register_buffer("latent_mean",None)
        self.register_buffer("latent_var",None)
        self.eps=1e-5

    def set_stats(self,mean:torch.Tensor,var:torch.Tensor):
        self.latent_mean=mean
        self.latent_var=var

    @property
    def normalized(self)->bool:
        return self.latent_mean is not None

    @torch.no_grad()
    def encode(self,flux:torch.Tensor,noise:bool=False)->torch.Tensor:
        # flux (B,4,96,96) nanomaggies -> (B, C, 24, 24), noised (stage 1 training) and/or standardized (stage 2)
        z=self.encoder(flux)["patch"]
        if noise and self.noise_tau>0:
            sigma=self.noise_tau*torch.rand((z.size(0),)+(1,)*(z.dim()-1),device=z.device)
            z=z+sigma*torch.randn_like(z)
        b,n,c=z.shape
        z=z.transpose(1,2).reshape(b,c,self.grid,self.grid)
        if self.normalized:
            z=(z-self.latent_mean)/torch.sqrt(self.latent_var+self.eps)
        return z

    def decode(self,z:torch.Tensor)->torch.Tensor:
        # (B, C, 24, 24) -> normalized image (B, 4, 96, 96)
        if self.normalized:
            z=z*torch.sqrt(self.latent_var+self.eps)+self.latent_mean
        b,c,h,w=z.shape
        z=z.reshape(b,c,h*w).transpose(1,2)
        out=self.decoder(z,drop_cls_token=False).logits
        return self.decoder.unpatchify(out)


def build_ditdh(size:str,latent_dim:int,grid:int,num_classes:int,cond:str,class_dropout_prob:float=0.1):
    from stage2.models.DDT import DiTwDDTHead
    from models import RedshiftEmbedder
    hidden,depth,heads=DITDH[size]
    net=DiTwDDTHead(input_size=grid,patch_size=1,in_channels=latent_dim,hidden_size=hidden,depth=depth,num_heads=heads,
                    mlp_ratio=4.0,class_dropout_prob=class_dropout_prob,num_classes=max(num_classes,1),use_qknorm=False,
                    use_swiglu=True,use_rope=True,use_rmsnorm=True,wo_shift=False,use_pos_embed=True)
    if cond=="redshift":
        net.y_embedder=RedshiftEmbedder(hidden[0],class_dropout_prob)
    return net


def time_shift(latent_shape)->float:
    # RAE: sqrt(C*H*W / 4096)
    return math.sqrt(math.prod(latent_shape)/4096)


def make_transport(latent_shape,time_dist_type:str="logit-normal_0_1"):
    from stage2.transport import create_transport,Sampler
    transport=create_transport(path_type="Linear",prediction="velocity",loss_weight=None,time_dist_type=time_dist_type,
                               time_dist_shift=time_shift(latent_shape))
    return transport,Sampler(transport)


@torch.no_grad()
def sample_ditdh(net,sampler,n,cond,y_null,latent_shape,device,num_steps:int=50,cfg_scale:float=1.0,
                 cfg_interval=(0.0,1.0),generator=None):
    '''
    RAE's sampling (train.py/sample.py): Euler ODE over RAE's (shifted) time grid; CFG through DiTwDDTHead.forward_with_cfg
    on a doubled batch, keeping the conditional half
    '''
    ode=sampler.sample_ode(sampling_method="euler",num_steps=num_steps,atol=1e-6,rtol=1e-3,reverse=False)
    z=torch.randn((n,*latent_shape),device=device,generator=generator)
    if cfg_scale>1.0:
        z=torch.cat([z,z],0)
        y=torch.cat([cond,y_null],0)
        out=ode(z,net.forward_with_cfg,y=y,cfg_scale=cfg_scale,cfg_interval=cfg_interval)[-1]
        return out.chunk(2,dim=0)[0]
    return ode(z,net.forward,y=cond)[-1]

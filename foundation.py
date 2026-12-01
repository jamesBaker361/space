'''
frozen foundation-model features of a galaxy image, one interface for all of them:

    enc=load_encoder(name,device)
    out=enc(flux)   # flux: (B,4,96,96) griz nanomaggies
    out["patch"]    # (B, 576, D) spatial tokens on the 24x24 grid, row-major, aligned with SiT-*/4 patches
    out["global"]   # (B, D) one vector per image (REG's class token, FD_* metrics, realism/diversity)

    aion       AION-1 (Parker et al. 2025): the Legacy Survey image codec (MagVit + FSQ, 4x4 px per token, so
               its 576 tokens are exactly the 24x24 grid) and then the 4M transformer encoder on those tokens
               alone. "patch" is the encoder's output (after its final LayerNorm); "global" is their mean, the
               pooling the AION tutorial and Minuet use (AION has no class token). Token order is raster order:
               a bright source at pixel (r,c) changes the tokens around (r//4, c//4) (checked in test_foundation.py)
    dinov2     DINOv2 ViT-B/14 (the encoder REPA and REG use) on the Legacy Survey RGB rendering, upsampled 96 ->
               336 px so its 14px patches also form a 24x24 grid; pos_embed resampled to 24x24 as REPA does for
               16x16. "global" is DINOv2's normalized class token, as in REG
    minuet     not available: Minuet (Gagliano et al. 2025) has no public checkpoint. MinuetEncoder documents what a
               plug-in needs; its 5-d latent is global only (no spatial tokens)

normalize_patch=True (RAE) returns the encoder tokens after a LayerNorm without its affine parameters, the way
RAE's Dinov2withNorm drops DINOv2's final LayerNorm weight and bias
'''
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from render import flux_to_rgb

GRID=24
IMAGENET_MEAN=(0.485,0.456,0.406)
IMAGENET_STD=(0.229,0.224,0.225)


def autocast_dtype(device)->torch.dtype:
    # bf16 where the GPU supports it (Ampere+), fp32 otherwise: fp16 isn't safe for a frozen net trained in bf16
    if torch.device(device).type=="cuda" and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float32


class AIONEncoder(nn.Module):
    def __init__(self,name:str="polymathic-ai/aion-base",device="cuda",normalize_patch:bool=False,
                 precision:str="auto"):
        super().__init__()
        from aion import AION
        from aion.codecs import CodecManager
        self.model=AION.from_pretrained(name).to(device).eval().requires_grad_(False)
        self.codecs=CodecManager(device=device)
        self.device=torch.device(device)
        self.normalize_patch=normalize_patch
        self.dim=self.model.encoder_norm.normalized_shape[0]
        self.num_register_tokens=self.model.num_register_tokens
        self.dtype=autocast_dtype(device) if precision=="auto" else {"fp32":torch.float32,"bf16":torch.bfloat16}[precision]
        # the image codec loads lazily on first use; load it now so it's frozen like the rest
        self.tokenize(torch.zeros(1,4,96,96,device=self.device))
        for codec in [self.codecs._load_codec(m) for m in self._modalities()]:
            codec.eval().requires_grad_(False)

    def _modalities(self):
        from aion.modalities import LegacySurveyImage
        return [LegacySurveyImage]

    @torch.no_grad()
    def tokenize(self,flux:torch.Tensor)->torch.Tensor:
        # (B,4,96,96) nanomaggies -> (B,576) codec token ids; always in fp32 (FSQ rounds the codec's latent)
        from aion.modalities import LegacySurveyImage
        # the codec clamps and rescales its input in place: give it a copy
        image=LegacySurveyImage(flux=flux.detach().float().clone().to(self.device),bands=["DES-G","DES-R","DES-I","DES-Z"])
        with torch.autocast(device_type=self.device.type,enabled=False):
            return self.codecs.encode(image)["tok_image"]

    @torch.no_grad()
    def forward(self,flux:torch.Tensor)->dict:
        tokens=self.tokenize(flux)
        assert tokens.shape[1]==GRID*GRID,tokens.shape
        with torch.autocast(device_type=self.device.type,dtype=self.dtype,enabled=self.dtype!=torch.float32):
            enc_tokens,enc_emb,enc_mask,_=self.model.embed_inputs({"tok_image":tokens},num_encoder_tokens=GRID*GRID)
            x=enc_tokens+enc_emb
            for blk in self.model.encoder:
                x=blk(x,mask=enc_mask)
        x=x.float()
        # register tokens (none in aion-base) come first
        x=x[:,self.num_register_tokens:]
        norm=self.model.encoder_norm
        normed=norm(x)
        patch=F.layer_norm(x,norm.normalized_shape,eps=norm.eps) if self.normalize_patch else normed
        # "global" is always the pooled output of AION's own final LayerNorm
        return {"patch":patch,"global":normed.mean(dim=1)}


class DINOv2Encoder(nn.Module):
    def __init__(self,arch:str="vitb14",device="cuda",normalize_patch:bool=False,precision:str="auto"):
        super().__init__()
        import timm
        enc=torch.hub.load("facebookresearch/dinov2",f"dinov2_{arch}")
        del enc.head
        enc.pos_embed.data=timm.layers.pos_embed.resample_abs_pos_embed(enc.pos_embed.data,[GRID,GRID])
        enc.head=nn.Identity()
        self.model=enc.to(device).eval().requires_grad_(False)
        self.patch_size=enc.patch_embed.patch_size[0]
        self.input_size=GRID*self.patch_size
        self.dim=enc.embed_dim
        self.device=torch.device(device)
        self.normalize_patch=normalize_patch
        self.dtype=autocast_dtype(device) if precision=="auto" else {"fp32":torch.float32,"bf16":torch.bfloat16}[precision]
        self.register_buffer("mean",torch.tensor(IMAGENET_MEAN).view(1,3,1,1).to(device))
        self.register_buffer("std",torch.tensor(IMAGENET_STD).view(1,3,1,1).to(device))

    @torch.no_grad()
    def forward(self,flux:torch.Tensor)->dict:
        rgb=flux_to_rgb(flux.to(self.device))
        # REPA's order: normalize, then resize
        x=(rgb-self.mean)/self.std
        x=F.interpolate(x,size=(self.input_size,self.input_size),mode="bicubic",align_corners=False)
        with torch.autocast(device_type=self.device.type,dtype=self.dtype,enabled=self.dtype!=torch.float32):
            if self.normalize_patch:
                # RAE: last block output through a LayerNorm without affine
                tokens=self.model.prepare_tokens_with_masks(x)
                for blk in self.model.blocks:
                    tokens=blk(tokens)
                tokens=tokens.float()
                n_prefix=1+getattr(self.model,"num_register_tokens",0)
                patch=F.layer_norm(tokens[:,n_prefix:],(self.dim,),eps=self.model.norm.eps)
                glob=self.model.norm(tokens)[:,0]
                return {"patch":patch,"global":glob.float()}
            z=self.model.forward_features(x)
        return {"patch":z["x_norm_patchtokens"].float(),"global":z["x_norm_clstoken"].float()}


class MinuetEncoder(nn.Module):
    '''
    placeholder: Minuet has no released weights. To plug a trained one in, load its daep encoder here and return
    {"global": (B,5) latent} computed on the central 72x72 grz crop (its training input: flux[:, [0,1,3], 12:84, 12:84]
    after its own normalization). With no spatial tokens, REPA could only align a pooled hidden state to it (not
    implemented), REG can use it as the class token, and RAE would diffuse the 5-d latent and decode with Minuet's
    own diffusion decoder.
    '''
    def __init__(self,*args,**kwargs):
        raise NotImplementedError("Minuet has no public checkpoint; see MinuetEncoder's docstring to add one")


ENCODERS={"aion":AIONEncoder,"dinov2":DINOv2Encoder,"minuet":MinuetEncoder}


def load_encoder(name:str,device,**kwargs)->nn.Module:
    # "aion", "aion:polymathic-ai/aion-large", "dinov2", "dinov2:vitl14"
    base,_,variant=name.partition(":")
    if base not in ENCODERS:
        raise ValueError(f"unknown encoder {name}; choose from {list(ENCODERS)}")
    if variant:
        kwargs["name" if base=="aion" else "arch"]=variant
    return ENCODERS[base](device=device,**kwargs)

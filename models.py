'''
the SiT diffusion transformers, loaded straight from the REPA and REG submodules (their models/sit.py; both are
called "models", so each is loaded from its file under its own module name)

    build_sit(method, model, num_classes, z_dim, ...)
        method "plain": REPA's SiT with no projector (the no-alignment control)
               "repa":  REPA's SiT with one projector MLP from block `encoder_depth` to the encoder's dim
               "reg":   REG's SiT: the encoder's global token is noised alongside the image, prepended as an extra
                        token, denoised by its own output head, and also aligned
        model: SiT-{S,B,L,XL}/{2,4,8}; SiT-B/4 on 96x96x4 pixels is the 24x24 token grid of AION and of DINOv2 at
               336px

redshift conditioning (--cond redshift) replaces the class-label embedder by RedshiftEmbedder: a sinusoidal
embedding of z through an MLP, with a learned null embedding (z < 0) for classifier-free guidance dropout
'''
import os
import sys
import math
import importlib.util
import torch
import torch.nn as nn

# importing from the submodules would leave __pycache__ folders in them (and REG tracks some of its own)
sys.dont_write_bytecode=True
ROOT=os.path.dirname(os.path.abspath(__file__))
_MODULES={}


def load_module(name:str,path:str):
    if name not in _MODULES:
        spec=importlib.util.spec_from_file_location(name,os.path.join(ROOT,path))
        mod=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _MODULES[name]=mod
    return _MODULES[name]


def repa_sit():
    return load_module("repa_sit","REPA/models/sit.py")


def reg_sit():
    return load_module("reg_sit","REG/models/sit.py")


NULL_REDSHIFT=-1.0


class RedshiftEmbedder(nn.Module):
    '''
    drop-in for SiT's LabelEmbedder: forward(z, train, force_drop_ids=None) -> (N, hidden); z < 0 is the null
    condition (CFG). z is embedded like a timestep (frequencies over z*1000, as SiT does for t in [0,1])
    '''
    def __init__(self,hidden_size:int,dropout_prob:float,frequency_embedding_size:int=256):
        super().__init__()
        self.mlp=nn.Sequential(nn.Linear(frequency_embedding_size,hidden_size),nn.SiLU(),nn.Linear(hidden_size,hidden_size))
        self.null=nn.Parameter(torch.zeros(hidden_size))
        self.dropout_prob=dropout_prob
        self.frequency_embedding_size=frequency_embedding_size
        nn.init.normal_(self.mlp[0].weight,std=0.02)
        nn.init.normal_(self.mlp[2].weight,std=0.02)
        nn.init.normal_(self.null,std=0.02)

    def embed(self,z):
        half=self.frequency_embedding_size//2
        freqs=torch.exp(-math.log(10000)*torch.arange(half,dtype=torch.float32,device=z.device)/half)
        args=(z.float()*1000)[:,None]*freqs[None]
        return torch.cat([torch.cos(args),torch.sin(args)],dim=-1)

    def forward(self,z,train,force_drop_ids=None):
        z=z.float()
        drop=z<0
        if train and self.dropout_prob>0:
            drop=drop|(torch.rand(z.shape[0],device=z.device)<self.dropout_prob)
        if force_drop_ids is not None:
            drop=drop|(force_drop_ids==1)
        emb=self.mlp(self.embed(z.clamp(min=0)).to(self.mlp[0].weight.dtype))
        return torch.where(drop[:,None],self.null.to(emb.dtype).expand_as(emb),emb)


def null_condition(cond:str,num_classes:int,n:int,device)->torch.Tensor:
    # the "no condition" input for classifier-free guidance
    if cond=="redshift":
        return torch.full((n,),NULL_REDSHIFT,device=device)
    return torch.full((n,),num_classes,dtype=torch.long,device=device)


def build_sit(method:str,model:str,cond:str,num_classes:int,z_dim:int=768,input_size:int=96,in_channels:int=4,
              encoder_depth:int=4,projector_dim:int=2048,class_dropout_prob:float=0.1,fused_attn:bool=True,
              qk_norm:bool=False)->nn.Module:
    assert method in ("plain","repa","reg"),method
    mod=reg_sit() if method=="reg" else repa_sit()
    kwargs=dict(input_size=input_size,in_channels=in_channels,num_classes=max(num_classes,1),
                class_dropout_prob=class_dropout_prob,encoder_depth=encoder_depth,projector_dim=projector_dim,
                z_dims=[] if method=="plain" else [z_dim],fused_attn=fused_attn,qk_norm=qk_norm)
    net=mod.SiT_models[model](**kwargs)
    if cond=="redshift":
        hidden=net.y_embedder.embedding_table.weight.shape[1]
        net.y_embedder=RedshiftEmbedder(hidden,class_dropout_prob)
    net.sit_method=method
    return net


def sit_forward(net:nn.Module,x,t,y,cls=None):
    '''
    one call for both model families -> (velocity, projected tokens list, cls velocity or None)
    REG's SiT needs its class token (it exits without one)
    '''
    if net.sit_method=="reg":
        assert cls is not None,"REG needs the noisy class token"
        v,zs,cls_v=net(x,t,y,cls_token=cls)
        return v,zs,cls_v
    v,zs=net(x,t,y)
    return v,zs,None

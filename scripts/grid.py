'''
a PNG grid for eyeballing samples: the first row is the matched real test galaxies, then one row per samples file
(the same test indices, via each file's `ref`), rendered like the Legacy Survey viewer (render.flux_to_rgb)

    python scripts/grid.py outputs/astrogen_pmf/samples_final_w7.npz outputs/astrogen_ddpm/samples_final.npz \
        --out outputs/grids/pmf_vs_ddpm.png
'''
import os
import sys
import argparse
import numpy as np
import torch
from PIL import Image

sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data import FluxTransform,GalaxyData
from render import flux_to_rgb

parser=argparse.ArgumentParser()
parser.add_argument("samples",nargs="+")
parser.add_argument("--data",type=str,default="data/galaxy10_ls.h5")
parser.add_argument("--n",type=int,default=12,help="galaxies per row")
parser.add_argument("--seed",type=int,default=0)
parser.add_argument("--out",type=str,required=True)
args=parser.parse_args()

T=FluxTransform.from_file(args.data)
first=np.load(args.samples[0])
test=GalaxyData(args.data,"test",str(first["cond"]))
# test galaxies present (as ref) in every file
common=set(first["ref"].tolist())
for p in args.samples[1:]:
    common&=set(np.load(p)["ref"].tolist())
pick=np.random.default_rng(args.seed).choice(sorted(common),size=min(args.n,len(common)),replace=False)

rows=[flux_to_rgb(test.flux[torch.as_tensor(pick)])]
for p in args.samples:
    d=np.load(p)
    pos={r:i for i,r in reversed(list(enumerate(d["ref"].tolist())))}  # first sample of each test galaxy
    y=torch.from_numpy(d["y"][[pos[r] for r in pick]])
    rows.append(flux_to_rgb(T.inverse(y)))
img=torch.cat([torch.cat(list(r),dim=2) for r in rows],dim=1)     # (3, rows*96, n*96)
os.makedirs(os.path.dirname(os.path.abspath(args.out)),exist_ok=True)
Image.fromarray((img.clamp(0,1).permute(1,2,0).numpy()*255).astype(np.uint8)).save(args.out)
print(f"wrote {args.out}: rows = real, "+", ".join(args.samples))

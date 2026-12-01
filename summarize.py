'''
collect every evaluated run of one conditioning setting into tables:
    python summarize.py --cond class   -> outputs/summary_class/summary.md, summary.csv (every metric)
a run is outputs/<run>/{metrics,astro}_<tag>.json; rows are (run, tag); the real-data ceiling (real_<cond>) first
'''
import os
import glob
import json
import argparse
import numpy as np

parser=argparse.ArgumentParser()
parser.add_argument("--cond",type=str,default="class",choices=["class","class10","redshift"])
parser.add_argument("--output_root",type=str,default="outputs")

# (column, key, lower is better?)
MAIN=[("FID","fid_test",True),("sFID","sfid_test",True),("IS","inception_score",False),("KID","kid_test",True),
      ("Prec","precision_test",False),("Rec","recall_test",False),("FD-DINOv2","fd_dinov2_test",True),
      ("FD-AION","fd_aion_test",True),("FID(train)","fid_train",True),("copy","copy_rate",True)]
CLASS=[("consist.","consistency",False),("kNN-AION","knn_class_acc_aion",False),("kNN-DINO","knn_class_acc_dinov2",False),
       ("real.AION","realism_aion",False),("div.AION","diversity_aion",True),("real.DINO","realism_dinov2",False),
       ("div.DINO","diversity_dinov2",True)]
REDSHIFT=[("z-MAE AION","knn_z_mae_aion",True),("z-bias AION","knn_z_bias_aion",None),("z-MAE DINO","knn_z_mae_dinov2",True)]
ASTRO=[("SGD","sgd",True),("WSGD","wsgd",True),("Color-WD","color_wd",True),("HLR-WD","hlr_wd",True),
       ("JSD SMA","jsd_ag_semi_major_axis",True),("JSD SI","jsd_ag_sersic_index",True),("JSD IA","jsd_ag_isophotal_area",True),
       ("JSD Ell","jsd_ag_ellipticity",True),("W1 HSM σ","w1_hsm_sigma",True),("W1 HSM |g|","w1_hsm_g",True),
       ("W1 Gini","w1_sm_gini",True),("W1 M20","w1_sm_m20",True),("W1 n","w1_sm_sersic_n",True),("PSD L1","psd_l1",True)]
BCD=[("BCD SMA","bcd_semi_major_axis",True),("BCD SI","bcd_sersic_index",True),("BCD IA","bcd_isophotal_area",True),
     ("BCD Ell","bcd_ellipticity",True)]


def load_rows(root,cond):
    rows=[]
    for path in sorted(glob.glob(os.path.join(root,"*","metrics_*.json"))+glob.glob(os.path.join(root,"*","astro_*.json"))):
        run=os.path.basename(os.path.dirname(path))
        kind,tag=os.path.basename(path)[:-5].split("_",1)
        if tag.endswith("_stats"):
            continue
        d=json.load(open(path))
        if d.get("cond")!=cond:
            continue
        key=(run,tag)
        row=next((r for r in rows if r["key"]==key),None)
        if row is None:
            row={"key":key,"run":run,"tag":tag,"values":{}}
            rows.append(row)
        row["values"].update({k:v for k,v in d.items() if isinstance(v,(int,float)) and not isinstance(v,bool)})
    rows.sort(key=lambda r:(not r["run"].startswith("real_"),r["run"],r["tag"]))
    return rows


def fmt(v):
    if v is None or (isinstance(v,float) and not np.isfinite(v)):
        return "–"
    a=abs(v)
    return f"{v:.3g}" if a<1e-2 or a>=1e3 else f"{v:.3f}" if a<10 else f"{v:.2f}"


def table(rows,cols,title):
    cols=[c for c in cols if any(c[1] in r["values"] for r in rows)]
    if not cols:
        return ""
    best={}
    for name,key,lower in cols:
        vals=[r["values"].get(key) for r in rows if not r["run"].startswith("real_")]
        vals=[v for v in vals if v is not None and np.isfinite(v)]
        if vals and lower is not None:
            best[key]=min(vals) if lower else max(vals)
    lines=[f"### {title}","","| run | tag | "+" | ".join(f"{n} {'↓' if l else '↑' if l is not None else ''}" for n,_,l in cols)+" |",
           "|"+"---|"*(len(cols)+2)]
    for r in rows:
        cells=[]
        for _,key,_ in cols:
            v=r["values"].get(key)
            s=fmt(v)
            if key in best and v is not None and v==best[key]:
                s=f"**{s}**"
            cells.append(s)
        lines.append(f"| {r['run']} | {r['tag']} | "+" | ".join(cells)+" |")
    return "\n".join(lines)+"\n"


def main(args):
    rows=load_rows(args.output_root,args.cond)
    if not rows:
        print(f"no evaluated runs for cond {args.cond}")
        return
    out_dir=os.path.join(args.output_root,f"summary_{args.cond}")
    os.makedirs(out_dir,exist_ok=True)
    parts=[f"# {args.cond}-conditioned generation: {len(rows)} evaluated (run, tag) pairs","",
           "test-split references; bold = best model (real_* rows are the real-data ceiling at the same N, not models).",
           "Inception/DINOv2 metrics are on Legacy Survey RGB renderings; FD-AION is circular for AION-aligned runs and "
           "FD-DINOv2 for DINOv2-aligned ones.",""]
    parts.append(table(rows,MAIN,"Image-distribution metrics (REPA/REG/RAE, astroddpm, GalCatDiff)"))
    parts.append(table(rows,CLASS if args.cond!="redshift" else REDSHIFT,"Conditioning (GalaxySD consistency/realism/diversity, kNN)"))
    parts.append(table(rows,ASTRO,"Astrophysical distributions (astroddpm SGD, GalCatDiff WSGD, AstroGen JSD, Lanusse HSM/statmorph, Minuet PSD)"))
    if args.cond=="redshift":
        parts.append(table(rows,BCD,"Redshift-binned morphology (AstroGen BCD, 8 bins over the test z range)"))
    with open(os.path.join(out_dir,"summary.md"),"w") as f:
        f.write("\n".join(parts))
    keys=sorted({k for r in rows for k in r["values"]})
    with open(os.path.join(out_dir,"summary.csv"),"w") as f:
        f.write("run,tag,"+",".join(keys)+"\n")
        for r in rows:
            f.write(f"{r['run']},{r['tag']},"+",".join(str(r["values"].get(k,"")) for k in keys)+"\n")
    print("\n".join(parts))
    print(f"wrote {out_dir}/summary.md and summary.csv")


if __name__=="__main__":
    main(parser.parse_args())

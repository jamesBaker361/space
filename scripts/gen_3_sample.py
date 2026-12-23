# stage 3 (after 2): for every finished run, sample the test set and evaluate:
#   final          the last EMA weights, unguided (every method's main number)
#   final_guided   the method's published guided sampler (experiment_config.GUIDED)
#   <step>         EMA snapshots (convergence curve; GPU metrics only)
# each sample job is followed by evaluate.py (GPU) and, for final tags, evaluate_astro.py (CPU). The real-data ceiling
# of each setting goes first: it also builds the cached reference features/statistics, and every other evaluation of
# this batch waits for it (no two jobs build the same cache)
# usage: python scripts/gen_3_sample.py [setting ...] | bash
import os
import sys
import glob
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from experiment_config import (selected_settings,runs,sbatch,done,active,GUIDED,SNAPSHOTS,REPORT_STEP,SMALL_GPU_SCRIPT,TRAIN_SCRIPT,
                               CPU_SCRIPT,ASTROGEN_ENV)

ASTRO_CPU=f"--mem=32000 --time=2-00:00:00 {CPU_SCRIPT}"
submitted=set()


def evaluate_jobs(job,samples,final,after,ref_jobs):
    lines=[]
    metrics=samples.replace("samples_","metrics_").replace(".npz",".json")
    astro=samples.replace("samples_","astro_").replace(".npz",".json")
    if not os.path.exists(metrics) and not active(f"eval_{job}"):
        lines.append(sbatch(f"eval_{job}",f"eval/{job}",f"evaluate.py --samples {samples}",script=SMALL_GPU_SCRIPT,
                            after=after+ref_jobs["gpu"]))
    if final and not os.path.exists(astro) and not active(f"astro_{job}"):
        # the CPU jobs run on another cluster (chip-cpu), and slurm dependencies don't cross clusters: an astro job can
        # only wait for other CPU jobs, so it is submitted once its samples exist (rerun this script after sampling)
        if after or not os.path.exists(samples):
            print(f"# astro_{job}: rerun after its samples are written",file=sys.stderr)
        elif ref_jobs["cpu"] is None:
            print(f"# astro_{job}: rerun after the real-data astro reference (astro_real) can be built",file=sys.stderr)
        else:
            lines.append(sbatch(f"astro_{job}",f"eval/{job}_astro",f"evaluate_astro.py --samples {samples}",
                                script=ASTRO_CPU,after=ref_jobs["cpu"]))
    return lines


for setting in selected_settings():
    # the real-data ceiling (and the reference caches)
    ref_jobs={"gpu":[],"cpu":[]}
    real=f"outputs/real_{setting}/samples_final.npz"
    if not os.path.exists(real.replace("samples_","metrics_").replace(".npz",".json")):
        if active(f"real_{setting}"):
            # still running from an earlier submission: rerun this script once it is done
            print(f"# setting {setting}: waiting for real_{setting}",file=sys.stderr)
            continue
        print(sbatch(f"real_{setting}",f"eval/real_{setting}",f"evaluate.py --real {setting}",script=SMALL_GPU_SCRIPT))
        ref_jobs["gpu"]=[f"real_{setting}"]
    if not os.path.exists(real.replace("samples_","astro_").replace(".npz",".json")):
        if ref_jobs["gpu"] or not os.path.exists(real):
            # its samples come from the GPU job above (another cluster): the astro jobs wait for a rerun
            ref_jobs["cpu"]=None
        elif active(f"astro_real_{setting}"):
            ref_jobs["cpu"]=None
        else:
            print(sbatch(f"astro_real_{setting}",f"eval/real_{setting}_astro",f"evaluate_astro.py --samples {real}",
                         script=ASTRO_CPU))
            ref_jobs["cpu"]=[f"astro_real_{setting}"]

    for name,r in runs(setting).items():
        if r["kind"]=="rae1":
            continue
        if not done(name):
            print(f"# {name}: not trained yet",file=sys.stderr)
            continue
        out_dir=f"outputs/{name}_{setting}" if r.get("uncond") else f"outputs/{name}"
        if r["kind"]=="astrogen":
            samples=f"{out_dir}/samples_final.npz"
            job=f"{name}_{setting}"
            after=[]
            if not os.path.exists(samples):
                if active(f"sample_{job}"):
                    continue
                # pmf sampling runs out of memory on the 24 GB RTX 6000s TRAIN_SCRIPT also allows: 48/80 GB cards only
                print(sbatch(f"sample_{job}",f"sample/{job}",f"astrogen_run.py sample --name {name} --model {r['model']}",
                             script=f"--constraint='L40S|H100|rtx_8000' {TRAIN_SCRIPT}",env=ASTROGEN_ENV))
                after=[f"sample_{job}"]
            for line in evaluate_jobs(job,samples,True,after,ref_jobs):
                print(line)
            continue
        tags=[("final","",True)]
        if r["method"] in GUIDED:
            tags.append(("final_guided",f"--tag guided {GUIDED[r['method']]}",True))
        for step in SNAPSHOTS:
            if os.path.exists(f"weights/{name}/ema_{step:07d}.pt"):
                tags.append((str(step),f"--step {step}",step==REPORT_STEP))
                if step==REPORT_STEP and r["method"] in GUIDED:
                    tags.append((f"{step}_guided",f"--step {step} --tag guided {GUIDED[r['method']]}",True))
        for tag,flags,final in tags:
            samples=f"{out_dir}/samples_{tag}.npz"
            job=f"{name}_{setting}_{tag}"
            after=[]
            if not os.path.exists(samples):
                if active(f"sample_{job}"):
                    continue
                eval_cond=f"--eval_cond {setting}" if r.get("uncond") else ""
                # RAE sampling (AION encoder + ViT decoder + DiTDH, CFG-doubled batch) runs out of memory on the 11 GB
                # 2080 Tis of the small-GPU script: use the 48/80 GB cards, like its training
                script=f"--constraint='L40S|H100|rtx_8000' {TRAIN_SCRIPT}" if r["kind"]=="rae" else SMALL_GPU_SCRIPT
                print(sbatch(f"sample_{job}",f"sample/{job}",f"sample.py --run {name} {eval_cond} {flags}",script=script))
                after=[f"sample_{job}"]
            for line in evaluate_jobs(job,samples,final,after,ref_jobs):
                print(line)

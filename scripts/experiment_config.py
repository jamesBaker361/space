# the experiments, shared by the numbered stage scripts (run each once the previous stage's jobs are done; each prints
# sbatch commands: python scripts/gen_<N>_<stage>.py [setting ...] | bash; finished work is skipped, so re-running
# a stage only submits what's missing):
#   gen_1_data.py       the dataset (CPU: Galaxy10 catalog + Legacy Survey DR10 cutouts)
#   gen_2_train.py      every model, plus the two morphology classifiers; RAE stage 2 waits for stage 1, AstroGen
#                       training for its export
#   gen_3_sample.py     samples of every finished run (final + each method's guided setting + EMA snapshots for the
#                       convergence curve), each followed by evaluate.py (GPU) and, for final samples,
#                       evaluate_astro.py (CPU); also the real-data ceiling of each setting
#   gen_4_summarize.py  summarize.py per setting (fast; runs directly, not through sbatch)
#
# settings: the conditioning. "class" = the 6 GalCatDiff classes (GalCatDiff's comparison), "redshift" = Galaxy10's
# redshifts (AstroGen's comparison). In each: plain SiT (control), REPA and REG with AION-1 and with DINOv2 (the
# encoder the papers use), RAE with AION-1 (stage 1 shared), astroddpm (unconditional, shared), and the setting's own
# published baseline(s).
import os
import sys

DATA="data/galaxy10_ls.h5"
TRAIN_SCRIPT="runpygpu_chip_heavy.sh"      # L40S/H100/RTX 8000/RTX 6000 nodes
SMALL_GPU_SCRIPT="runpygpu_chip.sh"         # classifiers, sampling, evaluation
CPU_SCRIPT="runpycpu_chip.sh"
ASTROGEN_ENV="astrogen"                     # conda env from scripts/setup_astrogen_env.sh
# EMA snapshots kept for the convergence curve (train_sit/train_rae --snapshot_every 25000, 200k steps)
SNAPSHOTS=[25000,50000,100000,150000,175000]
# the step every SiT/REPA/REG/RAE run is reported at: sit_plain_class and reg_dinov2_class diverge in bf16 after
# ~176k-195k and repa_aion_redshift has a transient loss spike at 172k-176k (its 175k EMA: FID 44 vs 14.8 at 150k);
# 150k is healthy for every run, so it gets the full evaluation (guided samples + the CPU astro metrics)
REPORT_STEP=150000

SIT_COMMON="--model SiT-B/4 --encoder_depth 4 --batch_size 128 --max_steps 200000"
# each method's published guided sampler (sample.py flags); RAE's best uses autoguidance, which needs a second model
GUIDED={
    "plain":"--cfg_scale 1.8 --guidance_high 0.7",           # REPA's (SiT-XL: cfg 1.8, interval [0, 0.7])
    "repa":"--cfg_scale 1.8 --guidance_high 0.7",
    "reg":"--cfg_scale 2.3 --cls_cfg_scale 2.3 --guidance_high 0.85",   # REG eval.sh
    "galcatdiff":"--cfg_scale 6",                            # GalCatDiff's training-time previews
}


def runs(setting:str)->dict:
    '''
    name -> {"kind", "train" (script args), "after" (names of runs that must finish first), "method", "cond"}
    '''
    cond=setting
    r={}
    r[f"sit_plain_{cond}"]=dict(kind="sit",method="plain",train=f"train_sit.py --method plain --cond {cond} {SIT_COMMON}")
    for enc in ("aion","dinov2"):
        r[f"repa_{enc}_{cond}"]=dict(kind="sit",method="repa",train=f"train_sit.py --method repa --encoder {enc} --cond {cond} {SIT_COMMON}")
        # REG's global token is noised with N(0,1): standardized per dimension so AION's pooled token (per-dim std
        # ~0.2) and DINOv2's class token (~0.6) enter at the same signal-to-noise; the raw run below is REG as published
        r[f"reg_{enc}_{cond}"]=dict(kind="sit",method="reg",
                                    train=f"train_sit.py --method reg --encoder {enc} --cls_norm standardize --cond {cond} {SIT_COMMON}")
    if cond=="class":
        r[f"reg_dinov2_raw_{cond}"]=dict(kind="sit",method="reg",
                                         train=f"train_sit.py --method reg --encoder dinov2 --cls_norm none --cond {cond} {SIT_COMMON}")
    r["rae_aion"]=dict(kind="rae1",method="rae",train="train_rae.py --stage 1 --encoder aion --decoder ViTB --batch_size 64",shared=True)
    r[f"rae_aion_{cond}"]=dict(kind="rae",method="rae",after=["rae_aion"],
                               train=f"train_rae.py --stage 2 --model DiTDH-B --cond {cond} --stage1 weights/rae_aion/stage1.pt --batch_size 128 --grad_accum 4")
    r["astroddpm"]=dict(kind="baseline",method="astroddpm",train="baselines.py --baseline astroddpm --cond none",shared=True,uncond=True)
    if cond in ("class","class10"):
        r[f"galcatdiff_{cond}"]=dict(kind="baseline",method="galcatdiff",train=f"baselines.py --baseline galcatdiff --cond {cond}")
    if cond=="redshift":
        for m in ("ddpm","pmf"):
            r[f"astrogen_{m}"]=dict(kind="astrogen",method=f"astrogen_{m}",model=m)
        # pmf with zero instead of circular padding: the circular one can only make tiled textures (astrogen_run.py)
        r["astrogen_pmf_zp"]=dict(kind="astrogen",method="astrogen_pmf",model="pmf",zero_pad=True)
    for v in r.values():
        v["cond"]=cond
    return r


SETTINGS=["class","redshift"]


def selected_settings()->list:
    s=sys.argv[1:] or SETTINGS
    if any(x not in ("class","class10","redshift") for x in s):
        sys.exit(f"usage: python {sys.argv[0]} [setting ...]  (settings: class class10 redshift)")
    return s


def sbatch(job:str,log:str,cmd:str,script:str=TRAIN_SCRIPT,after:list=None,env:str="")->str:
    '''
    a bash line that submits the job and stores its id in $JOB_<job> (so later lines can depend on it); `after` are
    job names submitted earlier in the same printed script
    '''
    dep=""
    if after:
        ids=":".join(f"${{JOB_{a}}}" for a in after)
        dep=f"--dependency=afterok:{ids} "
    exp=f"--export=ALL,CONDA_ENV={env} " if env else ""
    var=job.replace("-","_").replace(".","_")
    # --parsable prints "<id>;<cluster>" for a job on another cluster (runpycpu_chip.sh's chip-cpu): keep the id, which
    # is what --dependency takes (dependencies only work between jobs of the same cluster)
    return (f"mkdir -p slurm_chip/{os.path.dirname(log)} && JOB_{var}=$(sbatch --parsable -J {job} {dep}{exp}"
            f"--err=slurm_chip/{log}.err --out=slurm_chip/{log}.out {script} {cmd} | cut -d';' -f1) && "
            f"[ -n \"$JOB_{var}\" ] && echo \"{job}: $JOB_{var}\"")


def done(name:str)->bool:
    return os.path.exists(f"weights/{name}/DONE")


_ACTIVE=None


def active(job:str)->bool:
    '''
    whether a job of this name is queued or running on any cluster (so the gen_* scripts don't submit it twice; a
    duplicate training job would write the same checkpoint)
    '''
    global _ACTIVE
    if _ACTIVE is None:
        import subprocess,getpass
        try:
            out=subprocess.run(["squeue","-h","-M","all","-u",getpass.getuser(),"-o","%200j"],capture_output=True,
                               text=True,timeout=60).stdout
            _ACTIVE={l.strip() for l in out.splitlines() if l.strip() and not l.startswith("CLUSTER:")}
        except (OSError,subprocess.SubprocessError):
            print("# squeue unavailable: not checking for jobs already queued",file=sys.stderr)
            _ACTIVE=set()
    if job in _ACTIVE:
        print(f"# {job}: already queued or running",file=sys.stderr)
        return True
    return False

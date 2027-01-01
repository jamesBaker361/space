# stage 2 (after 1): train every model of the selected settings, and the morphology classifiers the consistency
# metric needs. Shared runs (RAE stage 1, astroddpm) are submitted once. RAE stage 2 depends on stage 1 when both are
# submitted together; AstroGen's training depends on its export.
# usage: python scripts/gen_2_train.py [setting ...] | bash
import os
import sys
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from experiment_config import selected_settings,runs,sbatch,done,active,DATA,TRAIN_SCRIPT,SMALL_GPU_SCRIPT,CPU_SCRIPT,ASTROGEN_ENV

if not os.path.exists(DATA):
    sys.exit(f"{DATA} missing: run scripts/gen_1_data.py first")
submitted=set()
# their 512 runs out of memory at 96x96; pmf's training step also differentiates through the network (a JVP), so it
# needs about twice ddpm's memory per image (38.7 GB at 128)
ASTROGEN_BATCH={"ddpm":128,"pmf":64}
# epochs of the exported (8x dihedral) training set; 0: theirs divided by 8. Theirs leaves pmf at ~17k steps on our
# 6.8k galaxies (FID 181, val loss flat): 150 epochs = ~121k steps, ~63 h on an L40S (their trainer can't resume, so
# it has to fit in one 3-day job)
ASTROGEN_EPOCHS={"ddpm":0,"pmf":150}
# pmf's 150 epochs (~121k steps) take ~25 h on an H100 (0.75 s/step) but ~5 days elsewhere (3.6 s/step on g20-13),
# past the 3-day limit, and their trainer can't resume (a requeue starts over): H100 only for pmf
ASTROGEN_GPUS={"ddpm":"L40S|H100|rtx_8000","pmf":"H100"}
for setting in selected_settings():
    if setting!="redshift" and not os.path.exists(f"weights/classifier_{setting}/model.pt") and f"clf_{setting}" not in submitted \
            and not active(f"clf_{setting}"):
        print(sbatch(f"clf_{setting}",f"train/classifier_{setting}",f"train_classifier.py --cond {setting}",script=SMALL_GPU_SCRIPT))
        submitted.add(f"clf_{setting}")
    for name,r in runs(setting).items():
        if name in submitted or active(name):
            continue
        if r["kind"]=="rae1":
            if os.path.exists(f"weights/{name}/stage1.pt"):
                continue
        elif r["kind"]=="astrogen":
            if done(name):
                continue
            # one export for both AstroGen models (they read the same files; two exports at once clash on the lock)
            exported=all(os.path.exists(f"data/astrogen/4x96x96_{p}.hdf5") for p in ("training","validation"))
            if not exported and "astrogen_export" not in submitted and not active("astrogen_export"):
                print(sbatch("astrogen_export","train/astrogen_export",f"astrogen_run.py export --name {name}",
                             script=f"--mem=64000 --time=04:00:00 {CPU_SCRIPT}"))
                submitted.add("astrogen_export")
            # their loader holds the whole training set in RAM (7.6 GB) and hands a copy to each of its 4 spawned
            # workers: the default 32 GB is not enough (the job is killed as the first epoch starts).
            # pmf at batch 64 needs ~26 GB of GPU memory (OOM on a 24 GB RTX 6000): keep AstroGen to the 48/80 GB cards
            print(sbatch(name,f"train/{name}",f"astrogen_run.py train --name {name} --model {r['model']} --batch_size {ASTROGEN_BATCH[r['model']]} --max_epochs {ASTROGEN_EPOCHS[r['model']]}"+(" --zero_pad" if r.get("zero_pad") else ""),
                         script=f"--mem=96000 --constraint='{ASTROGEN_GPUS[r['model']]}' {TRAIN_SCRIPT}",after=["astrogen_export"] if "astrogen_export" in submitted else None,
                         env=ASTROGEN_ENV))
            submitted.add(name)
            continue
        elif done(name):
            continue
        after=[a for a in r.get("after",[]) if a in submitted]
        missing=[a for a in r.get("after",[]) if a not in submitted and not os.path.exists(f"weights/{a}/stage1.pt")]
        if missing:
            # its dependency is neither finished nor submitted in this batch (e.g. still running from an earlier
            # submission): submit it once that one is done
            print(f"# {name}: waiting for {missing}",file=sys.stderr)
            continue
        # RAE runs out of memory on the 24 GB RTX 6000s the heavy script also allows (stage 2 at batch 128 too):
        # keep them to the 48/80 GB cards (a command-line --constraint overrides the script's)
        script=f"--constraint='L40S|H100|rtx_8000' {TRAIN_SCRIPT}" if r["kind"] in ("rae","rae1") else TRAIN_SCRIPT
        print(sbatch(name,f"train/{name}",f"{r['train']} --name {name}",script=script,after=after))
        submitted.add(name)

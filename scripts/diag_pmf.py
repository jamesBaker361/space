'''
diagnostic for AstroGen pmf (FID ~186 after 150 epochs): one-step samples at several CFG scales, each with its pixel
statistics against the real test set (printed in slurm_chip/sample/pmfdiag_w<omega>.out) and the GPU metrics
(slurm_chip/eval/pmfdiag_w<omega>.out). Their default is omega 7 on CFG interval [0.1, 0.7].

    python scripts/diag_pmf.py | bash
'''
from experiment_config import sbatch,TRAIN_SCRIPT,SMALL_GPU_SCRIPT,ASTROGEN_ENV

for o in (1,2,4,7):
    j=f"pmfdiag_w{o}"
    print(sbatch(f"sample_{j}",f"sample/{j}",f"astrogen_run.py sample --name astrogen_pmf --model pmf --omega {o} --tag w{o}",
                 script=f"--constraint='L40S|H100|rtx_8000' {TRAIN_SCRIPT}",env=ASTROGEN_ENV))
    print(sbatch(f"eval_{j}",f"eval/{j}",f"evaluate.py --samples outputs/astrogen_pmf/samples_final_w{o}.npz",
                 script=SMALL_GPU_SCRIPT,after=[f"sample_{j}"]))

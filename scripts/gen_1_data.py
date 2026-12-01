# stage 1: the dataset (Galaxy10 DECaLS catalog + one Legacy Survey DR10 griz cutout per galaxy) on a CPU node.
# The cutout download resumes where it stopped, so a failed or requeued job can simply be resubmitted.
# usage: python scripts/gen_1_data.py | bash
import os
import sys
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from experiment_config import DATA,CPU_SCRIPT,sbatch

if os.path.exists(DATA):
    print(f"# {DATA} already built",file=sys.stderr)
else:
    print(sbatch("data","data/build",f"data.py --out {DATA} --workers 8",script=f"--time=1-00:00:00 --mem=32000 {CPU_SCRIPT}"))

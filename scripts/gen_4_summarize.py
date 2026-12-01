# stage 4 (after 3): the tables, one per setting (reads small JSON files: runs directly, no sbatch)
# usage: python scripts/gen_4_summarize.py [setting ...]
import os
import sys
import subprocess
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from experiment_config import selected_settings

for setting in selected_settings():
    subprocess.run([sys.executable,"summarize.py","--cond",setting],check=False)

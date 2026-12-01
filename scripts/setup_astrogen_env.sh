#!/bin/bash
# one-time: the conda env AstroGen's JAX/Flax code runs in (astrogen_run.py train/sample; scripts pass
# CONDA_ENV=astrogen to the slurm wrappers). Run on a GPU node so jax picks up CUDA:
#   srun --partition=gpu --gres=gpu:1 --pty bash scripts/setup_astrogen_env.sh
set -e
eval "$(conda shell.bash hook)"
conda create -y -n astrogen python=3.11
conda activate astrogen
pip install "jax[cuda12]" "flax>=0.12.0" ml_collections mlflow orbax-checkpoint einops nvidia-ml-py psutil tqdm pyyaml \
    h5py sep photutils python-dotenv pytorch_lightning
# CPU torch is enough here (their data loaders are PyTorch Lightning; the models are JAX)
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e AstroGen --no-deps
python -c "import jax; print(jax.devices())"

# space

Representation-guided diffusion for galaxy images with an astronomy foundation model. The repo tests whether
**AION-1** (Parker et al. 2025) can stand in for DINOv2 as the frozen representation in three recipes:

- **REPA** (Yu et al. 2025): align a diffusion transformer's hidden states to the encoder's patch features.
- **REG** (Wu et al. 2025): also generate the encoder's global token jointly with the image.
- **RAE** (Zheng et al. 2025): diffuse directly in the encoder's latent space and decode with a trained ViT decoder.

These are compared against a plain diffusion transformer, the same recipes with DINOv2, and the astronomy diffusion
baselines in `baselines/`, all on the same data with the same metrics.

## Data

`data.py` builds `data/galaxy10_ls.h5`:

- **Images.** One Legacy Survey DR10 *griz* flux cutout per Galaxy10 DECaLS galaxy: 17,736 galaxies at 96×96 px and
  0.262″/px, in nanomaggies. This is exactly the input AION-1 was trained on.
- **Labels.** Galaxy10 morphology classes, and their merge into GalCatDiff's six "Galaxy6" classes.
- **Redshifts.** From the Galaxy10 catalog.
- **Validity.** Galaxies missing any band are dropped.
- **Split.** Stratified 80/20 train/test.

Models see `y = (asinh(flux/a_b) − mean_b)/std_b`, where `a_b` is the band's noise level. The transform is fit on the
training split and is exactly invertible, so every sample is converted back to nanomaggies for the astrophysical
metrics.

## Models

All runs are pixel-space and on the same data. SiT-B/4 on 4×96×96 gives a 24×24 token grid. That grid matches AION's
576 image tokens (4×4 px each) one-to-one, and DINOv2 at 336 px.

| run | what | code |
|---|---|---|
| `sit_plain_*` | SiT-B/4, denoising loss only (control) | `train_sit.py --method plain` |
| `repa_aion_*`, `repa_dinov2_*` | + REPA alignment at block 4, coefficient 0.5 | `train_sit.py --method repa` |
| `reg_aion_*`, `reg_dinov2_*` | + REG global token: noised, denoised (coefficient 0.03) and aligned | `train_sit.py --method reg` |
| `reg_dinov2_raw_class` | REG exactly as published (raw DINOv2 class token) | `--cls_norm none` |
| `rae_aion` → `rae_aion_*` | RAE: ViT-B decoder on frozen AION latents (stage 1), then DiT^DH-B on 768×24×24 (stage 2) | `train_rae.py` |
| `astroddpm` | Smith et al. 2022, retrained (unconditional, as published) | `baselines.py` |
| `galcatdiff_class` | Fan et al. 2025, retrained (class-conditional) | `baselines.py` |
| `astrogen_ddpm`, `astrogen_pmf` | Yang et al. 2026 DDPM and one-step pixel MeanFlow, retrained (redshift-conditional, JAX) | `astrogen_run.py` |

Each run is trained in two settings: `class` (GalCatDiff's six classes) and `redshift` (AstroGen's task).

Where each recipe comes from:

- **SiT, REPA and REG.** The networks are loaded straight from the `REPA/` and `REG/` submodules.
  - The losses are a port of their `SILoss`; `test_train_sit.py` checks the port gives identical numbers.
  - The samplers are ported from theirs and give identical outputs, except that the guidance null label is passed in
    rather than hardcoded to ImageNet's 1000.
- **RAE.** Uses `RAE/src` throughout: decoder, DiT^DH, transport, LPIPS and DINO discriminator. AION is wrapped as the
  frozen encoder.
- **astroddpm and GalCatDiff.** Their own `Unet`/`GaussianDiffusion` and training recipes, inside this repo's data
  pipeline.
- **AstroGen.** Runs with their own trainer and configs, in a separate conda env.

**Minuet** has no public checkpoint, so it is not run. `foundation.MinuetEncoder` documents what a trained one needs to
plug in. Its 5-d latent is global only: it fits REG and RAE, but REPA would need a pooled alignment.

## Metrics

Everything the baseline and method papers report is computed for every model. Two scripts do the work:
`evaluate.py` for the GPU metrics and `evaluate_astro.py` for the CPU metrics.

| metric | used by | notes |
|---|---|---|
| FID (Inception pool3) | astroddpm, GalCatDiff, REPA, REG, RAE | vs the test split (and the train split, as a memorization check); bootstrap std |
| sFID | REPA, REG, RAE | ADM's spatial features (`mixed_6/conv[:7]` = `Mixed_6d.branch1x1`); a PyTorch port, not bit-identical to TF |
| Inception Score | REPA, REG, RAE | weakly meaningful for galaxies; reported for completeness |
| precision / recall (k=3) | REPA, REG, RAE | Kynkäänniemi et al. |
| KID | (common) | unbiased, cubic kernel |
| per-class FID | GalCatDiff | class runs |
| FD-DINOv2 | (Stein et al. 2023) | ViT-L/14; circular for DINOv2-aligned runs |
| FD-AION | new | AION's embedding of the flux itself; circular for AION-aligned runs |
| rFID, PSNR, SSIM | RAE (reconstruction) | stage-1 decoder on the test split, plus the aperture-magnitude error per band (`weights/rae_aion/stage1_recon.json`) |
| SGD = W1 of g, r, z mags, R_e, g−r, r−z | astroddpm | reimplements Smith42/synthetic-galaxy-distance, including its R_e definition (see caveats) |
| Cohen's d per quantity | astroddpm | |
| Color-WD, HLR-WD, WSGD | GalCatDiff | same quantities |
| JSD of SMA, Sérsic index, isophotal area, ellipticity | AstroGen | their SEP pipeline on the g band; 50 bins |
| redshift-binned BCD (+ bootstrap) | AstroGen | `bcd_*`: 8 bins over our z range; `bcd4_*`: their [0,4] bins |
| determinant radius σ, ellipticity \|g\| (HSM) | Lanusse et al. | GalSim adaptive moments, r band; W1 |
| Gini, M20, multimode/intensity/deviation (MID) | Lanusse et al. | statmorph, r band |
| concentration, asymmetry, smoothness (CAS) | GalaxySD (mentioned) | statmorph |
| Sérsic n, r50 (fit) | — | statmorph |
| radially averaged power spectrum | Minuet | per band, normalized; L1 between the mean spectra |
| realism, diversity | GalaxySD | per class; AION and DINOv2 embeddings (their SimCLR encoder isn't public) |
| consistency | GalaxySD | classifier trained on real images (`train_classifier.py`); `consistency_real` is its ceiling |
| kNN class accuracy, kNN redshift MAE/bias/R² | new | does the sample match its condition, in embedding space |
| copy rate, NN distance | (memorization) | ratio test (nearest < ⅓ second nearest); also DINOv2 cos > 0.95 |

`real_<setting>` scores real training galaxies matched to the test set as if they were a model. It is the ceiling at
this sample size, like astroddpm's "SDSS" row. `summarize.py` writes `outputs/summary_<setting>/summary.md` and
`summary.csv` with every metric.

## Running on the cluster

```bash
git submodule update --init
conda activate p11 && pip install -r requirements.txt && pip install -e AION
srun --partition=gpu --gres=gpu:1 --pty bash scripts/setup_astrogen_env.sh   # once: AstroGen's JAX env

python scripts/gen_1_data.py | bash        # dataset (CPU; resumable download)
python scripts/gen_2_train.py | bash       # classifiers + every model (RAE stage 2 and AstroGen chain themselves)
python scripts/gen_3_sample.py | bash      # after training: samples + evaluation (+ real ceiling, convergence snapshots)
python scripts/gen_4_summarize.py          # tables
```

Each `gen_*` script prints `sbatch` lines; leave off `| bash` to inspect them first. Re-running a stage only submits
what's missing.

To run just one setting, pass it as an argument: `python scripts/gen_2_train.py class`.

Training resumes after a requeue: the wrappers requeue 15 minutes before the time limit. The exception is AstroGen,
whose trainer can't resume mid-run. A requeued AstroGen job starts over, so if one keeps hitting the limit, lower
`--max_epochs` (default: their epoch count / 8).

The SLURM wrappers now activate `${CONDA_ENV:-p11}`; the AstroGen jobs set `CONDA_ENV=astrogen`.

**Compute.** A rough estimate (unverified):

- SiT-B/4 at batch 128 for 200k steps is about 1 s/step on an L40S, including the frozen encoder.
- That makes about 2–3 days per SiT run. Runs requeue themselves as needed.
- Knobs: `--max_steps`, `--batch_size` and `--model`.

EMA snapshots every 25k steps give the convergence curve (REPA's headline claim is faster convergence).

## Deviations and caveats

- **REG's global token is standardized per dimension** for both encoders. AION's mean-pooled token varies with a
  per-dimension std of about 0.2, DINOv2's class token about 0.6, and REG noises it with N(0,1); unstandardized, AION
  would enter at a third of DINOv2's signal-to-noise. `reg_dinov2_raw_class` is REG as published.
- **AION's "global" token** is the mean of its encoder outputs, since AION has no class token.
- **The DDPM baselines see the same normalized images**, min-max scaled to [−1, 1] with the training extremes. They
  clamp x₀ to [−1, 1] while sampling, and the scaling clips no training pixel. All models get random dihedral
  augmentation.
- **AstroGen.** Its loader has no augmentation, so the training set is exported in all 8 orientations and their epoch
  count divided by 8. Their samplers' hardcoded (64, 64, 5) noise shape is overridden from outside; the submodule is
  unmodified.
- **AstroGen's "Sérsic index"** is log 2 / log((1+e)/(1−e)), a function of ellipticity. It is reproduced as published,
  including the isophote fit that only acts as a failure filter. statmorph's fitted `sm_sersic_n` is the real one.
- **The SGD reference code's R_e** uses the disc inside radius r−1 where an annulus was meant. `sgd_re` keeps it, for
  comparability; `sgd_re_annulus` is the corrected version.
- **AstroGen's BCD bins** span z ∈ [0, 4] in 8 steps, which puts every Galaxy10 galaxy (z < 0.3) in a single bin. That
  is why `bcd_*` rebins over our range.
- **GalCatDiff** removed 311 images by eye; that can't be reproduced. **GalaxySD and Lanusse et al.** are not retrained
  (Stable Diffusion text fine-tune; TF1 HST model), but their metrics are computed for every model.
- **RAE's LPIPS and GAN losses** act on RGB renderings, the only images they understand. Its L1 loss is on all four
  bands.
- **Model size.** DiT^DH-B has a 2048-wide head: 294M parameters, against SiT-B/4's 130M (plain) and 137–139M (with
  REPA/REG projectors). DiT^DH-S is 196M; pass `--model DiTDH-S` to `train_rae.py` for a closer match.
- **Guidance.** Every model is evaluated unguided (`final`) and with its published guided sampler (`final_guided`).
- **Absolute distances.** FID and the other absolute distances are biased at N ≈ 3k test galaxies. Compare runs at
  equal N, and against `real_*`.

## Tests

```bash
python -m pytest -q
```

The tests cover:

- the loss port and samplers against the REPA and REG originals;
- AION token order (a point source moves the tokens of its own grid cell) and that the codec never mutates its input;
- data transforms and resuming the training loader;
- the metrics against textbook values;
- RAE and baseline shapes at 4×96×96.

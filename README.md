# SigmaFlow

Code for the MSc dissertation *SigmaFlow: Riemannian Flow Matching for Generative Protein-Ligand Docking*.

[Read the MSc thesis (PDF)](SigmaFlow_MSc_Thesis.pdf)

SigmaFlow is a minimally invasive replacement of SigmaDock's score-based
SE(3) diffusion by Riemannian flow matching. The fragment state space, the
EquiformerV2 backbone, the data pipeline and the evaluation protocol are kept
fixe, only the generative mechanism changes.

## Quick start

### 1. Download a checkpoint

Choose a model from the [SigmaFlow Weights release](https://github.com/jmuelleo/SigmaFlow/releases/tag/SigmaFlow_Weights). These are the saved endpoints used in the 72-hour dissertation comparisons.

| Model | Checkpoint | Saved epoch | Code directory |
| --- | --- | ---: | --- |
| SigmaFlow-NE | [Download NE (231 MiB)](https://github.com/jmuelleo/SigmaFlow/releases/download/SigmaFlow_Weights/SigmaFlow-NE-72h.ckpt) | 232 | `SigmaFlow_Minimal/` |
| SigmaFlow-TR | [Download TR (260 MiB)](https://github.com/jmuelleo/SigmaFlow/releases/download/SigmaFlow_Weights/SigmaFlow-TR-72h.ckpt) | 222 | `SigmaFlow_FM_Specific/EXP-110_two_head_vector_field/` |

### 2. Set up SigmaFlow

Run these commands in Bash on Linux or WSL with Python 3.11. The example uses SigmaFlow-NE. For SigmaFlow-TR, use its code directory and checkpoint from the table.

```bash
git clone --branch SigmaFlow_Weights https://github.com/jmuelleo/SigmaFlow.git
cd SigmaFlow/SigmaFlow_Minimal
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install numpy torch pytorch-lightning torch-geometric e3nn \
  rdkit biopython tqdm matplotlib scipy esm hydra-core posebusters spyrmsd networkx
```

### 3. Dock one ligand

Replace the four example paths with your checkpoint, receptor PDB, ligand SDF, and a reference ligand SDF. The reference ligand locates the binding pocket and must be in the same coordinate frame as the receptor. For redocking, you can use the bound ligand SDF for both ligand inputs.

```bash
PYTHONPATH=src python scripts/sample.py \
  ckpt=/path/to/SigmaFlow-NE-72h.ckpt \
  inference.protein_pdb=/path/to/receptor.pdb \
  inference.ligand_sdf=/path/to/ligand.sdf \
  inference.reference_sdf=/path/to/reference_ligand.sdf \
  hardware.accelerator=cpu hardware.devices=1 \
  data.num_workers=0 output_dir=./docking-output \
  postprocessing.scoring=null postprocessing.bust_config=null
```

Find the docked poses as `.sdf` files under `docking-output/results/`. This example runs on CPU with GNINA scoring and PoseBusters checks disabled.

## The three models

| Directory | Name in the dissertation | Generative mechanism |
|---|---|---|
| *(not in this repository, see below)* | SigmaDock | score-based SE(3) diffusion |
| `SigmaFlow_Minimal/` | **SigmaFlow-NE** | flow matching, inherited Newton–Euler readout |
| `SigmaFlow_FM_Specific/EXP-110_two_head_vector_field/` | **SigmaFlow-TR** | flow matching, separate translation and rotation heads |

The directory names are the ones used during the experiments and are hard-coded
in the SLURM scripts under `arc/`. They are deliberately left unchanged so that
every script in this repository runs exactly as it did for the reported results.

SigmaFlow-NE differs from SigmaDock in the probability path, the learned field
(velocity instead of score) and the source distribution. SigmaFlow-TR differs
from SigmaFlow-NE only in the output block: the shared `l=1` field is replaced
by two blocks on the same trunk, and the Newton–Euler reduction is dropped from
the rotational path.

## Layout

```
SigmaFlow_Minimal/            SigmaFlow-NE: model, configs, training and sampling entry points
SigmaFlow_FM_Specific/
  EXP-110_two_head_vector_field/   SigmaFlow-TR, same structure
arc/                          SLURM scripts: training, sampling, redocking, GNINA scoring
SigmaFlow_Evaluation/         RMSD and PoseBusters evaluation, ranking rules
analysis/
  cluster_selection/          binding-mode clustering, cluster oracle, confidence measures
  dataset_overlap/            training-set overlap and similarity analyses
SigmaFlow_Variants/           analysis, table and figure scripts, and the frozen result set
docs/                         the interactive pages linked from the dissertation
```

## Reproducing the results

**Training.** `arc/train_final_72h.slurm`, submitted through `arc/submit_final.sh`.
The main results of the dissertation come from three 72-hour runs, one per model,
on a single GPU at batch size 32. `arc/final_horizon_*.env` holds the per-model
epoch horizons, calibrated from measured throughput.

Two later families of runs use the training recipe published with SigmaDock
(`pb_check`, random rotational augmentation, protein–ligand interaction
features, longer parameter averaging). They differ in their training data:
family A on the original PDBbind v2020 release, family B on the reprocessed
v2020.R1 release with broken complexes removed. Their configurations are the
`pdbbind2020-*` and `*-kuratiert` experiment files under each model's
`conf/experiments/`.

**Sampling and evaluation.** `arc/eval_snapshots_cpu.slurm` samples a checkpoint
over a grid of integration step counts and seeds; `arc/posebusters_redock.slurm`
computes symmetry-corrected RMSD and the PoseBusters checks;
`arc/score_gnina.slurm` adds the Vinardo scores that the mixed score uses.
`arc/neuer_punkt.sh` chains these three with the completeness checks that the
individual scripts do not perform on their own.

**Tables and figures.** `SigmaFlow_Variants/ergebnisse_72h.py` computes every
reported Top-1 rate as an expectation over random K-subsets, using 10,000 draws
per complex and a fixed seed, and writes `ergebnisse_72h_aggregat.csv`. That
file is the single source of truth: `final_tables.py`, `final_comparison.py` and
`plot_ranking.py` read it rather than recomputing, so tables and figures cannot
drift apart.

## What is not in this repository

The pretrained checkpoints are available from the [SigmaFlow Weights release](https://github.com/jmuelleo/SigmaFlow/releases/tag/SigmaFlow_Weights).
The scripts here can regenerate the generated poses and per-pose evaluation tables.
`ergebnisse_72h_je_komplex.csv`, the per-complex table behind the paired
bootstrap tests, is also omitted for size; `ergebnisse_72h.py` writes it
alongside the aggregate file.

The SigmaDock source tree is not included. It is third-party code and not mine
to redistribute. The baseline reported in the dissertation is our own
reproduction, trained from that code under the configuration recorded in `arc/`.

## Environment

Python 3.11, PyTorch with PyTorch Geometric, RDKit, `spyrmsd` for
symmetry-corrected RMSD, `posebusters` for the validity checks, and GNINA for
Vinardo scoring. Per-model dependencies are in each model's `pyproject.toml`.

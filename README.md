# LORIS manuscript code

Analysis code for *LORIS* (LncRNA-Optimized, Reading frame-Insensitive Splicing prediction:
lncRNA fine-tuning of splicing models to reduce reading frame bias; Chen et al., in preparation).
Processed data and model weights are on Zenodo ([DOI]); the general-purpose tools (shuffle test,
splice-site prediction, VCF scoring with the LORIS models) are the separate package
[loris-splicing](https://github.com/chenkenbio/loris-splicing).

## Layout

```
finetune/              fine-tuning code of the 5 LORIS models + the 3 SpliceAI control recipes
shuffle_test/          block-shuffle scorer, exon-cohort builders, stop-free orders, run drivers
  metrics/             R_PD/PP, ladders, bias-score options, margin sweep, codon enrichment (from data/shuffle/)
variant_effect/        exact-site variant-effect scorers: score_variants.py (re-scores any data/predictions
                       table) + the analysis scorers, launchers, caches and metrics behind the manuscript
  controls/            the SpliceAI training controls (matched mRNA / lncRNA fine-tuning, joint training)
deletion_bias/         1-nt vs 3-nt deletion-effect ratio R_del (from data/predictions/)
periodicity/           splice-site composition, intron phase, 3-nt periodicity, per-exon correlations
splice_site_accuracy/  held-out-chromosome splice-site accuracy (GPU scorer + metrics)
lcl/                   rare-variant (LCL) precision-recall and null ranks (from data/lcl/)
loris_core/              vendored training / scoring package of the analysis repo (see finetune/CODE_VERSIONS.md)
scripts/release/       builds and checks the Zenodo data folder, packs the upload (maintainers)
tests/                 pytest: scorer unit tests + fidelity against the manuscript's stored results
```

`data/` and `model_weights/` are the Zenodo records unpacked next to the code (git-ignored; the
maintainers' copies are symlinks to `../loris-zenodo/`). Every compute script reads `data/` by default
(`--data-dir` to change it). Which script makes which figure panel, from which file, is listed in one
table: `data/README.md`, section "Panels". Scratch outputs go to the git-ignored `runs/`.

Each folder has a `README.md` (what each file does, the commands used for the manuscript) and, for
copied code, a `MANIFEST.tsv` (source path + sha256) and `PATCHES.md` (every change to a copy).

## Setup

```bash
mamba env create -f environment.yml && conda activate loris-manuscript   # pins torch, transformers, ...
pip install -e ../loris-splicing          # only to develop against a local loris-splicing checkout
# data: download data.tar.gz and model_weights.<model>.tar.gz from Zenodo and unpack them here
python -m pytest tests -q
```

`tests/test_score_variants.py` needs no data. `tests/test_fidelity.py` re-derives stored manuscript
results and is skipped without the local analysis repos and the GRCh37 genome HDF5.

## Licence

`LICENSE` (academic research use only, Copyright (c) 2026 The University of Chicago). Vendored
third-party code and the terms of the base models the LORIS weights derive from:
`THIRD_PARTY_NOTICES.md`.

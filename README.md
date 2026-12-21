# LORIS manuscript code

Analysis code for *LORIS* (LncRNA-Optimized, Reading frame-Insensitive Splicing prediction:
lncRNA fine-tuning of splicing models to reduce reading frame bias; Chen et al., bioRxiv 2026,
<https://doi.org/10.64898/2026.12.14.773968>).
Processed data and model weights are on Zenodo
([10.5281/zenodo.25136445](https://doi.org/10.5281/zenodo.25136445)); the general-purpose tools (shuffle test,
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

`data/` and `model_weights/` are the two tarballs of the Zenodo record unpacked next to the code
(git-ignored; the maintainers' copies are symlinks to `../loris-zenodo/`). Every compute script reads
`data/` by default (`--data-dir` to change it). Which script makes which figure panel, from which file,
is listed in one table: `data/README.md`, section "Panels". Scratch outputs go to the git-ignored `runs/`.

Each folder has a `README.md` (what each file does, the commands used for the manuscript) and, for
copied code, a `MANIFEST.tsv` (source path + sha256) and `PATCHES.md` (every change to a copy).

## Setup

```bash
mamba env create -f environment.yml && conda activate loris-manuscript   # pins torch, transformers, ...
pip install -e ../loris-splicing          # only to develop against a local loris-splicing checkout
wget https://zenodo.org/records/25136445/files/data.tar.gz && tar xzf data.tar.gz
wget https://zenodo.org/records/25136445/files/model_weights.tar.gz && tar xzf model_weights.tar.gz
python -m pytest tests -q
```

`tests/test_score_variants.py` needs no data. `tests/test_fidelity.py` re-derives stored manuscript
results and is skipped without the local analysis repos and the GRCh37 genome HDF5.

## Licence

The LORIS analysis code is released under the [BSD 3-Clause License](LICENSE).
See [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) for the separate terms
that apply to vendored code, model weights and data.

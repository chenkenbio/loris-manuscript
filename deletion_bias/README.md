# Deletion bias (R_del)

Compute code for the 1-nt vs 3-nt deletion-effect ratio on OpenSplice:
R_del = mean |effect| of 1-nt deletions / mean |effect| of 3-nt deletions, exon body,
exon-bootstrap CIs. A model that reads the codon frame scores frameshifting 1-nt deletions
higher than frame-keeping 3-nt deletions (R_del > 1). Everything runs on the release `data/`
(no model is re-run): `variant_effect/metrics/exact_inputs.py --data-dir` first derives the
exact-site frames from `data/predictions/opensplice.tsv.gz` (+ `controls.opensplice.tsv.gz`
for the Fig. 2c control arms, when present) into `runs/exact_inputs_release/`.

| script | computes | panels (v10) |
|---|---|---|
| `compute_del1v3_bias.py` | per model: R_del of the exon-body 1-nt / 3-nt deletions, multinomial exon-weight bootstrap (2,000 replicates, seed 0); `--no-stop` drops stop-gain deletions; `--keep-ties` = the figure setting | 1b, 2b (R_del half), 2c (R_del), ED1 |
| `deletions.py` | deletion table loader (`load`, `stop_status`) used by both scripts; copy of the figure module | (library) |
| `rdel_bars.py` | `--table bars`: measured and SpliceAI-ensemble pooled |effect| bars + R_del test (paired exon bootstrap, two-sided Mann-Whitney U), exonic / intronic; `--table rdel_models`: log2(R_del) per model; `--table model_bars`: bars + tests of every base model on all exonic, stop-gain-free exonic and intronic deletions | 1a, 1b, ED1 |
| `run_all.sh` | runs all of the above (22 `compute_del1v3_bias` jobs, 25 with the control arms, + 5 tables; about 60 s on 8 cores) | |

Inputs: `data/predictions/opensplice.tsv.gz` (and `controls.opensplice.tsv.gz` for the Fig. 2c
control arms). Outputs (default `runs/deletion_bias/`):

```
compute_del1v3.ties.exact/{exonbody,exonbody_nostop}/<model>.tsv, <model>.boot.tsv
rdel_bars/{bars,bars_nostop,model_bars}/{bars,tests}.csv, rdel_bars/rdel_models[_nostop]/models.csv
```

Model handles: `measured`, `spliceai.base.ens`, `spliceai.lncrna.ens` (SpliceAI-LORIS),
`pangolin.base.ens12`, `pangolin.lncrna.ens12`, `ag.base.S16384`, `ag.decFT.lr5e-4.S16384`,
`splicebert.base.ens`, `splicebert.lncrna.ens`, `spt.base`, `spt.fullFT.lr1e-4`; control arms
`spliceai.novmrnaFT.ens`, `spliceai.novlncFT.ens`, `jointbase.ens`.

Differences from the figures: SpliceAI2 is not released, so its rows (Fig. 1b, ED Fig. 1) are
absent; the three re-scored release cells (Pangolin base, SpliceBERT base and LORIS; `action =
replaced` in `data/predictions/fidelity.tsv`) shift R_del by < 1e-3. `scripts/release/check_compute_opensplice.py --group deletion_bias` compares every
output with the figures' plot data.

Usage: `bash deletion_bias/run_all.sh` (`OUT=`, `DATA=`, `JOBS=` to override)

`MANIFEST.tsv` lists source and sha256 of each copied file; `PATCHES.md` has the diffs.

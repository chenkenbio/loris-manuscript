# `scripts/release/`: build the Zenodo data deposit

Builds the deposit folder `data/` (a symlink to `../loris-zenodo/data`; git-ignored) from the
manuscript's recorded outputs in the analysis repositories (`~/Documents/cisplice/cisplice`,
`~/Documents/cisplice/cisplice-manuscript`; read-only, not public), checks every number it can
against the figures' plot data, and packs the upload. These scripts are maintainer tools: the
source paths only exist on the authors' machines. Users of the deposit need only the compute code
in the other folders (`deletion_bias/`, `shuffle_test/metrics/`, `periodicity/`,
`splice_site_accuracy/`, `lcl/`, `variant_effect/`), which reads `data/`.

```bash
bash scripts/release/collect_release.sh    # build + check data/ (log: data/logs/collect.<ts>.log)
bash scripts/release/pack_upload.sh        # tarballs + SHA256SUMS -> ../loris-zenodo/upload/ (earlier
                                           # per-model layout; the deposited tarballs were packed in
                                           # ../loris-zenodo/scripts/, see pack_upload.sh header)
```

`model_weights/` (`../loris-zenodo/model_weights`) is curated outside this build: `collect_weights.py`
copied the checkpoints from the training runs (sha256-checked), and
`loris-zenodo/scripts/strip_model_weights.sh` then removed the run records (`summary.json`,
`manifest.tsv`), cut each `config.json` to its model settings and renamed the files
`<model>/<model>.<member>.pt` (`<model>/<model>.pt` for a single network) with one
`<model>/config.json` per model. `collect_release.sh` only checks it with `sha256sum -c`.

## Steps of `collect_release.sh`

| step | script | writes (in `data/`) |
|---|---|---|
| 1 | `collect_exons.py --step {shuffle_cohorts,periodicity,perms}` | `exons/shuffle_*`, `exons/periodicity_matched.*`, `shuffle/perms.tsv.gz` |
| 1 | `collect_predictions.py --benchmark <b>` | `predictions/<b>.tsv.gz` (+ the heatmap metrics vs the figure) |
| 1 | `collect_shuffle.py --step {mrna,mrna_controls,lncrna,margin_sweep}` | `shuffle/scores.*.tsv.gz`, `exons/margin_sweep/*` |
| 1 | `collect_accuracy.py` | `accuracy/*` |
| 1 | `collect_lcl.py` | `lcl/*` |
| 1 | `collect_periodicity.py` | `periodicity/opensplice_del1_s3nt.tsv.gz` |
| 2 | `collect_controls.py --benchmark <b>`, `collect_refalt.py --benchmark <b>` | `predictions/controls.<b>.tsv.gz`, `predictions/<b>.refalt.tsv.gz` (read `predictions/<b>.tsv.gz`) |
| 3 | `check_compute_{shuffle,lcl,accuracy,controls,opensplice,logit}.py` | runs the released compute code on `data/` (outputs in `runs/release_checks/`; `periodicity/run_all.sh` also reads the public GRCh37 / GRCh38 genome HDF5 and GENCODE v50 GTFs: `GENOME37`, `GENOME38`, `GTF37`, `GTF38`) and compares with the plot data |
| 4 | `check_release.py` | `<folder>/fidelity.tsv` (all comparisons; fails on a gated row over tolerance), README / column / stale-file checks, weights `sha256sum -c` |
| 5 | (in the shell script) | `SHA256SUMS` |

Every step writes a log `data/logs/<step>.<timestamp>.log` and its comparison rows to
`data/logs/fidelity.<timestamp>/<step>.tsv` (merged in step 4). `check_compute_accuracy.py` runs only
when a full `splice_site_accuracy/compute_accuracy.py` run exists (it needs the ~25 GB of per-member
probabilities). `templates/data.README.md` is copied to `data/README.md`; it holds the single
panel -> file -> code table of the deposit.

Helpers: `release_io.py` (source paths, text-exact TSV I/O, metrics), `fidelity_rows.py` (comparison
rows of the non-benchmark steps). `pack_upload.sh` writes byte-reproducible tarballs (fixed mtime,
owner and order; `gzip -n`); the deposited `model_weights.tar.gz`
(`../loris-zenodo/scripts/stage_model_weights.sh`, byte-reproducible the same way) has its sha256 in
the `loris-splicing` registry (`TARBALL_SHA256`).

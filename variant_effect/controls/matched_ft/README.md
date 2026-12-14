# variant_effect/controls/matched_ft/ — SpliceAI control arms on the MPRA benchmarks (Supplementary Table 1)

Scoring and metric code of the two matched fine-tuning controls (csp060) of Fig. 2c and
Supplementary Table 1:

- **mRNA-FT (control)** `spliceai.novmrnaFT.m1-5` and **lncRNA-FT (control)** `spliceai.novlncFT.m1-5`:
  published SpliceAI m*k* fine-tuned on GTEx mRNA genes or GENCODE lncRNA genes of chr3, 5, 7, 9 with
  matched window counts (training code: `finetune/control_matched_ft/`);
- **joint-train (control)** `joint-base.s0-s4` is scored by `../joint_training/` (csp055 / csp059).

Scores = exact-site ΔP (README of `variant_effect/`), ensemble = 5-member mean. The release deposit of
these scores is `data/predictions/controls.<benchmark>.tsv.gz` (built by
`scripts/release/collect_controls.py`), columns `spliceai.mrna_ft` / `spliceai.lncrna_ft` (members
`.m1-5`) and `spliceai.joint` (members `.s0-s4`); the analysis handles above (`novmrnaFT`,
`novlncFT`, `joint-base` / `jointbase`) are kept in the scoring code and in the outputs of
`compute_controls.py` (provenance only).

## Files

| file | what it does | inputs | outputs | panels |
| --- | --- | --- | --- | --- |
| `compute_controls.py` (new) | Supplementary Table 1 metric of the 5 ensembles (SpliceAI, the 3 controls, SpliceAI-LORIS) and the per-member values of the 2 matched arms (Δ ens, Δ member mean, separation, exact Mann–Whitney *p*) | `data/predictions/<benchmark>.tsv.gz`, `data/predictions/controls.<benchmark>.tsv.gz` | `five_datasets.tsv`, `members.tsv`, log | Supplementary Table 1; Fig. 2c perf bars (OpenSplice ρ_all) |
| `table_five_datasets_tex.py` (patched) | LaTeX table + wide CSV of Supplementary Table 1 (`--set v6_controls`) | `five_datasets.tsv` | `five_datasets.v6_controls.tex`, `data/five_datasets.v6_controls/table.csv` | Supplementary Table 1 |
| `run_mpra_eval.sh`, `eval_gpu.sbatch`, `make_eval_tasks.sh` | randi GPU scoring of OpenSplice SNVs / deletions and MFASS (GRCh38) for m2-m5 of both arms + ensemble (m1 = link to the v1 run) | analysis tables, checkpoints | `mpra-eval/eval_<set>/preds/` | (scores) |
| `score_small.sh` | lab0 GPU scoring of every member on MFASS GRCh37 (csp043 rows), Vex-seq SNVs / deletions / insertions, MaPSy, FAS (REF / ALT per site) | analysis tables, checkpoints | `scores/<set>/preds/` | (scores) |
| `compute_rigorous.py` | the analysis's metric code: parts `opensplice`, `small`, `fas`, `rdel`, `shuffle`, `members`, `table` -> csp060 `tables/{five_datasets,members,rdel,bias_perf}.tsv` | analysis caches through the manuscript figure modules | csp060 `compute/`, `tables/` | Supplementary Table 1, Fig. 2c |
| `compute_{opensplice,small,fas,rdel}_arms.py` | the manuscript modules `compute_rigorous.py` imports (`extended_fig_training_arms/`) | analysis caches | `extended_fig_training_arms/data/compute*` | ED training-arms panels |
| `evaluate_mpra.py` | per-prediction-file MPRA evaluation called by `run_mpra_eval.sh` (copy of the analysis repo's evaluation skill script) | `preds/` | `mpra-eval/eval_<set>/eval/` | (QC) |

The launchers and `compute_rigorous.py` / `compute_*_arms.py` are copies of what ran
(`../../MANIFEST.tsv`, `../../PATCHES.md`). Their data paths are the analysis repos' (the csp060 run
folder `RDIR` under `WORK_DIR`, tables, checkpoints, the manuscript's gate tables); their code is
this repository's (`CODE_DIR`): `finetune/control_matched_ft/rigorous_test/models.sh`,
`variant_effect/scorer/`, `evaluate_mpra.py`, and under `compute_*_arms.py` the
`variant_effect/metrics/` and `deletion_bias/` copies; the manuscript bar values that
`compute_rigorous.py` took from `panel_bias_bars_arms.py` are inlined. They record what ran; they do
not run from the release (their inputs are the analysis caches and the per-member REF / ALT files,
not deposited).
`compute_controls.py` is the release re-implementation of their Supplementary Table 1 / members
parts on the deposit, with the same metric definitions (Spearman ρ vs ΔΨ / PSI, average precision
of SDVs / consistent ESMs). `table_five_datasets_tex.py` is patched to import `arm_sets` from the
finetune copy and to inline `supp_tables_xlsx.rank` (`../../PATCHES.md`).

Not computed here: the R_del bars of Fig. 2c (`deletion_bias/`, which reads
`controls.opensplice.tsv.gz` through `exact_inputs.use_release_data`) and the log2(R_PD/PP) bars
(`shuffle_test/`, `data/shuffle/scores.mrna_controls.tsv.gz`); the R_del row of csp060
`members.tsv` (per-member R_del).

## Usage

```bash
python variant_effect/controls/matched_ft/compute_controls.py --data-dir data --out-dir runs/matched_ft
python variant_effect/controls/matched_ft/table_five_datasets_tex.py --set v6_controls \
    --tables-dir runs/matched_ft --out-dir runs/matched_ft
python scripts/release/check_compute_controls.py --compute-dir runs/matched_ft --fidelity-dir <dir>
```

Reproduction: every control value of Supplementary Table 1 and of `members.tsv` to ≤ 3e-15. The
SpliceAI and SpliceAI-LORIS MFASS cells differ (0.46836 / 0.53733 vs 0.46830 / 0.53726, one printed
digit of the SpliceAI cell): the release MFASS table holds GRCh37 re-scores of every row, the table
used GRCh38 scores for 27,642 rows (`data/predictions/fidelity.tsv`, action `replaced`).

## How it ran (csp060, 2026-11-21)

randi `sbatch --array=0-2%2 eval_gpu.sbatch` (job 18211461; tasks from `make_eval_tasks.sh`:
`run_mpra_eval.sh opensplice_del|opensplice_snv|mfass novmrnaFT novlncFT`), lab0 `bash pipeline/score_small.sh`
(04:18), then lab0 `python pipeline/compute_rigorous.py --part <p>` for `fas` (04:24), `opensplice`
(07:30), `rdel` (07:34), `small` (07:34), `members`, `table` (07:35) and
`python pipeline/table_five_datasets_tex.py --set v6_controls --out-dir <manuscript>/extended_fig_training_arms`
(11:28).

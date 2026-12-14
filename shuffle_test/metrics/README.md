# Shuffle-test metrics (compute code of the shuffle panels)

Compute scripts behind the block-shuffle panels, copied from the manuscript repo
(`cisplice-manuscript/figures/`) and patched to read the released score tables instead of the
analysis runs. Drawing code is not included: each script writes the table its figure reads.
Run on the release `data/`, every output is identical to the stored figure data (max |Δ|
1.4e-14; see Verification).

Definitions (`loris/bias.py`, Methods): ΔP = P(shuffled) − P(reference) at the annotated donor /
acceptor; per exon × site × k, m = mean |ΔP| over the 10 replicates;
R_PD/PP = mean m(k = 4, 5, 7, 8) / mean m(k = 3, 6), pooled over exons and both sites (the
`RF_ge4` score). CIs are exon-cluster bootstraps (seed 0, 2,000 draws over the sorted exon ids).
Paired ΔR uses the same draws for both arms, with two-sided p = 2·min(P(d ≤ 0), P(d ≥ 0)), floored
at 1/2,000.

## Scripts

| script | computes | outputs (under `runs/shuffle_metrics/`) | panels |
|---|---|---|---|
| `shuffle_data.py` | NEW: loader of the release tables (`--data-dir`): arm keys → release models (`ARM_MODELS`), manifests, ΔP via `loris.shuffle_deltas` | - | - |
| `compute_shuffle_bias.py` | pooled R (R43, R23, R453, R76, RF_ge4; mean / median) with bootstrap CIs and the 2,000 draws, per arm | `compute_shuffle_bias/<arm>.{tsv,boot.tsv}` | Fig. 1d (R_PD/PP), 2b right, 2c (shuffle bias) |
| `summarize_shuffle_bias.py` | all arms' scores and the paired ΔR [CI], p_boot of the 5 base / LORIS pairs | `summary/{scores,pairs}.tsv` | Fig. 2b right |
| `ladder.py` | extract of `panel_k_ladder.py`: per-exon mean ΔP / mean \|ΔP\| per site × k, per-k summary, per-site R | `ladder/<model>/{per_exon,summary,bias}.csv` | ED Fig. 2b, d–g |
| `ft_ladder.py` | extract of `panel_ft_ladder.py`: the same for a base / LORIS pair, plus paired per-site ΔR [CI], p_boot | `ft_ladder/<model>/{per_exon,summary,bias,bias_pairs}.csv` | ED Fig. 5a–e |
| `compute_rshuffle_models.py` | R_PD/PP of a base model on mRNA, lncRNA and the CPC2-free lncRNA subset | `compute_rshuffle/<arm>.{rf_ge4,}.tsv` | Fig. 1g |
| `compute_readingframe_bias.py` | R and dz for the four PD/PP block-size versions (`fs_all`, `fs_ge4`, `pd45_pp3`, `pd78_pp6`) | `compute_readingframe_bias/<arm>.<set>.{tsv,boot.tsv}` | Supp. Fig. 2 |
| `compute_margin_sweep.py` | SpliceAI R_PD/PP on the common exons at protected margins 1, 3, 10, 20, 50 nt, and the paired dlog2R vs 3 nt | `compute_margin_sweep/<cohort>.m<M>.tsv` | Supp. Fig. 3 |
| `margin_sweep_k.py` | extract of `panel_margin_sweep_k.py`: per-exon ΔP (`raw`) / \|ΔP\| (`abs`) per k and margin, with bootstrap means | `margin_sweep_k/{raw,abs}/{per_exon,points}.csv` | Supp. Fig. 3 |
| `compute_shuffle_codon_pwm.py` | codon-position base counts of the shuffled spans per k: the saved stop-free orders replayed, or `--unconstrained` seeded shuffles (sequence only, no scores) | `codon_pwm/codon_pwm[.unconstrained].k<K>.tsv` | ED Fig. 2a |
| `codon_pwm_table.py` | extract of `panel_shuffle_codon_pwm.py`: per-k frequencies and log2(F/F_span) | `codon_pwm_table/{all,stopfree}/pwm.csv` | ED Fig. 2a |
| `run_all.sh` | NEW: runs everything above in dependency order (79 jobs, about 1.5 min on 8 cores) | logs `<name>.<timestamp>.log` beside each output | - |

## Inputs

- `data/shuffle/scores.mrna.tsv.gz`, `scores.mrna_controls.tsv.gz`, `scores.lncrna.tsv.gz`, and
  `scores.margin_sweep.tsv.gz` (margins 1, 10, 20 and 50; margin 3 is the `spliceai.base` rows of
  the mRNA / lncRNA files).
- `data/exons/shuffle_mrna.manifest.tsv`, `shuffle_lncrna.manifest.tsv`,
  `shuffle_lncrna_cpc2free.bed`, and `margin_sweep/<cohort>.m<M>.manifest.tsv`.
- ED Fig. 2a only: `data/shuffle/perms.tsv.gz` plus the GRCh37 primary assembly as a loris_core
  `GenomeH5` (`--genome-h5`, default `~/db/gencode/GRCh37/GRCh37.primary_assembly.genome.fa.h5`). The
  replay check imports `shuffle_test/scripts/run_shuffle_test.py`, which needs torch.

## Arms

The scripts keep the figure arm keys, so their outputs match the plot data column for column.

| arm key | release model | figure label |
|---|---|---|
| `spliceai.base` / `spliceai.lncrna` | `spliceai.base` / `spliceai.loris` | SpliceAI / SpliceAI-LORIS |
| `pangolin.base` / `pangolin.lncrna` | `pangolin.base` / `pangolin.loris` | Pangolin / Pangolin-LORIS |
| `alphagenome.S16384` | `alphagenome.published` | AlphaGenome (Fig. 1d, 1g, ED Fig. 2) |
| `alphagenome.base.S16384` / `alphagenome.lncrna.S16384` | `alphagenome.base` / `alphagenome.loris` | AlphaGenome / -LORIS (Fig. 2b, ED Fig. 5) |
| `splicebert.base` / `splicebert.lncrna` | `splicebert.base` / `splicebert.loris` | SpliceBERT / -LORIS |
| `sptransformer` / `sptransformer.lncrna` | `sptransformer.base` / `sptransformer.loris` | SpliceTransformer / -LORIS |
| `spliceai.novmrnaFT` / `spliceai.novlncFT` / `jointbase` | `spliceai.mrna_ft` / `spliceai.lncrna_ft` / `spliceai.joint` | Fig. 2c controls |

`alphagenome.published` = the published AlphaGenome weights through the alphagenome-pytorch adapter;
`alphagenome.base` = the same base model through the fine-tuning checkpoint scorer (the base of the
LORIS pair; = the `alphagenome.base` column of `data/predictions/`).

## Usage

```bash
bash shuffle_test/metrics/run_all.sh [data dir] [jobs]   # then:
python scripts/release/check_compute_shuffle.py --fidelity-dir <dir>
```

One script alone: `python shuffle_test/metrics/compute_shuffle_bias.py --arm spliceai.base --data-dir data`.

## Verification

`scripts/release/check_compute_shuffle.py` compares every output with the stored compute output
or plot-data file in the manuscript repo: 1,138 gated rows, one per file × numeric column
(tolerance 1e-9; integer columns exact). All are bit-identical except 7 rows with float-rounding
differences, in values the plot scripts derive: Fig. 2b `changes.csv` log2 R and pct (max
1.4e-14), Fig. 2c log2 R and csp060 `rf_ratio.tsv` (max 3.1e-16). Rows the release does not hold are
dropped from the figure side before comparing: SpliceAI2, `spliceai.mrna` and its mRNA-FT pair,
and margin 0.

## Copies

`MANIFEST.tsv` lists the source path and the sha256 of both the source and the copy;
`PATCHES.md` holds the diff of each copy. Patches are limited to imports (`style`,
`build_inputs`, `panel_*` names now come from `shuffle_data.py` or a sibling copy), `--data-dir`,
default output dirs under `runs/shuffle_metrics/`, removal of the SpliceAI2 / `spliceai.mrna` arms,
and new `main()`s for the four compute-only extracts. `shuffle_data.py`, `run_all.sh` and this
README are new.

## Not reproducible from the release

- SpliceAI2 (Fig. 1d dot, ED Fig. 2c, Fig. 1g / Supp. Fig. 2 bars): its scores are not released
  (licence).
- Fig. 1d Spearman's ρ: needs the deletion-side R_del (`variant_effect/`).
- Margin 0 (the csh021 run without protected bases): not in the figure, not released.

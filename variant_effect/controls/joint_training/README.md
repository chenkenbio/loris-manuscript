# variant_effect/controls/joint_training/ — joint-train (control) exact-site scores (csp055)

GPU launchers of the exact-site scores of **joint-train (control)** (Fig. 2c, Supplementary Table 1):
SpliceAI-10k trained from scratch on mRNA + lncRNA genes, the 5 gmean-selected seeds
`joint-base.s0-s4` (checkpoints `$C/dev/cisplice-bases/runs/joint-base.s*`, not shipped), ensemble
= 5-member mean (`jointbase.ens`).

| file | scores | output |
| --- | --- | --- |
| `score_arms.sh opensplice_snv opensplice_del` | OpenSplice SNVs + 1/3/6/21 nt deletions (csp052 SpliceAI shard CLI, `--site-halfwidth 0`) | `data/scores/opensplice_exact/<sub>/preds/` |
| `score_arms_small.sh [dataset ...]` | MFASS (GRCh38 + the 91 csp043 GRCh37 SNVs), Vex-seq SNVs / deletions / insertions, MaPSy | `data/scores/small_exact/<dataset>/preds/` |

FAS exon 6: csp059 task 29 (`../../fas_csp059/`). Launchers of
`$M/figures/extended_fig_training_arms/` (data paths kept; scorers = this repository's
`variant_effect/scorer/`, `CODE_DIR`) except that the csp055 SpliceAI
mRNA-FT members (`spliceai.mrna.m1-5`, not in v10) are removed (`../../PATCHES.md`); the matched
mRNA-FT / lncRNA-FT controls of v10 are in `../matched_ft/`. Run record: `../../README.md` step 7.
The release deposit of these scores: `spliceai.joint` columns (members `spliceai.joint.s0-s4`) of
`data/predictions/controls.<benchmark>.tsv.gz`.

Usage (lab0 GPU, torch env): `bash score_arms.sh opensplice_snv opensplice_del; bash score_arms_small.sh`

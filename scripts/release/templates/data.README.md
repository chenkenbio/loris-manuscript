# LORIS manuscript data

Data behind the figures and tables of the LORIS manuscript (LncRNA-Optimized, Reading
frame-Insensitive Splicing prediction): the exon sets of the reading-frame analyses, the
block-shuffle chunk orders and scores, exact-site variant-effect predictions of the five models
and their LORIS versions (and of three SpliceAI training controls) on five benchmarks, the
held-out-chromosome splice-site accuracy of SpliceAI and SpliceAI-LORIS, the 3-nt periodicity
changes of the OpenSplice 1-nt deletions, and the rare-variant (LCL) benchmark rows with the RNA-seq
accessions. The model weights are in the same Zenodo record (`model_weights.tar.gz`); AlphaGenome-LORIS
is not deposited ([Licences](#licences-and-third-party-data)). [Panels](#panels) maps every figure panel and table to its
files here and to the code that computes it; the rest of this README names analyses, not panels.

Every table is copied from the manuscript's recorded outputs (values kept as their source text),
renamed where noted, and re-checked: the build recomputes every benchmark metric of the
five-benchmark heatmap, the exon periodicity summary, the shuffle-test ratios, the control and
logit-scale tables, the splice-site APs, the LCL APs and null ranks from these files, also by
running the released compute code on them, and compares them with the values the figures drew
(`fidelity.tsv` in each folder, [Fidelity](#fidelity)). The
exception is 21 of the 50 prediction cells (benchmark × model). In these, the score was replaced by
the sum of exact-site per-site re-scores, which changes the benchmark metric by at most 4.8e-3
(Vex-seq SpliceTransformer, ρ_all −4.8e-3) ([Copied, replaced, versioned](#copied-replaced-versioned)).

## Licences and third-party data

Our own data in this folder are released under **CC BY 4.0**
(https://creativecommons.org/licenses/by/4.0/): the tables, model predictions and derived columns
we made (scores, per-site columns, REF / ALT probabilities, shuffle orders and scores, exon sets,
accuracy, periodicity, LCL and fidelity tables). CC BY 4.0 does **not** cover the third-party
values and the AlphaGenome outputs listed below, which keep their own terms. This section states
the terms as we read them; it is not legal advice.

**OpenSplice: CC BY-NC 4.0** (https://creativecommons.org/licenses/by-nc/4.0/; non-commercial use
only). Every value that comes from OpenSplice keeps that licence: the measured ΔΨ and the OpenSplice
identifiers and labels, i.e. `variant_id`, `gene`, `exon_id`, `region_label`, `delta_psi_pct` and
the variant descriptions read from the ids (`mut_type`, `del_len`) in `predictions/opensplice.tsv.gz`;
`variant_id` as the key of `predictions/controls.opensplice.tsv.gz` and
`predictions/opensplice.refalt.tsv.gz`; and `variant_id`, `exon_key`, `delta_psi_pct` in
`periodicity/opensplice_del1_s3nt.tsv.gz`. Source: Quarantani, G. et al. OpenSplice: the impact of
half a million mutations on the alternative splicing of 600 human exons. *bioRxiv* (2026),
https://doi.org/10.64898/2026.05.22.727141 (CC BY-NC 4.0); data on figshare,
https://doi.org/10.6084/m9.figshare.32337414. Our changes: the variants are mapped to GRCh38
VCF-style records with the exon's annotated sites (`chrom`, `pos`, `ref`, `alt`, `strand`,
`acceptor_pos`, `donor_pos`, `exon_start`, `exon_end`, `del_start`, `del_end`, distances); the
donor of exon GNAO1_e2 is corrected; the region partition `region`, `snv_class` and
`del_stop_status` are added; and the model predictions are added. The measured values are copied
unchanged (as text).

**Vex-seq, MaPSy and MFASS: Apache-2.0, via the MMSplice paper repository.** We took these
benchmark tables from https://github.com/gagneurlab/MMSplice_paper (Apache License 2.0,
"Copyright (c) 2018 Jun Cheng."; Cheng, J. et al. *Genome Biol.* 20, 48 (2019)). The licence is
copied verbatim (from commit `89e9885`) into `predictions/LICENSE.MMSplice_paper.txt`. Our changes:
reformatted to one row per variant with VCF-style records and the exon's annotated sites
(Vex-seq lifted from GRCh37 to GRCh38, the original GRCh37 record kept in `pos_hg19`, `ref_hg19`,
`alt_hg19`; MaPSy and MFASS kept on GRCh37), columns renamed, flags added (`sdv`,
`esm_consistent`, `fig2d_ed7_set`), and the model predictions added; the measured values (ΔΨ, read
counts, log ratios) are copied unchanged. Please also cite the original assays: Vex-seq, Adamson,
S. I., Zhan, L. & Graveley, B. R. *Genome Biol.* 19, 71 (2018); MaPSy, Soemedi, R. et al. *Nat.
Genet.* 49, 848–855 (2017), both as released for the CAGI5 challenges (Critical Assessment of
Genome Interpretation); MFASS, Chong, R. et al. *Mol. Cell* 73, 183–194 (2019).

**FAS exon 6.** The PSI values and mutant sequences of `predictions/fas.tsv.gz` are from GEO
GSE244179 (https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE244179). Cite Baeza-Centurión, P.
et al. Deep indel mutagenesis reveals the regulatory and modulatory architecture of alternative
exon splicing. *Nat. Commun.* 16, 8117 (2025). Our changes: VCF-style GRCh38 / GRCh37 records with
the annotated exon-6 sites, grouping of equivalent names (`seq_group`, `n_names_in_group`), and the
model predictions.

**AlphaGenome outputs: AlphaGenome Output Terms of Use (not CC BY 4.0).** The AlphaGenome and
AlphaGenome-LORIS predictions in this folder are AlphaGenome Output: every column whose name starts
with `alphagenome.` in `predictions/` (the scores, the per-site `dP` columns and the REF / ALT
probabilities of `<benchmark>.refalt.tsv.gz`); the rows of `shuffle/scores.mrna.tsv.gz` and
`shuffle/scores.lncrna.tsv.gz` whose `model` is `alphagenome.published`, `alphagenome.base` or
`alphagenome.loris`; and the rows of `predictions/fidelity.tsv` and `shuffle/fidelity.tsv` computed
from them.

> **These AlphaGenome outputs and output derivatives are provided under and subject to the
> AlphaGenome Output Terms of Use found at
> https://deepmind.google.com/science/alphagenome/output-terms. By using this information, you
> agree to AlphaGenome Output Terms of Use found at
> https://deepmind.google.com/science/alphagenome/output-terms.**

No other terms (including CC BY 4.0) apply to them. Modifications we made to the AlphaGenome
Output: we keep only the splice-site probabilities at the exon's two annotated sites and report
the exact-site readout, ΔP = P(ALT) − P(REF) at the acceptor and the donor (per-site columns),
their sum (score; [Score](#score)), the REF / ALT probabilities, and P of the reference vs the
block-shuffled exon sequences. Predictions were computed with the PyTorch port
`alphagenome-pytorch` of the AlphaGenome weights; the `alphagenome.loris` outputs come from our
fine-tuned adapter (AlphaGenome-LORIS) on that model.

**AlphaGenome-LORIS weights are not deposited.** The AlphaGenome Model Terms allow sharing a
derivative of the model parameters only with non-commercial organisations, which an open download
cannot ensure. The adapter is available for non-commercial use from Ken Chen
(chenkenbio [at] gmail.com). The other LORIS weights and their licences are in `model_weights.tar.gz`
of this record (its `README.md`).

## Panels

The one place in this README that names figure panels (manuscript version of 2026-12). Code paths
are in the code repository https://github.com/chenkenbio/loris-manuscript; `loris.*` functions are
in https://github.com/chenkenbio/loris-splicing. "public" = GRCh37 / GRCh38 genome and GENCODE
annotation from https://www.gencodegenes.org/.

| panel | what | deposit file(s) | code |
|---|---|---|---|
| Fig. 1a, Extended Data Fig. 1 | measured and predicted 1-nt vs 3-nt deletion effects, R_del | `predictions/opensplice.tsv.gz` | `deletion_bias/compute_del1v3_bias.py`, `deletion_bias/rdel_bars.py` (`deletion_bias/run_all.sh`) |
| Fig. 1b | log2 R_del per model | `predictions/opensplice.tsv.gz` | `deletion_bias/compute_del1v3_bias.py`, `deletion_bias/rdel_bars.py` |
| Fig. 1c | block-shuffle test | `exons/shuffle_mrna.manifest.tsv`, `exons/shuffle_mrna.bed`, `shuffle/perms.tsv.gz` | `shuffle_test/`, `loris.shuffle_exon`, `loris.rpdpp` |
| Fig. 1d | R_del vs log2 R_PD/PP | `shuffle/scores.mrna.tsv.gz`, `predictions/opensplice.tsv.gz` | `shuffle_test/metrics/compute_shuffle_bias.py`, `deletion_bias/compute_del1v3_bias.py` |
| Fig. 1e | G / U frequencies around coding mRNA and lncRNA splice sites | public | `periodicity/fig1_pwm/compute_site_pwm.py`, `periodicity/fig1_pwm/compute_periodicity.py` (`periodicity/run_all.sh`) |
| Fig. 1f, Supplementary Fig. 4 | normalized 3-nt periodicity of length-matched exons | `exons/periodicity_matched.tsv`, `exons/periodicity_matched.mrna.bed`, `exons/periodicity_matched.lncrna.bed` | `periodicity/fig1_pwm/compute_periodicity_exon.py`, `periodicity/fig1_pwm/compute_periodicity_exon_match.py`, `periodicity/fig1_pwm/length_score.py`, `loris.s3nt_corr` |
| Fig. 1g | R_PD/PP of coding vs lncRNA exons | `shuffle/scores.mrna.tsv.gz`, `shuffle/scores.lncrna.tsv.gz`, `exons/shuffle_lncrna_cpc2free.bed` | `shuffle_test/metrics/compute_rshuffle_models.py` |
| Fig. 2a | LORIS fine-tuning | `model_weights.tar.gz` of this record (AlphaGenome-LORIS on request, see [Licences](#licences-and-third-party-data)) | `finetune/` |
| Fig. 2b | deletion- and shuffle-based bias, base vs LORIS | `predictions/opensplice.tsv.gz`, `shuffle/scores.mrna.tsv.gz` | `deletion_bias/compute_del1v3_bias.py`, `shuffle_test/metrics/compute_shuffle_bias.py`, `shuffle_test/metrics/summarize_shuffle_bias.py` |
| Fig. 2c | control training strategies: bias and OpenSplice ρ_all | `predictions/controls.opensplice.tsv.gz`, `shuffle/scores.mrna_controls.tsv.gz` (+ the Fig. 2b files) | `deletion_bias/compute_del1v3_bias.py`, `shuffle_test/metrics/compute_shuffle_bias.py`, `variant_effect/controls/matched_ft/compute_controls.py` |
| Fig. 2d, Supplementary Table 2 | five-benchmark performance | `predictions/opensplice.tsv.gz`, `predictions/vexseq.tsv.gz`, `predictions/fas.tsv.gz`, `predictions/mapsy.tsv.gz`, `predictions/mfass.tsv.gz` | `variant_effect/metrics/` (metric definitions), recomputed by `scripts/release/collect_predictions.py` |
| Fig. 2e | per-exon ρ, SpliceAI vs SpliceAI-LORIS | `predictions/opensplice.tsv.gz` | `periodicity/fig2_exon_gain_and_bias/compute_per_exon.py`, `scatter_wilcoxon.py` |
| Fig. 2f, Supplementary Table 3, Extended Data Fig. 8 | median per-exon ρ by variant group and region | `predictions/opensplice.tsv.gz` | `variant_effect/metrics/fig2_opensplice_performance/compute_performance.py` |
| Fig. 2g | per-exon ρ between ΔS_3nt and splicing effects of exonic 1-nt deletions | `periodicity/opensplice_del1_s3nt.tsv.gz` | `periodicity/fig2_exon_gain_and_bias/exon_rho.py` (table: `compute_periodicity_exon.py`, `compute_periodicity_variant.py`) |
| Extended Data Fig. 2a | codon-position enrichment before / after shuffling | `shuffle/perms.tsv.gz`, `exons/shuffle_mrna.manifest.tsv` (+ public GRCh37) | `shuffle_test/metrics/compute_shuffle_codon_pwm.py`, `shuffle_test/metrics/codon_pwm_table.py` |
| Extended Data Fig. 2b, d-g | shuffle responses per block size | `shuffle/scores.mrna.tsv.gz` | `shuffle_test/metrics/ladder.py` |
| Extended Data Fig. 3a | splice-junction position in the codon (intron phase) | public (GENCODE v50 GTF) | `periodicity/fig1_codon_phase/compute_junction_phase.py` |
| Extended Data Fig. 3b-d | nucleotide frequencies around splice sites | public | `periodicity/fig1_pwm/compute_site_pwm.py` |
| Extended Data Fig. 4 | held-out-chromosome PR curves | `accuracy/spliceai.base.mrna.pr_curve.tsv` and the other `accuracy/*` files | `splice_site_accuracy/` |
| Extended Data Fig. 5 | shuffle responses, base vs LORIS (ΔR, paired bootstrap) | `shuffle/scores.mrna.tsv.gz` | `shuffle_test/metrics/ft_ladder.py` |
| Extended Data Fig. 6 | Vex-seq and FAS scatter | `predictions/vexseq.tsv.gz`, `predictions/fas.tsv.gz` | `variant_effect/metrics/fig2_mfass_vexseq_mapsy/compute_corr.py`, `variant_effect/metrics/fig2_fas_sub-ins-del/compute_fas.py` |
| Extended Data Fig. 7 | MaPSy and MFASS PR curves | `predictions/mapsy.tsv.gz`, `predictions/mfass.tsv.gz` | `variant_effect/metrics/fig2_mfass_vexseq_mapsy/compute_mapsy.py`, `compute_pr.py` |
| Extended Data Fig. 9a | rare-variant PR curves | `lcl/lcl427_benchmark.tsv.gz` | `lcl/compute_pr.py` |
| Extended Data Fig. 9b-e | null ranks of the example variants | `lcl/lcl427_benchmark.tsv.gz` | `lcl/null_ranks.py` |
| Supplementary Fig. 1 | OpenSplice region partition | `predictions/opensplice.tsv.gz` (`region`) | `variant_effect/metrics/partition/` |
| Supplementary Fig. 2 | bias-score options | `shuffle/scores.mrna.tsv.gz`, `shuffle/scores.lncrna.tsv.gz` | `shuffle_test/metrics/compute_readingframe_bias.py` |
| Supplementary Fig. 3 | protected-margin sweep | `shuffle/scores.margin_sweep.tsv.gz`, `exons/margin_sweep/` | `shuffle_test/metrics/compute_margin_sweep.py`, `shuffle_test/metrics/margin_sweep_k.py` |
| Supplementary Table 1 | control strategies on five benchmarks | `predictions/controls.<benchmark>.tsv.gz`, `predictions/<benchmark>.tsv.gz` | `variant_effect/controls/matched_ft/compute_controls.py`, `table_five_datasets_tex.py` |
| Supplementary Tables 4-5 | logit-scale scores | `predictions/<benchmark>.refalt.tsv.gz`, `predictions/<benchmark>.tsv.gz` | `variant_effect/metrics/supp_logit_scale/compute_logit.py` |
| Supplementary Table 6 | fine-tuning settings | - | `finetune/` |
| Supplementary Data 1 | LCL RNA-seq accessions | `lcl/lcl427_rnaseq_accessions.csv` | - |

Not reproducible from this deposit:
- **SpliceAI2** (Illumina; scores not redistributable): its dot in Fig. 1b and 1d, Extended Data
  Figs. 1 and 2c, its bars in Fig. 1g and Supplementary Fig. 2, the Fig. 1d correlation over six
  models, and the Holm correction of Extended Data Fig. 9a (which includes a SpliceAI2
  comparison; the code reports raw P values, equal to the figure's in every row).
- The per-member splice-site probabilities behind Extended Data Fig. 4 (about 25 GB):
  `splice_site_accuracy/` regenerates them on a GPU from the weights and public data.
- The RNA-seq coverage and junction tracks of Extended Data Fig. 9b-e.


## Contents

```
README.md                                this file
SHA256SUMS                               sha256 of every file below (`sha256sum -c SHA256SUMS`)
exons/
 |- shuffle_mrna.manifest.tsv            block-shuffle cohort, 591 coding mRNA exons
 |- shuffle_mrna.bed                     the same exons, BED6
 |- shuffle_lncrna.manifest.tsv          block-shuffle control cohort, 571 lncRNA exons
 |- shuffle_lncrna.bed                   the same exons, BED6
 |- shuffle_lncrna_cpc2free.bed          its 232 CPC2-free exons, BED6
 |- margin_sweep/                        margin-sweep spans of the common exons, 4 margins x 2 cohorts
 |- periodicity_matched.tsv              length-matched exons with their 3-nt periodicity scores (2 x 31,483)
 |- periodicity_matched.mrna.bed         the mRNA half, BED6
 |- periodicity_matched.lncrna.bed       the lncRNA half, BED6
shuffle/
 |- perms.tsv.gz                         stop-free chunk orders of the mRNA shuffles (591 exons x 9 k x 10 replicates)
 |- scores.mrna.tsv.gz                   block-shuffle P, 591 mRNA exons x 11 models x 91 sequences
 |- scores.mrna_controls.tsv.gz          the same for the 3 SpliceAI training controls
 |- scores.lncrna.tsv.gz                 block-shuffle P, 571 lncRNA exons x 5 base models x 91 sequences
 |- scores.margin_sweep.tsv.gz           SpliceAI at protected margins 1, 10, 20, 50 nt, common exons
 |- fidelity.tsv                         shuffle numbers recomputed from these tables vs the figures
predictions/
 |- opensplice.tsv.gz                    OpenSplice, 590,104 variants in 599 exons (306,343 SNVs + 283,761 1/3/6/21-nt deletions)
 |- vexseq.tsv.gz                        Vex-seq, 2,055 variants (1,971 SNVs, 75 deletions, 9 insertions)
 |- fas.tsv.gz                           FAS exon 6, 7,918 variants (189 substitutions, 1,985 deletions, 5,744 insertions)
 |- mapsy.tsv.gz                         MaPSy (CAGI5), 5,698 SNVs (4,951 train = the evaluation set)
 |- mfass.tsv.gz                         MFASS, 27,733 SNVs (1,050 SDVs)
 |- controls.<benchmark>.tsv.gz          the 3 SpliceAI training controls, same rows and key (5 files)
 |- <benchmark>.refalt.tsv.gz            member-mean REF / ALT site probabilities of the 10 arms (5 files)
 |- fidelity.tsv                         metrics recomputed from these tables vs the values the figures drew
 |- LICENSE.MMSplice_paper.txt           Apache-2.0 licence of the MMSplice_paper repository (Vex-seq, MaPSy, MFASS source)
accuracy/
 |- spliceai.base.mrna.metrics.tsv       SpliceAI on the mRNA test set: AP and top-1L of each member + ensemble
 |- spliceai.base.mrna.pr_curve.tsv      its ensemble PR curves (donor, acceptor)
 |- spliceai.base.lncrna.metrics.tsv     SpliceAI on the lncRNA test set
 |- spliceai.base.lncrna.pr_curve.tsv
 |- spliceai.lncrna.mrna.metrics.tsv     SpliceAI-LORIS on the mRNA test set
 |- spliceai.lncrna.mrna.pr_curve.tsv
 |- spliceai.lncrna.lncrna.metrics.tsv   SpliceAI-LORIS on the lncRNA test set
 |- spliceai.lncrna.lncrna.pr_curve.tsv
 |- fidelity.tsv                         APs vs the figure data and the text
periodicity/
 |- opensplice_del1_s3nt.tsv.gz          3-nt periodicity change of the OpenSplice exonic 1-nt deletions (32,155 deletions)
 |- fidelity.tsv                         periodicity, deletion-ratio and per-exon numbers recomputed vs the figures
lcl/
 |- lcl427_benchmark.tsv.gz              rare-variant variant-site pairs of the gain (126,945) and loss (63,540) tasks
 |- lcl427_benchmark.columns.tsv         its column dictionary
 |- lcl427_rnaseq_accessions.csv         ENCODE RNA-seq and 1000 Genomes ids of the 427 LCLs
 |- fidelity.tsv                         APs, confidence intervals and null ranks vs the figure data
```

## Genome builds and coordinates

| files | build | convention |
|---|---|---|
| `exons/*` (all) | GRCh37 (`GRCh37.primary_assembly.genome.fa`, GENCODE v50lift37 annotation) | BED: 0-based half-open; `exon_id` / BED `name` = `chrom:start-end(strand)` in the same 0-based half-open coordinates. `periodicity_matched.tsv` `start` / `end` are **1-based inclusive** (GTF) |
| `shuffle/perms.tsv.gz` | GRCh37 | `g_start` / `g_end` 0-based half-open; `span_*` exon-local, sense strand |
| `predictions/opensplice.tsv.gz` | GRCh38 | scorer columns 1-based (`pos`: VCF, a deletion's anchor base); `exon_start` / `exon_end` and `del_start` / `del_end` 0-based **closed** |
| `predictions/vexseq.tsv.gz` | GRCh38 (scorer columns); the Vex-seq ids, `exon_hg19` and `pos_hg19` / `ref_hg19` / `alt_hg19` are GRCh37 | 1-based |
| `predictions/fas.tsv.gz` | GRCh38 (chr10; `pos_hg19` = the same record on GRCh37) | 1-based, VCF alleles on `+` |
| `predictions/mapsy.tsv.gz` | GRCh37 (hg19), the assay's build | 1-based |
| `predictions/mfass.tsv.gz` | GRCh37 (hg19), the assay's build, for every row | 1-based |
| `shuffle/scores.*.tsv.gz`, `exons/margin_sweep/*` | GRCh37 | `exon_id` as in the manifests; all positions exon-local, sense strand (no genomic coordinates in the score tables) |
| `predictions/controls.<benchmark>.tsv.gz`, `predictions/<benchmark>.refalt.tsv.gz` | that of `predictions/<benchmark>.tsv.gz` (MFASS controls: see their section) | keyed by the first column of `predictions/<benchmark>.tsv.gz` |
| `accuracy/*` | GRCh37 (`GRCh37.primary_assembly.genome.fa`; GTEx / GENCODE v50lift37 test sets) | no coordinates (summary tables) |
| `periodicity/opensplice_del1_s3nt.tsv.gz` | GRCh38 | no coordinates; `variant_id` / `exon_key` = `predictions/opensplice.tsv.gz` `variant_id` / `exon_id` |
| `lcl/*` | GRCh38 (GENCODE v50) | 1-based (`pos`, `effect_pos`) |

## `exons/`

### Block-shuffle cohorts (`shuffle_mrna.*`, `shuffle_lncrna.*`)

The exons whose internal sequence was block-shuffled (k = 1-9 nt blocks, 10 replicates per k; Methods
"Reading frame bias analysis"). mRNA: 591 coding exons of protein-coding genes, 100-4,999 nt, entirely
inside the CDS, sampled length-uniformly (at most 20 per 100-nt bin). lncRNA: 571 internal,
constitutive lncRNA exons (GENCODE v50lift37 `basic` transcripts, no CDS overlap on either strand,
reference splice-site screen), sampled length-uniformly; 232 of them lie in genes without a CPC2
coding flag (`coding_potential == "noncoding"`, `shuffle_lncrna_cpc2free.bed`).

- **Row order is meaningful.** Row *i* of a manifest (0-based, header excluded) is `exon_index` *i*
  of `shuffle/perms.tsv.gz` and of the shuffle seeds. The BED files keep the manifest order (they are
  not position-sorted; sort them for tools that need it).
- The manifests are verbatim copies of the analysis files (mRNA: csh017, the same file as the
  exact-site re-score csh019; lncRNA: the `supp_lncRNA-shuffle-control` cohort).
- Shuffled span: `[region_start, region_start + region_len)` of the exon in sense orientation =
  `[3, 3 + 3⌊(L − 6)/3⌋)`: the 3 nt at each exon end stay fixed.
- Splice-site check at build time (GRCh37, sense strand): AG in the 2 nt before the exon and GT in the
  2 nt after it in 580 of 591 mRNA exons (588 AG, 582 GT) and in all 571 lncRNA exons.

`shuffle_mrna.manifest.tsv` (15 columns) and `shuffle_lncrna.manifest.tsv` (21 columns):

| column | description |
|---|---|
| `exon_id` | `chrom:exon_start-exon_end(strand)` (= BED `name`) |
| `gene_name`, `gene_type` | GENCODE gene symbol and type (`protein_coding` / `lncRNA`) |
| `chrom`, `strand` | chromosome, transcript strand |
| `exon_start`, `exon_end` | exon, 0-based half-open (GRCh37) |
| `exon_len` | `exon_end − exon_start` (nt) |
| `n_transcripts` | transcripts in which the exon is internal |
| `first_codon_start` | exon-local start (sense) of the first in-frame codon; `-1` for lncRNA (no reading frame) |
| `region_start`, `region_len` | the shuffled span, exon-local and sense (start 3; length a multiple of 3) |
| `n_shuffle_codons` | `region_len / 3` (period-3 blocks; for lncRNA not biological codons) |
| `status` | `kept` (every row) |
| `cds_region_start` | mRNA only: exon-local start of the codon-aligned CDS region; `cds_region_start mod 3` is the CDS codon grid the stop-free rule checks (`perms.tsv.gz` `cds_grid0`) |
| `gene_id` | lncRNA only: GENCODE gene id |
| `coding_potential` | lncRNA only: gene-level CPC2 label, `noncoding` (CPC2-free, 232) or `coding_like` (339) |
| `max_coding_prob` | lncRNA only: the CPC2 maximum coding probability of a `coding_like` gene; `NA` for `noncoding` |
| `cds_overlap` | lncRNA only: CDS overlap of the exon (`none` for every row) |
| `ref_donor_p`, `ref_acceptor_p` | lncRNA only: reference donor / acceptor probability of SpliceAI `m1` used by the cohort screen (> 0.4493 and > 0.6482, the 10th percentiles of the mRNA cohort) |
| `len_bin` | lncRNA only: 100-nt length bin of the length-uniform sampling |

BED files: `chrom`, `start`, `end` (0-based half-open), `name` (= `exon_id`), `score` (0), `strand`;
no header.

### Margin-sweep spans (`margin_sweep/`)

The common exon set of the protected-margin sweep is every cohort exon of at least 150 nt: 578 of
the 591 mRNA exons and 426 of the 571 lncRNA exons, in cohort order. The shuffled span at margin M
is `[M, M + 3⌊(L − 2M)/3⌋)` (`region_start` = M). Columns and conventions as
`shuffle_mrna.manifest.tsv` / `shuffle_lncrna.manifest.tsv`; row *i* is `exon_index` *i* of
`shuffle/scores.margin_sweep.tsv.gz`. Margin 3 is not repeated: it is the `spliceai.base` rows of
`shuffle/scores.mrna.tsv.gz` / `shuffle/scores.lncrna.tsv.gz` on these exons.

| cohort | 1 nt | 10 nt | 20 nt | 50 nt |
|---|---|---|---|---|
| mRNA (578) | `margin_sweep/mrna.m1.manifest.tsv` | `margin_sweep/mrna.m10.manifest.tsv` | `margin_sweep/mrna.m20.manifest.tsv` | `margin_sweep/mrna.m50.manifest.tsv` |
| lncRNA (426) | `margin_sweep/lncrna.m1.manifest.tsv` | `margin_sweep/lncrna.m10.manifest.tsv` | `margin_sweep/lncrna.m20.manifest.tsv` | `margin_sweep/lncrna.m50.manifest.tsv` |

### Length-matched exons (`periodicity_matched.*`)

Non-redundant internal exons (≥ 36 nt) of canonical GENCODE v50lift37 transcripts on GRCh37: mRNA
exons that are entirely coding, and lncRNA exons; both sampled to equal numbers per 10-nt exon-length
bin (seeded, without replacement): 31,483 exons per biotype. The score is the whole-exon normalized
3-nt periodicity score of Methods ("Nucleotide composition and 3-nt periodicity"): `excess` =
S_3nt^corr = `score` − `expected`. Copied from `periodicity.exon_matched.whole.parquet` (every
column; floats written at full precision, re-read bit-identical).

| column | description |
|---|---|
| `name` | `chrom:start0-end(strand)`, 0-based half-open (= BED `name`; `start0 = start − 1`) |
| `biotype` | `mrna` / `lncrna` |
| `chrom`, `strand` | chromosome, transcript strand |
| `start`, `end` | exon, **1-based inclusive** (GTF coordinates) |
| `exon_len` | `end − start + 1` (nt) |
| `gene_id`, `transcript_id` | GENCODE v50lift37 ids (the first transcript of the exon after de-duplication) |
| `win_len` | scored length (= `exon_len`, the whole exon) |
| `gc` | GC fraction of the exon |
| `score` | raw score Σ_b Σ_r (p_{b,r} − π_b)², r = position mod 3 from the exon's 5′ end |
| `score_shuf` | the raw score of one random permutation of the exon |
| `expected` | exact permutation expectation of `score` (Methods) |
| `excess` | `score − expected` = the normalized score plotted |
| `ratio` | `score / expected` |
| `len_bin` | 10-nt length bin of the matching (bin start, nt) |

## `shuffle/perms.tsv.gz`

The stop-free chunk orders of the 591 mRNA exons (csh017, copied verbatim; the exact-site re-score
csh019 replays the same file): one row per (exon, k, replicate), 53,190 rows. Blocks are cut from a
sub-span of the shuffled span whose length is a multiple of k; the leftover `rem_fixed` nt stay in
place, at the donor end (`anchor = left`, replicates 0-4) or the acceptor end (`anchor = right`,
replicates 5-9). No order adds a stop codon on the exon's CDS reading frame. The lncRNA control shuffles
are unconstrained seeded permutations and are not tabulated.

| column | description |
|---|---|
| `exon_id`, `exon_index` | exon (= manifest `exon_id`) and its manifest row (0-based) |
| `chrom`, `strand` | as the manifest |
| `k`, `replicate`, `seed` | block size (1-9), replicate (0-9), RNG seed of the order |
| `codon_offset` | 0 (the reading-frame offset of the span; only 0 is used) |
| `span_start`, `span_end` | the shuffled sub-span, exon-local, sense (`[span_start, span_end)`, length a multiple of k) |
| `g_start`, `g_end` | the same sub-span in genomic coordinates (0-based half-open) |
| `n_chunks` | `(span_end − span_start) / k` |
| `chunk_order` | comma-separated permutation: slot j of the shuffled span gets source block `chunk_order[j]` |
| `inframe_stops` | stops gained on the CDS frame (0 in every row) |
| `offframe_stops_orig`, `offframe_stops_shuf` | stops on the two other frames before / after (not constrained) |
| `n_proposals`, `accept_rate`, `n_fixed` | sampler diagnostics: swap proposals, accepted fraction, blocks left in their original slot |
| `cds_grid0` | the exon's CDS codon grid (`cds_region_start mod 3`) |
| `grid_offset` | the span start relative to that grid (`(3 − cds_grid0) mod 3`) |
| `anchor`, `rem_fixed` | which end holds the leftover (`left` / `right`) and its length (nt) |

## `shuffle/scores.*.tsv.gz`

Splice-site probabilities of the reference exon sequence and of its block-shuffled versions (Methods
"Reading frame bias analysis"). For each exon, the shuffled span (`region_start`, `region_len` of
the manifest) is cut into k-nt blocks (k = 1-9, 10 replicates per k) and the blocks are permuted.
The `span mod k` leftover stays in place: replicates 0-4 shuffle `[s, e − rem)`, 5-9 shuffle
`[s + rem, e)`. mRNA orders are stop-free (`perms.tsv.gz`, replayed for every model); lncRNA orders
are unconstrained, seeded by `seed`. The readout is the exact annotated site: acceptor = first exon
base, donor = last exon base. One tidy long table per file, one row per exon × model × (k,
replicate): 91 rows per exon and model (1 reference + 9 × 10). Values are copied from the scorer
output (float32 probabilities), not recomputed. ΔP = `*_shuf − *_orig`. R_PD/PP = mean over exons
and both sites of the per exon × site mean |ΔP| at k = 4, 5, 7, 8, divided by the same at k = 3, 6
(`loris.shuffle_deltas`, `loris.rpdpp`). `shuffle_test/metrics/` (code repository) turns these
tables into the figure numbers.

| file | rows | exons | models |
|---|---|---|---|
| `scores.mrna.tsv.gz` | 591,591 | 591 mRNA | `spliceai.base`, `spliceai.loris`, `pangolin.base`, `pangolin.loris`, `alphagenome.published`, `alphagenome.base`, `alphagenome.loris`, `splicebert.base`, `splicebert.loris`, `sptransformer.base`, `sptransformer.loris` |
| `scores.mrna_controls.tsv.gz` | 161,343 | 591 mRNA | `spliceai.mrna_ft`, `spliceai.lncrna_ft`, `spliceai.joint` |
| `scores.lncrna.tsv.gz` | 259,805 | 571 lncRNA | `spliceai.base`, `pangolin.base`, `alphagenome.published`, `splicebert.base`, `sptransformer.base` |
| `scores.margin_sweep.tsv.gz` | 365,456 | 578 mRNA + 426 lncRNA (common set) × 4 margins | `spliceai.base` |

Models (one weight each; analysis handle / scorer `member` in parentheses): `spliceai.base`
(`spliceai.base.m1`), `spliceai.loris` (`spliceai.lncrna.m1`), `pangolin.base`
(`pangolin.base::t0r1`), `pangolin.loris` (`pangolin.lncrna.r1t0`), `alphagenome.published`
(`alphagenome.S16384`: the published weights through the alphagenome-pytorch adapter),
`alphagenome.base` / `alphagenome.loris` (`alphagenome.base.S16384` / `alphagenome.lncrna.S16384`:
the fine-tuning pair through the checkpoint scorer; `alphagenome.base` is the same published base
model as `alphagenome.published`, = the `alphagenome.base` column of `predictions/`),
`splicebert.base` (`splicebert.base.gtex2020`), `splicebert.loris`
(`splicebert.mlm-mrna-lncrna-ft.seed2020`), `sptransformer.base` (`sptransformer`),
`sptransformer.loris` (`sptransformer.lncrna.fullFT.lr1e-4`), and the training controls
`spliceai.mrna_ft` / `spliceai.lncrna_ft` (`spliceai.novmrnaFT.m1` / `spliceai.novlncFT.m1`:
SpliceAI fine-tuned on matched mRNA / lncRNA genes) and `spliceai.joint` (`joint-base.s0.ep09`:
SpliceAI-10k trained from scratch on mRNA + lncRNA).

| column | description |
|---|---|
| `cohort` | `scores.margin_sweep.tsv.gz` only: `mrna` / `lncrna` |
| `margin` | `scores.margin_sweep.tsv.gz` only: nt kept fixed at each exon end (1, 10, 20, 50) |
| `exon_id` | as in the manifest |
| `exon_index` | 0-based row of the exon in its manifest (`exons/shuffle_mrna.manifest.tsv`, `exons/shuffle_lncrna.manifest.tsv`, or the `exons/margin_sweep/` manifest of the margin) |
| `model` | model name (above) |
| `k` | block size 1-9; 0 = the reference (unshuffled) sequence |
| `replicate` | 0-9; −1 on `k` = 0 rows |
| `seed` | the scorer's seed `derive_seed(0, exon_index, k, replicate)` (`loris.derive_seed`; draws the lncRNA orders; mRNA orders come from `perms.tsv.gz`); −1 on `k` = 0 rows |
| `donor_orig`, `acceptor_orig` | P of the reference sequence at the annotated donor / acceptor (one value per exon and model) |
| `donor_shuf`, `acceptor_shuf` | P of the shuffled sequence at the same positions (= `donor_orig` / `acceptor_orig` on `k` = 0 rows) |

Rows: models in the order of the table above, then `exon_index`, `k`, `replicate` (margin file:
`cohort` mRNA then lncRNA and `margin` ascending first). All models of one file share the same
shuffled sequences (same `seed`, same orders). The mRNA stop-free orders of the margin sweep (other
margins than 3) are not tabulated: `shuffle_test/mrna/stopfree_plain_perms.py --anchor-split
--seed 0` rebuilds them from the margin manifests.

## `predictions/`

Variant-effect predictions of the five models and their LORIS versions on the five benchmarks
(the five-benchmark heatmap), one table per benchmark and one row per variant. Column order in every table: metadata
(the first column is a unique variant key), then the 10 score columns, then the 20 per-site
columns, then the 10 SpliceAI member columns.

### Scorer columns

Every table carries the same seven columns, the input of `variant_effect/score_variants.py`
(see [Re-scoring](#re-scoring)). They use the table's genome build and are 1-based:

| column | description |
|---|---|
| `chrom` | chromosome (`chr1` ...) |
| `pos` | first base of `ref` (VCF position; for an indel, the anchor base) |
| `ref`, `alt` | forward-strand alleles, VCF style (indels keep the anchor base; the 11 Vex-seq MNVs keep their shared padding base, e.g. `CT` > `GT`) |
| `strand` | transcript strand of the assayed exon (`+` / `-`) |
| `acceptor_pos` | the exon's annotated acceptor: its first base in transcript sense (on `-`, the higher coordinate, so `acceptor_pos > donor_pos`) |
| `donor_pos` | the exon's annotated donor: its last base in transcript sense |

Checked at build time:
- `pos − acceptor_pos` and `pos − donor_pos`, sign-flipped on `-`, equal the `dist_to_acceptor`
  / `dist_to_donor` of the tables the scorers read, on every row;
- REF equals the genome at `[pos, pos + len(ref))` on every row (GRCh38 / GRCh37
  `primary_assembly`; 0 mismatches in all five tables);
- the 2 intronic bases before the acceptor are AG, and the 2 after the donor are GT or GC
  (sense strand):

| table | exons | AG acceptor | GT donor | GC donor |
|---|---|---|---|---|
| OpenSplice | 599 | 599 | 594 | 4 |
| Vex-seq | 110 | 110 | 108 | 2 |
| FAS | 1 | 1 | 1 | 0 |
| MaPSy | 2,566 | 2,557 | 2,544 | 19 |
| MFASS | 2,185 | 2,185 | 2,173 | 12 |

### Score

Every score column is the exact-site exon-inclusion score of Methods ("Variant-impact prediction"):

```
ΔP = (P_donor^ALT − P_donor^REF) + (P_acceptor^ALT − P_acceptor^REF)
```

P is the model's predicted probability at the exon's **annotated** splice sites (`donor_pos` =
last exonic base, `acceptor_pos` = first exonic base), on the reference and the alternate
sequence. ALT coordinates are realigned across indels, and a site removed by a deletion gets
P^ALT = 0. Ensembles average the member scores (equivalently the member probabilities, since ΔP is
linear). Positive = stronger native sites = more exon inclusion predicted. The heatmap metric of
each benchmark: Spearman's ρ_all of ΔP with the measured value over all rows (OpenSplice,
Vex-seq: ΔΨ; FAS: PSI), and average precision with |ΔP| (MaPSy, consistent ESMs) or −ΔP (MFASS,
SDVs) as the score.

Score columns, in this order in every table:

| column | manuscript name | analysis handle (source) | ensemble |
|---|---|---|---|
| `spliceai.base` | SpliceAI | `spliceai.base.ens` | 5 published nets |
| `spliceai.loris` | SpliceAI-LORIS | `spliceai.lncrna.ens` (earlier CoreSplice / FRESP) | 5 |
| `pangolin.base` | Pangolin | `pangolin.base.ens12`: the official Pangolin v2 nets. MaPSy: `pangolin.published.ens` (the nets in the lab scorer's geometry, fp32, `mapsy_pangolin_matched`); OpenSplice, Vex-seq, FAS: the csp059 exact REF / ALT re-score of the same nets (fp32 port); MFASS: `variant_effect/score_variants.py` (`pangolin_base`, the published v2 nets, fp32) | 12 |
| `pangolin.loris` | Pangolin-LORIS | `pangolin.lncrna.ens12` | 12 |
| `alphagenome.base` | AlphaGenome | `ag.base.S16384` (local PyTorch port, 16,384-nt input) | 1 |
| `alphagenome.loris` | AlphaGenome-LORIS | `ag.decFT.lr5e-4.S16384` | 1 |
| `splicebert.base` | SpliceBERT | `splicebert.base.ens` (= `mlm-mRNA-ft`, the published SpliceAI-GTEx fine-tunes) | 5 |
| `splicebert.loris` | SpliceBERT-LORIS | `splicebert.lncrna.ens` (= `mlm-mRNA-lncRNA-ft`, csp040) | 5 |
| `sptransformer.base` | SpliceTransformer | `spt.base` | 1 |
| `sptransformer.loris` | SpliceTransformer-LORIS | `spt.fullFT.lr1e-4` | 1 |
| `spliceai.base.m1`, `spliceai.base.m2`, `spliceai.base.m3`, `spliceai.base.m4`, `spliceai.base.m5` | SpliceAI members | `spliceai.base.m<k>` | - |
| `spliceai.loris.m1`, `spliceai.loris.m2`, `spliceai.loris.m3`, `spliceai.loris.m4`, `spliceai.loris.m5` | SpliceAI-LORIS members | `spliceai.lncrna.m<k>` (= `spliceai.lncrnaFT.m<k>`) | - |

`spliceai.base` / `spliceai.loris` = the mean of their 5 member columns (checked to ≤ 4.5e-16).
SpliceAI2 is not included (licence). Values are the recorded text of the source files (parquet
floats as their shortest round-trip text). The exceptions are the replaced cells (below) and two
cases where the value is exact or computed the way the figure computed it:

- **Ensembles the figure computes on the fly** are computed the same way (member mean, float64):
  Vex-seq SpliceAI and Pangolin-LORIS on the deletions and insertions, Vex-seq AlphaGenome and
  SpliceBERT on the 9 insertions (csp043 members), and MaPSy `pangolin.loris` (mean of 12 members).
- **Vex-seq `pangolin.base`** is the csp059 re-score that the heatmap uses: the official hg19 Vex-seq
  Pangolin bundle gives spurious full-loss scores to 54 of its 84 indels, so its column is not shipped.

### Per-site columns

`<arm>.dP_donor` = member-mean P_donor^ALT − member-mean P_donor^REF, and `<arm>.dP_acceptor` the
same at the acceptor. They come from the exact-site REF / ALT member files of each cell, the inputs
of the logit-scale supplementary tables (`cisplice-manuscript/figures/supp_logit_scale/sources.py`), averaged
over members per site in float64 and written as round-trip text. For the 18 cells re-scored by
`variant_effect/score_variants.py`, the per-site columns are that scorer's `dP_donor` /
`dP_acceptor` (source text). `dP_donor + dP_acceptor` equals the score column to ≤ 2e-7 in copied
cells (the stored scores vs float32 REF / ALT text) and to ≤ 1e-6 in replaced cells (exactly for the
per-site sums). This is checked per cell (`per_site_sum` in `fidelity.tsv`).

| arm | donor | acceptor |
|---|---|---|
| SpliceAI | `spliceai.base.dP_donor` | `spliceai.base.dP_acceptor` |
| SpliceAI-LORIS | `spliceai.loris.dP_donor` | `spliceai.loris.dP_acceptor` |
| Pangolin | `pangolin.base.dP_donor` | `pangolin.base.dP_acceptor` |
| Pangolin-LORIS | `pangolin.loris.dP_donor` | `pangolin.loris.dP_acceptor` |
| AlphaGenome | `alphagenome.base.dP_donor` | `alphagenome.base.dP_acceptor` |
| AlphaGenome-LORIS | `alphagenome.loris.dP_donor` | `alphagenome.loris.dP_acceptor` |
| SpliceBERT | `splicebert.base.dP_donor` | `splicebert.base.dP_acceptor` |
| SpliceBERT-LORIS | `splicebert.loris.dP_donor` | `splicebert.loris.dP_acceptor` |
| SpliceTransformer | `sptransformer.base.dP_donor` | `sptransformer.base.dP_acceptor` |
| SpliceTransformer-LORIS | `sptransformer.loris.dP_donor` | `sptransformer.loris.dP_acceptor` |

### Copied, replaced, versioned

Each cell (benchmark × arm) gets one of three actions at build time (`action` in `fidelity.tsv`):

- **copied**: max |dP_donor + dP_acceptor − score| ≤ 1e-6. The score keeps its source text.
  29 of 50 cells. A separate sample check (re-scoring a sample of rows with `score_variants.py`)
  flags the 2 copied SpliceTransformer cells on OpenSplice: their stored scores ran with TF32
  (base 90.6 % / LORIS 95.4 % of sampled rows within 2e-3, max 0.10). The other 27 copied cells
  (OpenSplice 5, Vex-seq 8, FAS 8, MaPSy 6) match within 1.8e-3 on every sampled row (per-site
  ρ ≥ 0.9999).
- **replaced**: otherwise, if the heatmap metric recomputed with score := dP_donor + dP_acceptor is
  within 0.01 of the figure's value. The score becomes the per-site sum (for a re-scored SpliceAI
  cell, its member columns are replaced too). 21 cells, listed below.
- **versioned**: otherwise. The table keeps the old score and leaves the cell's per-site columns
  empty. The new score, per-site columns and members go to `predictions/<benchmark>.v2.tsv.gz`
  (`predictions/opensplice.v2.tsv.gz`, `predictions/vexseq.v2.tsv.gz`, `predictions/fas.v2.tsv.gz`,
  `predictions/mapsy.v2.tsv.gz`, `predictions/mfass.v2.tsv.gz`), which holds the key column and the
  changed columns, named as in the main table. None in this build.

| replaced cell | rows with \|Δ\| > 1e-6 / > 1e-3 (max \|Δ\|) | heatmap metric: figure → table | why the sources differ |
|---|---|---|---|
| OpenSplice `pangolin.base` | 587,910 / 217 (1.6e-3) | ρ_all 0.653062 → 0.652976 | figure: the official Pangolin code (stored bundle, 6 decimals, sign flipped); here: csp059, an fp32 port of the same 12 nets with exact REF / ALT |
| OpenSplice `splicebert.base`, `splicebert.loris` | 662, 764 rows, all in GNAO1_e2 (1.9e-4, 3.4e-4) | ρ_all +1.1e-7, −2.0e-7 | the figure's GNAO1_e2 rows (donor fixed) come from a separate re-run; fp16 run-to-run noise |
| MFASS, all 10 arms | 956-27,652 / 2-2,659 (1.1e-3 Pangolin base to 0.32 SpliceTransformer base) | AP −2.0e-5 (Pangolin base) to +1.0e-3 (SpliceTransformer base) | re-scored by `score_variants.py` on GRCh37 for every row; the figure's scores were GRCh38 for 27,642 rows. Every non-SpliceTransformer row that moved > 2e-3 sits where the GRCh37 and GRCh38 input windows differ (355-1,618 rows, depending on the model's reach); on identical windows those arms match within 1.8e-3. SpliceTransformer: also TF32 (below) |
| MaPSy `splicebert.base`, `splicebert.loris` | 4,806, 5,627 / 2, 4 (1.1e-3, 1.2e-3) | AP +1.1e-5, +5.4e-5 | 11 test rows whose site lies outside the variant window were clamped by the old scorer and are now re-centred (they move ≤ 1e-4); every row is within 1.2e-3 |
| MaPSy `sptransformer.base`, `sptransformer.loris` | 5,622, 5,686 / 682, 633 (0.093, 0.060) | AP −3.1e-4, −1.4e-4 | the same 11 re-centred rows (≤ 9.8e-3); strict fp32 here, TF32 in the stored scores |
| Vex-seq `sptransformer.base`, `sptransformer.loris` | 2,024, 2,054 / 322, 240 (0.060, 0.054) | ρ_all −4.8e-3, +1.5e-4 | strict fp32 here; the stored scores ran with TF32, which differs from strict fp32 by up to 0.1 per variant |
| FAS `sptransformer.base`, `sptransformer.loris` | 7,901, 7,906 / 3,159, 1,593 (0.054, 0.026) | ρ_all +2.8e-4, −3.2e-5 | as Vex-seq (TF32 vs strict fp32) |

The OpenSplice Pangolin replacement also moves that arm's per-exon, per-region medians by ≤ 1.8e-3.
These rows are listed in `fidelity.tsv` with `gated = false`.

Missing values are empty fields (only in metadata columns, and in the per-site columns of a
versioned cell; no score is missing). Booleans are `true` / `false`.

### `opensplice.tsv.gz` (GRCh38; 590,104 rows)

| column | description |
|---|---|
| `variant_id` | OpenSplice variant id (`<gene>_e<exon>_<mutation>`) |
| `gene`, `exon_id`, `ensembl_exon_id` | gene symbol; assayed exon (`<gene>_e<n>`, the unit of the per-exon ρ); its Ensembl exon id |
| `chrom`, `pos`, `ref`, `alt`, `strand`, `acceptor_pos`, `donor_pos` | scorer columns (GRCh38): deletions are VCF-anchored (`pos` = the base before the deleted block); sites = `exon_start + 1` / `exon_end + 1` by strand |
| `exon_start`, `exon_end` | assayed exon, 0-based **closed** `[exon_start, exon_end]` |
| `mut_type` | `sub` (SNV) or `∆1nt` / `∆3nt` / `∆6nt` / `∆21nt` |
| `del_len` | deleted length (0 for SNVs) |
| `del_start`, `del_end` | deleted block, 0-based closed (SNVs: the variant base) |
| `dist_to_acceptor`, `dist_to_donor` | `pos` − site, transcript-oriented |
| `region_label` | OpenSplice's location label (`exon` / `upstream_intron` / `downstream_intron`) |
| `delta_psi_pct` | measured ΔΨ (percentage points) |
| `region` | the Methods region of the per-region analyses: `splice_site` (3 exonic + 20 intronic nt at the acceptor, 3 exonic + 6 intronic nt at the donor; any overlapping deletion), else `exonic` / `intronic`. Built with the analysis repo's partition skill, as `compute_performance.py` |
| `snv_class` | exonic-region SNVs: `synonymous` / `missense` / `stop` (stop gain or loss; ANNOVAR refGene `exonicfunc_refgene`), the SNV classes of the per-region analysis; empty otherwise |
| `del_stop_status` | deletions: `stop_gain` (a new stop codon in the shifted frame before the exon end), `kept` (no stop gain: noncoding, or clean CDS without one), `undetermined` (junction codon incomplete in the exon), `other` (partial CDS / ambiguous phase); empty for SNVs. The per-region analysis splits the exonic 1-nt deletions into `stop_gain` and the rest |
| score, per-site columns | see [Score](#score), [Per-site columns](#per-site-columns) |

### `vexseq.tsv.gz` (GRCh38; 2,055 rows)

| column | description |
|---|---|
| `variant_id` | Vex-seq `ID` (`chr_<hg19 pos>_<ref>_<alt>`) |
| `exon_hg19` | assayed exon as `seqnames:start:end` of the Vex-seq table (GRCh37, 1-based inclusive; an identifier) |
| `chrom`, `pos`, `ref`, `alt`, `strand`, `acceptor_pos`, `donor_pos` | scorer columns: the scored GRCh38 record. Sites = the `exon_hg19` ends by strand, shifted by the variant's offset `pos − pos_hg19` |
| `pos_hg19`, `ref_hg19`, `alt_hg19` | the original GRCh37 record |
| `class` | `snv` (1,960 SNVs + the 11 padded MNVs) / `del` / `ins` |
| `region_label` | `exon` / `upstream_intron` / `downstream_intron` |
| `split` | CAGI5 Vex-seq `train` / `test` split (not used by the figures: all rows are pooled) |
| `delta_psi_pct` | measured ΔΨ (percentage points) |
| score, per-site columns | see [Score](#score), [Per-site columns](#per-site-columns) |

### `fas.tsv.gz` (GRCh38 chr10, `+` strand; 7,918 rows)

| column | description |
|---|---|
| `id` | variant name in Baeza-Centurión et al. 2025 (unique) |
| `class` | `substitution` / `deletion` / `insertion` |
| `seq_group`, `n_names_in_group` | first-listed name of the group of names giving the same exon sequence; group size (equivalent names share one sequence and one PSI) |
| `chrom`, `pos`, `ref`, `alt`, `strand`, `acceptor_pos`, `donor_pos` | scorer columns: VCF-style GRCh38 record, strand `+`, the annotated exon-6 sites chr10:89,010,753 (acceptor) and 89,010,815 (donor) |
| `variant_id` | `chr10_<pos>_<ref>_<alt>_hg38` |
| `pos_hg19` | the same record on GRCh37 |
| `sequence` | mutant exon-6 sequence |
| `psi` | measured PSI (%; wild type 49.1) |
| `es`, `standard_error` | DiMSum enrichment score and its standard error |
| score, per-site columns | see [Score](#score), [Per-site columns](#per-site-columns) |

### `mapsy.tsv.gz` (GRCh37 / hg19; 5,698 rows)

Every row of the MaPSy variant table (CAGI5 MaPSy, as in the MMSplice paper repository), the
two flags the figures use, and the scores.

| column | description |
|---|---|
| `variant_key` | `<set>:<chrom>:<pos>:<ref>:<alt>@<exon_start>-<exon_end>` (unique) |
| `set` | `train` (CAGI5 training set, 4,951) / `test` (CAGI5 test single SNVs on shortened exons, 747) |
| `exon_key` | `chrom:exon_start:exon_end:strand` |
| `source_id` | original row id |
| `chrom`, `pos`, `ref`, `alt`, `strand` | scorer columns (GRCh37, plus-strand alleles; transcript strand) |
| `exon_start`, `exon_end` | 1-based inclusive exon (the full exon, also for shortened test oligos) |
| `acceptor_pos`, `donor_pos` | scorer columns: 1-based exon-boundary site positions (`exon_start` / `exon_end` by strand) |
| `dist_to_acceptor`, `dist_to_donor` | transcript-oriented `pos − site` |
| `region` | `exon` / `downstream_intron` |
| `exon_len`, `exon_shortened`, `oligo_layout`, `coord_source` | exon length; whether the oligo carries only part of the exon; oligo layout; which exon coordinates rebuilt the oligo (`file` / `id`) |
| `log2_vivo_ratio`, `log2_vitro_ratio` | measured log2[(ALT spliced / ALT input) / (REF spliced / REF input)], in vivo (HEK293T minigene) and in vitro (HeLa nuclear extract); ±inf kept |
| `esm`, `esm_direction` | exonic splicing mutation flag (`1` / `0`); `lower` / `higher` / `none` |
| `vivo_{ref,alt}_{spliced,input}`, `vitro_{ref,alt}_{spliced,input}` | raw read counts |
| `fig2d_ed7_set` | the evaluation set of the heatmap and PR curves (the column name keeps its build-time panel names): `set == train` and both sites within 499 nt (4,951 rows) |
| `esm_consistent` | the positive class: `esm == 1` and the in vivo and in vitro log ratios have the same sign (440 positives in the 4,951-row set) |
| score, per-site columns | see [Score](#score), [Per-site columns](#per-site-columns) |

The 8 count columns are `vivo_ref_spliced`, `vivo_alt_spliced`, `vivo_ref_input`, `vivo_alt_input`,
`vitro_ref_spliced`, `vitro_alt_spliced`, `vitro_ref_input` and `vitro_alt_input`.

### `mfass.tsv.gz` (GRCh37 / hg19; 27,733 SNVs)

MFASS is native hg19 and every row is given on GRCh37, including the 91 csp043 rows: 90 rows in 6
exons whose hg19 → hg38 liftover is inverted, plus 1 row (`ENSE00001384956_001`) where GRCh38
carries the alt. Only GRCh37 fits these rows. Every shipped arm is the `variant_effect/score_variants.py`
re-score on GRCh37 for all 27,733 rows (replaced cells, above). The figure's own scores were GRCh38 for
the 27,642 other rows, at the same exon sites (same transcript-sense distances, checked); its Pangolin
base read the official bundle, which ran on GRCh37 for every row.

| column | description |
|---|---|
| `variant_id` | MFASS refined-table `id` (`<Ensembl exon id>_<index>`) |
| `exon_id` | assayed exon (Ensembl exon id) |
| `chrom`, `pos`, `ref`, `alt`, `strand`, `acceptor_pos`, `donor_pos` | scorer columns: GRCh37 record (`snp_position`, `ref_allele` / `alt_allele` on the plus strand), transcript strand; sites from the hg19 construct geometry (`[intron1_len][exon_len][intron2_len]` from `start`, `build_full_inputs.hg19_geometry`) |
| `delta_psi_pct` | measured ΔΨ (percentage points) |
| `sdv` | splice-disrupting variant: `delta_psi_pct ≤ −50` (1,050) |
| `mfass_label` | MFASS location label (`exon` / `upstr_intron` / `downstr_intron`) |
| score, per-site columns | see [Score](#score), [Per-site columns](#per-site-columns) |

### `controls.<benchmark>.tsv.gz` (`controls.opensplice.tsv.gz`, `controls.vexseq.tsv.gz`, `controls.fas.tsv.gz`, `controls.mapsy.tsv.gz`, `controls.mfass.tsv.gz`)

Exact-site predictions of the three SpliceAI training controls. Same rows, order and first column
(key) as `<benchmark>.tsv.gz` (`variant_id` for OpenSplice, Vex-seq, MFASS; `variant_key` for MaPSy;
`id` for FAS). Score = exact-site ΔP as in the main tables; values are the source text.

| column | description |
|---|---|
| `spliceai.mrna_ft` | SpliceAI fine-tuned on GTEx mRNA genes of chr3, 5, 7, 9 (window count matched to the lncRNA arm; analysis handle `spliceai.novmrnaFT`); 5-member ensemble (member mean) |
| `spliceai.lncrna_ft` | SpliceAI fine-tuned on GENCODE lncRNA genes of the same chromosomes (`spliceai.novlncFT`); 5-member ensemble |
| `spliceai.joint` | SpliceAI-10k trained from scratch on mRNA + lncRNA genes (`joint-base`); 5-seed ensemble |
| `spliceai.mrna_ft.dP_donor`, `spliceai.mrna_ft.dP_acceptor`, `spliceai.lncrna_ft.dP_donor`, `spliceai.lncrna_ft.dP_acceptor`, `spliceai.joint.dP_donor`, `spliceai.joint.dP_acceptor` | per-site ΔP (member-mean ALT − member-mean REF at the donor / acceptor); donor + acceptor = the ensemble (≤ 1.2e-7, float32 text of the member files) |
| `spliceai.mrna_ft.m1`, `spliceai.mrna_ft.m2`, `spliceai.mrna_ft.m3`, `spliceai.mrna_ft.m4`, `spliceai.mrna_ft.m5`, `spliceai.lncrna_ft.m1`, `spliceai.lncrna_ft.m2`, `spliceai.lncrna_ft.m3`, `spliceai.lncrna_ft.m4`, `spliceai.lncrna_ft.m5` | member scores (member *k* initialised from published SpliceAI m*k*) |
| `spliceai.joint.s0`, `spliceai.joint.s1`, `spliceai.joint.s2`, `spliceai.joint.s3`, `spliceai.joint.s4` | member scores (training seeds) |

Build: that of `<benchmark>.tsv.gz`, except MFASS: GRCh38 scores for 27,642 rows and GRCh37 for the
91 rows GRCh38 excludes (the analysis's split; the 10 arms of `mfass.tsv.gz` were re-scored on
GRCh37 for every row, the controls were not). Ensembles where the analysis read an ensemble file:
that file; MFASS / Vex-seq csp043 rows: member mean of the score; FAS: Σ_site (member-mean ALT −
member-mean REF).

### `<benchmark>.refalt.tsv.gz` (`opensplice.refalt.tsv.gz`, `vexseq.refalt.tsv.gz`, `fas.refalt.tsv.gz`, `mapsy.refalt.tsv.gz`, `mfass.refalt.tsv.gz`)

Member-mean probability of the donor / acceptor class at the exon's annotated donor / acceptor site,
on the REF and on the ALT sequence, for the 10 arms of `<benchmark>.tsv.gz`: the inputs of the
per-site ΔP columns (`<arm>.dP_donor` = `<arm>.donor_alt` − `<arm>.donor_ref`, exactly) and of the
logit-scale scores. Same rows, order and key as `<benchmark>.tsv.gz`. When a deletion removes the
annotated base, ALT = 0 (the exact-site rule). Columns, 4 per arm:

- `spliceai.base.donor_ref`, `spliceai.base.donor_alt`, `spliceai.base.acceptor_ref`, `spliceai.base.acceptor_alt`
- `spliceai.loris.donor_ref`, `spliceai.loris.donor_alt`, `spliceai.loris.acceptor_ref`, `spliceai.loris.acceptor_alt`
- `pangolin.base.donor_ref`, `pangolin.base.donor_alt`, `pangolin.base.acceptor_ref`, `pangolin.base.acceptor_alt`
- `pangolin.loris.donor_ref`, `pangolin.loris.donor_alt`, `pangolin.loris.acceptor_ref`, `pangolin.loris.acceptor_alt`
- `alphagenome.base.donor_ref`, `alphagenome.base.donor_alt`, `alphagenome.base.acceptor_ref`, `alphagenome.base.acceptor_alt`
- `alphagenome.loris.donor_ref`, `alphagenome.loris.donor_alt`, `alphagenome.loris.acceptor_ref`, `alphagenome.loris.acceptor_alt`
- `splicebert.base.donor_ref`, `splicebert.base.donor_alt`, `splicebert.base.acceptor_ref`, `splicebert.base.acceptor_alt`
- `splicebert.loris.donor_ref`, `splicebert.loris.donor_alt`, `splicebert.loris.acceptor_ref`, `splicebert.loris.acceptor_alt`
- `sptransformer.base.donor_ref`, `sptransformer.base.donor_alt`, `sptransformer.base.acceptor_ref`, `sptransformer.base.acceptor_alt`
- `sptransformer.loris.donor_ref`, `sptransformer.loris.donor_alt`, `sptransformer.loris.acceptor_ref`, `sptransformer.loris.acceptor_alt`

### Re-scoring

`variant_effect/score_variants.py` (code repository) re-scores any of these tables from its scorer
columns (`chrom`, `pos`, `ref`, `alt`, `strand`, `acceptor_pos`, `donor_pos`; the key = the first
column) for one model arm per call, and writes the predictions to a separate file: key, `score`,
`dP_donor`, `dP_acceptor`, the member-mean REF / ALT probability at each site (`donor_ref`,
`donor_alt`, `acceptor_ref`, `acceptor_alt`) and `score.<member>`. `variant_effect/run_scores.sh`
holds the call of every benchmark × arm (genome build, SpliceBERT window geometry, weights):

```
bash variant_effect/run_scores.sh mapsy all                # every arm -> runs/score_variants/mapsy/<column>.tsv.gz
bash variant_effect/run_scores.sh opensplice spliceai.loris --keys keys.txt   # a subset of rows (one key per line)
```

The base arms need the converted base weights (`$BASE_WEIGHTS`) and, for Pangolin, the Pangolin
repository (`$PANGOLIN_ROOT`); `variant_effect/README.md` (Weights) lists how to build each file.
It uses each model's own window geometry and the exact-site rule above. A site outside a model's
variant-centred output window is scored in a window centred on the site, and fp32 models run
without TF32. Re-scoring on another GPU moves fp16 scores by up to about 1e-3 per variant
(`variant_effect/README.md`).

When the release is rebuilt, re-scored cells placed in `runs/score_variants/<benchmark>/<column>.tsv.gz`
(code repository, git-ignored) take the place of the per-site sources for those cells, under the
same copied / replaced / versioned rule.

## `accuracy/`

Donor and acceptor prediction of SpliceAI (`spliceai.base`, the 5 published models) and
SpliceAI-LORIS (`spliceai.lncrna`, its 5 members) on the chromosomes held out from fine-tuning (1,
3, 5, 7, 9; paralog-free genes). Test sets: `mrna` = the SpliceAI GTEx annotation (79,949,996
positions; 22,003 donors, 22,345 acceptors), `lncrna` = GENCODE v50lift37 multi-exon lncRNA
transcripts (327,899,999 positions; 37,035 donors, 37,885 acceptors). Every labelled position of
every 5,000-nt window is scored; every non-site position is a negative. The ensemble is the mean of
the member probabilities. Files: `<model>.<testset>.metrics.tsv` and `<model>.<testset>.pr_curve.tsv`,
`<model>` = `spliceai.base` / `spliceai.lncrna` (the handle used inside the files; `spliceai.lncrna`
= SpliceAI-LORIS). Copied verbatim from the analysis outputs (sha256).

`*.metrics.tsv` (24 rows: 6 models x 2 classes x 2 metrics):

| column | description |
|---|---|
| `model` | `<handle>.<member>`: members `m1`-`m5`, ensemble `ens` |
| `arm` | analysis arm key: `base` (SpliceAI) / `lncrna` (SpliceAI-LORIS) |
| `testset` | `mrna` / `lncrna` |
| `member` | `m1`-`m5` or `ens` |
| `class` | `donor` / `acceptor` |
| `metric` | `auprc` = average precision (`sklearn.metrics.average_precision_score`, exact); `top1L` = precision among the top k positions, k = number of annotated sites of the class |
| `value` | the metric |
| `n_total`, `n_pos` | positions scored, annotated sites of the class |

`*.pr_curve.tsv` (ensemble only): `model`, `arm`, `testset`, `class` as above; `recall`, `precision`
= the precision-recall curve at the recall-increase points, step-sampled to about 1,000 recall
values (draw with `steps-pre`).

The per-member probabilities these tables are computed from (about 25 GB) are not deposited;
`splice_site_accuracy/` (code repository) regenerates them from the GRCh37 genome, the two test
sets, the published SpliceAI and the SpliceAI-LORIS weights.

## `periodicity/opensplice_del1_s3nt.tsv.gz` (32,155 rows)

Every OpenSplice 1-nt deletion whose deleted base lies in the score window (transcript offsets
[3, L − 3)) of a scored exon (the 544 exons ≥ 36 nt without N), whose mutant exon is still ≥ 36 nt,
and whose `region_label` is `exon`. Scores are whole-exon S_3nt (Methods, "Nucleotide composition and
3-nt periodicity") of the sense-strand GRCh38 exon sequence, and of the mutant exon after deleting the
base; `excess` = S_3nt minus its exact permutation expectation, the normalized score of
`exons/periodicity_matched.tsv`. The plotted statistic is Spearman's ρ(`d_excess`, effect) per exon
with ≥ 5 deletions (533 exons). The source table is copied as text; rows are in the compute's seeded
sample order.

| column | description |
|---|---|
| `variant_id` | OpenSplice variant id (= `predictions/opensplice.tsv.gz` `variant_id`) |
| `exon_key` | OpenSplice exon (= `exon_id` there) |
| `group` | `del1` (every 1-nt deletion, any frame class) |
| `del_len` | 1 |
| `offset` | transcript offset (0-based, from the exon's 5′ end) of the deleted base |
| `score_wt`, `score_mut` | raw S_3nt of the WT and mutant exon |
| `expected_wt`, `expected_mut` | its exact permutation expectation |
| `excess_wt`, `excess_mut` | `score − expected` (normalized score) |
| `d_excess` | `excess_mut − excess_wt` |
| `delta_psi_pct` | measured ΔΨ (percentage points) = `opensplice.tsv.gz` `delta_psi_pct` |
| `spliceai`, `loris` | SpliceAI / SpliceAI-LORIS exact-site ΔP, inclusion-oriented, ALT − REF (= `opensplice.tsv.gz` `spliceai.base` / `spliceai.loris`; checked, max abs. diff 0) |

## `lcl/`

Rare variants (1-4 carriers) in 427 lymphoblastoid cell lines (ENCODE total RNA-seq + 1000 Genomes
genotypes), paired with candidate splice sites within 50 nt (Methods "Construction of the
rare-variant dataset"). `lcl427_benchmark.tsv.gz` holds the rows of the two precision-recall tasks,
taken from the manuscript's Supplementary Data table `lcl427_splice_benchmark.tsv.gz` (219,445 pairs;
text copied, source row order), plus two task flags and the bootstrap unit:

- gain task (`in_gain_task`): `ascertainable_gain` and (`label = gain`, or `label = null` and
  `testable`): 2,760 gain + 124,185 unchanged pairs;
- loss task (`in_loss_task`): `ascertainable_loss` and (`label = loss`, or `label = null` and
  `testable`): 5,723 loss + 57,817 unchanged pairs. Its unchanged pairs of a site type are the
  null-rank reference sets (28,502 acceptor and 29,315 donor pairs);
- `rid`: the (variant, gene strand) record, the unit of the paired bootstrap (rows sharing a `rid`
  are resampled together). `rid` < 396,627 = the testable variant records of the scoring input; each
  bootstrap resample draws 396,627 records with replacement, also records without a row in this
  table, so that number (not a column) is needed to reproduce the confidence intervals and P values.

No pair is in both tasks (190,485 rows). Scores: gains rank by `<model>_delta`, losses by
`−<model>_delta` (`<model>` = `loris` for SpliceAI-LORIS, `spliceai` for SpliceAI; ensemble site
probability at the candidate site, REF / ALT / ALT − REF). Column dictionary:
`lcl427_benchmark.columns.tsv` (`column`, `type`, `description`; the source dictionary + the task
flags and `rid`). Booleans are `true` / `false`; missing values `NA`.

`lcl427_rnaseq_accessions.csv` = the manuscript's RNA-seq accession table (427 rows): `Cell line` (ENCODE biosample),
`1000 Genomes sample` (the cell line with `NA` in place of `GM`), `ENCODE experiment` (total RNA-seq
dataset accession), `FASTQ R1`, `FASTQ R2` (file accessions of the paired-end reads); accessions
resolve at https://www.encodeproject.org/.

## Fidelity

Each folder's `fidelity.tsv` (`predictions/fidelity.tsv`, `shuffle/fidelity.tsv`,
`accuracy/fidelity.tsv`, `lcl/fidelity.tsv`, `periodicity/fidelity.tsv`) lists every comparison the
build made (`periodicity/fidelity.tsv` also holds the checks of `deletion_bias/` and
`periodicity/`, which read `predictions/`, `exons/` and the public genome): a number
recomputed from the tables of that folder (re-read as text), directly or by running the released
compute code on them, against the value the figure's plot data (or the manuscript table / text)
holds. Every gated row is within its tolerance (`predictions/`: 1e-9; `ens_member_mean` 1e-12;
`per_site_sum` 1e-6; `genome_ref` 0; other steps: their stated tolerance, usually ≤ 1e-9 or the
rounding of the recorded value). Rows with `gated = false` record known, explained differences
(the replaced cells, and table cells computed from scores that were re-scored for this release);
they are logged, not gated.

| column | description |
|---|---|
| `benchmark` | benchmark (`opensplice` / `vexseq` / `fas` / `mapsy` / `mfass`), or the build step for the other comparisons |
| `check` | check id; ids keep the panel names of the build (see [Panels](#panels)): `fig2d` (the heatmap value, 10 arms per benchmark); `pooled_metrics` / `compute_exact` / `compute` / `st1_corrected` (the compute tables behind it); `ed8`, `fig2e`, `fig2f` (OpenSplice per-exon medians and per-exon ρ); `points` / `ed6_points` (Vex-seq / FAS scatter points), `ed7_curve` (MaPSy PR curves); `csp059_members` (FAS scores = member-mean Σ(ALT − REF)); `ens_member_mean`; `per_site_sum` (dP_donor + dP_acceptor = score); `genome_ref` (rows whose REF differs from the genome); the other steps name the compared table |
| `arm` | analysis handle or model (`spliceai.base.ens`, ...; `-` where not applicable) |
| `column` | release column (or file) compared |
| `action` | `predictions/` main tables: the cell's `copied` / `replaced` / `versioned` ([above](#copied-replaced-versioned)); other steps: `copied` / `computed`; `-` where not applicable |
| `metric` | what was compared |
| `n` | rows (or exons) entering the metric |
| `ours`, `figure`, `abs_diff`, `tolerance` | recomputed value, recorded value, absolute difference, allowed difference |
| `gated` | `true`: the build fails beyond `tolerance`; `false`: logged only |
| `metric_before`, `metric_after` | `fig2d` rows: the heatmap metric of the source score and of the per-site sum (or re-scored cell); empty on other rows |
| `source_csv` | the recorded file, relative to its repository |

## Provenance

Repositories: `cisplice` = the analysis repository, `cisplice-manuscript` = the figure repository
(both read-only for this build).

| file | source |
|---|---|
| `exons/shuffle_mrna.manifest.tsv` | `cisplice/analysis/shuffle-test/canonical-cohort/csh017.stopfree_plain_p3nt/manifest.margin3.plain.tsv` (verbatim; = `csh019.stopfree_plain_p3nt_exact/manifest.margin3.plain.tsv`) |
| `exons/shuffle_lncrna.manifest.tsv` | `cisplice-manuscript/figures/supp_lncRNA-shuffle-control/data/cohort/manifest.margin3.plain.tsv` (verbatim); CPC2-free subset = `cpc2free.exons.tsv` there (checked) |
| `exons/periodicity_matched.*` | `cisplice-manuscript/figures/fig1_pwm/data/compute/periodicity.exon_matched.whole.parquet` (`compute_periodicity_exon_match.py --whole`), checked against the plot data `data/pwm_periodicity.exon_matched.violin.overlay.es.whole/{scores,summary}.csv` |
| `shuffle/perms.tsv.gz` | `cisplice/analysis/shuffle-test/canonical-cohort/csh017.stopfree_plain_p3nt/perms.tsv.gz` (verbatim; = csh019's) |
| `predictions/opensplice.tsv.gz` | metadata: `cisplice/analysis/spliceai-pangolin_FT/csp049.exact_site_readout/inputs/opensplice.refined.GRCh38.csp052.tsv` (GNAO1_e2 donor fixed; `exact_inputs.REFINED`); `region` from `.../figures_exact/caches/del_inputs/opensplice.mpra.partitioned.parquet` + `cisplice/.claude/skills/cisplice_partition_variants`; `snv_class` from `cisplice/data/benchmark-MPRA/analysis/protein-level-change/opensplice.protein_impact.tsv`; `del_stop_status` from `caches/del_inputs/deletion_frame.parquet` + `caches/stop_gain/stop_gain.tsv`. Scores: SpliceAI / Pangolin arms and SpliceAI members `caches/{snv,del_inputs}/predictions.parquet` (`exact_inputs.PRED`), AG / SpT / SpliceBERT `caches/lab/<handle>.tsv` (`exact_inputs.LAB_TSV`). Checked against `cisplice-manuscript/figures/fig2_opensplice_performance/data/compute.exact/{pooled,region_class}.metrics.tsv`, `figures/fig2_exon_gain_and_bias/data/compute.exact/spliceai.per_exon.tsv` and the per-exon plot data |
| `predictions/vexseq.tsv.gz`, `predictions/mfass.tsv.gz` | metadata: `cisplice-data/data/benchmark-MPRA/{vexseq,mfass}.refined.GRCh38.tsv` (MFASS GRCh37 sites: `cisplice-manuscript/figures/fig2_mfass_vexseq_mapsy/build_full_inputs.py` `hg19_geometry`; + the csp043 full-set rows `cisplice-manuscript/figures/fig2_mfass_vexseq_mapsy/data/scores/full_set/excluded_variants.tsv`). Scores (copied cells; re-scored: Vex-seq SpliceTransformer, every MFASS arm): the csp052 small-set caches `cisplice/analysis/spliceai-pangolin_FT/csp049.exact_site_readout/figures_exact/caches/small/` (`pbv/results/<ds>/predictions/predictions.parquet`, `rescored{,_del}/`, `splicebert/`, `vexseq_del/preds/`, `full_set/<ds>/preds/`; `exact_inputs.*_SMALL`), and the csp059 Vex-seq Pangolin base re-score `cisplice-manuscript/figures/supp_logit_scale/data/prob/scores/vexseq.pangolin.base.ens12.tsv`. Checked against `figures/fig2_mfass_vexseq_mapsy/data/compute.exact/{vexseq_full.corr,vexseq_full.points,mfass_full.auprc}.tsv` and `figures/supp_logit_scale/data/st1_corrected/heatmap.csv` |
| `predictions/mapsy.tsv.gz` | metadata: `cisplice/data/MaPSy/mapsy.hg19.tsv`. Scores (copied cells; SpliceTransformer and SpliceBERT re-scored): `caches/small/mapsy/{preds,members}/`, `caches/small/splicebert/preds_lab/ens/mapsy/` (`exact_inputs.MAPSY_PREDS` / `MAPSY_MEMBERS` / `SPLICEBERT_MAPSY_SMALL`; Pangolin base = `pangolin.published.ens`, the official v2 nets). Checked against `figures/fig2_mfass_vexseq_mapsy/data/compute.exact/mapsy_train.auprc.tsv` and `extended_ft_pairs/data/mapsy_pr.exact/curves.csv` |
| `predictions/fas.tsv.gz` | metadata: `cisplice-data/data/DANGO/fas_indel.GRCh38.tsv`. Scores (copied cells; SpliceTransformer re-scored): `cisplice-manuscript/figures/fig2_fas_sub-ins-del/data/compute/scores.tsv.gz` (`compute_fas.py`, the member-mean Σ(ALT − REF) of the csp059 member files `figures/supp_logit_scale/csp059.refalt_exact/scores/fas/preds/`, `exact_inputs.FAS_PREDS`; re-checked). Checked against `fig2_fas_sub-ins-del/data/compute/rho_by_class.tsv` and `fig2_mfass_vexseq_mapsy/extended_ft_pairs/data/fas_scatter.v2.exact/points.csv` |
| `predictions/*` (per-site columns, replaced cells) | the exact-site REF / ALT member files of `cisplice-manuscript/figures/supp_logit_scale/sources.py` (`SOURCES[(benchmark, handle)]`; member mean per site with its `compute_logit.load_sites`): csp049 `cisplice/analysis/spliceai-pangolin_FT/csp049.exact_site_readout/scores/<set>/exact[.csp052]/preds/` (+ `figures_exact/caches/lab/` for OpenSplice AG / SpT), csp059 `cisplice-manuscript/figures/supp_logit_scale/csp059.refalt_exact/scores/<set>/preds/` (Pangolin base on OpenSplice / Vex-seq, SpliceBERT on OpenSplice, every arm on FAS) and, for MaPSy Pangolin base, `cisplice/analysis/mapsy_benchmark/pangolin_matched/raw/`. The replaced OpenSplice Pangolin base and SpliceBERT cells are these csp059 files; the official bundle the figure read for OpenSplice Pangolin base was `caches/{snv,del_inputs}/predictions.parquet` |
| `predictions/*` (the 18 re-scored cells: MFASS all 10 arms, MaPSy SpliceTransformer / SpliceBERT, Vex-seq / FAS SpliceTransformer) | `variant_effect/score_variants.py` of this code repository, run by `variant_effect/run_scores.sh` on lab0 (GPU; SpliceTransformer strict fp32) with each table's scorer columns as input; outputs `runs/score_variants/<benchmark>/<column>.tsv.gz` (not deposited). Code: `variant_effect/score_variants.py` and `variant_effect/run_scores.sh` at commit `a2a2e71` (the run logs record its parent `1e66049`: the files were not yet committed, and are byte-identical to `a2a2e71`). Each run's log records the command line and host. The figure's MFASS Pangolin base was the official bundle `tsplice/benchmarks/mfass/predictions/pangolin_v2_prob.12single_ensembles.wide.tsv.gz` (`inference_build=GRCh37`) |
| `predictions/*` (all) | heatmap values: `cisplice-manuscript/figures/fig2_mfass_vexseq_mapsy/extended_ft_pairs/data/ft_pairs_heatmap_best.exact/heatmap.csv` |
| `shuffle/scores.mrna.tsv.gz` | csh019 `cisplice/analysis/shuffle-test/canonical-cohort/csh019.stopfree_plain_p3nt_exact/m3.<group>/tracks/shuffle_scores.parquet`, the `member` rows of each model: `m3.spliceai_series` (SpliceAI, Pangolin base + LORIS), `m3.alphagenome_S16384`, `m3.alphagenome_ft_S16384`, `m3.splicebert`, `m3.sptransformer`, `m3.sptransformer_fullft` |
| `shuffle/scores.mrna_controls.tsv.gz` | `spliceai.mrna_ft`, `spliceai.lncrna_ft`: csp060 `cisplice/analysis/spliceai_newpc_ft/csp060.spliceai_novel_mrna_lncrna_FT/rigorous_test/shuffle/tracks/shuffle_scores.parquet` (same manifest, orders and exact-site readout as csh019); `spliceai.joint`: csh019 `m3.joint_base` |
| `shuffle/scores.lncrna.tsv.gz` | csh020 `cisplice-manuscript/figures/supp_lncRNA-shuffle-control/data/scores/csh020.shuffle_p3nt_exact/m3.<model>/tracks/shuffle_scores.parquet` |
| `shuffle/scores.margin_sweep.tsv.gz`, `exons/margin_sweep/*` | csh021 `cisplice-manuscript/figures/supp_margin_sweep/data/scores/csh021/<cohort>/margin<M>/` (`manifest.margin<M>.plain.tsv` verbatim, built by `supp_margin_sweep/build_inputs.py`; scores `m<M>.spliceai_base/tracks/shuffle_scores.parquet`, mRNA with per-margin stop-free orders, lncRNA unconstrained) |
| `predictions/controls.*` | `spliceai.mrna_ft` / `spliceai.lncrna_ft`: csp060 `cisplice/analysis/spliceai_newpc_ft/csp060.spliceai_novel_mrna_lncrna_FT/rigorous_test/` `mpra-eval/eval_{opensplice_snv,opensplice_del,mfass}/preds/` and `scores/{mfass_g37,vexseq_snv,vexseq_del,vexseq_g2,mapsy,fas}/preds/`; `spliceai.joint`: `cisplice-manuscript/figures/extended_fig_training_arms/data/scores/{opensplice_exact,small_exact}/` (csp055) and, for FAS, `cisplice-manuscript/figures/supp_logit_scale/csp059.refalt_exact/scores/fas/preds/` |
| `predictions/*.refalt.tsv.gz` | the re-scored cells: `runs/score_variants/<benchmark>/<arm>.tsv.gz` of the code repository (`variant_effect/score_variants.py`); every other cell: the member files of `cisplice-manuscript/figures/supp_logit_scale/sources.py` `SOURCES` (csp049 / csp052 / csp059 / Pangolin matched), float64 member mean |
| `accuracy/*` | `cisplice-manuscript/figures/fig2_accuracy/data/compute/{base,lncrna}.{mrna,lncrna}.{metrics,pr_curve}.tsv` (verbatim; `compute_accuracy.py` on the csp033 `score_test.sh` scores of `cisplice/analysis/spliceai-pangolin_FT/{init/spliceai_m<k>.init.pt,spliceai.ss-class.FT/lncrna/m<k>/best.pt}`), renamed `<arm>` → `spliceai.<arm>` |
| `periodicity/opensplice_del1_s3nt.tsv.gz` | `cisplice-manuscript/figures/fig2_exon_gain_and_bias/periodicity_variants/all_exons/data/compute.exact.whole/variants.del1.n32155.tsv` (`compute_periodicity_variant.py --group del1 --n-per-group 32155 --top-frac 1.0 --exact --whole`) |
| `lcl/lcl427_benchmark.*` | `cisplice-manuscript/manuscripts/supplementary_data/lcl427_splice_benchmark.{tsv.gz,columns.tsv}` (`figures/fig2_lcl_variants/export_benchmark.py`); `rid` from `figures/fig2_lcl_variants/data/dataset/lcl427_rare.sites.tsv.gz` (+ the 396,627 units: `data/inputs/variants.tsv.gz` `in_p2`) |
| `lcl/lcl427_rnaseq_accessions.csv` | `cisplice-manuscript/manuscripts/supplementary_data/Supplementary_Data_1.xlsx` (rows as CSV) |

## Build

`scripts/release/collect_release.sh` in the code repository rebuilds this folder: one Python step
per file group, in parallel (logs in `logs/`, not deposited), then the released compute code is run
on the result and compared with the figures (`fidelity.tsv`). Every step re-reads what it wrote;
`.tsv.gz` files are written with gzip mtime 0, so a rebuild is byte-identical. The figure plot data
and the analysis outputs the build reads are in the authors' analysis repositories (`cisplice`,
`cisplice-manuscript`), which are not public; their paths above are provenance.

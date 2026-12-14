# 3-nt periodicity

Compute code for the sequence side of the reading-frame analysis: base composition around
splice sites, the codon phase of coding introns, the 3-nt periodicity score of exons
(S_3nt, normalized by its exact shuffle expectation: `excess`), and how OpenSplice 1-nt
deletions change it. The folders mirror the manuscript's figure folders. Inputs are public
(GENCODE GTFs, genomes) and the release `data/`; no model is run.

| script | computes | inputs | panels (v10) |
|---|---|---|---|
| `fig1_pwm/compute_site_pwm.py` | per-position base counts / frequencies (Wilson CIs) around donor and acceptor sites of canonical mRNA (fully coding) and lncRNA introns, per phase for mRNA; site and junction tables | GTF37, GENOME37 | ED3b-d |
| `fig1_pwm/compute_periodicity.py` | `--length 90`: S_3nt of the 90-nt exonic window next to each site, PWMs of exon + intron +-30 nt | GTF37, GENOME37, `compute_site_pwm` outputs | 1e |
| `fig1_pwm/compute_periodicity_exon.py` | `--whole`: S_3nt, shuffle expectation and excess of every internal exon >= 36 nt | GTF37, GENOME37 | 1f, SF4 |
| `fig1_pwm/compute_periodicity_exon_match.py` | `--whole`: mRNA / lncRNA exons matched in number per 10-nt length bin (31,483 each), Mann-Whitney U, Cliff's delta, KS test | the two `compute_periodicity_exon` tables | 1f, SF4 |
| `fig1_pwm/length_score.py` | score vs exon length on the matched exons: decile means + bootstrap CIs, Spearman's rho, length KS test | `data/exons/periodicity_matched.tsv` | SF4 |
| `fig1_codon_phase/compute_junction_phase.py` | `--dataset gencode_v50`: codon phase of every coding junction (Wilson CIs), canonical / constitutive / alternative groups | GTF38 | ED3a |
| `fig2_exon_gain_and_bias/compute_per_exon.py` | per-exon Spearman rho of base and LORIS scores with measured dPSI (SNVs by region; `all_variants`) | `data/predictions/opensplice.tsv.gz` | 2e |
| `fig2_exon_gain_and_bias/scatter_wilcoxon.py` | Fig. 2e points, winner counts, paired Wilcoxon of rho_LORIS vs rho_base | `compute_per_exon` output | 2e |
| `fig2_exon_gain_and_bias/compute_periodicity_exon.py` | `--whole`: excess of the OpenSplice exons (GRCh38) | GENOME38, `data/predictions/opensplice.tsv.gz` | 2g |
| `fig2_exon_gain_and_bias/compute_periodicity_variant.py` | `--group del1 --top-frac 1.0 --whole`: per 1-nt deletion, excess of the mutant exon - WT (`d_excess`) with dPSI and SpliceAI / SpliceAI-LORIS dP | GENOME38, the exon table above, `data/predictions/opensplice.tsv.gz` | 2g |
| `fig2_exon_gain_and_bias/exon_rho.py` | per-exon rho(d_excess, effect) for measured / SpliceAI / LORIS, bootstrap CIs of the medians, Wilcoxon tests, model-vs-measured pairs | `data/periodicity/opensplice_del1_s3nt.tsv.gz` (or the variant table above) | 2g |
| `fasta_to_h5.py` | genome FASTA -> the integer-encoded HDF5 the scripts read (`--genome`) | GENCODE primary-assembly FASTA | |
| `run_all.sh` | all of the above in 3 waves (about 8 min; the GTF / genome scans dominate) | | |

Public inputs (set as env for `run_all.sh`):

- `GTF37` = `gencode.v50lift37.annotation.gtf.gz`, `GTF38` = `gencode.v50.primary_assembly.annotation.gtf.gz` (GENCODE release 50).
- `GENOME37` / `GENOME38` = `GRCh37.primary_assembly.genome.fa.gz` / `GRCh38.primary_assembly.genome.fa.gz` (GENCODE),
  converted with `python periodicity/fasta_to_h5.py <fa.gz> <out.h5>` (one uint8 array per
  sequence, N/A/C/G/T = 0..4; byte-equal to the arrays the figures used, checked on chr21 / chrY).

Outputs (default `runs/periodicity/`): `fig1_pwm/compute/` (`<biotype>.{sites,junctions}.parquet`,
`<biotype>.pwm.tsv`, `<biotype>.periodicity.w90*`, `<biotype>.periodicity.exon.whole.parquet`,
`periodicity.exon_matched.whole.{parquet,tsv,_len.tsv}`), `fig1_pwm/length_score/`,
`fig1_codon_phase/compute/gencode_v50.{junctions.parquet,phase_counts.tsv}`,
`fig2_exon_gain_and_bias/{compute.exact,compute.exact.whole,variants.exact.whole,scatter_spliceai_eps0,exon_rho}/`;
one log per job in `logs/` and each script's own log beside its outputs.

Differences from the figure folders: the GTF / genome paths are CLI args; the OpenSplice inputs
come from the release tables (`variant_effect/metrics/exact_inputs.py --data-dir`). The release
carries the deletion stop-gain status but not the full coding frame class or the ANNOVAR SNV
classes, so `compute_periodicity_variant.py` rejects the groups that need them (`del1_fs`,
`del3_inframe`, `missense`, `synonymous`, `stop_snv`; not in v10 panels). The plot-data columns that
need the per-exon WT PSI / WT site probability (Fig. 2g `points.csv` log2 columns, pooled
`stats.csv`) are not computed; the panel's per-exon statistics do not use them.
`compute_junction_phase.py --dataset spliceai_gtex` needs the SpliceAI / GTEx junction tables
(`--junc-dir`; not released, not in v10 panels). `scripts/release/check_compute_opensplice.py
--group periodicity` compares every output with the stored figure compute outputs and plot data.

Usage: `GENOME37=... GENOME38=... GTF37=... GTF38=... bash periodicity/run_all.sh`

`MANIFEST.tsv` lists source and sha256 of each copied file; `PATCHES.md` has the diffs.

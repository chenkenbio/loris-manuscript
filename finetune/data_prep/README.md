# Data preparation: splice-site BEDs and genome HDF5s

Every fine-tuning run reads its labels on the fly from a tabix-indexed splice-site BED
(`chrom start end gene_name donor/acceptor strand paralog`, one 1-nt row per site; donor
= last exonic base, acceptor = first exonic base) and its sequence from an integer-coded
genome HDF5 (`loris_core.datasets.splice_bed.SpliceSiteBedDataset`). This folder holds the
scripts that built those files. The BEDs and genomes themselves are not bundled.

Scripts here are verbatim copies (see `../MANIFEST.tsv`). Two more builders are in the
vendored package and are not duplicated here:

- `loris_core/datasets/build_splice_bed.py`: GENCODE GTF to splice-site BED (GRCh38 sets).
- `loris_core/datasets/encode_genome.py`: FASTA to genome HDF5.

| File | Origin | Role |
|---|---|---|
| `convert_gencode_lncRNA_to_spliceai.py` | `cisplice-data/data/spliceai-data/lncrna_scripts/` | GENCODE GTF to 8-column SpliceAI table (GRCh37 lncRNA) |
| `spliceai_dataset_to_bed.py` | `tsplice/scripts/` | 8-column table to splice-site BED (bgzip + tabix) |
| `liftover_dataset.py` | `tsplice/scripts/` | 8-column table, GRCh37 to GRCh38 by liftOver (GTEx validation set) |
| `filter_spliceai_table_chroms.py` | `cisplice-data/data/spliceai-data/lncrna_scripts/` | drop table rows on contigs missing from the genome HDF5 |
| `logs/*.log` | beside the outputs | the only records of the build parameters (absolute paths as recorded); run records, not distributed: the commands they record are quoted below |

The 8-column format is `gene paralog chrom strand tx_start tx_end jn_starts jn_ends`
(SpliceAI's `create_datafile.py` layout).

**Reproduction check (2026-11-23).** Every command below was re-run into a scratch
folder. Each output was byte-identical (md5) to the file used for training: tables, audit
and summary TSVs, all BEDs, and both genome HDF5s on chr21. The BED md5s also match those
recorded at training time (`supplementary_materials/{spliceai-ft,alphagenome-ft}/finetuning/training_config.json`).
Environment: Python 3.12, pysam 0.23.1, polars 1.32.3 (`liftover_dataset.py` also needs
`pyliftover`).

## BED -> arm

| BED | Build | Used by |
|---|---|---|
| `gencode_v50lift37_lncrna_dataset.GRCh37.bed.gz` | GRCh37 | SpliceAI-LORIS, Pangolin-LORIS, SpliceBERT-LORIS (train + val); joint training (lncRNA half); csp060 lncRNA-FT control (chr3/5/7/9 and chr1 subsets) |
| `gtex_dataset.GRCh37.bed.gz` | GRCh37 | joint training (mRNA half); csp060 mRNA-FT control (chr3/5/7/9 and chr1 subsets) |
| `hg38/gencode_v50_lncrna_dataset.GRCh38.bed.gz` | GRCh38 | AlphaGenome-LORIS, SpliceTransformer-LORIS (train + first validation arm) |
| `hg38/gtex_primary_dataset.GRCh38.bed.gz` | GRCh38 | AlphaGenome-LORIS, SpliceTransformer-LORIS (second, validation-only arm, `--val-bed`) |
| `hg38/gencode_v50_allgene_dataset.GRCh38.bed.gz` | GRCh38 | input to the AlphaGenome off-target label mask (`finetune/alphagenome/build_offtarget_mask.py`) |

The csp060 matched-control subsets (`{gtex,lncrna}.chr3579.GRCh37.bed.gz`,
`{gtex,lncrna}.chr1.GRCh37.bed.gz`) are cut from the first two BEDs by `make_beds.sh` and
counted by `count_splits.py`. Both scripts are in `finetune/control_matched_ft/`.

Paths below are relative to the working directory recorded in each log (`cwd`). In July
2026 the data folder was `tsplice/data/spliceai-data/`. It now lives at
`cisplice-data/data/spliceai-data/` (`cisplice/data` is a symlink to `cisplice-data/data`).

## 1. GRCh37 lncRNA table and BED (GENCODE v50lift37)

Inputs: `gencode.v50lift37.annotation.gtf.gz`, plus an Ensembl 112 BioMart paralogue
table (`biomart_paralog.ensembl112.may2024.txt.gz`, md5 `d3ff8f8951cabc893e36177874ae703a`).
The table sets `paralog = 1` for genes with a paralogue; those genes are excluded from
evaluation. Settings: all `lncRNA` genes, all transcripts (not basic-only), primary
chromosomes; transcript bounds are seeded from the Ensembl-canonical transcript, then
expanded over pooled junctions.

Command, **reconstructed** from the parameters logged in
`logs/gencode_v50lift37_lncrna_dataset.GRCh37.convert.20260721_214420.log` (source:
`cisplice-data/data/spliceai-data/`; the log has every argument value but not the argv
line):

```bash
cd /data1/Documents/tsplice
python data/spliceai-data/lncrna_scripts/convert_gencode_lncRNA_to_spliceai.py \
    --gtf /home/kenchen/db/gencode/GRCh37/v50lift37/gencode.v50lift37.annotation.gtf.gz \
    --gene-type lncRNA --tx-boundary canonical \
    --paralog-table data/spliceai-data/ensembl/biomart_paralog.ensembl112.may2024.txt.gz \
    --out data/spliceai-data/gencode_v50lift37_lncrna_dataset.GRCh37.txt \
    --annotation-out data/spliceai-data/gencode_v50lift37_lncrna_dataset.GRCh37.audit.tsv \
    --summary-out data/spliceai-data/gencode_v50lift37_lncrna_dataset.GRCh37.summary.tsv
python scripts/spliceai_dataset_to_bed.py data/spliceai-data/gencode_v50lift37_lncrna_dataset.GRCh37.txt
```

The second line is also **reconstructed**, from
`logs/gencode_v50lift37_lncrna_dataset.GRCh37.bed.20260721_214710.log`, which records the
input, the default output and the cwd. The paralogue table now sits at
`data/spliceai-data/ensembl_paralog/` (same md5).

Outputs:
- `gencode_v50lift37_lncrna_dataset.GRCh37.txt`: md5 `7a602b8a392c5a9ff8084889a3b2aab0`,
  30,519 genes (34,505 candidates; 3,986 without splice sites; 31 paralog-flagged).
- `gencode_v50lift37_lncrna_dataset.GRCh37.bed.gz`: md5 `8fe528ae034f0b4aecbf13bc498a298b`,
  254,554 sites (126,091 donors, 128,463 acceptors).

## 2. GRCh37 GTEx (mRNA) BED

Input: `gtex_dataset.GRCh37.txt` (md5 `283a57b9b6eb77089b62e4c72591f5ba`, 18,678 genes).
This is SpliceAI's GTEx-supported training annotation (Jaganathan et al., 2019). It was
ported from an earlier in-house project and is not regenerated in any repo (see the
`liftover_dataset.py` docstring). Its original download record was not found.

Command, **reconstructed**. There is no log. The BED, the canonical-set BED and the script
share an mtime (2026-06-29 21:57), and `convert_format.md` beside the data is the only note.

```bash
cd /data1/Documents/tsplice
python scripts/spliceai_dataset_to_bed.py data/spliceai-data/gtex_dataset.GRCh37.txt
```

Output: `gtex_dataset.GRCh37.bed.gz`, md5 `87f7222a919a03acfa1a7280fe09f7a5`, 556,165
sites (275,319 donors, 280,846 acceptors).

## 3. GRCh38 lncRNA BED (GENCODE v50)

Command **found** (`logs/gencode_v50_lncrna_dataset.GRCh38.build.20261008-031047.log`;
source `cisplice-data/data/spliceai-data/hg38/`; host lab0):

```bash
cd /data1/Documents/cisplice/cisplice
python -m loris_core.datasets.build_splice_bed \
    --gtf /home/kenchen/db/gencode/GRCh38/v50/gencode.v50.annotation.gtf.gz \
    --gene-type lncRNA \
    --paralog-table data/spliceai-data/ensembl_paralog/biomart_paralog.ensembl112.may2024.txt.gz \
    -o data/spliceai-data/hg38/gencode_v50_lncrna_dataset.GRCh38.bed.gz
```

Output: md5 `fafb9afc3d510ca6a1f5c280ef4ab03b`, 258,101 sites over 30,841 genes (127,744
donors, 130,357 acceptors). The log ends with a GT/AG sanity check (donor GT 97.5%,
acceptor AG 99.9%). This BED has an extra 8th column, `gene_type`.

## 4. GRCh38 GTEx validation BED (`gtex_primary`)

This is the GRCh37 GTEx table lifted to GRCh38, filtered to contigs present in the GRCh38
genome HDF5, then converted to a BED. Commands are **reconstructed**: no logs. The
liftOver output mtime (2026-07-01 16:15:57) follows the script's (16:15:36). The filter
and BED steps follow the logged pattern of the sibling SpliceMap build
(`log/filter_splicemap_nc_primary_grch38_*.log`). Chain file: UCSC `hg19ToHg38.over.chain.gz`.

```bash
cd /data1/Documents/tsplice
python scripts/liftover_dataset.py --input data/spliceai-data/gtex_dataset.GRCh37.txt \
    --chain hg19ToHg38.over.chain.gz --genome ~/db/gencode/GRCh38/GRCh38.primary_assembly.genome.fa \
    --out data/spliceai-data/gtex_dataset.GRCh38.txt --qc-dir <qc_dir>
python data/spliceai-data/lncrna_scripts/filter_spliceai_table_chroms.py \
    --table data/spliceai-data/gtex_dataset.GRCh38.txt \
    --genome-h5 ~/db/gencode/GRCh38/GRCh38.primary_assembly.genome.fa.h5 \
    --out data/spliceai-data/gtex_primary_dataset.GRCh38.txt \
    --dropped-out data/spliceai-data/gtex_primary_dataset.GRCh38.dropped_chroms.tsv
python scripts/spliceai_dataset_to_bed.py data/spliceai-data/gtex_primary_dataset.GRCh38.txt
```

Outputs:
- `gtex_dataset.GRCh38.txt`: md5 `a83d238d0fb331209136705736b83f12`, 18,662 of 18,678
  genes lifted.
- `gtex_primary_dataset.GRCh38.txt`: md5 `10cff0c3fe1cfb11ac36e60657d660bc`; 24 rows on
  alt contigs dropped.
- `gtex_primary_dataset.GRCh38.bed.gz`: md5 `3373fcc0b204e9abe8682f7f39e26f6d`, 555,531
  sites (274,996 donors, 280,535 acceptors).

## 5. GRCh38 all-gene BED (AlphaGenome mask input)

Command **found** (`logs/gencode_v50_allgene_dataset.GRCh38.build.20261008-173144.log`):

```bash
cd /data1/Documents/cisplice/cisplice
python -m loris_core.datasets.build_splice_bed \
    --gtf /home/kenchen/db/gencode/GRCh38/v50/gencode.v50.annotation.gtf.gz \
    --paralog-table data/spliceai-data/ensembl_paralog/biomart_paralog.ensembl112.may2024.txt.gz \
    -o data/spliceai-data/hg38/gencode_v50_allgene_dataset.GRCh38.bed.gz
```

Output: md5 `a5ee5398f184012850d7d31d3ee95e68`, 906,376 sites over 54,117 genes, all gene
types. The AlphaGenome arm turns it into its off-target mask (all-gene sites minus lncRNA
sites), which is passed as `--mask-bed`.

## 6. Genome HDF5s

Files: `GRCh37.primary_assembly.genome.fa.h5` (84 contigs, uint8, uncompressed) and
`GRCh38.primary_assembly.genome.fa.h5` (194 contigs, uint8, lzf). One dataset per contig,
codes N/A/C/G/T = 0/1/2/3/4. Both were built before this project (February and May 2025)
with an earlier in-house encoder, and no build log exists.
`loris_core/datasets/encode_genome.py` was written to match their layout. Command,
**reconstructed** (equivalent, not the original):

```bash
python -m loris_core.datasets.encode_genome --fasta GRCh37.primary_assembly.genome.fa \
    -o GRCh37.primary_assembly.genome.fa.h5 --verify 1000
python -m loris_core.datasets.encode_genome --fasta GRCh38.primary_assembly.genome.fa \
    -o GRCh38.primary_assembly.genome.fa.h5 --verify 1000
```

Check: re-encoding chr21 of each FASTA gave arrays identical to the existing HDF5s. The
compression may differ (the encoder defaults to lzf), but reads do not depend on it. The
training launchers copy the genome HDF5 to node-local disk, so run configs record
`/tmp/kenchen-<jobid>/genome.fa.h5`.

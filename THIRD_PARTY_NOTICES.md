# Third-party notices

The code in this repository is covered by `LICENSE` (Copyright (c) 2026 The University of
Chicago; academic research use only), except for the third-party material listed here, which
keeps its own licence.

## Vendored code

| file | origin | licence |
|---|---|---|
| `loris_core/models/sptransformer.py` (the network classes marked "Vendored from SpliceTransformer") | SpliceTransformer `model/model.py`, https://github.com/ShenLab-Genomics/SpliceTransformer, commit `b67a51d` (You et al., *Nat. Commun.* 2024) | Apache License 2.0 (https://www.apache.org/licenses/LICENSE-2.0). Module names and parameter layout are kept; changes are marked in the file |

No code from Illumina SpliceAI, SpliceAI2, Pangolin, SpliceBERT or AlphaGenome is included. The
SpliceAI2 adapters (`loris_core/models/spliceai2.py`, `shuffle_test/scripts/spliceai2_adapter.py`)
import a separately obtained SpliceAI2 checkout at run time; SpliceAI2 code, weights and outputs
are not distributed here or in the Zenodo deposit (internal-use licence).

## Model weights (Zenodo deposit, `model_weights/`)

The LORIS weights are fine-tunes of published models, so the base model's terms also apply to
them. The terms below are those stated in each base model's repository; check them before use.

| LORIS weights | base model | base model terms |
|---|---|---|
| SpliceAI-LORIS | SpliceAI (Jaganathan et al. 2019; Illumina, `spliceai{1..5}.h5`) | model weights CC BY-NC 4.0 (commercial use needs an Illumina licence); SpliceAI code PolyForm Strict 1.0.0 |
| Pangolin-LORIS | Pangolin v2 (Zeng & Li 2022; tkzeng/Pangolin `final.<r>.<t>.3.v2`) | GPL-3.0 |
| SpliceBERT-LORIS | SpliceBERT `SpliceBERT.1024nt` (Chen et al. 2024) and its SpliceAI-GTEx fine-tunes | BSD 3-Clause |
| AlphaGenome-LORIS | AlphaGenome (Avsec et al.), PyTorch port `alphagenome-pytorch` | not distributed on Zenodo (AlphaGenome Model Terms: derivatives of the parameters may be shared only with non-commercial organisations); available for non-commercial use from chenkenbio [at] gmail.com. The base weights are not redistributed |
| SpliceTransformer-LORIS | SpliceTransformer `SpTransformer_pytorch.ckpt` | Apache-2.0 |

## Data

Benchmark and annotation data keep their original terms: GENCODE, OpenSplice, FAS exon 6
mutagenesis, MFASS / Vex-seq / MaPSy (via the MMSplice paper repository), ENCODE RNA-seq and
1000 Genomes genotypes. Sources are listed in the manuscript's Data availability statement and in
`data/README.md` of the deposit.

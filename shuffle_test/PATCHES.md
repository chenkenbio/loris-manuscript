# Patches in `shuffle_test/`

Every other file listed in `MANIFEST.tsv` is a byte-identical copy of its source (sha256 re-checked). Diffs below: source (`---`, absolute path in the analysis repos) vs. the released copy (`+++`, repo-relative).

All copies: package and skill-copy names renamed to `loris_core` / `loris_*` (identifiers only; source paths unchanged); reversing the rename reproduces the source bytes. The diffs below use the new names on both sides.

## `shuffle_test/scripts/run_shuffle_test.py`

import paths: shuffle_sequence -> loris.shuffle; frozen series at shuffle_test/loris_spliceai_series; release repo root prepended to sys.path (loris + vendored loris_core); third-party clones from $PANGOLIN_ROOT / $SPT_ROOT / $AG_ROOT / $SPLICEAI2_ROOT (no default paths; a missing root is a CLI error); docstring / comment: vendored loris_core via sys.path, no PYTHONPATH

```diff
--- /data1/Documents/cisplice/cisplice/.claude/skills/cisplice_codon_shuffle_probe/scripts/run_shuffle_test.py
+++ shuffle_test/scripts/run_shuffle_test.py
@@ -51,9 +51,11 @@
 token classifier; each site read from its own site-centred crop, ±512 nt of context;
 :class:`splicebert_adapter.SplicebertCkptMember`).
 
-Env: ``$HOME/opt/miniforge3/envs/torch/bin/python`` (needs torch); ``PYTHONPATH`` must
-include the loris_core repo root so ``import loris_core._io._genome`` resolves (``run.sh``
-sets it).
+Env: ``$HOME/opt/miniforge3/envs/torch/bin/python`` (needs torch). The repo root is put first
+on ``sys.path`` (below), so ``import loris_core._io._genome`` resolves to the vendored
+``loris_core/``; ``loris.shuffle`` comes from the loris-splicing package. Third-party clones
+come from ``--pangolin-root`` / ``--sptransformer-root`` / ``--alphagenome-root`` /
+``--spliceai2-root`` or ``$PANGOLIN_ROOT`` / ``$SPT_ROOT`` / ``$AG_ROOT`` / ``$SPLICEAI2_ROOT``.
 
 Author: Ken Chen (chenkenbio@gmail.com)
 """
@@ -76,10 +78,11 @@
 SKILL_ROOT = Path(__file__).resolve().parent.parent
 sys.path.insert(0, str(SKILL_ROOT / "scripts"))
 # The frozen SpliceAI-series release (loader + inference + window-max idiom).
-sys.path.insert(0, str(SKILL_ROOT.parent / "loris_spliceai_series"))
+sys.path.insert(0, str(SKILL_ROOT / "loris_spliceai_series"))
+sys.path.insert(0, str(SKILL_ROOT.parent))  # release repo root: loris.shuffle + vendored loris_core
 
 from _phase import fetch_phase  # noqa: E402
-from shuffle_sequence import (  # noqa: E402
+from loris.shuffle import (  # noqa: E402
     DEFAULT_BLOCK_SIZES,
     DEFAULT_MARGIN,
     block_shuffle,
@@ -704,18 +707,18 @@
                         "(channels [1,4,7,10] x 3 reps); donor/acceptor are positional reads of "
                         "the same head. Optional; combine with --handle/--ckpt in one run.")
     p.add_argument("--pangolin-root", type=expand_path,
-                   default=str(SKILL_ROOT.parents[2] / "related-works/Pangolin"),
+                   default=os.environ.get("PANGOLIN_ROOT"),
                    help="root holding pangolin/model.py + pangolin/models/final.*.v2 "
-                        "(only used with --pangolin-orig).")
+                        "(default: $PANGOLIN_ROOT; only used with --pangolin-orig).")
     p.add_argument("--sptransformer", default=None, metavar="NAME",
                    help="add SpliceTransformer (SpTransformer) as one single-member arm "
                         "labelled NAME (e.g. 'sptransformer'). Reads its 3-class splice head "
                         "(softmaxed) remapped to {none, donor, acceptor}. Optional; combine "
                         "with other sources in one run.")
     p.add_argument("--sptransformer-root", type=expand_path,
-                   default=f"{home}/Documents/cisplice/misc/splice_model_bench/tools/SpliceTransformer",
+                   default=os.environ.get("SPT_ROOT"),
                    help="root of the cloned SpliceTransformer repo (holds model/model.py; "
-                        "only used with --sptransformer).")
+                        "default: $SPT_ROOT; only used with --sptransformer).")
     p.add_argument("--sptransformer-ckpt", type=expand_path,
                    default=None,
                    help="path to SpTransformer_pytorch.ckpt (default: "
@@ -726,9 +729,9 @@
                         "(Donor+/Acceptor+) remapped to {none, donor, acceptor}. Run once per "
                         "context length via --alphagenome-length. Optional; combine in one run.")
     p.add_argument("--alphagenome-root", type=expand_path,
-                   default=f"{home}/Documents/alphagenome-pytorch",
+                   default=os.environ.get("AG_ROOT"),
                    help="root of the AlphaGenome-PyTorch repo (for a <root>/src import "
-                        "fallback; only used with --alphagenome).")
+                        "fallback; default: $AG_ROOT; only used with --alphagenome).")
     p.add_argument("--alphagenome-weights", type=expand_path,
                    default=None,
                    help="path to the AlphaGenome weights safetensors (default: "
@@ -763,8 +766,8 @@
                         "site-shifted donor/acceptor sigmoids at S=196,608, strict fp32 (TF32 "
                         "off). Internal use only (license). Optional; combine in one run.")
     p.add_argument("--spliceai2-root", type=expand_path,
-                   default=os.environ.get("SPLICEAI2_ROOT", "/data1/Documents/from_github/SpliceAI2"),
-                   help="upstream SpliceAI2 clone (default: $SPLICEAI2_ROOT or the lab0 clone; "
+                   default=os.environ.get("SPLICEAI2_ROOT"),
+                   help="upstream SpliceAI2 clone (default: $SPLICEAI2_ROOT; "
                         "only used with --spliceai2).")
     p.add_argument("--spliceai2-ckpt", default=None, metavar="PATH[,PATH...]",
                    help="comma-joined SpliceAI2 checkpoints in member order (Illumina model.ckpt "
@@ -840,6 +843,15 @@
     if args.anchor_split and (args.perm_table or args.codon_disrupt_offsets):
         p.error("--anchor-split is for seeded shuffles without the codon test (use --no-frame "
                 "or --codon-disrupt-offsets with no values, and no --perm-table)")
+    # third-party clones: the flag or its environment variable (no default path)
+    if args.pangolin_orig and not args.pangolin_root:
+        p.error("--pangolin-orig needs --pangolin-root or $PANGOLIN_ROOT")
+    if args.sptransformer and not args.sptransformer_root:
+        p.error("--sptransformer needs --sptransformer-root or $SPT_ROOT")
+    if args.alphagenome and not (args.alphagenome_root or args.alphagenome_weights):
+        p.error("--alphagenome needs --alphagenome-weights or --alphagenome-root / $AG_ROOT")
+    if args.spliceai2 and not args.spliceai2_root:
+        p.error("--spliceai2 needs --spliceai2-root or $SPLICEAI2_ROOT")
     # derive default weight paths from the model roots (kept out of the argparse defaults so
     # they track a user-supplied --*-root).
     if args.sptransformer and not args.sptransformer_ckpt:
@@ -879,7 +891,7 @@
     else:
         logger.info("device=%s torch=%s", device, torch.__version__)
 
-    from loris_core._io._genome import GenomeH5  # live data infra (via PYTHONPATH)
+    from loris_core._io._genome import GenomeH5  # vendored loris_core (repo root on sys.path)
     import h5py
 
     manifest = pl.read_csv(args.manifest, separator="\t")
```

## `shuffle_test/scripts/build_exon_set.py`

import paths: shuffle_sequence -> loris.shuffle; release repo root on sys.path

```diff
--- /data1/Documents/cisplice/cisplice/.claude/skills/cisplice_codon_shuffle_probe/scripts/build_exon_set.py
+++ shuffle_test/scripts/build_exon_set.py
@@ -44,8 +44,9 @@
 import numpy as np
 
 sys.path.insert(0, str(Path(__file__).resolve().parent))
+sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # release repo root (loris)
 from _phase import fetch_phase  # noqa: E402
-from shuffle_sequence import (  # noqa: E402
+from loris.shuffle import (  # noqa: E402
     DEFAULT_MARGIN,
     ShuffleRegion,
     codon_test_span,
```

## `shuffle_test/scripts/build_lncrna_exon_set.py`

import paths: shuffle_sequence -> loris.shuffle; repo-root sys.path entry parents[3] -> parents[1] (release layout)

```diff
--- /data1/Documents/cisplice/cisplice/.claude/skills/cisplice_codon_shuffle_probe/scripts/build_lncrna_exon_set.py
+++ shuffle_test/scripts/build_lncrna_exon_set.py
@@ -54,10 +54,10 @@
 SCRIPTS_DIR = Path(__file__).resolve().parent
 sys.path.insert(0, str(SCRIPTS_DIR))
 from build_exon_set import MANIFEST_COLUMNS, get_attr, has_tag, open_text  # noqa: E402
-from shuffle_sequence import DEFAULT_MARGIN, DEFAULT_MIN_SHUFFLE_CODONS, plain_region  # noqa: E402
+from loris.shuffle import DEFAULT_MARGIN, DEFAULT_MIN_SHUFFLE_CODONS, plain_region  # noqa: E402
 
 # repo root on sys.path so `import loris_core._io._genome` resolves even without PYTHONPATH
-sys.path.insert(0, str(SCRIPTS_DIR.parents[3]))
+sys.path.insert(0, str(SCRIPTS_DIR.parents[1]))
 from loris_core._io._genome import GenomeH5  # noqa: E402
 
 logging.basicConfig(
```

## `shuffle_test/scripts/alphagenome_adapter.py`

<root>/src import fallback only when a root is given (else an ImportError naming --alphagenome-root / $AG_ROOT); docstring / comment: vendored loris_core via the scorer's sys.path, no PYTHONPATH

```diff
--- /data1/Documents/cisplice/cisplice/.claude/skills/cisplice_codon_shuffle_probe/scripts/alphagenome_adapter.py
+++ shuffle_test/scripts/alphagenome_adapter.py
@@ -155,9 +155,9 @@
     ----------
     name : str
         Arm label; used as the single member handle (per-member rows) and output ``handle``.
-    alphagenome_root : str or os.PathLike
+    alphagenome_root : str or os.PathLike or None
         Root of the AlphaGenome-PyTorch repo (for a ``<root>/src`` import fallback); ``~`` /
-        env-vars expanded.
+        env-vars expanded. ``None``: the installed ``alphagenome_pytorch`` only.
     weights_path : str or os.PathLike
         Path to ``model_all_folds.safetensors`` (loads as one model via ``from_pretrained``).
     length : int
@@ -184,7 +184,6 @@
     FileNotFoundError
         If ``weights_path`` is missing.
     """
-    root = Path(os.path.expandvars(os.path.expanduser(str(alphagenome_root))))
     weights = Path(os.path.expandvars(os.path.expanduser(str(weights_path))))
     if not weights.exists():
         raise FileNotFoundError(f"AlphaGenome weights not found: {weights}")
@@ -193,6 +192,10 @@
         from alphagenome_pytorch import AlphaGenome                       # env install
         from alphagenome_pytorch.config import DtypePolicy
     except ImportError:                                                   # <root>/src fallback
+        if not alphagenome_root:
+            raise ImportError("alphagenome_pytorch is not installed; pass --alphagenome-root "
+                              "or set $AG_ROOT") from None
+        root = Path(os.path.expandvars(os.path.expanduser(str(alphagenome_root))))
         sys.path.insert(0, str(root / "src"))
         from alphagenome_pytorch import AlphaGenome                       # noqa: E402
         from alphagenome_pytorch.config import DtypePolicy                # noqa: E402
@@ -273,8 +276,9 @@
 
     Rebuilds the model with ``loris_core.train.checkpoint.load_model`` (the checkpoint's own
     ``model_class`` + ``config``; the frozen base is reloaded from ``$ALPHAGENOME_WEIGHTS`` or
-    the config's ``base_weights`` and sha256-checked), so ``PYTHONPATH`` must hold the loris_core
-    repo root and the env must have ``alphagenome_pytorch``.
+    the config's ``base_weights`` and sha256-checked): the vendored ``loris_core`` at the repo
+    root (``run_shuffle_test.py`` puts it on ``sys.path``), and the env must have
+    ``alphagenome_pytorch``.
 
     Parameters
     ----------
@@ -294,7 +298,7 @@
     tuple
         ``(members, handles)`` -- a one-element member list and ``[name]``.
     """
-    from loris_core.train.checkpoint import load_model    # live repo (via PYTHONPATH)
+    from loris_core.train.checkpoint import load_model    # vendored loris_core (repo root on sys.path)
 
     path = Path(os.path.expandvars(os.path.expanduser(str(ckpt_path))))
     if not path.exists():
```

## `shuffle_test/scripts/spliceai2_adapter.py`

docstring / comment: vendored loris_core via the scorer's sys.path (no PYTHONPATH); clone from --spliceai2-root / $SPLICEAI2_ROOT

```diff
--- /data1/Documents/cisplice/cisplice/.claude/skills/cisplice_codon_shuffle_probe/scripts/spliceai2_adapter.py
+++ shuffle_test/scripts/spliceai2_adapter.py
@@ -28,7 +28,8 @@
 outputs must not train other models).
 
 Env: torch + lightning (lab0 ``torch``; randi ``miniforge3.202511/envs/torch``).
-``PYTHONPATH`` must include the loris_core repo root.
+``loris_core`` is the vendored package at the repo root, which ``run_shuffle_test.py`` puts on
+``sys.path``; the upstream clone comes from ``--spliceai2-root`` / ``$SPLICEAI2_ROOT``.
 
 Author: Ken Chen (chenkenbio@gmail.com)
 """
@@ -138,7 +139,7 @@
         If a checkpoint is missing.
     """
     os.environ["SPLICEAI2_ROOT"] = os.path.expandvars(os.path.expanduser(str(spliceai2_root)))
-    from loris_core.models.spliceai2 import load_spliceai2, sha256_file   # live package (PYTHONPATH)
+    from loris_core.models.spliceai2 import load_spliceai2, sha256_file   # vendored loris_core (repo root on sys.path)
 
     torch.backends.cuda.matmul.allow_tf32 = False
     torch.backends.cudnn.allow_tf32 = False
```

## `shuffle_test/scripts/splicebert_adapter.py`

docstrings / comment: vendored loris_core via the scorer's sys.path (no PYTHONPATH)

```diff
--- /data1/Documents/cisplice/cisplice/.claude/skills/cisplice_codon_shuffle_probe/scripts/splicebert_adapter.py
+++ shuffle_test/scripts/splicebert_adapter.py
@@ -25,8 +25,9 @@
 GTEx.2020.ckpt.pt`` and the csp002 lncRNA fine-tune ``seed2020/best.pt`` (trained from
 SpliceBERT-1024nt, not from the GTEx base).
 
-Env: the torch env with ``transformers`` (``$HOME/opt/miniforge3/envs/torch``); ``PYTHONPATH``
-must hold the loris_core repo root (``loris_core.train.checkpoint.load_model``).
+Env: the torch env with ``transformers`` (``$HOME/opt/miniforge3/envs/torch``);
+``loris_core.train.checkpoint.load_model`` is the vendored ``loris_core`` at the repo root, which
+``run_shuffle_test.py`` puts on ``sys.path``.
 
 Author: Ken Chen (chenkenbio@gmail.com)
 """
@@ -116,8 +117,8 @@
     """Load one loris_core ``SpliceBERTForSpliceSite`` checkpoint as a single-member arm.
 
     Rebuilds the model with ``loris_core.train.checkpoint.load_model`` (the checkpoint's own
-    ``model_class`` + ``config``), so ``PYTHONPATH`` must hold the loris_core repo root and the
-    env must have ``transformers``.
+    ``model_class`` + ``config``) from the vendored ``loris_core`` at the repo root
+    (``run_shuffle_test.py`` puts it on ``sys.path``); the env must have ``transformers``.
 
     Parameters
     ----------
@@ -145,7 +146,7 @@
         If the checkpoint crops a flank (``flanking_size != 0``) -- the crops assume 1:1
         logits over the 1,024-nt input.
     """
-    from loris_core.train.checkpoint import load_model    # live repo (via PYTHONPATH)
+    from loris_core.train.checkpoint import load_model    # vendored loris_core (repo root on sys.path)
 
     path = Path(os.path.expandvars(os.path.expanduser(str(ckpt_path))))
     if not path.exists():
```

## `shuffle_test/loris_spliceai_series/model/inference.py`

exact-site only: score_variants(site_halfwidth) default 3 -> 0, any other value raises ValueError (not used by the shuffle scorer, which calls _window_max(..., 0))

```diff
--- /data1/Documents/cisplice/cisplice/.claude/skills/cisplice_spliceai_series/model/inference.py
+++ shuffle_test/loris_spliceai_series/model/inference.py
@@ -313,7 +313,7 @@
     key_col: str = "variant_id",
     pos_col: str = "position",
     window: int = DEFAULT_WINDOW,
-    site_halfwidth: int = 3,
+    site_halfwidth: int = 0,
     batch_size: int = 64,
     num_workers: int = 8,
     device: str = "cpu",
@@ -343,8 +343,8 @@
         Per-variant key column and 1-based position column.
     window : int, default 5000
         Model output-window length ``W`` (``L = 2*flank + W``).
-    site_halfwidth : int, default 3
-        ±bp max-read around each placed site index.
+    site_halfwidth : int, default 0
+        Must be 0: P is read at the placed site index only (exact-site readout).
     batch_size, num_workers : int
         DataLoader knobs.
     device : str, default "cpu"
@@ -382,6 +382,8 @@
                         num_workers=num_workers, pin_memory=(device == "cuda"))
 
     h = site_halfwidth
+    if h != 0:
+        raise ValueError(f"site_halfwidth must be 0 (exact-site readout only), got {h}")
     keys: list[str] = []
     # per-model accumulators: list of (B, 4) tensors -> [donor_ref, donor_alt, acc_ref, acc_alt]
     per_model: list[list[torch.Tensor]] = [[] for _ in models]
```

## `shuffle_test/mrna/build_length_uniform_manifest.py`

import paths: skill scripts -> shuffle_test/scripts; shuffle_sequence -> loris.shuffle (release repo root on sys.path)

```diff
--- /data1/Documents/cisplice/cisplice/analysis/shuffle-test/canonical-cohort/scripts/build_length_uniform_manifest.py
+++ shuffle_test/mrna/build_length_uniform_manifest.py
@@ -37,12 +37,12 @@
 import h5py
 import numpy as np
 
-SKILL_SCRIPTS = Path(os.path.expanduser(
-    "~/Documents/cisplice/cisplice/.claude/skills/cisplice_codon_shuffle_probe/scripts"))
+SKILL_SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"   # release: shuffle_test/scripts
 sys.path.insert(0, str(SKILL_SCRIPTS))
+sys.path.insert(0, str(SKILL_SCRIPTS.parents[1]))                  # release repo root (loris)
 from _phase import fetch_phase  # noqa: E402
 from build_exon_set import collect_candidates, parse_gtf, write_manifest  # noqa: E402
-from shuffle_sequence import shuffleable_region  # noqa: E402
+from loris.shuffle import shuffleable_region  # noqa: E402
 
 logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s",
                     datefmt="%Y-%m-%d %H:%M:%S")
```

## `shuffle_test/mrna/make_margin_manifests.py`

import paths: skill scripts -> shuffle_test/scripts; shuffle_sequence -> loris.shuffle (release repo root on sys.path)

```diff
--- /data1/Documents/cisplice/cisplice/analysis/shuffle-test/margin-sweep/scripts/make_margin_manifests.py
+++ shuffle_test/mrna/make_margin_manifests.py
@@ -39,13 +39,14 @@
 
 # Read-only import of the frozen skill helpers (the skill is never modified).
 SKILL_SCRIPTS = (
-    Path(__file__).resolve().parents[4]
-    / ".claude/skills/cisplice_codon_shuffle_probe/scripts"
+    Path(__file__).resolve().parents[1]
+    / "scripts"                                                # release: shuffle_test/scripts
 )
 sys.path.insert(0, str(SKILL_SCRIPTS))
+sys.path.insert(0, str(SKILL_SCRIPTS.parents[1]))              # release repo root (loris)
 from _phase import fetch_phase  # noqa: E402
 from build_exon_set import write_manifest  # noqa: E402  (uses MANIFEST_COLUMNS internally)
-from shuffle_sequence import shuffleable_region  # noqa: E402
+from loris.shuffle import shuffleable_region  # noqa: E402
 
 logging.basicConfig(
     level=logging.INFO,
```

## `shuffle_test/mrna/build_manifests.sh`

code from this repo (build_length_uniform_manifest.py, make_margin_manifests.py -> shuffle_test/mrna/); run folder = cwd (canonical-cohort/)

```diff
--- /data1/Documents/cisplice/cisplice/analysis/shuffle-test/canonical-cohort/scripts/build_manifests.sh
+++ shuffle_test/mrna/build_manifests.sh
@@ -8,8 +8,8 @@
 # Env knobs: MARGINS="3 5 10 20 30" SEED=0 GTF=... ORF_H5=...
 set -euo pipefail
 
-HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"       # canonical-cohort/
-MARGIN_SWEEP="$HERE/../margin-sweep/scripts"
+HERE="$PWD"                                                    # canonical-cohort/ (run from there)
+CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"           # this repo's shuffle_test/mrna/
 PY_BASE="$HOME/opt/miniforge3/bin/python"
 
 MARGINS="${MARGINS:-3 5 10 20 30}"; SEED="${SEED:-0}"
@@ -27,12 +27,12 @@
 t0=$SECONDS
 
 echo; echo "--- [1/2] length-uniform master manifest ---"
-"$PY_BASE" scripts/build_length_uniform_manifest.py \
+"$PY_BASE" "$CODE/build_length_uniform_manifest.py" \
     --gtf "$GTF" --orf-h5 "$ORF_H5" --out-dir manifests \
     --margins $MARGINS --min-shuffle-codons 10 --seed "$SEED"
 
 echo; echo "--- [2/2] per-margin manifests ---"
-"$PY_BASE" "$MARGIN_SWEEP/make_margin_manifests.py" \
+"$PY_BASE" "$CODE/make_margin_manifests.py" \
     --master manifests/manifest.master.tsv --orf-h5 "$ORF_H5" --out-dir manifests \
     --margins $MARGINS --min-shuffle-codons 10
 md5sum manifests/manifest.*.tsv
```

## `shuffle_test/mrna/stopfree_plain_perms.py`

import paths: shuffle_sequence -> loris.shuffle; REPO_ROOT parents[4] -> parents[2] (release repo root); docstring / comment: repo root on sys.path, no PYTHONPATH

```diff
--- /data1/Documents/cisplice/cisplice/analysis/shuffle-test/canonical-cohort/scripts/stopfree_plain_perms.py
+++ shuffle_test/mrna/stopfree_plain_perms.py
@@ -27,8 +27,8 @@
 ``span_start`` / ``span_end`` are then the sub-span, plus columns ``anchor`` (``left`` /
 ``right``) and ``rem_fixed``.
 
-Env: base ``$HOME/opt/miniforge3/bin/python``; ``PYTHONPATH`` must include the loris_core
-repo root so ``import loris_core._io._genome`` resolves.
+Env: base ``$HOME/opt/miniforge3/bin/python``; the repo root is put on ``sys.path`` (below), so
+``import loris_core._io._genome`` resolves to the vendored ``loris_core/``.
 
 Author: Ken Chen (chenkenbio@gmail.com)
 """
@@ -45,10 +45,10 @@
 import numpy as np
 import polars as pl
 
-REPO_ROOT = Path(__file__).resolve().parents[4]
-sys.path.insert(0, str(REPO_ROOT / ".claude/skills/cisplice_codon_shuffle_probe/scripts"))
+REPO_ROOT = Path(__file__).resolve().parents[2]                  # release repo root
+sys.path.insert(0, str(REPO_ROOT))
 
-from shuffle_sequence import (  # noqa: E402  (skill, read-only)
+from loris.shuffle import (  # noqa: E402  (skill, read-only)
     DEFAULT_BLOCK_SIZES,
     block_shuffle,
     derive_seed,
@@ -165,7 +165,7 @@
     t0 = time.time()
     logger.info("cmd: %s", " ".join(sys.argv))
     logger.info("cwd: %s", os.getcwd())
-    from loris_core._io._genome import GenomeH5  # live data infra (via PYTHONPATH)
+    from loris_core._io._genome import GenomeH5  # vendored loris_core (repo root on sys.path)
 
     kept = pl.read_csv(args.manifest, separator="\t").filter(pl.col("status") == "kept")
     exon = kept.row(args.exon_index, named=True)
```

## `shuffle_test/mrna/run_csh015_perms.sh`

code from this repo (stopfree_plain_perms.py -> shuffle_test/mrna/, PYTHONPATH -> this repo root); plain-manifest heredoc imports loris.shuffle (was the skill's shuffle_sequence); run folder = cwd (canonical-cohort/)

```diff
--- /data1/Documents/cisplice/cisplice/analysis/shuffle-test/canonical-cohort/scripts/run_csh015_perms.sh
+++ shuffle_test/mrna/run_csh015_perms.sh
@@ -20,9 +20,9 @@
 #            PY_BASE=$HOME/opt/miniforge3/bin/python (randi: $HOME/opt/miniforge3.202511/bin/python)
 set -euo pipefail
 
-HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"       # canonical-cohort/
-REPO_ROOT="$(cd "$HERE/../../.." && pwd)"
-SKILL="$REPO_ROOT/.claude/skills/cisplice_codon_shuffle_probe/scripts"
+HERE="$PWD"                                                    # canonical-cohort/ (run from there)
+CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"           # this repo's shuffle_test/mrna/ (= scripts/)
+REPO_ROOT="$(cd "$CODE/../.." && pwd)"                         # this repo (vendored loris_core)
 
 PY_BASE="${PY_BASE:-$HOME/opt/miniforge3/bin/python}"
 GENOME_H5="${GENOME_H5:-$HOME/db/gencode/GRCh37/GRCh37.primary_assembly.genome.fa.h5}"
@@ -34,7 +34,7 @@
 MANIFEST="$OUT/manifest.margin$MARGIN.plain.tsv"
 
 cd "$HERE"
-export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"     # so `import loris_core._io._genome` resolves
+export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"     # so `import loris_core._io._genome` resolves (vendored)
 if [ -e "$OUT/perms.tsv.gz" ]; then
     echo "skip: $OUT/perms.tsv.gz exists"; exit 0
 fi
@@ -44,16 +44,15 @@
 echo "=== csh015 perms @ $(date -Iseconds) ==="
 echo "host=$(hostname) cwd=$(pwd) src_manifest=$SRC_MANIFEST margin=$MARGIN nshuf=$NSHUF seed=$SEED nproc=$NPROC"
 echo "anchor_split=${ANCHOR_SPLIT:-off} (${SPLIT_FLAG:-no flag}) py=$PY_BASE"
-echo "genome_h5=$GENOME_H5"; echo "skill=$SKILL"
+echo "genome_h5=$GENOME_H5"; echo "code=$CODE"
 t0=$SECONDS
 
-# plain-span manifest (kept rows, same order; the skill's plain_region rule)
-"$PY_BASE" - "$SRC_MANIFEST" "$MANIFEST" "$MARGIN" "$SKILL" <<'EOF'
+# plain-span manifest (kept rows, same order; the skill's plain_region rule = loris.shuffle)
+"$PY_BASE" - "$SRC_MANIFEST" "$MANIFEST" "$MARGIN" <<'EOF'
 import sys
 import polars as pl
-src, dst, margin, skill = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
-sys.path.insert(0, skill)
-from shuffle_sequence import plain_region
+src, dst, margin = sys.argv[1], sys.argv[2], int(sys.argv[3])
+from loris.shuffle import plain_region
 kept = pl.read_csv(src, separator="\t").filter(pl.col("status") == "kept")
 regs = [plain_region(int(n), margin) for n in kept["exon_len"]]
 assert all(r.status == "kept" for r in regs), "an exon is too short for the plain span"
@@ -72,7 +71,7 @@
     .filter(pl.col('status') == 'kept').height)" "$MANIFEST")
 [ "$N" -gt 0 ] || { echo "no kept exons in $MANIFEST" >&2; exit 1; }
 
-seq 0 $((N - 1)) | xargs -P "$NPROC" -I{} "$PY_BASE" "$HERE/scripts/stopfree_plain_perms.py" \
+seq 0 $((N - 1)) | xargs -P "$NPROC" -I{} "$PY_BASE" "$CODE/stopfree_plain_perms.py" \
     --manifest "$MANIFEST" --exon-index {} --genome-h5 "$GENOME_H5" \
     --n-shuffles "$NSHUF" --seed "$SEED" $SPLIT_FLAG -o "$OUT/perms/{}.tsv"
 
```

## `shuffle_test/mrna/run_csh010_randi.sh`

code from this repo (skill scripts -> shuffle_test/scripts, PYTHONPATH -> this repo root); run folder = cwd (canonical-cohort/); third-party clones from the environment (SPT_ROOT, AG_ROOT, SAI2_ROOT or SPLICEAI2_ROOT, PANGOLIN_ROOT; no lab defaults); checkpoint defaults still in the analysis repo

```diff
--- /data1/Documents/cisplice/cisplice/analysis/shuffle-test/canonical-cohort/scripts/run_csh010_randi.sh
+++ shuffle_test/mrna/run_csh010_randi.sh
@@ -62,20 +62,24 @@
 #       --export=ALL,MARGIN=3,NSHUF=10,SMOKE=0,RUNS=csh017.stopfree_plain_p3nt,MODELS=<m> (README there)
 set -euo pipefail
 
-HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"       # canonical-cohort/
-REPO_ROOT="$(cd "$HERE/../../.." && pwd)"
-SKILL="$REPO_ROOT/.claude/skills/cisplice_codon_shuffle_probe/scripts"
+HERE="$PWD"                                                    # canonical-cohort/ (run from there)
+REPO_ROOT="$(cd "$HERE/../../.." && pwd)"                      # analysis repo: data inputs only
+LORIS_REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"   # this repo (release copy)
+SKILL="$LORIS_REPO/shuffle_test/scripts"                       # = the skill's scripts/
 
 SPT_PY="${SPT_PY:-$HOME/opt/miniforge3.202511/envs/splicetransformer/bin/python}"
 AG_PY="${AG_PY:-$HOME/opt/miniforge3.202511/envs/alphagenome/bin/python}"
-SPT_ROOT="${SPT_ROOT:-$HOME/Documents/cisplice/misc/splice_model_bench/tools/SpliceTransformer}"
-AG_ROOT="${AG_ROOT:-/gpfs/data/mchen-lab/kenchen/Documents/alphagenome-pytorch}"
-AG_WEIGHTS="${AG_WEIGHTS:-$AG_ROOT/weights/model_all_folds.safetensors}"
+# third-party clones come from the environment (as run: SPT_ROOT = misc/splice_model_bench/tools/
+# SpliceTransformer, AG_ROOT / SAI2_ROOT = randi clones, PANGOLIN_ROOT = <analysis repo>/related-works/Pangolin)
+SPT_ROOT="${SPT_ROOT:-}"
+AG_ROOT="${AG_ROOT:-}"
+PANGOLIN_ROOT="${PANGOLIN_ROOT:-}"
+AG_WEIGHTS="${AG_WEIGHTS:-${AG_ROOT:+$AG_ROOT/weights/model_all_folds.safetensors}}"
 AG_LENGTH="${AG_LENGTH:-16384}"; AG_MB="${AG_MB:-8}"
 # SpliceAI2 defaults as analysis/shuffle-test/spliceai2/scripts/run_sai2_randi.sh (csh009);
 # one weight (m01): the figures use one weight per model
 SAI2_PY="${SAI2_PY:-$HOME/opt/miniforge3.202511/envs/torch/bin/python}"   # torch 2.8 + lightning
-SAI2_ROOT="${SAI2_ROOT:-/gpfs/data/mchen-lab/kenchen/Documents/SpliceAI2}"
+SAI2_ROOT="${SAI2_ROOT:-${SPLICEAI2_ROOT:-}}"
 SAI2_CKPT="${SAI2_CKPT:-/gpfs/data/mchen-lab/kenchen/Documents/SpliceAI2_models/spliceai2_multispecies_13M_01/model.ckpt}"
 SAI2_MB="${SAI2_MB:-8}"
 PANG_PY="${PANG_PY:-$HOME/opt/miniforge3.202511/envs/torch/bin/python}"  # genuine Pangolin (torch only)
@@ -111,7 +115,7 @@
 fi
 
 cd "$HERE"
-export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"     # so `import loris_core._io._genome` resolves
+export PYTHONPATH="$LORIS_REPO${PYTHONPATH:+:$PYTHONPATH}"    # so `import loris_core._io._genome` resolves (vendored)
 TS="$(date +%Y%m%d_%H%M%S)"
 echo "=== csh010 randi @ $TS host=$(hostname) job=${SLURM_JOB_ID:-none} cwd=$(pwd) ==="
 nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
@@ -137,8 +141,8 @@
     spliceai2)  # one checkpoint -> member spliceai2.base.m01 (the adapter drops the .ens)
         py="$SAI2_PY"; args=(--spliceai2 spliceai2.base.ens --spliceai2-root "$SAI2_ROOT"
                              --spliceai2-ckpt "$SAI2_CKPT" --spliceai2-micro-batch "$SAI2_MB") ;;
-    pangolin)   # genuine published Pangolin: 12 nets from <repo>/related-works/Pangolin
-        py="$PANG_PY"; args=(--pangolin-orig pangolin.base.ens --pangolin-root "$REPO_ROOT/related-works/Pangolin") ;;
+    pangolin)   # genuine published Pangolin: 12 nets from $PANGOLIN_ROOT
+        py="$PANG_PY"; args=(--pangolin-orig pangolin.base.ens --pangolin-root "$PANGOLIN_ROOT") ;;
     alphagenome_ft)  # AlphaGenome base vs lncRNA-FT, loris_core checkpoints (S = 16384)
         py="$AGFT_PY"; args=(--ag-ckpt "alphagenome.base.S16384=$AGFT_BASE"
                              --ag-ckpt "alphagenome.lncrna.S16384=$AGFT_FT"
@@ -150,7 +154,7 @@
     spliceai_series)  # SpliceAI-series handles (torch env) + genuine Pangolin at margin 3 (run_local.sh)
         py="$PANG_PY"; args=(--handle "$HANDLES")
         [ "$MARGIN" = "3" ] && args+=(--pangolin-orig pangolin.base.ens
-                                      --pangolin-root "$REPO_ROOT/related-works/Pangolin") ;;
+                                      --pangolin-root "$PANGOLIN_ROOT") ;;
     ckpt)  # one raw SpliceAI checkpoint arm, NAME=PATH (e.g. csp038 joint base, csp040 lncRNA-only)
         [ -n "$CKPT_SPEC" ] && [ -n "$CKPT_GROUP" ] \
             || { echo "MODELS=ckpt needs CKPT_SPEC=NAME=PATH and CKPT_GROUP" >&2; return 1; }
```

## `shuffle_test/mrna/csh019/run_lane.sh`

code from this repo (run_csh010_randi.sh, spt_python.sh); run folder = cwd (canonical-cohort/); AG_ROOT / SAI2_ROOT no longer hard-set (environment; csh019 values in a comment)

```diff
--- /data1/Documents/cisplice/cisplice/analysis/shuffle-test/canonical-cohort/csh019.stopfree_plain_p3nt_exact/run_lane.sh
+++ shuffle_test/mrna/csh019/run_lane.sh
@@ -16,8 +16,9 @@
 # Pre-flight overrides: P3NT_RUNS P3NT_MANIFEST P3NT_PERMS NSHUF AG_MB SAI2_MB (4) SB_MB SPT_MB (8)
 set -euo pipefail
 LANE="${1:?usage: run_lane.sh <1-4>}"
-HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"       # canonical-cohort/
-REPO="$(cd "$HERE/../../.." && pwd)"
+HERE="$PWD"                                                    # canonical-cohort/ (run from there)
+REPO="$(cd "$HERE/../../.." && pwd)"                           # analysis repo: data inputs only
+CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"           # this repo's shuffle_test/mrna/csh019/
 PY="$HOME/opt/miniforge3/envs/torch/bin/python"               # torch 2.7.1+cu128 (sm_120)
 SRC=csh017.stopfree_plain_p3nt                                # manifest + perms (read-only)
 ROOT=csh019.stopfree_plain_p3nt_exact
@@ -26,10 +27,11 @@
 export RUNS="${P3NT_RUNS:-$ROOT}" MANIFEST="${P3NT_MANIFEST:-$SRC/manifest.margin3.plain.tsv}"
 export SCORE_EXTRA="--no-frame --perm-table ${P3NT_PERMS:-$SRC/perms.tsv.gz}"
 export AG_PY="$PY" AGFT_PY="$PY" SB_PY="$PY" SAI2_PY="$PY" PANG_PY="$PY"
-export SPT_PY="$HERE/$ROOT/spt_python.sh"                     # SpT: micro-batched forwards (SPT_MB)
+export SPT_PY="$CODE/spt_python.sh"                           # SpT: micro-batched forwards (SPT_MB)
 export SAI2_MB="${SAI2_MB:-4}"                                # 8 OOMs on 16 GB (pre-flight)
-export AG_ROOT=/data1/Documents/from_github/alphagenome-pytorch
-export SAI2_ROOT=/data1/Documents/from_github/SpliceAI2
+# third-party clones come from the environment (AG_ROOT SAI2_ROOT SPT_ROOT PANGOLIN_ROOT); as run:
+# AG_ROOT=/data1/Documents/from_github/alphagenome-pytorch SAI2_ROOT=/data1/Documents/from_github/SpliceAI2
+# SPT_ROOT=~/Documents/cisplice/misc/splice_model_bench/tools/SpliceTransformer PANGOLIN_ROOT=$REPO/related-works/Pangolin
 export SAI2_CKPT=/data0/db/SpliceAI2_models/spliceai2_multispecies_13M_01/model.ckpt
 export SB_FT="$REPO/analysis/splicebert_ft/csp040.mlm-mrna-lncrna-ft/ckpt_flank0/csp040.seed2020.flank0.ckpt.pt"
 export SB_FT_NAME=splicebert.mlm-mrna-lncrna-ft.seed2020
@@ -38,7 +40,7 @@
 echo "=== csh019 lane $LANE @ $(date -Iseconds) host=$(hostname) cwd=$(pwd) ==="
 echo "runs=$RUNS manifest=$MANIFEST nshuf=$NSHUF score_extra=$SCORE_EXTRA py=$PY"
 echo "ag_mb=${AG_MB:-default} sai2_mb=${SAI2_MB:-default} sb_mb=${SB_MB:-default}"
-D=scripts/run_csh010_randi.sh
+D="$CODE/../run_csh010_randi.sh"
 case "$LANE" in
   1) MODELS=spliceai2 bash "$D" ;;
   2) MODELS="alphagenome_ft alphagenome" bash "$D" ;;
```

## `shuffle_test/mrna/csh019/queue_exact.sh`

code from this repo (run_lane.sh, check_scores.py, lncrna/run_control_exact.sh run in the csh020 folder, variant_effect/splicebert/csp056/score_exact.sh); csh019 run folder + log in the analysis repo; removed: step 2 (lncRNA-only deletions) and step 6's csp056 SpliceAI2 deletions (arms not released); step 3 without the HW-3 smoke gate (release scorer is exact only)

```diff
--- /data1/Documents/cisplice/cisplice/analysis/shuffle-test/canonical-cohort/csh019.stopfree_plain_p3nt_exact/queue_exact.sh
+++ shuffle_test/mrna/csh019/queue_exact.sh
@@ -5,27 +5,34 @@
 # only starts after its HW-3 smoke reproduced the stored +/-3 file (check_scores.py del --ref).
 #   1  csh019 lane 4   SpliceAI series + genuine Pangolin, SpliceBERT pair, joint, lncbase
 #   2  csp056          lncRNA-only s0-s4 exact deletions (extended_fig_lncRNA-only/score_exact.sh)
-#   3  csp056          SpliceBERT gtex.2020 v1-scorer exact deletions (splicebert_ft/csp056.../score_exact.sh)
+#                      -- removed in the release copy (the lncRNA-only arm is not released)
+#   3  csp056          SpliceBERT gtex.2020 v1-scorer exact deletions (splicebert_ft/csp056.../score_exact.sh
+#                      = ../../../variant_effect/splicebert/csp056/score_exact.sh)
 #   4  csh019 lane 3, lane 2   SpT pair, AG pair (+ check vs csh017)
-#   5  csh020          5 non-SpliceAI2 lncRNA-control models (supp_lncRNA-shuffle-control/run_control_exact.sh)
+#   5  csh020          5 non-SpliceAI2 lncRNA-control models (supp_lncRNA-shuffle-control/run_control_exact.sh
+#                      = ../../lncrna/run_control_exact.sh)
 #   6  SpliceAI2       csh019 lane 1; csh020 spliceai2 (3 shards + merge); csp056 sai2.base.m01 deletions
+#                      (the deletions, spliceai2_ft/.../score_sai2_exact.sh, removed in the release copy)
 # Usage (lab0, from anywhere): nohup bash queue_exact.sh > /dev/null 2>&1 &
 #   STEPS="4 5" bash queue_exact.sh      # a subset, in the order given
-# Log: queue_exact.<ts>.log beside this file (each step also logs beside its outputs).
+# Log: queue_exact.<ts>.log in the csh019 run folder (each step also logs beside its outputs).
+# Release copy: code from this repo, run folders (data) still in the analysis repos; no HW-3
+# smoke gates (the release deletion scorers read the exact site only).
 #
 # Author: Ken Chen (chenkenbio@gmail.com)
 set -uo pipefail
-HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"            # csh019 folder
-CANON="$(cd "$HERE/.." && pwd)"
-C="$HOME/Documents/cisplice/cisplice"
+CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"            # this repo's shuffle_test/mrna/csh019/
+LORIS_REPO="$(cd "$CODE/../../.." && pwd)"                       # this repo
+C="$HOME/Documents/cisplice/cisplice"                            # analysis repo: data only
+CANON="$C/analysis/shuffle-test/canonical-cohort"
+HERE="$CANON/csh019.stopfree_plain_p3nt_exact"                   # csh019 folder
 FIG="$HOME/Documents/cisplice/cisplice-manuscript/figures"
-LNC="$FIG/extended_fig_lncRNA-only"
 CTRL="$FIG/supp_lncRNA-shuffle-control"
-SB="$C/analysis/splicebert_ft/csp056.opensplice_exact"
-SAI2="$C/analysis/spliceai2_ft/mpra-eval/csp056.opensplice_exact"
+CTRL_SH="$LORIS_REPO/shuffle_test/lncrna/run_control_exact.sh"   # run in $CTRL (reads data/ there)
+SB="$LORIS_REPO/variant_effect/splicebert/csp056"                # score_exact.sh writes beside itself
 PYB="$HOME/opt/miniforge3/bin/python"
-CHECK="$PYB $HERE/check_scores.py"
-STEPS="${STEPS:-1 2 3 4 5 6}"
+CHECK="$PYB $CODE/check_scores.py"
+STEPS="${STEPS:-1 3 4 5 6}"
 TS="$(date +%Y%m%d_%H%M%S)"
 exec > >(tee -a "$HERE/queue_exact.$TS.log") 2>&1
 echo "=== csh019 queue @ $(date -Iseconds) host=$(hostname) cwd=$(pwd) steps=[$STEPS] ==="
@@ -37,48 +44,33 @@
   if "$@"; then echo "    [$label] OK in $((SECONDS - t0)) s"; return 0; fi
   echo "!!! [$label] FAILED after $((SECONDS - t0)) s"; FAILED+=("$label"); return 1
 }
-lane() { (cd "$CANON" && bash "$HERE/run_lane.sh" "$1"); }
+lane() { (cd "$CANON" && bash "$CODE/run_lane.sh" "$1"); }
+ctrl() { (cd "$CTRL" && "$@"); }  # run a command in the csh020 folder
 check_csh019() { (cd "$CANON" && $CHECK shuffle --new "$HERE" --old csh017.stopfree_plain_p3nt "$@"); }
 check_csh020() { $CHECK shuffle --new "$CTRL/data/scores/csh020.shuffle_p3nt_exact" \
                    --old "$CTRL/data/scores/csh018.shuffle_p3nt"; }
-LNC_M=("$LNC"/data/scores/opensplice_exact/del/preds/lncbase.s{0,1,2,3,4}.tsv)
 
 for step in $STEPS; do
   case "$step" in
     1) run "csh019 lane 4" lane 4 ;;
-    2) if run "csp056 lncbase smoke hw3" env LIMIT=500 HW=3 bash "$LNC/score_exact.sh" \
-          && run "csp056 lncbase smoke check" $CHECK del \
-               --pred "$LNC/data/scores/opensplice_exact/del.smoke_hw3/preds/lncbase.s0.tsv" \
-               --n-rows 500 --ref "$LNC/data/scores/opensplice_del/lncbase.s0.tsv"; then
-         run "csp056 lncbase full" bash "$LNC/score_exact.sh" \
-           && run "csp056 lncbase check" $CHECK del --pred "${LNC_M[@]}" \
-                --ens "$LNC/data/scores/opensplice_exact/del/preds/lncbase.ens.tsv" --n-rows 283761 \
-                --log "$(ls -t "$LNC"/data/scores/opensplice_exact/del/logs/score.*.log | head -1)"
-       fi ;;
-    3) if run "csp056 splicebert smoke hw3" env LIMIT=500 HW=3 bash "$SB/score_exact.sh" \
-          && run "csp056 splicebert smoke check" $CHECK del --pred "$SB/smoke_hw3/gtex.2020.tsv" \
-               --n-rows 500 --ref "$C/analysis/splicebert_ft/eval_opensplice.v1/preds_indel/gtex.2020.tsv"; then
-         run "csp056 splicebert full" bash "$SB/score_exact.sh" \
-           && run "csp056 splicebert check" $CHECK del --pred "$SB/preds_indel/gtex.2020.tsv" \
-                --n-rows 283761 --log "$(ls -t "$SB"/logs/score_exact.2*.log | head -1)"
-       fi ;;
+    # 2) csp056 lncRNA-only deletions: removed in the release copy (arm not released)
+    3) # release copy: no HW-3 smoke gate (the release score_exact.sh reads the exact site only)
+       run "csp056 splicebert full" bash "$SB/score_exact.sh" \
+         && run "csp056 splicebert check" $CHECK del --pred "$SB/preds_indel/gtex.2020.tsv" \
+              --n-rows 283761 --log "$(ls -t "$SB"/logs/score_exact.2*.log | head -1)" ;;
     4) run "csh019 lane 3" lane 3; run "csh019 lane 2" lane 2
        run "csh019 check (lanes 2-4)" check_csh019 ;;
     5) for m in spliceai splicebert pangolin sptransformer alphagenome; do
-         run "csh020 $m" bash "$CTRL/run_control_exact.sh" "$m"
+         run "csh020 $m" ctrl bash "$CTRL_SH" "$m"
        done
        run "csh020 check (5 models)" check_csh020 ;;
     6) run "csh019 lane 1" lane 1
        run "csh019 check (all lanes)" check_csh019 --arm-members
-       for s in 0 1 2; do run "csh020 spliceai2 shard $s" env NSHARD=3 SHARD=$s bash "$CTRL/run_control_exact.sh" spliceai2; done
-       run "csh020 spliceai2 merge" env NSHARD=3 bash "$CTRL/run_control_exact.sh" spliceai2 merge
+       for s in 0 1 2; do run "csh020 spliceai2 shard $s" ctrl env NSHARD=3 SHARD=$s bash "$CTRL_SH" spliceai2; done
+       run "csh020 spliceai2 merge" ctrl env NSHARD=3 bash "$CTRL_SH" spliceai2 merge
        run "csh020 check (6 models)" check_csh020
-       if run "csp056 sai2 smoke hw3" env LIMIT=8 HW=3 bash "$SAI2/score_sai2_exact.sh" \
-          && run "csp056 sai2 smoke check" $CHECK del --pred "$SAI2/smoke_hw3/sai2.base.m01.indel.tsv" \
-               --n-rows 8 --ref "$C/analysis/spliceai2_ft/mpra-eval/eval_opensplice/preds/sai2.base.m01.indel.tsv"; then
-         run "csp056 sai2 full" bash "$SAI2/score_sai2_exact.sh" \
-           && run "csp056 sai2 check" $CHECK del --pred "$SAI2/preds/sai2.base.m01.indel.tsv" --n-rows 70613
-       fi ;;
+       # csp056 sai2.base.m01 deletions (score_sai2_exact.sh): removed in the release copy
+       ;;
     *) echo "unknown step $step"; FAILED+=("step $step") ;;
   esac
 done
```

## `shuffle_test/mrna/csh019/check_scores.py`

ARM_MEMBERS inlined from the manuscript repo's figures/fig1_shuffling_test/style.py (was a file-path import); --noise default = the csh019 run folder in the analysis repo (was the script's own folder)

```diff
--- /data1/Documents/cisplice/cisplice/analysis/shuffle-test/canonical-cohort/csh019.stopfree_plain_p3nt_exact/check_scores.py
+++ shuffle_test/mrna/csh019/check_scores.py
@@ -25,7 +25,6 @@
 from __future__ import annotations
 
 import argparse
-import importlib.util
 import logging
 import re
 import sys
@@ -35,19 +34,33 @@
 
 LOGGER = logging.getLogger("check_scores")
 KEYS = ["exon_id", "handle", "member", "mode", "replicate", "codon_offset", "seed"]
-STYLE = Path.home() / "Documents/cisplice/cisplice-manuscript/figures/fig1_shuffling_test/style.py"
-NOISE = Path(__file__).resolve().parent / "preflight" / "preflight.summary.tsv"
+# release copy: the csh019 run folder of the analysis repo (data), was this script's own folder
+NOISE = (Path.home() / "Documents/cisplice/cisplice/analysis/shuffle-test/canonical-cohort"
+         / "csh019.stopfree_plain_p3nt_exact/preflight/preflight.summary.tsv")
 # csh020 run suffix -> the csh017 group whose pre-flight noise envelope it shares
 NOISE_TWIN = {"spliceai_base": "spliceai_series", "pangolin_base": "spliceai_series"}
+# release copy: inlined from the manuscript repo's figures/fig1_shuffling_test/style.py
+# (ARM_MEMBERS, unchanged from backup c38a11d, 2026-11-11, through the csh019 run), which the
+# analysis copy imported by file path
+ARM_MEMBERS: dict[str, str] = {
+    "spliceai.base": "spliceai.base.m1", "spliceai.mrna": "spliceai.mrna.m1",
+    "spliceai.lncrna": "spliceai.lncrna.m1", "pangolin.base": "pangolin.base::t0r1",
+    "pangolin.mrna": "pangolin.mrna.r1t0", "pangolin.lncrna": "pangolin.lncrna.r1t0",
+    "sptransformer": "sptransformer", "alphagenome.S16384": "alphagenome.S16384",
+    "sptransformer.lncrna": "sptransformer.lncrna.fullFT.lr1e-4",
+    "alphagenome.base.S16384": "alphagenome.base.S16384",
+    "alphagenome.lncrna.S16384": "alphagenome.lncrna.S16384",
+    "spliceai2.base": "spliceai2.base.m01",
+    "splicebert.base": "splicebert.base.gtex2020",
+    "splicebert.lncrna": "splicebert.mlm-mrna-lncrna-ft.seed2020",
+    "fresp": "spliceai.lncrna.m1", "jointbase": "joint-base.s0.ep09",
+    "spliceai": "spliceai.base.m1", "lncbase": "lncbase.s0",
+}
 
 
 def arm_members() -> set[str]:
-    """``fig1_shuffling_test/style.ARM_MEMBERS`` weight names (read-only import)."""
-    spec = importlib.util.spec_from_file_location("fig1_shuffle_style", STYLE)
-    assert spec is not None and spec.loader is not None
-    mod = importlib.util.module_from_spec(spec)
-    spec.loader.exec_module(mod)
-    return set(mod.ARM_MEMBERS.values())
+    """``ARM_MEMBERS`` weight names (``fig1_shuffling_test/style.ARM_MEMBERS``, inlined above)."""
+    return set(ARM_MEMBERS.values())
 
 
 def noise_envelope(path: Path) -> dict[str, float]:
```

## `shuffle_test/lncrna/run_control.sh`

code from this repo (skill scripts -> shuffle_test/scripts, flag_pool.py / select_cohort.py beside it; PYTHONPATH and cwd -> this repo root); run folder (data/) = cwd; CODE_DIR -> ANALYSIS_REPO (data input CODING only)

```diff
--- /data1/Documents/cisplice/cisplice-manuscript/figures/supp_lncRNA-shuffle-control/run_control.sh
+++ shuffle_test/lncrna/run_control.sh
@@ -17,7 +17,7 @@
 #   check    rows per exon, shuffle-run reference P = screen P
 # Scorer / builder / analyzer = the codon-shuffle skill's scripts, called read-only.
 #
-# Usage (lab0 GPU; torch env for the scorer, base env otherwise):
+# Usage (lab0 GPU; torch env for the scorer, base env otherwise; from the run folder, which holds data/):
 #   SMOKE=1 bash run_control.sh        # 5 pool exons -> data/smoke/ (shuffles the pool itself)
 #   bash run_control.sh                # full run -> data/{cohort,scores}/
 #   STEPS="select shuffle check" bash run_control.sh   # resume from a step
@@ -26,16 +26,18 @@
 # Author: Ken Chen (chenkenbio@gmail.com)
 set -euo pipefail
 
-HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
-CODE_DIR="${CODE_DIR:-$HOME/Documents/cisplice/cisplice}"
+HERE="$PWD"                                                    # run folder (supp_lncRNA-shuffle-control/): data/
+CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"           # this repo's shuffle_test/lncrna/
+LORIS_REPO="$(cd "$CODE/../.." && pwd)"                        # this repo (vendored loris_core)
+ANALYSIS_REPO="$HOME/Documents/cisplice/cisplice"              # data input (CODING) only
 PY="$HOME/opt/miniforge3/envs/torch/bin/python"
 PY_BASE="$HOME/opt/miniforge3/bin/python"
-SKILL="$CODE_DIR/.claude/skills/cisplice_codon_shuffle_probe/scripts"
+SKILL="$LORIS_REPO/shuffle_test/scripts"                       # = the skill's scripts/
 LNC_GTF="$HOME/db/gencode/annotations/GRCh37/gencode.v50lift37.long_noncoding_RNAs.gtf.gz"
 ANN_GTF="$HOME/db/gencode/annotations/GRCh37/gencode.v50lift37.annotation.gtf.gz"
 GENOME37="$HOME/db/gencode/GRCh37/GRCh37.primary_assembly.genome.fa.h5"
 CPC2="$HOME/Documents/cisplice/cisplice-data/data/lncRNA-review/cpc2_codingfree/cpc2_removed_genes.tsv"
-CODING="$CODE_DIR/analysis/shuffle-test/canonical-cohort/csh015.stopfree_plain/m20.spliceai_series/tracks/shuffle_scores.parquet"
+CODING="$ANALYSIS_REPO/analysis/shuffle-test/canonical-cohort/csh015.stopfree_plain/m20.spliceai_series/tracks/shuffle_scores.parquet"
 HANDLE="spliceai.base.m1"
 CHROMS="$(echo chr{1..22} chrX chrY | tr ' ' ',')"
 PER_BIN="${PER_BIN:-200}"
@@ -66,11 +68,11 @@
 done
 echo "--- sha256 (inputs, scripts)"
 sha256sum "$LNC_GTF" "$CPC2" "$SKILL/build_lncrna_exon_set.py" "$SKILL/run_shuffle_test.py" \
-  "$HERE/flag_pool.py" "$HERE/select_cohort.py"
+  "$CODE/flag_pool.py" "$CODE/select_cohort.py"
 
-export PYTHONPATH="$CODE_DIR${PYTHONPATH:+:$PYTHONPATH}"
+export PYTHONPATH="$LORIS_REPO${PYTHONPATH:+:$PYTHONPATH}"
 export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONWARNINGS=ignore
-cd "$CODE_DIR"
+cd "$LORIS_REPO"
 
 # score <manifest> <n_shuffles> <out parquet>: the skill scorer, SpliceAI base m1 only
 score() {
@@ -87,12 +89,12 @@
       "$PY_BASE" "$SKILL/build_lncrna_exon_set.py" --gtf "$LNC_GTF" --genome-h5 "$GENOME37" \
         --cpc2 "$CPC2" --chroms "$CHROMS" --min-exon-len 100 --max-exon-len 4999 \
         -n "$N_POOL" --margin 20 --min-region-len 30 --seed 0 -o "$COH/pool.manifest.tsv"
-      "$PY_BASE" "$HERE/flag_pool.py" --manifest "$COH/pool.manifest.tsv" --gtf "$ANN_GTF" \
+      "$PY_BASE" "$CODE/flag_pool.py" --manifest "$COH/pool.manifest.tsv" --gtf "$ANN_GTF" \
         --out "$COH/pool.tsv" ;;
     screen)
       score "$COH/pool.tsv" 0 "$SCREEN/tracks/shuffle_scores.parquet" ;;
     select)
-      "$PY_BASE" "$HERE/select_cohort.py" --pool "$COH/pool.tsv" \
+      "$PY_BASE" "$CODE/select_cohort.py" --pool "$COH/pool.tsv" \
         --screen "$SCREEN/tracks/shuffle_scores.parquet" --coding "$CODING" \
         --member "$HANDLE" --per-bin "$PER_BIN" --seed 0 --outdir "$COH" ;;
     shuffle)
```

## `shuffle_test/lncrna/run_control_exact.sh`

code from this repo (skill scripts, csh019 spt_python.sh; PYTHONPATH and cwd -> this repo root); run folder (data/) = cwd; third-party clones from the environment (AG_ROOT, SPLICEAI2_ROOT, PANGOLIN_ROOT, SPT_ROOT; csh020 values in a comment); CODE_DIR -> ANALYSIS_REPO (SpliceBERT checkpoint only)

```diff
--- /data1/Documents/cisplice/cisplice-manuscript/figures/supp_lncRNA-shuffle-control/run_control_exact.sh
+++ shuffle_test/lncrna/run_control_exact.sh
@@ -11,7 +11,7 @@
 # are what reproduce csh018's SpliceAI2 sequences.
 #   spliceai2 (3 shards + merge)  pangolin  alphagenome  splicebert  spliceai  sptransformer
 #
-# Usage (lab0, from this folder):
+# Usage (lab0, from the run folder, which holds data/):
 #   for m in spliceai splicebert pangolin sptransformer alphagenome; do bash run_control_exact.sh $m; done
 #   for s in 0 1 2; do NSHARD=3 SHARD=$s bash run_control_exact.sh spliceai2; done
 #   NSHARD=3 bash run_control_exact.sh spliceai2 merge
@@ -21,41 +21,45 @@
 set -euo pipefail
 
 MODEL="${1:?usage: bash run_control_exact.sh <spliceai2|pangolin|alphagenome|splicebert|sptransformer|spliceai> [score|merge]}"
-HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
-CODE_DIR="${CODE_DIR:-$HOME/Documents/cisplice/cisplice}"
-SKILL="$CODE_DIR/.claude/skills/cisplice_codon_shuffle_probe/scripts"
+HERE="$PWD"                                                    # run folder (supp_lncRNA-shuffle-control/): data/
+CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"           # this repo's shuffle_test/lncrna/
+LORIS_REPO="$(cd "$CODE/../.." && pwd)"                        # this repo (vendored loris_core)
+ANALYSIS_REPO="$HOME/Documents/cisplice/cisplice"              # data inputs (checkpoints) only
+SKILL="$LORIS_REPO/shuffle_test/scripts"                       # = the skill's scripts/
 GENOME37="$HOME/db/gencode/GRCh37/GRCh37.primary_assembly.genome.fa.h5"
 ID=csh020; MARGIN=3; MAN="$HERE/data/cohort/manifest.margin3.plain.tsv"
 ROOT="$HERE/data/scores/csh020.shuffle_p3nt_exact"; EXTRA=(--anchor-split)
 TORCH="$HOME/opt/miniforge3/envs/torch/bin/python"
 ANALYZE_PY="${ANALYZE_PY:-$HOME/opt/miniforge3/bin/python}"
-AG_ROOT=/data1/Documents/from_github/alphagenome-pytorch
-SPT_PY="$CODE_DIR/analysis/shuffle-test/canonical-cohort/csh019.stopfree_plain_p3nt_exact/spt_python.sh"
+# third-party clones come from the environment; as run: AG_ROOT=/data1/Documents/from_github/alphagenome-pytorch
+# SPLICEAI2_ROOT=/data1/Documents/from_github/SpliceAI2 PANGOLIN_ROOT=$ANALYSIS_REPO/related-works/Pangolin
+# SPT_ROOT=~/Documents/cisplice/misc/splice_model_bench/tools/SpliceTransformer
+AG_ROOT="${AG_ROOT:-}"; SPLICEAI2_ROOT="${SPLICEAI2_ROOT:-}"; PANGOLIN_ROOT="${PANGOLIN_ROOT:-}"; SPT_ROOT="${SPT_ROOT:-}"
+SPT_PY="$LORIS_REPO/shuffle_test/mrna/csh019/spt_python.sh"
 
 case "$MODEL" in
   spliceai2)  # one checkpoint -> member spliceai2.base.m01 (the adapter drops the .ens)
     py="$TORCH"; suffix=spliceai2_base
-    args=(--spliceai2 spliceai2.base.ens --spliceai2-root /data1/Documents/from_github/SpliceAI2
+    args=(--spliceai2 spliceai2.base.ens --spliceai2-root "$SPLICEAI2_ROOT"
           --spliceai2-ckpt /data0/db/SpliceAI2_models/spliceai2_multispecies_13M_01/model.ckpt
           --spliceai2-micro-batch "${SAI2_MB:-4}") ;;
   pangolin)   # genuine published Pangolin, 12 nets (the figures read pangolin.base::t0r1)
     py="$TORCH"; suffix=pangolin_base
-    args=(--pangolin-orig pangolin.base.ens --pangolin-root "$CODE_DIR/related-works/Pangolin") ;;
+    args=(--pangolin-orig pangolin.base.ens --pangolin-root "$PANGOLIN_ROOT") ;;
   alphagenome)
     py="$TORCH"; suffix=alphagenome_S16384
     args=(--alphagenome alphagenome.S16384 --alphagenome-root "$AG_ROOT"
-          --alphagenome-weights "$AG_ROOT/weights/model_all_folds.safetensors"
+          --alphagenome-weights "${AG_ROOT:+$AG_ROOT/weights/model_all_folds.safetensors}"
           --alphagenome-length 16384 --alphagenome-micro-batch 8) ;;
   splicebert)  # base only
     py="$TORCH"; suffix=splicebert
-    args=(--splicebert-ckpt "splicebert.base.gtex2020=$CODE_DIR/analysis/splicebert_ft/splicebert/gtex_wrapped/SpliceBERT.SpliceAI-GTEx.2020.ckpt.pt"
+    args=(--splicebert-ckpt "splicebert.base.gtex2020=$ANALYSIS_REPO/analysis/splicebert_ft/splicebert/gtex_wrapped/SpliceBERT.SpliceAI-GTEx.2020.ckpt.pt"
           --splicebert-micro-batch 64) ;;
   spliceai)  # spliceai.base.m1
     py="$TORCH"; suffix=spliceai_base; args=(--handle spliceai.base.m1) ;;
   sptransformer)
     py="$SPT_PY"; suffix=sptransformer
-    args=(--sptransformer sptransformer
-          --sptransformer-root "$HOME/Documents/cisplice/misc/splice_model_bench/tools/SpliceTransformer") ;;
+    args=(--sptransformer sptransformer --sptransformer-root "$SPT_ROOT") ;;
   *) echo "unknown model: $MODEL" >&2; exit 2 ;;
 esac
 PY="${PY:-$py}"
@@ -85,9 +89,9 @@
 echo "--- sha256 (scorer, manifest)"
 sha256sum "$SKILL/run_shuffle_test.py" "$SKILL/analyze_shuffle.py" "$MAN"
 
-export PYTHONPATH="$CODE_DIR${PYTHONPATH:+:$PYTHONPATH}"
+export PYTHONPATH="$LORIS_REPO${PYTHONPATH:+:$PYTHONPATH}"
 export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONWARNINGS=ignore
-cd "$CODE_DIR"
+cd "$LORIS_REPO"
 
 if [[ "$ACTION" == score ]]; then
   echo "py=$PY ($("$TORCH" -c 'import torch; print(torch.__version__, torch.cuda.get_device_name(0))'))"
```

## Appendix: upstream history of `run_shuffle_test.py` (not a release patch)

The manuscript runs csh019 / csh020 used the analysis-repo scorer at backup commit `2f189c3`
(sha256 `694a89dd02aa0c91b6bdc74efb8733987029d0c59e08088173061876f450b363`, logged by
`lncrna/run_control_exact.sh`) with `--site-halfwidth 0`. The released file is the later working
copy (sha256 `178f784ad31e0c323413fd54a339a5c4ba23e73bdb316fe1d29d0941c74bd46f`) plus the import
patch above. Below: `git diff 2f189c3 -- <scorer>` in the analysis repo (2f189c3 → 247e180: the
`--site-halfwidth` flag removed, the read hard-coded to the site, `_window_max(..., 0)`, the same
call the old code made with `--site-halfwidth 0`; 247e180 → working copy: the `--perm-table`
replay stop `assert` reads the exon bases only). No score changes.

```diff
diff --git a/.claude/skills/cisplice_codon_shuffle_probe/scripts/run_shuffle_test.py b/.claude/skills/cisplice_codon_shuffle_probe/scripts/run_shuffle_test.py
index a5a13fe..e6005dc 100755
--- a/.claude/skills/cisplice_codon_shuffle_probe/scripts/run_shuffle_test.py
+++ b/.claude/skills/cisplice_codon_shuffle_probe/scripts/run_shuffle_test.py
@@ -18,12 +18,14 @@ from ``stopfree_perms.py`` (no in-frame stop gained); everything else is unchang
 ``cds_grid0`` column (csh015: a ``--no-frame`` plain span off the codon grid) gives the CDS
 grid of the replay stop check. A table row whose span is a **sub-span** of the manifest span
 (csh017 ``--anchor-split``: length a multiple of ``k``, the leftover bases held in place)
-shuffles only that sub-span; the stop check stays on the whole manifest span.
+shuffles only that sub-span; the stop check stays on the whole manifest span. The replay
+stop check reads the exon bases only, as the perms scripts do (2026-11-22, csh021 0 nt margin).
 ``--anchor-split`` (opt-in, csh018) does the same for the seeded shuffles: replicates
 ``r < n // 2`` shuffle ``[s, e - rem)``, the rest ``[s + rem, e)`` (``rem = (e - s) % k``).
 Every variant + the original share one length, so a single batched forward per model
 member per exon yields all their donor (5'SS) and acceptor (3'SS) probabilities, read
-with the repo's validated ``_window_max`` (+/-``site_halfwidth``) idiom.
+at the exact site: P of the annotated base (``_window_max(..., 0)``). The +/-3 window-max
+readout (``--site-halfwidth``) was removed 2026-11-19; reproduce it at backup 2f189c3.
 
 Window geometry (``flank = member.flanking_size`` = 5000, ``pad = --site-pad``):
 
@@ -33,9 +35,7 @@ Window geometry (``flank = member.flanking_size`` = 5000, ``pad = --site-pad``):
     acceptor read at output idx  pad           (exon's first sense base)
     donor    read at output idx  pad+exon_len-1 (exon's last sense base)
 
-The ``pad`` keeps both sites >= ``pad`` bp off the output-window edge, so the
-``+/-site_halfwidth`` read never clips (and absorbs SpliceAI's +/-1 site-labeling
-convention). Output = one tidy Parquet, one row per (exon x handle x mode x replicate);
+The ``pad`` keeps both sites >= ``pad`` bp off the output-window edge. Output = one tidy Parquet, one row per (exon x handle x mode x replicate);
 ``--per-member`` additionally writes each ensemble member's own row.
 
 Models come from ``--handle`` (frozen loris_spliceai_series release), ``--ckpt
@@ -231,11 +231,11 @@ def build_variants(
         dicts (``codon_offset = 0`` for the original + aligned rows, ``δ`` for disrupted;
         a disrupted row's ``seed`` equals its ``δ = 0`` replicate's).
     """
-    abs_start = window_offset + region_start
-    abs_end = window_offset + region_end
     aligned_len = region_end - region_start
-    # CDS codon grid inside `codes` for the replay stop check
-    grid = abs_start % 3 if stop_grid is None else (window_offset + stop_grid) % 3
+    # replay stop check on the exon bases only, exon-local CDS grid (as stopfree_*perms.py):
+    # on the whole window a span within 2 nt of an exon end also reads triplets with intron
+    # bases (e.g. exon -2, -1 + the donor's +1 G: TA|G), which are not mRNA codons (csh021 0 nt)
+    grid = region_start % 3 if stop_grid is None else stop_grid % 3
     chunk_spans = chunk_spans or {}
     assert not (chunk_spans and codon_disrupt_offsets), "sub-span replay has no δ rows"
     rows = [codes]
@@ -247,8 +247,9 @@ def build_variants(
             perm = None if chunk_orders is None else chunk_orders[(k, r)]
             a, b = chunk_spans.get((k, r), (region_start, region_end))      # held leftover (csh017)
             rows.append(block_shuffle(codes, window_offset + a, window_offset + b, k, rng, perm=perm))
-            # a replayed stop-free order must stay stop-free on the scored window (CDS grid)
-            assert perm is None or inframe_stops(rows[-1], grid, abs_start, abs_end) == 0, \
+            # a replayed stop-free order must stay stop-free on the exon (CDS grid)
+            assert perm is None or inframe_stops(
+                rows[-1][window_offset:window_offset + exon_len], grid, region_start, region_end) == 0, \
                 f"exon_index={exon_index} k={k} r={r}: replayed order gains an in-frame stop"
             meta.append({"mode": f"k{k}", "replicate": r, "seed": seed, "codon_offset": 0})
     # codon-disrupting off-frame variants: register-preserving k in {3, 6} only (k=9 excluded).
@@ -268,7 +269,8 @@ def build_variants(
                 rng = np.random.default_rng(seed)
                 perm = None if chunk_orders is None else chunk_orders[(k, r)]
                 rows.append(block_shuffle(codes, s, e, k, rng, perm=perm))
-                assert perm is None or inframe_stops(rows[-1], grid, s, e) == 0, \
+                assert perm is None or inframe_stops(
+                    rows[-1][window_offset:window_offset + exon_len], grid, *sub) == 0, \
                     f"exon_index={exon_index} k={k} r={r} δ={delta:+d}: replayed order gains an in-frame stop"
                 meta.append({"mode": f"k{k}", "replicate": r, "seed": seed, "codon_offset": delta})
     return np.stack(rows, axis=0), meta
@@ -280,11 +282,10 @@ def score_window_batch(
     batch: torch.Tensor,
     donor_idx: int,
     acceptor_idx: int,
-    halfwidth: int,
     device: str,
     use_amp: bool,
 ) -> tuple[np.ndarray, np.ndarray]:
-    """Return per-variant donor & acceptor probabilities for one model member.
+    """Return per-variant donor & acceptor probabilities at the exact site, one member.
 
     Parameters
     ----------
@@ -293,9 +294,8 @@ def score_window_batch(
     batch : torch.Tensor
         ``(B, 4, L)`` one-hot input (original + shuffles for one exon).
     donor_idx, acceptor_idx : int
-        Output-window indices of the donor / acceptor sites (same for every row).
-    halfwidth : int
-        +/-bp max-read window around each site.
+        Output-window indices of the donor / acceptor sites (same for every row); P is
+        read at these bases only.
     device : str
         Torch device.
     use_amp : bool
@@ -317,8 +317,8 @@ def score_window_batch(
     b = prob.shape[0]
     d_idx = torch.full((b,), donor_idx, dtype=torch.long, device=device)
     a_idx = torch.full((b,), acceptor_idx, dtype=torch.long, device=device)
-    donor = _window_max(prob, d_idx, halfwidth, DONOR).cpu().numpy()
-    acceptor = _window_max(prob, a_idx, halfwidth, ACCEPTOR).cpu().numpy()
+    donor = _window_max(prob, d_idx, 0, DONOR).cpu().numpy()  # halfwidth 0 = the site itself
+    acceptor = _window_max(prob, a_idx, 0, ACCEPTOR).cpu().numpy()
     return donor, acceptor
 
 
@@ -454,7 +454,7 @@ def process_exon(
     acc_mat = np.empty_like(donor_mat)
     for mi, member in enumerate(members):
         donor_mat[mi], acc_mat[mi] = score_window_batch(
-            member, batch, donor_idx, acceptor_idx, args.site_halfwidth, device, use_amp
+            member, batch, donor_idx, acceptor_idx, device, use_amp
         )
 
     donor_mean = donor_mat.mean(axis=0)
@@ -801,8 +801,6 @@ def parse_args() -> argparse.Namespace:
                    help="replicates per block size k (and per (k, δ) disrupting variant; default 20).")
     p.add_argument("--site-pad", type=int, default=10,
                    help="bp the sites are kept off the output-window edge (default 10).")
-    p.add_argument("--site-halfwidth", type=int, default=3,
-                   help="+/-bp max-read window around each site (default 3, matches the csp001 scorer).")
     p.add_argument("--margin", type=int, default=DEFAULT_MARGIN, help="exonic junction margin (bp).")
     p.add_argument("--min-shuffle-codons", type=int, default=MIN_SHUFFLE_CODONS,
                    help="minimum shuffleable codons per exon (in the codon-test span when "
@@ -928,9 +926,9 @@ def main() -> None:
                            "ckpts": [c.strip() for c in args.spliceai2_ckpt.split(",") if c.strip()],
                            "micro_batch": args.spliceai2_micro_batch}))
     logger.info("arms=%s block_sizes=%s codon_disrupt_offsets=%s n_shuffles=%d site_pad=%d "
-                "site_halfwidth=%d per_member=%s",
+                "readout=exact per_member=%s",
                 [a[0] for a in arm_specs], args.block_sizes, args.codon_disrupt_offsets,
-                args.n_shuffles, args.site_pad, args.site_halfwidth, args.per_member)
+                args.n_shuffles, args.site_pad, args.per_member)
 
     perms = None
     if args.perm_table:
```

`loris/shuffle.py` (imported instead of the skill's `shuffle_sequence.py`) equals `shuffle_sequence.py` up to its CLI demo: the only other difference is the dropped `import argparse`, so the import swap changes no function.

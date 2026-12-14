# Patches in `periodicity/`

Files listed in `MANIFEST.tsv` as `new` are written for the release. Diffs below: source (`---`, absolute path in the manuscript repo) vs. the released copy (`+++`, repo-relative). For the compute-only extracts the diff compares the copied functions only (plotting code not copied).

All copies: package and skill-copy names renamed to `loris_core` / `loris_*` (identifiers only; source paths unchanged); reversing the rename reproduces the source bytes. The diffs below use the new names on both sides.

## `periodicity/fig1_pwm/compute_site_pwm.py`

fig1 style import replaced by inlined constants (HERE, BASE_ORDER, PHASES) + RUNS; GTF / GENOME from --gtf / --genome (new add_ref_args / set_refs, used by the other fig1 scripts); default outdir runs/periodicity/fig1_pwm/compute

```diff
--- /data1/Documents/cisplice/cisplice-manuscript/figures/fig1_pwm/compute_site_pwm.py
+++ periodicity/fig1_pwm/compute_site_pwm.py
@@ -37,6 +37,10 @@
 the GTF ``frame`` (as in ``cds_phase()``). CDS codon usage (mRNA): in-frame codon counts
 over each transcript's spliced CDS (the +-1 offset-shuffle schematic).
 
+Release copy: the GTF and the GRCh37 genome HDF5 are CLI args (``--gtf``, ``--genome``;
+:func:`add_ref_args` / :func:`set_refs`, also used by the other ``compute_*`` scripts here);
+default outputs under ``<repo>/runs/periodicity/fig1_pwm/compute/``.
+
 Outputs (``--outdir``, default ``data/compute/``): ``<biotype>.sites.parquet`` (one
 row per site with its window sequence), ``<biotype>.junctions.parquet`` (one row per
 spliced junction with its 2F-nt mature window), ``<biotype>.pwm.tsv`` (long format,
@@ -65,12 +69,17 @@
 import polars as pl
 from statsmodels.stats.proportion import proportion_confint
 
-sys.path.insert(0, str(Path(__file__).resolve().parent))
-from style import BASE_ORDER, GENOME, HERE, PHASES, REF  # noqa: E402
+# release copy: fig1 style constants inlined; GTF / GENOME are set from --gtf / --genome
+HERE = Path(__file__).resolve().parent
+RUNS = HERE.parents[1] / "runs" / "periodicity" / HERE.name  # default outputs (git-ignored)
+BASE_ORDER: tuple[str, ...] = ("A", "C", "G", "U")
+PHASES: tuple[int, ...] = (0, 1, 2)
+# GRCh37 genome as HDF5: one uint8 array per chrom, N/A/C/G/T = 0/1/2/3/4 (set_refs)
+GENOME = Path("GRCh37.primary_assembly.genome.fa.h5")
 
 LOGGER = logging.getLogger("compute_site_pwm")
 
-GTF = REF / "gencode.v50lift37.annotation.gtf.gz"
+GTF = Path("gencode.v50lift37.annotation.gtf.gz")  # set_refs (--gtf)
 CHROMS = [f"chr{i}" for i in range(1, 23)] + ["chrX", "chrY"]
 TX_TYPE = {"mrna": "protein_coding", "lncrna": "lncRNA"}
 SITES = ("donor", "acceptor")
@@ -86,6 +95,24 @@
 A, C, G, T = 1, 2, 3, 4
 
 
+def add_ref_args(parser: argparse.ArgumentParser) -> None:
+    """Release copy: add the ``--gtf`` / ``--genome`` arguments (public inputs)."""
+
+    parser.add_argument("--gtf", required=True,
+                        help="GENCODE v50lift37 annotation GTF (gencode.v50lift37.annotation.gtf.gz)")
+    parser.add_argument("--genome", required=True,
+                        help="GRCh37 primary assembly as HDF5 (one uint8 array per chrom, "
+                        "N/A/C/G/T = 0..4; periodicity/fasta_to_h5.py)")
+
+
+def set_refs(args: argparse.Namespace) -> None:
+    """Release copy: point the module's ``GTF`` / ``GENOME`` at the files given on the CLI."""
+
+    global GTF, GENOME
+    GTF = Path(os.path.expandvars(os.path.expanduser(args.gtf)))
+    GENOME = Path(os.path.expandvars(os.path.expanduser(args.genome)))
+
+
 def setup_logging(log_path: Path) -> None:
     """Log to stderr and ``log_path`` with timestamps."""
 
@@ -613,8 +640,10 @@
     parser.add_argument("--flank", type=int, default=30, help="window half-width (nt)")
     parser.add_argument("--chroms", default=None,
                         help="comma-separated chromosome subset (smoke tests)")
-    parser.add_argument("--outdir", default=str(HERE / "data" / "compute"))
+    parser.add_argument("--outdir", default=str(RUNS / "compute"))
+    add_ref_args(parser)
     args = parser.parse_args()
+    set_refs(args)
 
     chroms = CHROMS
     if args.chroms:
```

## `periodicity/fig1_pwm/compute_periodicity.py`

style import -> compute_site_pwm (BASE_ORDER, PHASES, RUNS); --gtf / --genome (add_ref_args / set_refs); default src / outdir runs/periodicity/fig1_pwm/compute

```diff
--- /data1/Documents/cisplice/cisplice-manuscript/figures/fig1_pwm/compute_periodicity.py
+++ periodicity/fig1_pwm/compute_periodicity.py
@@ -73,10 +73,10 @@
 from compute_site_pwm import (  # noqa: E402
     CHROMS, fetch_windows, pct, read_annotation, to_long, to_strings,
 )
-from style import BASE_ORDER, HERE, PHASES  # noqa: E402
+from compute_site_pwm import BASE_ORDER, PHASES, RUNS, add_ref_args, set_refs  # noqa: E402  release copy
 
 LOGGER = logging.getLogger("compute_periodicity")
-SRC = HERE / "data" / "compute"  # written by compute_site_pwm.py
+SRC = RUNS / "compute"  # written by compute_site_pwm.py
 SITES = ("donor", "acceptor")
 GAP = 10  # nt between the splice site and the nearest window base (label +-10)
 DEFAULT_LENGTH = 21  # the untagged output name
@@ -255,7 +255,9 @@
     parser.add_argument("--seed", type=int, default=0, help="seed (shuffle + bootstrap)")
     parser.add_argument("--src", default=str(SRC), help="dir with <biotype>.sites.parquet")
     parser.add_argument("--outdir", default=str(SRC))
+    add_ref_args(parser)
     args = parser.parse_args()
+    set_refs(args)
     if args.offsets is not None:
         start, end = args.offsets
         L, gap = end - start, start + 1
```

## `periodicity/fig1_pwm/compute_periodicity_exon.py`

style import -> compute_site_pwm (GENOME set by set_refs, RUNS); --gtf / --genome; default outdir runs/periodicity/fig1_pwm/compute

```diff
--- /data1/Documents/cisplice/cisplice-manuscript/figures/fig1_pwm/compute_periodicity_exon.py
+++ periodicity/fig1_pwm/compute_periodicity_exon.py
@@ -51,10 +51,10 @@
 sys.path.insert(0, str(Path(__file__).resolve().parent))
 from compute_periodicity import s3nt, setup_logging  # noqa: E402
 from compute_site_pwm import CHROMS, COMPLEMENT, pct, read_annotation  # noqa: E402
-from style import GENOME, HERE  # noqa: E402
+import compute_site_pwm  # noqa: E402  release copy: GENOME / RUNS / add_ref_args / set_refs
 
 LOGGER = logging.getLogger("compute_periodicity")  # setup_logging configures this logger
-SRC = HERE / "data" / "compute"
+SRC = compute_site_pwm.RUNS / "compute"
 TRIM = 3  # nt left out at each exon end, as the .e3 site windows
 
 
@@ -154,7 +154,9 @@
     parser.add_argument("--whole", action="store_true",
                         help="score the whole exon (no trim, no 3' cut; s3nt_whole / "
                         "shuffle_expectation_whole); outputs <biotype>.periodicity.exon.whole.*")
+    compute_site_pwm.add_ref_args(parser)
     args = parser.parse_args()
+    compute_site_pwm.set_refs(args)
     outdir = Path(os.path.expandvars(os.path.expanduser(args.outdir)))
     name = f"{args.biotype}.periodicity.exon" + (".whole" if args.whole else "")
     setup_logging(outdir / f"{name}.log")
@@ -173,7 +175,7 @@
                 else f"exon offsets [{TRIM}, len - {TRIM}), cut to a multiple of 3")
     rng = np.random.default_rng(args.seed)
     rows, n_n = [], 0
-    with h5py.File(GENOME, "r") as f:
+    with h5py.File(compute_site_pwm.GENOME, "r") as f:
         for (chrom,), sub in exons.group_by(["chrom"], maintain_order=True):
             ds = f[chrom]
             assert isinstance(ds, h5py.Dataset)
```

## `periodicity/fig1_pwm/compute_periodicity_exon_match.py`

style.HERE -> compute_site_pwm.RUNS (default src / outdir runs/periodicity/fig1_pwm/compute)

```diff
--- /data1/Documents/cisplice/cisplice-manuscript/figures/fig1_pwm/compute_periodicity_exon_match.py
+++ periodicity/fig1_pwm/compute_periodicity_exon_match.py
@@ -49,10 +49,10 @@
 sys.path.insert(0, str(Path(__file__).resolve().parent))
 from compute_periodicity import boot_ci, setup_logging  # noqa: E402
 from compute_site_pwm import pct  # noqa: E402
-from style import HERE  # noqa: E402
+from compute_site_pwm import RUNS  # noqa: E402  release copy
 
 LOGGER = logging.getLogger("compute_periodicity")  # setup_logging configures this logger
-SRC = HERE / "data" / "compute"
+SRC = RUNS / "compute"
 BIOTYPES = ("mrna", "lncrna")
 NAME = "periodicity.exon_matched"
 
```

## `periodicity/fig1_codon_phase/compute_junction_phase.py`

fig1 style import replaced by inlined constants (HERE, PHASES) + RUNS; GTF from --gtf, SpliceAI / GTEx junction folder from --junc-dir (spliceai_gtex only); default outdir runs/periodicity/fig1_codon_phase/compute

```diff
--- /data1/Documents/cisplice/cisplice-manuscript/figures/fig1_codon_phase/compute_junction_phase.py
+++ periodicity/fig1_codon_phase/compute_junction_phase.py
@@ -32,6 +32,11 @@
 transcript; they form a fourth count group (``canonical``, main-figure set) next to
 all / constitutive / alternative (supplementary, all sites).
 
+Release copy: the GTF is a CLI arg (``--gtf``: v50lift37 for ``spliceai_gtex``, v50
+primary assembly for ``gencode_v50``), the SpliceAI / GTEx junction folder too
+(``--junc-dir``, ``spliceai_gtex`` only); default outputs under
+``<repo>/runs/periodicity/fig1_codon_phase/compute/``.
+
 Outputs (``--outdir``, default ``data/compute/``): ``<dataset>.junctions.parquet``,
 ``<dataset>.phase_counts.tsv`` (Wilson 95% CIs) and ``<dataset>.compute.log``.
 
@@ -55,25 +60,27 @@
 import polars as pl
 from statsmodels.stats.proportion import proportion_confint
 
-sys.path.insert(0, str(Path(__file__).resolve().parent))
-from style import HERE, PHASES, REF  # noqa: E402
+# release copy: fig1 style constants inlined; the GTF / junction folder come from the CLI
+HERE = Path(__file__).resolve().parent
+RUNS = HERE.parents[1] / "runs" / "periodicity" / HERE.name  # default outputs (git-ignored)
+PHASES: tuple[int, ...] = (0, 1, 2)
 
 LOGGER = logging.getLogger("compute_junction_phase")
 
 AUTOSOMES = [f"chr{i}" for i in range(1, 23)]
 DATASETS: dict[str, dict] = {
     "spliceai_gtex": {
-        "gtf": REF / "gencode.v50lift37.annotation.gtf.gz",
+        "gtf": "gencode.v50lift37.annotation.gtf.gz",  # --gtf
         "lift37": True,
         "chroms": AUTOSOMES,  # raw GTEx junctions cover chr1-22 only
     },
     "gencode_v50": {
-        "gtf": REF / "gencode.v50.primary_assembly.annotation.gtf.gz",
+        "gtf": "gencode.v50.primary_assembly.annotation.gtf.gz",  # --gtf
         "lift37": False,
         "chroms": AUTOSOMES + ["chrX", "chrY"],
     },
 }
-JUNC_DIR = REF / "junctions"
+JUNC_DIR = Path("junctions")  # --junc-dir (spliceai_gtex)
 GZIP = shutil.which("pigz") or "gzip"
 KEYS = ["chrom", "strand", "left", "right"]
 GTF_SCHEMA = {
@@ -467,10 +474,20 @@
     parser.add_argument("--dataset", required=True, choices=sorted(DATASETS))
     parser.add_argument("--chroms", default=None,
                         help="comma-separated chromosome subset (smoke tests)")
-    parser.add_argument("--outdir", default=str(HERE / "data" / "compute"))
+    parser.add_argument("--outdir", default=str(RUNS / "compute"))
+    parser.add_argument("--gtf", required=True,
+                        help="GENCODE GTF of the dataset (DATASETS[...]['gtf'] names the file)")
+    parser.add_argument("--junc-dir", default=None,
+                        help="spliceai_gtex only: folder with canonical_dataset.txt, "
+                        "gtex_dataset.txt and gtex_junctions/chr*.csv.gz")
     args = parser.parse_args()
+    if args.dataset == "spliceai_gtex" and args.junc_dir is None:
+        parser.error("--dataset spliceai_gtex needs --junc-dir")
+    global JUNC_DIR
+    if args.junc_dir:
+        JUNC_DIR = Path(os.path.expandvars(os.path.expanduser(args.junc_dir)))
 
-    cfg = DATASETS[args.dataset]
+    cfg = DATASETS[args.dataset] | {"gtf": Path(os.path.expandvars(os.path.expanduser(args.gtf)))}
     chroms = cfg["chroms"]
     if args.chroms:
         chroms = [c for c in chroms if c in set(args.chroms.split(","))]
```

## `periodicity/fig2_exon_gain_and_bias/compute_per_exon.py`

fig2 style import replaced by inlined constants (FAMILIES spliceai / pangolin, REGIONS, EPSILON); --data-dir -> exact_inputs.use_release_data; METRICS_SCRIPT / PARTITION_SKILL = the variant_effect/metrics copies; ARM_TSV empty (csp055 caches not released); exact_check skipped without REF_DELTA; default outdir runs/periodicity/fig2_exon_gain_and_bias/compute(.exact)

```diff
--- /data1/Documents/cisplice/cisplice-manuscript/figures/fig2_exon_gain_and_bias/compute_per_exon.py
+++ periodicity/fig2_exon_gain_and_bias/compute_per_exon.py
@@ -41,6 +41,12 @@
 as "base" from the csp055 lab caches (``ARM_TSV``), SpliceAI-LORIS as "ft" from ``PRED``;
 ``exact_check`` skipped (no ±3 reference), ``all_variants`` counts still asserted.
 
+Release copy: ``--exact`` reads the frames ``exact_inputs.use_release_data(--data-dir)`` derives
+from ``data/predictions/opensplice.tsv.gz``; metric code and partition skill are the copies in
+``variant_effect/metrics/``; families ``spliceai`` / ``pangolin`` only (the csp055 caches of
+``loris_vs_*`` are not released); ``exact_check`` (log only) is skipped without ``REF_DELTA``;
+default outdir ``<repo>/runs/periodicity/fig2_exon_gain_and_bias/compute.exact``.
+
 Author: Ken Chen (chenkenbio@gmail.com)
 """
 
@@ -60,8 +66,16 @@
 import numpy as np
 import polars as pl
 
-sys.path.insert(0, str(Path(__file__).resolve().parent))
-from style import ANALYSIS, EPSILON, FAMILIES, HERE, REGIONS  # noqa: E402
+# release copy: fig2 style constants inlined (FAMILIES: the released base / LORIS pairs)
+HERE = Path(__file__).resolve().parent
+ROOT = HERE.parents[1]  # repo root
+ANALYSIS = Path(os.path.expanduser("~/Documents/cisplice/cisplice"))  # source repo (--no-exact)
+FAMILIES: dict[str, dict[str, str]] = {
+    "spliceai": {"base": "spliceai.base.ens", "ft": "spliceai.lncrna.ens"},
+    "pangolin": {"base": "pangolin.base.ens12", "ft": "pangolin.lncrna.ens12"},
+}
+REGIONS: tuple[str, ...] = ("all", "exonic", "intronic")
+EPSILON = 0.02  # tie half-width of the per-exon ρ scatter
 
 LOGGER = logging.getLogger("compute_per_exon")
 FT = ANALYSIS / "analysis/spliceai-pangolin_FT"
@@ -69,8 +83,8 @@
 MPRA = FT / "mpra-eval/eval_opensplice_del/inputs/opensplice.mpra.partitioned.parquet"
 PRED = PBVT / "results/opensplice/predictions/predictions.parquet"  # SNV scores
 DEL_PRED = FT / "mpra-eval/eval_opensplice_del/inputs/predictions.parquet"  # deletion scores
-METRICS_SCRIPT = PBVT / "scripts/compute_group_metrics.py"
-PARTITION_SKILL = ANALYSIS / ".claude/skills/cisplice_partition_variants"
+METRICS_SCRIPT = ROOT / "variant_effect/metrics/helpers/compute_group_metrics.py"  # release copy
+PARTITION_SKILL = ROOT / "variant_effect/metrics/partition/loris_partition_variants"  # release copy
 EXON_DELTA = PBVT / "per-exon-delta/results"
 TRACKS = EXON_DELTA / "codon_shuffle/tracks"  # <family>.<arm>.keep<KEEP>.parquet
 TRACK_ARMS: dict[str, str] = {"base": "base", "ft": "lncrna"}  # our arm -> track arm
@@ -94,21 +108,20 @@
 EXACT = False  # set by use_exact() (--exact): ±3 reference checks become log-only
 # model -> csp055 exact-site lab cache (variant_id, score; inclusion-oriented 5-member mean,
 # every SNV and deletion) = extended_fig_training_arms/compute_opensplice_arms.LAB_EXACT
-ARM_TSV: dict[str, Path] = {
-    m: HERE.parent / "extended_fig_training_arms/data/scores/opensplice_exact/lab" / f"{m}.tsv"
-    for m in ("jointbase.ens", "spliceai.mrna.ens")
-}
+ARM_TSV: dict[str, Path] = {}  # release copy: the csp055 lab caches are not released
 ARM_FAMILIES: tuple[str, ...] = tuple(  # exact-only families (no ±3 references)
     f for f, arms in FAMILIES.items() if any(m in ARM_TSV for m in arms.values()))
 
 
-def use_exact() -> None:
-    """Swap ``MPRA`` / ``PRED`` / ``DEL_PRED`` for the csp052 exact-site inputs."""
+def use_exact(data_dir: Path) -> None:
+    """Swap ``MPRA`` / ``PRED`` / ``DEL_PRED`` for the exact-site inputs (release: derived
+    from ``data_dir``'s prediction tables by ``exact_inputs.use_release_data``)."""
 
     global MPRA, PRED, DEL_PRED, EXACT
-    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
+    sys.path.insert(0, str(ROOT / "variant_effect" / "metrics"))
     import exact_inputs  # noqa: E402  (only under --exact)
 
+    exact_inputs.use_release_data(data_dir)
     exact_inputs.check()
     MPRA, PRED, DEL_PRED = exact_inputs.MPRA, exact_inputs.PRED["snv"], exact_inputs.PRED["del"]
     EXACT = True
@@ -395,7 +408,9 @@
                         help="spliceai: SpliceAI -> FRESP; pangolin: base -> lncRNA-FT; "
                              "loris_vs_{joint,mrna}: joint training / SpliceAI(mRNA-FT) -> "
                              "SpliceAI-LORIS (exact only, ARM_TSV)")
-    parser.add_argument("--outdir", default=str(HERE / "data" / "compute"),
+    parser.add_argument("--data-dir", type=Path, default=ROOT / "data",
+                        help="release data/ (predictions/opensplice.tsv.gz)")
+    parser.add_argument("--outdir", default=str(ROOT / "runs" / "periodicity" / HERE.name / "compute"),
                         help="output dir for <family>.per_exon.tsv and the log")
     parser.add_argument("--min-var", type=int, default=5,
                         help="min variants of an exon in a region for its ρ (default 5)")
@@ -418,7 +433,7 @@
     LOGGER.info("cwd: %s", os.getcwd())
     LOGGER.info("log: %s", log)
     if args.exact:
-        use_exact()
+        use_exact(Path(os.path.expandvars(os.path.expanduser(args.data_dir))))
 
     mod = import_script("compute_group_metrics", METRICS_SCRIPT)
     LOGGER.info("metric code: %s", METRICS_SCRIPT)
@@ -443,6 +458,8 @@
         if EXACT:
             if args.family in ARM_FAMILIES:  # REF_DELTA / REF_WLT cover spliceai / pangolin only
                 LOGGER.info("%s: no ±3 reference, exact_check skipped", args.family)
+            elif not REF_DELTA.exists():  # release copy: the ±3 reference is not released
+                LOGGER.info("%s absent: exact_check (log only) skipped", REF_DELTA)
             else:
                 exact_check(rho, args.family)
         else:
```

## `periodicity/fig2_exon_gain_and_bias/compute_periodicity_exon.py`

--genome (GRCh38 HDF5) required; --data-dir -> exact_inputs.use_release_data; fidelity check vs the release run's fig1 output (--fig1-dir) with --genome37, else skipped; default outdir runs/periodicity/fig2_exon_gain_and_bias/compute(.exact)(.whole)

```diff
--- /data1/Documents/cisplice/cisplice-manuscript/figures/fig2_exon_gain_and_bias/compute_periodicity_exon.py
+++ periodicity/fig2_exon_gain_and_bias/compute_periodicity_exon.py
@@ -31,6 +31,12 @@
 L % 3 = 0); fidelity against fig1's ``mrna.periodicity.exon.whole.parquet``; default outdir
 gains ``.whole`` (``data/compute.exact.whole``).
 
+Release copy: ``--genome`` (GRCh38 HDF5) is required; ``--exact`` takes the exons from the
+frames ``exact_inputs.use_release_data(--data-dir)`` derives; the fidelity check re-scores the
+release run's ``fig1_pwm/compute_periodicity_exon.py`` output (``runs/periodicity/fig1_pwm/``)
+when ``--genome37`` is given and that output exists, otherwise it is skipped (logged); default
+outdir ``<repo>/runs/periodicity/fig2_exon_gain_and_bias/compute.exact[.whole]``.
+
 Author: Ken Chen (chenkenbio@gmail.com)
 """
 
@@ -50,13 +56,14 @@
 import polars as pl
 
 HERE = Path(__file__).resolve().parent
+ROOT = HERE.parents[1]  # release copy: repo root
 FT = Path(os.path.expanduser("~/Documents/cisplice/cisplice/analysis/spliceai-pangolin_FT"))
 EXONS = FT / "mpra-eval/eval_opensplice_del/inputs/opensplice.mpra.partitioned.parquet"
-GENOME = Path(os.path.expanduser("~/db/gencode/GRCh38/GRCh38.primary_assembly.genome.fa.h5"))
-FIG1 = HERE.parent / "fig1_pwm"
-FIG1_EXONS = FIG1 / "data/compute/mrna.periodicity.exon.parquet"  # fidelity check only
-FIG1_EXONS_WHOLE = FIG1 / "data/compute/mrna.periodicity.exon.whole.parquet"  # --whole
-FIG1_GENOME = Path(os.path.expanduser("~/db/gencode/GRCh37/GRCh37.primary_assembly.genome.fa.h5"))
+GENOME = Path("GRCh38.primary_assembly.genome.fa.h5")  # release copy: --genome
+FIG1 = ROOT / "runs" / "periodicity" / "fig1_pwm"  # release copy: the fig1_pwm/ outputs
+FIG1_EXONS = FIG1 / "compute/mrna.periodicity.exon.parquet"  # fidelity check only
+FIG1_EXONS_WHOLE = FIG1 / "compute/mrna.periodicity.exon.whole.parquet"  # --whole
+FIG1_GENOME: Path | None = None  # release copy: --genome37 (fidelity check only)
 N_FIDELITY = 500
 
 LOGGER = logging.getLogger("compute_periodicity_exon")
@@ -185,7 +192,12 @@
     ``whole``: against fig1's whole-exon table, with the whole-exon window and helpers.
     """
 
-    ref = pl.read_parquet(FIG1_EXONS_WHOLE if whole else FIG1_EXONS).head(N_FIDELITY)
+    src = FIG1_EXONS_WHOLE if whole else FIG1_EXONS
+    if FIG1_GENOME is None or not src.exists():  # release copy
+        LOGGER.info("fidelity check skipped (--genome37 %s, reference %s exists: %s)",
+                    FIG1_GENOME, src, src.exists())
+        return
+    ref = pl.read_parquet(src).head(N_FIDELITY)
     window = exon_window_whole if whole else exon_window
     worst, n_cut = 0.0, 0
     with h5py.File(FIG1_GENOME, "r") as f:
@@ -217,13 +229,15 @@
     return out
 
 
-def use_exact() -> None:
-    """Swap ``EXONS`` for the csp052 exact-site MPRA table (``exact_inputs.MPRA``)."""
+def use_exact(data_dir: Path) -> None:
+    """Swap ``EXONS`` for the exact-site MPRA table (``exact_inputs.MPRA``; release: derived
+    from ``data_dir`` by ``exact_inputs.use_release_data``)."""
 
     global EXONS
-    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
+    sys.path.insert(0, str(ROOT / "variant_effect" / "metrics"))
     import exact_inputs  # noqa: E402  (only under --exact)
 
+    exact_inputs.use_release_data(data_dir)
     exact_inputs.check()
     EXONS = exact_inputs.MPRA
     LOGGER.info("--exact: exons from %s", EXONS)
@@ -246,7 +260,16 @@
     )
     parser.add_argument("--min-exon", type=int, default=36,
                         help="minimum exon length (default 36, as Fig. 1: a >= 30-nt window)")
-    parser.add_argument("--outdir", default=str(HERE / "data" / "compute"))
+    parser.add_argument("--outdir", default=str(ROOT / "runs" / "periodicity" / HERE.name / "compute"))
+    parser.add_argument("--genome", required=True,
+                        help="GRCh38 primary assembly as HDF5 (one uint8 array per chrom, "
+                        "N/A/C/G/T = 0..4; periodicity/fasta_to_h5.py)")
+    parser.add_argument("--genome37", default=None,
+                        help="GRCh37 genome HDF5 for the fig1 fidelity check (skipped without)")
+    parser.add_argument("--fig1-dir", default=str(FIG1 / "compute"),
+                        help="fig1_pwm/compute_periodicity_exon.py outdir (fidelity reference)")
+    parser.add_argument("--data-dir", type=Path, default=ROOT / "data",
+                        help="release data/ (predictions/opensplice.tsv.gz)")
     parser.add_argument("--exact", action=argparse.BooleanOptionalAction, default=True,
                         help="on by default (2026-11-19; --no-exact: the retired ±3 readout); "
                         "csp052 exact-site inputs (exact_inputs.MPRA); default outdir "
@@ -255,6 +278,12 @@
                         help="score the whole exon (no trim, no 3' cut); default outdir gains "
                         ".whole (data/compute.exact.whole)")
     args = parser.parse_args()
+    global GENOME, FIG1_GENOME, FIG1_EXONS, FIG1_EXONS_WHOLE
+    GENOME = Path(os.path.expandvars(os.path.expanduser(args.genome)))
+    fig1_dir = Path(os.path.expandvars(os.path.expanduser(args.fig1_dir)))
+    FIG1_EXONS, FIG1_EXONS_WHOLE = (fig1_dir / FIG1_EXONS.name, fig1_dir / FIG1_EXONS_WHOLE.name)
+    if args.genome37:
+        FIG1_GENOME = Path(os.path.expandvars(os.path.expanduser(args.genome37)))
     if args.outdir == parser.get_default("outdir"):
         args.outdir += (".exact" if args.exact else "") + (".whole" if args.whole else "")
     outdir = Path(os.path.expandvars(os.path.expanduser(args.outdir)))
@@ -264,7 +293,7 @@
     LOGGER.info("cmd: %s", " ".join(map(shlex.quote, sys.argv)))
     LOGGER.info("cwd: %s", os.getcwd())
     if args.exact:
-        use_exact()
+        use_exact(Path(os.path.expandvars(os.path.expanduser(args.data_dir))))
     LOGGER.info("exons: %s", EXONS)
     LOGGER.info("genome: %s", GENOME)
 
```

## `periodicity/fig2_exon_gain_and_bias/compute_periodicity_variant.py`

--genome (GRCh38 HDF5) required; --data-dir -> exact_inputs.use_release_data; groups needing frame class / ANNOVAR rejected (NOT_RELEASED_GROUPS); --periodicity (exon table); ANALYSIS / ROOT from compute_per_exon; default outdir runs/periodicity/fig2_exon_gain_and_bias/variants(.exact)(.whole)

```diff
--- /data1/Documents/cisplice/cisplice-manuscript/figures/fig2_exon_gain_and_bias/compute_periodicity_variant.py
+++ periodicity/fig2_exon_gain_and_bias/compute_periodicity_variant.py
@@ -48,6 +48,14 @@
 asserts that the sampled variant_id column equals that TSV's, in order (all_exons: the
 ``--top-frac 1.0`` samples are the live ones).
 
+Release copy: ``--genome`` (GRCh38 HDF5) is required; ``--exact`` reads the frames
+``exact_inputs.use_release_data(--data-dir)`` derives from the release tables, where the
+deletion frame class is a stand-in built from ``del_stop_status`` (exact for ``del1_stop``,
+``del1`` and ``pooled``), so the groups that need the full frame class (``del1_fs``,
+``del3_inframe``) or ANNOVAR (``missense``, ``synonymous``, ``stop_snv``; not released) are
+rejected; ``--periodicity`` = the ``compute_periodicity_exon.py`` table (default: its release
+outdir); default outdir ``<repo>/runs/periodicity/fig2_exon_gain_and_bias/variants.exact[.whole]``.
+
 Author: Ken Chen (chenkenbio@gmail.com)
 """
 
@@ -72,10 +80,12 @@
 from compute_periodicity_exon import (  # noqa: E402
     GENOME, exon_window, exon_window_whole, fetch, score_window,
 )
-from style import ANALYSIS, HERE  # noqa: E402
+from compute_per_exon import ANALYSIS, ROOT  # noqa: E402  release copy (fig2 style inlined there)
 
 LOGGER = logging.getLogger("compute_periodicity_variant")
-PERIODICITY = HERE / "data/compute/opensplice.periodicity.exon.tsv"
+HERE = Path(__file__).resolve().parent
+RUNS = ROOT / "runs" / "periodicity" / HERE.name  # release copy: default outputs (git-ignored)
+PERIODICITY = RUNS / "compute/opensplice.periodicity.exon.tsv"
 # copied from fig2_opensplice_performance/compute_performance.py (FRAME, STOP_GAIN, IMPACT)
 FRAME = MPRA.parent / "deletion_frame.parquet"  # coding frame class of every deletion
 STOP_GAIN = HERE.parent / "fig1_1nt3nt_deletions/data/stop_gain/stop_gain.tsv"
@@ -96,6 +106,9 @@
     "pooled": (None, None, None, None),  # every exon-window variant, any type
     "del1": (1, None, None, None),  # every 1-nt deletion, any frame class (used in full)
 }
+#: release copy: groups whose frame class / ANNOVAR inputs the release does not carry
+NOT_RELEASED_GROUPS: tuple[str, ...] = ("missense", "synonymous", "stop_snv", "del1_fs",
+                                        "del3_inframe")
 TOL = 1e-12
 WHOLE = False  # --whole (use_whole): whole-exon window and scores
 
@@ -222,20 +235,22 @@
     return out.with_columns(d_excess=pl.col("excess_mut") - pl.col("excess_wt"))
 
 
-def use_exact() -> None:
-    """Swap the OpenSplice inputs for the csp052 exact-site ones (``exact_inputs``).
+def use_exact(data_dir: Path) -> None:
+    """Swap the OpenSplice inputs for the csp052 exact-site ones (``exact_inputs``; release:
+    derived from ``data_dir`` by ``exact_inputs.use_release_data``).
 
     ``MPRA``, ``FRAME``, ``STOP_GAIN``; ``PRED`` / ``DEL_PRED`` = ``exact_inputs.PRED`` snv /
     del; ``PERIODICITY`` = ``data/compute.exact`` (``compute_periodicity_exon.py --exact``).
     """
 
     global PRED, DEL_PRED, PERIODICITY
-    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
+    sys.path.insert(0, str(ROOT / "variant_effect" / "metrics"))
     import exact_inputs  # noqa: E402  (only under --exact)
 
+    exact_inputs.use_release_data(data_dir)
     exact_inputs.swap(sys.modules[__name__], ["MPRA", "FRAME", "STOP_GAIN"])
     PRED, DEL_PRED = exact_inputs.PRED["snv"], exact_inputs.PRED["del"]
-    PERIODICITY = HERE / "data/compute.exact/opensplice.periodicity.exon.tsv"
+    PERIODICITY = RUNS / "compute.exact/opensplice.periodicity.exon.tsv"
     LOGGER.info("--exact: MPRA %s, PRED %s, DEL_PRED %s, FRAME %s, STOP_GAIN %s, PERIODICITY %s",
                 MPRA, PRED, DEL_PRED, FRAME, STOP_GAIN, PERIODICITY)
 
@@ -271,7 +286,15 @@
     parser.add_argument("--top-frac", type=float, default=0.5,
                         help="keep exons with excess >= its 1 - top_frac quantile (default "
                         "0.5 = the median)")
-    parser.add_argument("--outdir", default=str(HERE / "periodicity_variants/data/compute"))
+    parser.add_argument("--outdir", default=str(RUNS / "variants"))
+    parser.add_argument("--genome", required=True,
+                        help="GRCh38 primary assembly as HDF5 (one uint8 array per chrom, "
+                        "N/A/C/G/T = 0..4; periodicity/fasta_to_h5.py)")
+    parser.add_argument("--data-dir", type=Path, default=ROOT / "data",
+                        help="release data/ (predictions/opensplice.tsv.gz)")
+    parser.add_argument("--periodicity", default=None,
+                        help="compute_periodicity_exon.py table (default: its default outdir "
+                        "under runs/, .exact / .whole as the flags)")
     parser.add_argument("--exact", action=argparse.BooleanOptionalAction, default=True,
                         help="on by default (2026-11-19; --no-exact: the retired ±3 readout); "
                         "csp052 exact-site inputs (exact_inputs) and data/compute.exact "
@@ -282,6 +305,10 @@
     parser.add_argument("--check-ids", default=None,
                         help="TSV whose variant_id column the sample must equal (in order)")
     args = parser.parse_args()
+    if args.group in NOT_RELEASED_GROUPS:
+        parser.error(f"--group {args.group}: needs inputs the release does not carry")
+    global GENOME
+    GENOME = Path(os.path.expandvars(os.path.expanduser(args.genome)))
     if args.outdir == parser.get_default("outdir"):
         args.outdir += (".exact" if args.exact else "") + (".whole" if args.whole else "")
     outdir = Path(os.path.expandvars(os.path.expanduser(args.outdir)))
@@ -292,9 +319,12 @@
     LOGGER.info("cmd: %s", " ".join(map(shlex.quote, sys.argv)))
     LOGGER.info("cwd: %s", os.getcwd())
     if args.exact:
-        use_exact()
+        use_exact(Path(os.path.expandvars(os.path.expanduser(args.data_dir))))
     if args.whole:
         use_whole()  # after use_exact: PERIODICITY = data/compute.exact.whole
+    if args.periodicity:  # release copy
+        global PERIODICITY
+        PERIODICITY = Path(os.path.expandvars(os.path.expanduser(args.periodicity)))
     LOGGER.info("variants: %s; genome: %s", MPRA, GENOME)
 
     v = eligible(args.group, top_exons(args.top_frac))
```

## `periodicity/fig1_pwm/length_score.py` (extract)

Compute-only extract (Supp. Fig. 4 tables bins / lengths / rho / summary); DIST_HUES, N_BINS, N_BOOT inlined; boot_ci from compute_periodicity.py; the plotting code is not copied.

Functions load (reads the release TSV or the compute parquet; the KS assert vs the compute summary only when that .tsv exists):

```diff
--- /data1/Documents/cisplice/cisplice-manuscript/figures/fig1_pwm/supp_periodicity_score/supp_periodicity_score.py
+++ periodicity/fig1_pwm/length_score.py
@@ -3,8 +3,9 @@
     excess), ``lengths`` (per exon), ``rho`` (per biotype x quantity, Spearman's rho with exon
     length) and ``summary`` (length quantiles, KS test)."""
 
-    df = pl.read_parquet(src).select("biotype", "exon_len", "score", "score_shuf",
-                                     "expected", "excess")
+    cols = ("biotype", "exon_len", "score", "score_shuf", "expected", "excess")
+    df = (pl.read_csv(src, separator="\t", columns=list(cols)) if src.suffix == ".tsv"
+          else pl.read_parquet(src)).select(*cols)
     edges = np.quantile(df["exon_len"].to_numpy(), np.linspace(0, 1, N_BINS + 1))
     edges[-1] += 1  # right-open bins; the longest exon falls in the last bin
     df = df.with_columns(
@@ -33,8 +34,9 @@
                         "p": float(r.pvalue), "n": g.height})
     a, c = (df.filter(pl.col("biotype") == b)["exon_len"].to_numpy() for b in DIST_HUES)
     ks = ks_2samp(a, c)
-    upstream = pl.read_csv(src.with_suffix(".tsv"), separator="\t")
-    assert abs(float(ks.pvalue) - upstream["ks_p"][0]) < 1e-6, (ks, upstream["ks_p"][0])
+    if src.suffix == ".parquet" and src.with_suffix(".tsv").exists():  # release: optional check
+        upstream = pl.read_csv(src.with_suffix(".tsv"), separator="\t")
+        assert abs(float(ks.pvalue) - upstream["ks_p"][0]) < 1e-6, (ks, upstream["ks_p"][0])
     summary = (df.group_by("biotype")
                .agg(n=pl.len(), len_q10=pl.col("exon_len").quantile(0.1),
                     len_median=pl.col("exon_len").median(),
```

## `periodicity/fig2_exon_gain_and_bias/scatter_wilcoxon.py` (extract)

Compute-only extract (Fig. 2e points.csv + wilcoxon.csv); EPSILON / FAMILIES inlined; COMPUTE_DIR = the release outdir of compute_per_exon.py; the plotting code is not copied.

Functions load (test() = the --wilcoxon block of draw() plus the winner counts):

byte-identical function bodies

Functions assign_group:

byte-identical function bodies

## `periodicity/fig2_exon_gain_and_bias/exon_rho.py` (extract)

Compute-only extract (Fig. 2g exon_rho / summary / pairs); SOURCES (y columns), PAIRS, X_COL = d_excess, MIN_N = 5, N_BOOT / SEED, TIE_TOL / GAP_MIN inlined; the plotting code is not copied.

Functions tie_rank, rho_x, rank_biserial, boot_ci, exon_rho, load -> summarize (y = raw Δ columns of the variants table (same per-exon ranks as the panel's log2 ratios); pooled stats not computed):

```diff
--- /data1/Documents/cisplice/cisplice-manuscript/figures/fig2_exon_gain_and_bias/panel_periodicity_exon_rho.py
+++ periodicity/fig2_exon_gain_and_bias/exon_rho.py
@@ -54,7 +54,7 @@
             x = sub[X_COL].to_numpy()
             rows.append({"group": g, "exon_key": e, "n": sub.height, **{
                 f"rho_{s}": rho_x(x, sub[y].to_numpy())[0]
-                for s, (y, _, _) in SOURCES.items()}})
+                for s, y in SOURCES.items()}})
     rho = pl.DataFrame(rows)
     cols = [f"rho_{s}" for s in SOURCES]
     ok = rho.filter(pl.all_horizontal(pl.col(c).is_not_nan() for c in cols))
@@ -64,36 +64,27 @@
     return (ok.sort("group", "exon_key")
             .with_columns(delta=pl.col("rho_spliceai") - pl.col("rho_loris")))
 
-def load(compute_dir: str | Path = COMPUTE_DIR, min_n: int = MIN_N) -> dict[str, pl.DataFrame]:
-    """Points (x = ``X_COL``), pooled Spearman per group × y, per-exon ρ and their summary.
+def summarize(pts: pl.DataFrame, min_n: int = MIN_N) -> dict[str, pl.DataFrame]:
+    """Per-exon ρ and their summary (median, bootstrap CI, Wilcoxon) and model-vs-measured pairs.
+
+    Parameters
+    ----------
+    pts
+        Variants table: group, exon_key, ``X_COL`` and the ``SOURCES`` y columns.
+    min_n
+        Minimum variants of an exon.
 
     Returns
     -------
     dict
-        ``points``, ``stats`` (pooled, the scatter facets), ``exon_rho`` and ``summary`` (see
-        the module docstring).
+        ``exon_rho``, ``summary`` and ``pairs`` (columns as the panel's dumps).
     """
 
-    pts = pl.concat([read_points(n, (g,), compute_dir) for g, n in GROUP_N.items()])
-    bad = ~pts[X_COL].is_finite()
-    LOGGER.info("dropped %d variants with non-finite %s (log2: S_mut = 0): %s",
-                int(bad.sum()), X_COL, pts.filter(bad).select(
-                    "variant_id", "group", "exon_key", "score_mut", "excess_wt").rows())
-    pts = pts.filter(~bad).select("variant_id", "exon_key", "group", X_COL, *Y_ROWS)
-    assert all(pts[c].is_finite().all() for c in Y_ROWS)
-    rows = []
-    for g in GROUP_N:
-        sub = pts.filter(pl.col("group") == g)
-        for y in Y_ROWS:
-            rho, p = rho_x(sub[X_COL].to_numpy(), sub[y].to_numpy())
-            rows.append({"group": g, "y": y, "n": sub.height, "spearman_rho": rho, "p": p,
-                         "median_x": float(sub[X_COL].median())})
-    stats = pl.DataFrame(rows)
-    LOGGER.info("pooled Spearman(%s, y):\n%s", X_COL, stats)
-
+    groups = pts["group"].unique(maintain_order=True).to_list()
+    assert pts.select(X_COL, *SOURCES.values()).null_count().sum_horizontal().item() == 0
     rho = exon_rho(pts, min_n)
     rows = []
-    for g in GROUP_N:
+    for g in groups:
         sub = rho.filter(pl.col("group") == g)
         idx = np.random.default_rng(SEED).integers(0, sub.height, (N_BOOT, sub.height))
         for s in (*SOURCES, "delta"):
@@ -108,10 +99,9 @@
     pairs = pl.DataFrame([
         {"group": g, "a": a, "b": b, "n_exons": sub.height, "median_diff": float(np.median(d)),
          "wilcoxon_p": float(wilcoxon(d).pvalue), "rank_biserial": rank_biserial(d)}
-        for g in GROUP_N for sub in [rho.filter(pl.col("group") == g)]
+        for g in groups for sub in [rho.filter(pl.col("group") == g)]
         for a, b in PAIRS for d in [(sub[f"rho_{a}"] - sub[f"rho_{b}"]).to_numpy()]])
     LOGGER.info("paired Wilcoxon of per-exon ρ, a vs b (median_diff = median of a − b):\n%s",
                 pairs)
-    return {"points": pts, "stats": stats, "exon_rho": rho, "summary": summary,
-            "pairs": pairs}
+    return {"exon_rho": rho, "summary": summary, "pairs": pairs}
 
```

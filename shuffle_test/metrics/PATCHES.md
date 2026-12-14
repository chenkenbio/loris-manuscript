# Patches in `shuffle_test/metrics/`

Every file listed in `MANIFEST.tsv` is a patched copy of a manuscript figure script; `shuffle_data.py`, `run_all.sh` and `README.md` are new. Diffs below: source (`---`, absolute path in the manuscript repo) vs. the released copy (`+++`, repo-relative). The compute-only extracts (`ladder.py`, `ft_ladder.py`, `margin_sweep_k.py`, `codon_pwm_table.py`) drop the plotting code of their source; the kept functions are unchanged unless shown.

All copies: package and skill-copy names renamed to `loris_core` / `loris_*` (identifiers only; source paths unchanged); reversing the rename reproduces the source bytes. The diffs below use the new names on both sides.

## `shuffle_test/metrics/ladder.py`

compute-only extract: load / bias_table / bias_pairs verbatim (load reads the release tables via shuffle_data.read_arms; no log2fc), drawing code removed, new main writes the CSVs

```diff
--- /data1/Documents/cisplice/cisplice-manuscript/figures/fig1_shuffling_test/panel_k_ladder.py
+++ shuffle_test/metrics/ladder.py
@@ -1,41 +1,23 @@
 #!/usr/bin/env python3
-"""Fig. 1d: block-size ladder of the exon-body shuffle (k = 1-9), donor and acceptor.
+"""COMPUTE (extract of ``fig1_shuffling_test/panel_k_ladder.py``): block-size ladder tables.
 
-For every exon of the canonical length-uniform cohort the plain exon span inside a
-``--margin``-nt protected junction margin (default 3: ``[3, 3 + 3 floor((L - 6) / 3))``,
-identical for every k, the (span mod k) leftover held in place) is cut into k-nt blocks that
-are permuted **without gaining an in-frame stop codon** (the stop-free sampler; k in {3, 6, 9}
-keeps each base's codon position), and the change in predicted site probability is read at the
-exact annotated site from the saved predictions (csh019, ``style.runs_for_margin``; one weight
-per model, ``style.ARM_MEMBERS``).
-Per exon the value is the mean over replicates of ``ΔP = P' - P`` (``--value raw``),
-``|ΔP|`` (``abs``) or ``log2((P' + ε)/(P + ε))`` (``log2fc``; exons with reference
-``P < 0.5`` dropped, so n <= 591 per site). Two views:
-
-* ``violin`` -- per-k violins dodged by hue level, plus a line joining the per-k median
-  (or mean). Default.
-* ``line``   -- mean ± SD across exons per k, one line per hue level; k in {3, 6, 9} shaded.
-
-Two layouts (``--hue``):
-
-* ``arm``  -- one axis per site (donor, acceptor), hue = arm (``style.ARM_COLORS``).
-* ``site`` -- exactly one arm on a single axis, hue = donor / acceptor
-  (``style.SITE_COLORS``).
-
-Reading frame bias (annotated under each axis title): per exon the magnitude ``m_e(k)`` =
-mean over replicates of ``|ΔP|`` (``|log2FC|`` for ``log2fc``), averaged over the off-frame
-ks ``RF_OF`` = 4, 5, 7, 8 (``m_e(OF)``) and the in-frame ks ``RF_IF`` = 3, 6 (``m_e(IF)``).
-``R_OF/IF = mean_e m_e(OF) / mean_e m_e(IF)`` (fs_ge4, since 2026-11-07; was k = 4 / 3) with
-an exon-bootstrap 95 % CI; ``d_z`` = mean / SD of the paired ``d_e = m_e(OF) - m_e(IF)``
-(with a paired Wilcoxon p and the share of exons with ``d_e > 0``).
-For a two-arm figure (base, lncRNA-FT) ``bias_pairs`` compares them on their common exons:
-``ΔR = R_FT - R_base`` with a paired exon-bootstrap CI and two-sided bootstrap p, ``Δd_z``,
-and a Wilcoxon test of ``d_e`` base vs FT. R is scale-free, so a lower overall FT
-sensitivity cannot fake a reduction.
-
-Outputs ``ladder_<style>_<value>_<tag>.p3nt.exact.{pdf,svg,png}`` and
-``data/ladder_<style>_<value>_<tag>.p3nt.exact/{per_exon,summary,bias[,bias_pairs]}.csv``
-(an arm not scored raises). ±3 readout retired 2026-11-19 (backup 884351a).
+Per exon of the cohort, per site and block size k = 1-9, the mean over the 10 replicates of
+``ΔP = P' - P`` (``value``, ``--value raw``) or ``|ΔP|`` (``abs``) and ``magnitude`` = mean
+``|ΔP|``; per (arm, site, k) the mean / SD / median over exons (``summary``). Reading frame bias
+per arm x site: ``m_e(OF)`` / ``m_e(IF)`` = the exon's magnitude averaged over the off-frame ks
+``RF_OF`` = 4, 5, 7, 8 / in-frame ks ``RF_IF`` = 3, 6; ``R_OF/IF = mean_e m_e(OF) / mean_e
+m_e(IF)`` with an exon-bootstrap 95 % CI (2,000 draws, seed 0); ``d_z`` = mean / SD of the paired
+``d_e = m_e(OF) - m_e(IF)`` (paired Wilcoxon p, % of exons with ``d_e > 0``). For two arms (base,
+LORIS) ``bias_pairs`` compares them on their common exons: ``ΔR = R_FT - R_base`` with a paired
+exon-bootstrap CI and two-sided bootstrap p, ``Δd_z`` and a Wilcoxon test of ``d_e``.
+
+Inputs: the release score tables (``shuffle_data.read_arms``, ``--data-dir``); arms are the
+figure keys (``shuffle_data.ARM_MODELS``). The drawing code (violin / line views) is not copied;
+``load``, ``bias_table`` and ``bias_pairs`` are the figure's functions (``load`` reads the release
+tables: δ = 0 rows only, no log2FC). Writes ``<outdir>/{per_exon,summary,bias[,bias_pairs]}.csv``
+(the figure's ``data/ladder_violin_raw_<tag>.p3nt.exact/``; ED Fig. 2b-g with ``--arms <base model>``).
+
+Usage: ``python ladder.py --arms spliceai.base --outdir <dir>``
 
 Author: Ken Chen (chenkenbio@gmail.com)
 """
@@ -53,34 +35,21 @@
 
 import numpy as np
 import polars as pl
-import seaborn as sns
-from matplotlib.axes import Axes
-from matplotlib.figure import Figure, FigureBase
-from matplotlib.lines import Line2D
-from matplotlib.patches import Patch
 from scipy.stats import wilcoxon
 
-from style import (
-    ARM_COLORS, ARM_LABELS, ARM_LINESTYLES, DEFAULT_MARGIN, EXACT_SUFFIX, P3NT_RUNS,
-    P3NT_SUFFIX, SHORT_ARM_LABELS, SITE_COLORS, SITE_TITLES, SITES, add_common_args,
-    add_margin_arg, add_panel_label, arm_order, dump_data, parse_figsize, place_legend,
-    read_arms, runs_for_margin, save_fig, set_style,
+sys.path.insert(0, str(Path(__file__).resolve().parent))  # release copy: shuffle_data.py
+from shuffle_data import (  # noqa: E402  (the release-table loader; style.py names)
+    DEFAULT_MARGIN, SITES, add_data_arg, add_margin_arg, dump_data, read_arms, runs_for_margin,
+    set_data_dir,
 )
 
 LOGGER = logging.getLogger("panel_k_ladder")
 
-# Saved predictions: <SRC>/m<margin>.<group>/tracks/shuffle_scores.parquet (csh019, exact site)
-SRC = P3NT_RUNS
-K_FRAME = (3, 6, 9)
-SHADE = "#E9EEF4"
 # R_OF/IF (fs_ge4) = mean m(OF) / mean m(IF), off-frame over in-frame block sizes, k >= 3
 # (the shuffle skill's rf_ratio); compute_shuffle_bias imports them
 RF_OF, RF_IF = (4, 5, 7, 8), (3, 6)
-R_LABEL = r"R$_{\mathrm{PD/PP}}$"  # bias annotation name of R
 N_BOOT = 2000
-NOTE_SIZE = 5  # pt, bias annotation
-Y_LABELS = {"raw": "ΔP (shuffled − reference)", "abs": "|ΔP|",
-            "log2fc": "log$_2$FC (shuffled / reference)"}
+
 
 
 def _magnitudes(per_exon: pl.DataFrame, arm: str, site: str) -> pl.DataFrame:
@@ -182,8 +151,8 @@
         ``"raw"`` = mean ``ΔP`` per exon; ``"abs"`` = mean ``|ΔP|``; ``"log2fc"`` = mean
         ``log2FC`` (reference ``P >= 0.5`` exons only).
     src
-        Root of the run dirs; ``None`` = the exact-site root of ``margin``
-        (``style.runs_for_margin``).
+        Release tables of the cohort x margin (``shuffle_data.Source``); ``None`` = the mRNA
+        cohort at ``margin`` (``shuffle_data.runs_for_margin``).
     exons
         Keep only these exon ids (e.g. a cohort subset); ``None`` = every scored exon.
 
@@ -195,9 +164,11 @@
         arm x site) and, for two arms, ``bias_pairs`` (one row per site).
     """
 
+    if value == "log2fc":  # release copy: the tables hold P, not the log2FC subset
+        raise SystemExit("--value log2fc is not available from the release tables (raw / abs)")
     if src is None:
         src = runs_for_margin(margin)
-    long = read_arms(src, arms, margin).filter(pl.col("codon_offset") == 0)
+    long = read_arms(src, arms, margin)  # release tables: codon-aligned (δ = 0) rows only
     if exons is not None:
         long = long.filter(pl.col("exon_id").is_in(list(exons)))
     col = "log2fc" if value == "log2fc" else "delta"
@@ -224,193 +195,27 @@
     return data
 
 
-def dodge(n: int, width: float = 0.8) -> np.ndarray:
-    """Centre offsets of ``n`` hue levels dodged within one category (seaborn layout)."""
-
-    return -width / 2 + width / n * (np.arange(n) + 0.5)
-
-
-def fmt_p(p: float) -> str:
-    """``p = 0.012`` / ``p < 0.001``."""
-
-    return "p < 0.001" if p < 0.001 else f"p = {p:.2g}"
-
-
-def bias_note(ax: Axes, ax_title: str, lines: list[str]) -> None:
-    """Title the axis with the bias ``lines`` in small text between title and axes."""
-
-    if not lines:
-        ax.set_title(ax_title)
-        return
-    ax.annotate("\n".join(lines), xy=(0.5, 1.0), xycoords="axes fraction", xytext=(0, 2),
-                textcoords="offset points", ha="center", va="bottom", fontsize=NOTE_SIZE,
-                linespacing=1.15)
-    ax.set_title(ax_title, pad=4 + 1.35 * NOTE_SIZE * len(lines))
-
-
-def draw(
-    subfig: FigureBase,
-    data: dict[str, pl.DataFrame],
-    *,
-    style: str = "violin",
-    center: str = "median",
-    hue: str = "arm",
-    title: str | None = None,
-    xlabel: str | None = None,
-    ylabel: str | None = None,
-    label: str | None = None,
-    legend_pos: str = "right",
-    split: bool = False,
-    r_label: str | None = None,
-) -> None:
-    """Draw the block-size ladder onto a ``Figure`` or ``SubFigure``.
-
-    Parameters
-    ----------
-    subfig
-        Target (sub)figure.
-    data
-        Output of :func:`load` (or :func:`style.read_data` on its data dir); ``bias`` /
-        ``bias_pairs`` are annotated when present.
-    style
-        ``"violin"`` (per-k violins + centre line) or ``"line"`` (mean ± SD).
-    center
-        Violin view only: per-k statistic joined by the overlay line.
-    hue
-        ``"arm"``: one axis per site, hue = arm. ``"site"``: one arm (required) on a
-        single axis, hue = donor / acceptor.
-    title, xlabel, ylabel, label, legend_pos
-        Figure title, axis labels, bold panel letter, legend side (``right``/``bottom``).
-    split
-        Violin view, two hue levels: one split violin per k (first level left, second
-        right) with both centre lines at the slot centre, instead of dodged violins,
-        and no d_z in the bias note.
-    r_label
-        Name of R in the bias annotation (mathtext); default ``R_LABEL`` (R$_{OF/IF}$).
-    """
-
-    per_exon, summary = data["per_exon"], data["summary"]
-    bias, pairs = data.get("bias"), data.get("bias_pairs")
-    arms = arm_order(summary)
-    kind = summary["value_kind"][0]
-    ks = sorted(summary["block_size"].unique().to_list())
-    # Panels are (filter column, key, axis title); hue levels are the other column.
-    if hue == "site":
-        if len(arms) != 1:
-            raise SystemExit(f"--hue site needs exactly one arm, got {arms}")
-        panels = [("arm", arms[0], ARM_LABELS[arms[0]])]
-        hue_col, levels = "site", list(SITES)
-        colors, linestyles, names = SITE_COLORS, {}, SITE_TITLES
-        short = {s: s for s in SITES}
-    else:
-        panels = [("site", s, SITE_TITLES[s]) for s in SITES]
-        hue_col, levels = "arm", arms
-        colors, linestyles, names = ARM_COLORS, ARM_LINESTYLES, ARM_LABELS
-        # base vs FT: "base" / the label minus the base model's name (SHORT_ARM_LABELS); arms of
-        # different models (no label extends the first's, e.g. csp038's) keep their labels
-        family = any(ARM_LABELS[a].startswith(ARM_LABELS[arms[0]]) for a in arms[1:])
-        rest = {a: ARM_LABELS[a].removeprefix(ARM_LABELS[arms[0]]).strip() for a in arms}
-        short = ({a: SHORT_ARM_LABELS.get(r, r) for a, r in rest.items()} if family
-                 else {a: ARM_LABELS[a] for a in arms})
-    axes = subfig.subplots(1, len(panels), sharey=True, squeeze=False)[0]
-    if style == "violin":
-        offsets = np.zeros(len(levels)) if split else dodge(len(levels))
-    else:
-        offsets = dodge(len(levels), 0.3)
-
-    for ax, (col, key, ax_title) in zip(axes, panels):
-        for k in K_FRAME:
-            x = ks.index(k) if style == "violin" else k
-            ax.axvspan(x - 0.5, x + 0.5, color=SHADE, lw=0, zorder=0)
-        if kind in ("raw", "log2fc"):
-            ax.axhline(0, color="0.6", lw=0.5, ls=":", zorder=1)
-        panel_sum = summary.filter(pl.col(col) == key)
-        if style == "violin":
-            sub = per_exon.filter(pl.col(col) == key).to_pandas()
-            sns.violinplot(data=sub, x="block_size", y="value", hue=hue_col, hue_order=levels,
-                           order=ks, palette=colors, density_norm="width", inner="box",
-                           cut=0, linewidth=0.4, saturation=1, legend=False, ax=ax,
-                           split=split,
-                           inner_kws={"box_width": 2, "whis_width": 0.5, "marker": "."})
-            for lv, off in zip(levels, offsets):
-                s = panel_sum.filter(pl.col(hue_col) == lv)
-                ax.plot(np.arange(len(ks)) + off, s[center], color=colors[lv],
-                        ls=linestyles.get(lv, "-"), lw=0.75, marker="o", ms=2,
-                        mec="white", mew=0.3, zorder=5)
-            ax.set_xlim(-0.6, len(ks) - 0.4)
-        else:
-            for lv, off in zip(levels, offsets):
-                s = panel_sum.filter(pl.col(hue_col) == lv)
-                ax.errorbar(s["block_size"] + off, s["mean"], yerr=s["sd"], color=colors[lv],
-                            ls=linestyles.get(lv, "-"), lw=0.75, marker="o", ms=2.5,
-                            elinewidth=0.5, capsize=1.2, capthick=0.5)
-            ax.set_xticks(ks)
-            ax.set_xlim(ks[0] - 0.6, ks[-1] + 0.6)
-        lines = []
-        if bias is not None:
-            for lv in levels:
-                b = bias.filter((pl.col(col) == key) & (pl.col(hue_col) == lv)).row(0, named=True)
-                prefix = f"{short[lv]}: " if len(levels) > 1 else ""
-                line = (f"{prefix}{r_label or R_LABEL} = {b['R']:.2f} "
-                        f"[{b['R_lo']:.2f}, {b['R_hi']:.2f}]")
-                if not split:
-                    line += f", d$_z$ = {b['d_z']:.2f}"
-                lines.append(line)
-        if pairs is not None and hue == "arm":
-            pr = pairs.filter(pl.col("site") == key).row(0, named=True)
-            lines.append(f"ΔR = {pr['dR']:+.2f} [{pr['dR_lo']:+.2f}, {pr['dR_hi']:+.2f}], "
-                         f"{fmt_p(pr['p_boot'])}".replace("-", "−"))
-        bias_note(ax, ax_title, lines)
-        ax.set_xlabel(xlabel or "block size k (nt)")
-    axes[0].set_ylabel(ylabel or Y_LABELS[kind])
-    for ax in axes[1:]:
-        ax.set_ylabel("")
-
-    handles: list
-    if style == "violin":
-        handles = [Patch(fc=colors[lv], ec="0.25", lw=0.4) for lv in levels]
-    else:
-        handles = [Line2D([], [], color=colors[lv], ls=linestyles.get(lv, "-"),
-                          marker="o", ms=2.5) for lv in levels]
-    handles.append(Patch(fc=SHADE, ec="none"))
-    labels = [names[lv] for lv in levels] + ["k = 3, 6, 9"]
-    place_legend(subfig, handles, labels, legend_pos)
-    if title:
-        subfig.suptitle(title)
-    add_panel_label(subfig, label)
-
-
 def main() -> None:
-    """CLI entry point."""
+    """CLI entry point: arms -> per_exon / summary / bias (/ bias_pairs) CSVs."""
 
     parser = argparse.ArgumentParser(
         description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
-    parser.add_argument("--arms", default="spliceai.base,spliceai.lncrna",
-                        help="comma-separated arm keys (style.ARM_MEMBERS); two arms = "
+    parser.add_argument("--arms", default="spliceai.base",
+                        help="comma-separated arm keys (shuffle_data.ARM_MODELS); two arms = "
                              "base, lncRNA-FT (adds bias_pairs)")
-    parser.add_argument("--value", choices=["raw", "abs", "log2fc"], default="raw",
-                        help="per-exon mean of ΔP (raw), |ΔP| (abs) or log2FC (log2fc; "
-                             "reference P >= 0.5 exons only)")
-    parser.add_argument("--style", choices=["line", "violin"], default="violin")
-    parser.add_argument("--center", choices=["median", "mean"], default="median",
-                        help="violin view: statistic joined by the overlay line")
-    parser.add_argument("--hue", choices=["arm", "site"], default="arm",
-                        help="arm: one axis per site, hue = arm; site: one arm on one axis, "
-                             "hue = donor / acceptor")
-    parser.add_argument("--tag", default="main", help="output stem suffix")
+    parser.add_argument("--value", choices=["raw", "abs"], default="raw",
+                        help="per-exon mean of ΔP (raw) or |ΔP| (abs)")
+    parser.add_argument("--outdir", required=True, help="output folder of the CSVs")
     add_margin_arg(parser)
-    add_common_args(parser, figsize="4.6,1.9")
+    add_data_arg(parser)
     args = parser.parse_args()
     logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
-    logging.getLogger("fontTools").setLevel(logging.WARNING)
-    logging.getLogger("matplotlib.category").setLevel(logging.WARNING)
     t0 = time.time()
     LOGGER.info("cmd: %s", " ".join(map(shlex.quote, sys.argv)))
     LOGGER.info("cwd: %s", os.getcwd())
 
-    set_style()
+    set_data_dir(args.data_dir)
     arms = [a.strip() for a in args.arms.split(",") if a.strip()]
-    stem = f"ladder_{args.style}_{args.value}_{args.tag}{P3NT_SUFFIX}{EXACT_SUFFIX}"
     src = runs_for_margin(args.margin)
     LOGGER.info("src: %s (margin %d)", src, args.margin)
     data = load(arms, args.margin, args.value, src)
@@ -419,12 +224,7 @@
         for key in ("bias", "bias_pairs"):
             if key in data:
                 LOGGER.info("%s:\n%s", key, data[key])
-    LOGGER.info("data dir: %s", dump_data(data, Path(args.datadir) / stem))
-    fig = Figure(figsize=parse_figsize(args.figsize), layout="constrained")
-    draw(fig, data, style=args.style, center=args.center, hue=args.hue, title=args.title,
-         xlabel=args.xlabel, ylabel=args.ylabel)
-    for path in save_fig(fig, args.outdir, stem, formats=args.formats.split(","), dpi=args.dpi):
-        LOGGER.info("wrote %s", path)
+    LOGGER.info("data dir: %s", dump_data(data, args.outdir))
     LOGGER.info("done in %.1fs", time.time() - t0)
 
 
```

## `shuffle_test/metrics/ft_ladder.py`

compute-only extract: load verbatim (manifest from data/exons/), drawing code removed, new main writes the CSVs

```diff
--- /data1/Documents/cisplice/cisplice-manuscript/figures/fig2_shuffle_bias/panel_ft_ladder.py
+++ shuffle_test/metrics/ft_ladder.py
@@ -1,29 +1,21 @@
 #!/usr/bin/env python3
-"""PANEL: base vs lncRNA-FT block-size ladder of the exon-body shuffle (k = 1-9), 2 x 1.
+"""COMPUTE (extract of ``fig2_shuffle_bias/panel_ft_ladder.py``): base vs LORIS ladder tables.
 
-Row 1 donor, row 2 acceptor; per-k violins of the per-exon mean ΔP = P' - P (exact-site
-readout, csh019: stop-free plain-span shuffles with a 3-nt protected junction margin, 591
-exons, 10 replicates, one weight per model; ``style.runs_for_margin``), hue = base
-(``SITE_COLORS["acceptor"]`` blue) / lncRNA-FT (``SITE_COLORS["donor"]`` red), a line
-through the per-k median (``--center``) and k = 3/6/9 shaded. Moved from
-``../fig1_shuffling_test`` (Fig. 1 is base-only); the per-exon data and the drawing come
-from its ``panel_k_ladder`` (imported read-only).
-
-Reading frame bias per site (annotated under each row title), the per-site version of the
-bar-dot R_OF/IF (``compute_shuffle_bias.ratios``, there donor + acceptor pooled): per exon
-``m_e(k)`` = mean over replicates of ``|ΔP|``, averaged over the off-frame ks ``RF_OF`` = 4,
-5, 7, 8 (``m_e(OF)``) and the in-frame ks ``RF_IF`` = 3, 6 (``m_e(IF)``); ``R = mean_e
-m_e(OF) / mean_e m_e(IF)`` (fs_ge4, since 2026-11-07; was k = 4 / 3; ``--stat median``:
-medians of those per-exon means) with an exon-bootstrap 95 % CI (``N_BOOT`` draws, ``SEED``).
-One resample index over the sorted cohort exons (asserted = the run manifest) is shared by
-both arms, so ``ΔR = R_FT - R_base`` gets a paired CI and a two-sided bootstrap p (floor
-1 / ``N_BOOT``).
-
-Outputs ``ladder_violin_raw_<tag>.p3nt.exact.{pdf,svg,png}`` and
-``data/ladder_violin_raw_<tag>.p3nt.exact/{per_exon,summary,bias,bias_pairs}.csv``; ``--split``
-draws one split violin per k (base left | lncRNA-FT right) to
-``ladder_split-violin_raw_<tag>.p3nt.exact`` instead. ``--margin`` (default 3, the only scored
-margin) picks the run root. ±3 readout retired 2026-11-19 (backup 884351a).
+Per-exon ladder of a base / lncRNA-FT pair (``ladder.load``, ``--value raw``) plus the per-site
+reading frame bias (the per-site version of the pooled R_OF/IF of ``compute_shuffle_bias``): per
+exon ``m_e(k)`` = mean over replicates of ``|ΔP|``, averaged over the off-frame ks ``RF_OF`` = 4,
+5, 7, 8 (``m_e(OF)``) and the in-frame ks ``RF_IF`` = 3, 6 (``m_e(IF)``); ``R = mean_e m_e(OF) /
+mean_e m_e(IF)`` (``stat`` mean; median: medians of those per-exon means) with an exon-bootstrap
+95 % CI (``N_BOOT`` draws, ``SEED``). One resample index over the sorted cohort exons (asserted =
+the cohort manifest) is shared by both arms, so ``ΔR = R_FT - R_base`` gets a paired CI and a
+two-sided bootstrap p (floor 1 / ``N_BOOT``).
+
+Inputs: the release score tables (``shuffle_data``, ``--data-dir``). The drawing code is not
+copied; ``load`` is the figure's (the manifest read from ``data/exons/``). Writes
+``<outdir>/{per_exon,summary,bias,bias_pairs}.csv`` (the figure's
+``data/ladder_violin_raw_<model>_ft.p3nt.exact/``; ED Fig. 5).
+
+Usage: ``python ft_ladder.py --arms spliceai.base,spliceai.lncrna --outdir <dir>``
 
 Author: Ken Chen (chenkenbio@gmail.com)
 """
@@ -40,30 +32,18 @@
 
 import numpy as np
 import polars as pl
-import seaborn as sns
-from matplotlib.figure import Figure, FigureBase
-from matplotlib.lines import Line2D
-from matplotlib.patches import Patch
 
 HERE = Path(__file__).resolve().parent
-FIG1 = HERE.parent / "fig1_shuffling_test"
-sys.path.insert(0, str(FIG1))  # the loader imports FIG1's own style.py
+sys.path.insert(0, str(HERE))  # release copy: compute_shuffle_bias.py, ladder.py, shuffle_data.py
 from compute_shuffle_bias import N_BOOT, SEED, boot_ratios, ratios  # noqa: E402
-from panel_k_ladder import (  # noqa: E402
-    K_FRAME, RF_IF, RF_OF, SHADE, Y_LABELS, bias_note, dodge, fmt_p,
-)
-from panel_k_ladder import load as load_ladder  # noqa: E402
-from style import (  # noqa: E402  (FIG1's)
-    ARM_LABELS, DEFAULT_MARGIN, EXACT_SUFFIX, P3NT_SUFFIX, SHORT_ARM_LABELS, SITE_COLORS,
-    SITE_TITLES, SITES, add_common_args, add_margin_arg, add_panel_label, dump_data,
-    parse_figsize, place_legend, runs_for_margin, save_fig, set_style,
+from ladder import RF_IF, RF_OF  # noqa: E402
+from ladder import load as load_ladder  # noqa: E402
+from shuffle_data import (  # noqa: E402  (the release-table loader; style.py names)
+    DEFAULT_MARGIN, SITES, add_data_arg, add_margin_arg, dump_data, manifest_path, runs_for_margin,
+    set_data_dir,
 )
 
 LOGGER = logging.getLogger("panel_ft_ladder")
-# note label: frame-disrupting (k = 4, 5, 7, 8) over frame-preserving (k = 3, 6) shuffles (FD/FP
-# since 2026-11-10, FS/FP "frameshifting" 2026-11-08, user; fig1's panel_k_ladder.R_LABEL keeps
-# R_OF/IF, so Fig. 1 is unchanged)
-R_LABEL = r"R$_{\mathrm{PD/PP}}$"
 STATS = ("mean", "median")
 
 
@@ -106,7 +86,7 @@
     base, ft = arms
     ladder = load_ladder(arms, margin=margin, value="raw")
     per_exon = ladder["per_exon"]
-    manifest = runs_for_margin(margin) / f"manifest.margin{margin}.plain.tsv"
+    manifest = manifest_path("mrna", margin)  # release copy: data/exons/shuffle_mrna.manifest.tsv
     cohort = sorted(pl.read_csv(manifest, separator="\t")
                     .filter(pl.col("status") == "kept")["exon_id"].to_list())
     n = len(cohort)
@@ -141,152 +121,32 @@
             "bias_pairs": pl.DataFrame(pairs)}
 
 
-def draw(
-    subfig: FigureBase,
-    data: dict[str, pl.DataFrame],
-    *,
-    stat: str = "mean",
-    center: str = "median",
-    title: str | None = None,
-    xlabel: str | None = None,
-    ylabel: str | None = None,
-    label: str | None = None,
-    legend_pos: str = "right",
-    orient: str = "col",
-    split: bool = False,
-    box_width: float = 2,
-    palette: tuple[str, str] | None = None,
-    note_labels: tuple[str, str] | None = None,
-) -> None:
-    """Draw the base vs lncRNA-FT ladder onto a ``Figure`` or ``SubFigure``.
-
-    Parameters
-    ----------
-    subfig
-        Target (sub)figure.
-    data
-        Output of :func:`load` (or ``style.read_data`` on its data dir).
-    stat
-        Bias statistic annotated per row (``bias`` / ``bias_pairs`` ``stat``).
-    center
-        Per-k statistic of ``summary`` joined by the overlay line.
-    title, xlabel, ylabel, label, legend_pos
-        Figure title, axis labels, bold panel letter, legend side (``right``/``bottom``).
-    orient
-        ``col``: 2 x 1, donor above acceptor (standalone); ``row``: 1 x 2, donor | acceptor
-        with the y label on the donor axes only (composite rows).
-    split
-        One split violin per k (base left, lncRNA-FT right) with both centre lines at the
-        slot centre, instead of dodged violins; the centre lines are black, base dotted and
-        lncRNA-FT solid (markers keep the arm colour).
-    box_width
-        Line width (pt) of the inner box (thinner for compact composites).
-    palette
-        ``(base, lncRNA-FT)`` colours; default ``SITE_COLORS`` acceptor blue / donor red.
-    note_labels
-        ``(base, lncRNA-FT)`` prefixes of the bias-note lines; default ``base`` /
-        ``SHORT_ARM_LABELS`` (``LORIS (lncRNA-FT)``).
-    """
-
-    per_exon, summary = data["per_exon"], data["summary"]
-    bias = data["bias"].filter(pl.col("stat") == stat)
-    pairs = data["bias_pairs"].filter(pl.col("stat") == stat)
-    base, ft = pairs["base"][0], pairs["ft"][0]
-    levels = [base, ft]
-    colors = dict(zip(levels, palette or (SITE_COLORS["acceptor"], SITE_COLORS["donor"])))
-    rest = ARM_LABELS[ft].removeprefix(ARM_LABELS[base]).strip()
-    short = dict(zip(levels, note_labels or ("base", SHORT_ARM_LABELS.get(rest, rest))))
-    ks = sorted(summary["block_size"].unique().to_list())
-    shape = (2, 1) if orient == "col" else (1, 2)
-    axes = subfig.subplots(*shape, sharex=True, sharey=True, squeeze=False).ravel()
-    offsets = np.zeros(len(levels)) if split else dodge(len(levels))
-    line_color = {lv: "black" if split else colors[lv] for lv in levels}
-    line_style = {base: ":" if split else "-", ft: "-"}
-
-    for ax, site in zip(axes, SITES):
-        for k in K_FRAME:
-            ax.axvspan(ks.index(k) - 0.5, ks.index(k) + 0.5, color=SHADE, lw=0, zorder=0)
-        ax.axhline(0, color="0.6", lw=0.5, ls=":", zorder=1)
-        sub = per_exon.filter(pl.col("site") == site).to_pandas()
-        sns.violinplot(data=sub, x="block_size", y="value", hue="arm", hue_order=levels,
-                       order=ks, palette=colors, density_norm="width", inner="box", cut=0,
-                       linewidth=0.4, saturation=1, legend=False, ax=ax, split=split,
-                       inner_kws={"box_width": box_width, "whis_width": 0.5, "marker": "."})
-        site_sum = summary.filter(pl.col("site") == site)
-        for lv, off in zip(levels, offsets):
-            s = site_sum.filter(pl.col("arm") == lv)
-            ax.plot(np.arange(len(ks)) + off, s[center], color=line_color[lv],
-                    ls=line_style[lv], lw=0.75, marker="o", ms=2, mfc=colors[lv], mec="white",
-                    mew=0.3, zorder=5)
-        ax.set_xlim(-0.6, len(ks) - 0.4)
-        lines = []
-        for lv in levels:
-            b = bias.filter((pl.col("site") == site) & (pl.col("arm") == lv)).row(0, named=True)
-            lines.append(f"{short[lv]}: {R_LABEL} = {b['R']:.2f} "
-                         f"[{b['R_lo']:.2f}, {b['R_hi']:.2f}]")
-        pr = pairs.filter(pl.col("site") == site).row(0, named=True)
-        lines.append(f"ΔR = {pr['dR']:+.2f} [{pr['dR_lo']:+.2f}, {pr['dR_hi']:+.2f}], "
-                     f"{fmt_p(pr['p_boot'])}".replace("-", "−"))
-        bias_note(ax, SITE_TITLES[site], lines)
-        ax.set_ylabel((ylabel or Y_LABELS["raw"]) if orient == "col" or ax is axes[0] else "")
-        ax.set_xlabel((xlabel or "block size k (nt)") if orient == "row" or ax is axes[-1]
-                      else "")
-
-    if split:  # violin colour + centre-line style in one Line2D (the composite reuses it)
-        handles = [Line2D([], [], color="black", ls=line_style[lv], lw=0.75, marker="s", ms=5,
-                          mfc=colors[lv], mec="0.25", mew=0.4) for lv in levels]
-    else:
-        handles = [Patch(fc=colors[lv], ec="0.25", lw=0.4) for lv in levels]
-    handles.append(Patch(fc=SHADE, ec="none"))
-    labels = [ARM_LABELS[lv] for lv in levels] + ["k = 3, 6, 9"]
-    place_legend(subfig, handles, labels, legend_pos)
-    if title:
-        subfig.suptitle(title)
-    add_panel_label(subfig, label)
-
-
 def main() -> None:
-    """CLI entry point."""
+    """CLI entry point: a base / LORIS pair -> per_exon / summary / bias / bias_pairs CSVs."""
 
     parser = argparse.ArgumentParser(
         description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
     parser.add_argument("--arms", default="spliceai.base,spliceai.lncrna",
-                        help="base,lncRNA-FT arm keys (fig1_shuffling_test/style.ARM_MEMBERS)")
-    parser.add_argument("--tag", default="spliceai_ft", help="output stem suffix")
-    parser.add_argument("--stat", choices=list(STATS), default="mean",
-                        help="R_OF/IF statistic annotated per row (default mean, as the bar-dot)")
-    parser.add_argument("--center", choices=["median", "mean"], default="median",
-                        help="statistic joined by the overlay line")
-    parser.add_argument("--split", action="store_true",
-                        help="one split violin per k (base left | lncRNA-FT right) -> "
-                             "ladder_split-violin_raw_<tag>")
+                        help="base,lncRNA-FT arm keys (shuffle_data.ARM_MODELS)")
+    parser.add_argument("--outdir", required=True, help="output folder of the CSVs")
     add_margin_arg(parser)
-    add_common_args(parser, figsize="3.6,3.8", outdir=HERE, datadir=HERE / "data")
+    add_data_arg(parser)
     args = parser.parse_args()
     logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
-    logging.getLogger("fontTools").setLevel(logging.WARNING)
-    logging.getLogger("matplotlib.category").setLevel(logging.WARNING)
     t0 = time.time()
     LOGGER.info("cmd: %s", " ".join(map(shlex.quote, sys.argv)))
-    LOGGER.info("cwd: %s; loader: %s", os.getcwd(), FIG1)
+    LOGGER.info("cwd: %s", os.getcwd())
+    set_data_dir(args.data_dir)
     LOGGER.info("runs: %s (margin %d)", runs_for_margin(args.margin), args.margin)
 
-    set_style()
     arms = [a.strip() for a in args.arms.split(",") if a.strip()]
     if len(arms) != 2:
         raise SystemExit(f"--arms needs base,lncRNA-FT, got {arms}")
-    stem = (f"ladder_{'split-violin' if args.split else 'violin'}_raw_{args.tag}"
-            + P3NT_SUFFIX + EXACT_SUFFIX)
     data = load(arms, margin=args.margin)
     with pl.Config(tbl_rows=-1, tbl_cols=-1):
         for key in ("summary", "bias", "bias_pairs"):
             LOGGER.info("%s:\n%s", key, data[key])
-    LOGGER.info("data dir: %s", dump_data(data, Path(args.datadir) / stem))
-    fig = Figure(figsize=parse_figsize(args.figsize), layout="constrained")
-    draw(fig, data, stat=args.stat, center=args.center, title=args.title, xlabel=args.xlabel,
-         ylabel=args.ylabel, split=args.split)
-    for path in save_fig(fig, args.outdir, stem, formats=args.formats.split(","), dpi=args.dpi):
-        LOGGER.info("wrote %s", path)
+    LOGGER.info("data dir: %s", dump_data(data, args.outdir))
     LOGGER.info("done in %.1fs", time.time() - t0)
 
 
```

## `shuffle_test/metrics/compute_shuffle_bias.py`

imports: ladder.py / shuffle_data.py (release tables, --data-dir) instead of panel_k_ladder / style; manifest from data/exons/; default outdir runs/shuffle_metrics/compute_shuffle_bias

```diff
--- /data1/Documents/cisplice/cisplice-manuscript/figures/fig2_shuffle_bias/compute_shuffle_bias.py
+++ shuffle_test/metrics/compute_shuffle_bias.py
@@ -33,6 +33,12 @@
 
 Usage: ``compute_shuffle_bias.py --arm spliceai.base [--margin 3] [--outdir DIR]``
 
+Release copy (loris-manuscript ``shuffle_test/metrics``): the magnitudes come from ``ladder.load`` on the release
+score tables (``shuffle_data``, ``--data-dir``; arms = figure keys, ``shuffle_data.ARM_MODELS``,
+incl. the Fig. 2c controls ``spliceai.novmrnaFT`` / ``spliceai.novlncFT`` / ``jointbase``), the
+cohort from ``data/exons/shuffle_mrna.manifest.tsv``; default outdir
+``runs/shuffle_metrics/compute_shuffle_bias``.
+
 Author: Ken Chen (chenkenbio@gmail.com)
 """
 
@@ -51,13 +57,12 @@
 import polars as pl
 
 HERE = Path(__file__).resolve().parent
-FIG1 = HERE.parent / "fig1_shuffling_test"
-sys.path.insert(0, str(FIG1))  # the loader imports FIG1's own style.py
-from panel_k_ladder import RF_IF, RF_OF  # noqa: E402  (the headline R_OF/IF ks)
-from panel_k_ladder import load as load_ladder  # noqa: E402
-from style import (  # noqa: E402  (FIG1's)
-    ARM_LABELS, ARM_MEMBERS, DEFAULT_MARGIN, EXACT_SUFFIX, P3NT_SUFFIX, add_margin_arg,
-    runs_for_margin,
+sys.path.insert(0, str(HERE))  # release copy: ladder.py + shuffle_data.py (release-table loader)
+from ladder import RF_IF, RF_OF  # noqa: E402  (the headline R_OF/IF ks)
+from ladder import load as load_ladder  # noqa: E402
+from shuffle_data import (  # noqa: E402  (style.py names)
+    ARM_LABELS, ARM_MEMBERS, DEFAULT_MARGIN, OUT, add_data_arg, add_margin_arg, manifest_path,
+    runs_for_margin, set_data_dir,
 )
 
 LOGGER = logging.getLogger("compute_shuffle_bias")
@@ -122,25 +127,27 @@
     parser = argparse.ArgumentParser(description=__doc__,
                                      formatter_class=argparse.RawDescriptionHelpFormatter)
     parser.add_argument("--arm", required=True, choices=sorted(ARM_MEMBERS),
-                        help="model arm (fig1_shuffling_test/style.ARM_MEMBERS key)")
+                        help="model arm (shuffle_data.ARM_MODELS key)")
     add_margin_arg(parser)
+    add_data_arg(parser)
     parser.add_argument("--outdir", default=None,
-                        help="default data/compute_shuffle_bias.p3nt.exact")
+                        help="default runs/shuffle_metrics/compute_shuffle_bias")
     args = parser.parse_args()
+    set_data_dir(args.data_dir)
     runs = runs_for_margin(args.margin)
     outdir = Path(os.path.expandvars(os.path.expanduser(
-        args.outdir or HERE / "data" / f"compute_shuffle_bias{P3NT_SUFFIX}{EXACT_SUFFIX}")))
+        args.outdir or OUT / "compute_shuffle_bias")))
     outdir.mkdir(parents=True, exist_ok=True)
     log = outdir / f"{args.arm}.{datetime.now():%Y%m%d_%H%M%S}.log"
     logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                         handlers=[logging.StreamHandler(), logging.FileHandler(log)])
     t0 = time.time()
     LOGGER.info("cmd: %s", " ".join(map(shlex.quote, sys.argv)))
-    LOGGER.info("cwd: %s; loader: %s; member: %s", os.getcwd(), FIG1, ARM_MEMBERS[args.arm])
+    LOGGER.info("cwd: %s; loader: %s; member: %s", os.getcwd(), HERE, ARM_MEMBERS[args.arm])
     LOGGER.info("runs: %s (margin %d)", runs, args.margin)
 
     exons, m = magnitudes(args.arm, margin=args.margin)
-    manifest = runs / f"manifest.margin{args.margin}.plain.tsv"
+    manifest = manifest_path("mrna", args.margin)
     cohort = sorted(pl.read_csv(manifest, separator="\t")
                     .filter(pl.col("status") == "kept")["exon_id"].to_list())
     assert exons == cohort, f"{args.arm}: {len(exons)} exons != the {len(cohort)} of {manifest}"
```

## `shuffle_test/metrics/summarize_shuffle_bias.py`

ARMS / PAIRS: released arms only (no SpliceAI2, no SpliceAI mRNA-FT); default dirs under runs/shuffle_metrics/

```diff
--- /data1/Documents/cisplice/cisplice-manuscript/figures/fig2_shuffle_bias/summarize_shuffle_bias.py
+++ shuffle_test/metrics/summarize_shuffle_bias.py
@@ -14,6 +14,10 @@
 score x stat) and a timestamped log (default outdir ``data/summary.p3nt.exact``); both
 tables are also logged. ±3 readout retired 2026-11-19 (backup 884351a).
 
+Release copy (loris-manuscript ``shuffle_test/metrics``): ``ARMS`` / ``PAIRS`` keep the released arms (no
+SpliceAI2, no SpliceAI mRNA-FT arm); default indir / outdir ``runs/shuffle_metrics/
+{compute_shuffle_bias,summary}``.
+
 Author: Ken Chen (chenkenbio@gmail.com)
 """
 
@@ -32,11 +36,14 @@
 import polars as pl
 
 HERE = Path(__file__).resolve().parent
+sys.path.insert(0, str(HERE))  # release copy: shuffle_data.OUT
+from shuffle_data import OUT  # noqa: E402
+
 LOGGER = logging.getLogger("summarize_shuffle_bias")
 
 # Table order of the arms (run_all.sh computes the same list).
 ARMS: tuple[str, ...] = (
-    "spliceai.base", "spliceai.mrna", "spliceai.lncrna", "spliceai2.base",
+    "spliceai.base", "spliceai.lncrna",
     "pangolin.base", "pangolin.lncrna",
     "alphagenome.S16384", "alphagenome.base.S16384", "alphagenome.lncrna.S16384",
     "sptransformer", "sptransformer.lncrna", "splicebert.base", "splicebert.lncrna",
@@ -49,7 +56,6 @@
     ("AlphaGenome", "lncRNA-FT", "alphagenome.base.S16384", "alphagenome.lncrna.S16384"),
     ("SpliceBERT", "lncRNA-FT", "splicebert.base", "splicebert.lncrna"),
     ("SpliceTransformer", "lncRNA-FT", "sptransformer", "sptransformer.lncrna"),
-    ("SpliceAI", "mRNA-FT", "spliceai.base", "spliceai.mrna"),
 )
 STATS: tuple[str, ...] = ("mean", "median")
 
@@ -93,8 +99,8 @@
 
     parser = argparse.ArgumentParser(description=__doc__,
                                      formatter_class=argparse.RawDescriptionHelpFormatter)
-    parser.add_argument("--indir", default=str(HERE / "data" / "compute_shuffle_bias.p3nt.exact"))
-    parser.add_argument("--outdir", default=str(HERE / "data" / "summary.p3nt.exact"))
+    parser.add_argument("--indir", default=str(OUT / "compute_shuffle_bias"))
+    parser.add_argument("--outdir", default=str(OUT / "summary"))
     args = parser.parse_args()
     indir, outdir = (Path(os.path.expandvars(os.path.expanduser(p)))
                      for p in (args.indir, args.outdir))
```

## `shuffle_test/metrics/compute_rshuffle_models.py`

imports: ladder.py / shuffle_data.py; pooled_r copied in from panel_rshuffle_bars.py; mRNA per-exon from ladder.load; run rows / manifest / CPC2-free from the release data; mRNA gate dir = --bias-dir; SpliceAI2 removed; default outdir runs/shuffle_metrics/compute_rshuffle

```diff
--- /data1/Documents/cisplice/cisplice-manuscript/figures/supp_lncRNA-shuffle-control/compute_rshuffle_models.py
+++ shuffle_test/metrics/compute_rshuffle_models.py
@@ -28,6 +28,13 @@
 ``<arm>.tsv`` (R₄/₃): rows mrna | lncrna | cpc2free, columns ``arm, set, k_num, k_den, R, R_lo,
 R_hi, m_num, m_den, n_exon, n_obs, n_boot``. ±3 readout retired 2026-11-19 (backup 884351a).
 
+Release copy (loris-manuscript ``shuffle_test/metrics``): reads the release score tables (``shuffle_data``,
+``--data-dir``): mRNA = ``ladder.load`` on ``scores.mrna`` (= the ED Fig. 2 ``per_exon.csv``),
+lncRNA = ``scores.lncrna`` (cohort ``data/exons/shuffle_lncrna.manifest.tsv``, CPC2-free =
+``data/exons/shuffle_lncrna_cpc2free.bed``); ``pooled_r`` copied in from
+``panel_rshuffle_bars.py``; the mRNA gate reads ``--bias-dir`` (``compute_shuffle_bias.py``
+outputs); SpliceAI2 is not released; default outdir ``runs/shuffle_metrics/compute_rshuffle``.
+
 Author: Ken Chen (chenkenbio@gmail.com)
 """
 
@@ -41,25 +48,25 @@
 import time
 from pathlib import Path
 
+import numpy as np
 import polars as pl
 
 HERE = Path(__file__).resolve().parent
-FIG1 = HERE.parent / "fig1_shuffling_test"
-FIG2 = HERE.parent / "fig2_shuffle_bias"
-sys.path[:0] = [str(HERE), str(FIG1)]
-from panel_k_ladder import load as load_ladder  # noqa: E402
-from panel_k_ladder import RF_IF, RF_OF  # noqa: E402
-from panel_rshuffle_bars import pooled_r  # noqa: E402
-from style import (ARM_MEMBERS, DEFAULT_MARGIN, EXACT_SUFFIX, P3NT_SUFFIX,  # noqa: E402  (FIG1's)
-                   add_margin_arg, runs_for_margin)
+sys.path.insert(0, str(HERE))  # release copy: the folder's scripts + shuffle_data.py
+from compute_shuffle_bias import N_BOOT, SEED, boot_ratios, ratios  # noqa: E402  (pooled_r)
+from ladder import load as load_ladder  # noqa: E402
+from ladder import RF_IF, RF_OF  # noqa: E402
+from shuffle_data import (ARM_MODELS, DEFAULT_MARGIN, OUT, add_data_arg,  # noqa: E402
+                          add_margin_arg, cpc2free_exons, manifest, read_scores, runs_for_margin,
+                          set_data_dir)
 
 LOGGER = logging.getLogger("compute_rshuffle_models")
 
-COHORT = HERE / "data" / "cohort"  # manifest.tsv, cpc2free.exons.tsv
-OUTDIR = HERE / "data" / "compute_rshuffle"
+OUTDIR = OUT / "compute_rshuffle"
+BIAS_DIR = OUT / "compute_shuffle_bias"  # compute_shuffle_bias.py outputs (the mRNA gate)
 # arm -> its run dir m<margin>.<run>
 RUNS: dict[str, str] = {
-    "spliceai.base": "spliceai_base", "spliceai2.base": "spliceai2_base",
+    "spliceai.base": "spliceai_base",
     "pangolin.base": "pangolin_base", "alphagenome.S16384": "alphagenome_S16384",
     "splicebert.base": "splicebert", "sptransformer": "sptransformer",
 }
@@ -71,13 +78,48 @@
 }
 
 
+def pooled_r(per_exon: pl.DataFrame, num: tuple[int, ...] = RF_OF,
+             den: tuple[int, ...] = RF_IF) -> dict[str, float]:
+    """Pooled ``mean m(num) / mean m(den)`` [bootstrap CI] of one ``per_exon`` table (one arm).
+
+    Release copy: ``panel_rshuffle_bars.pooled_r`` (a plotting script), copied verbatim.
+
+    Parameters
+    ----------
+    per_exon
+        ``panel_k_ladder`` per-exon table (``exon_id, site, block_size, magnitude``).
+    num, den
+        Block sizes averaged per exon x site into ``m_num`` / ``m_den``; default R_OF/IF
+        (``RF_OF`` / ``RF_IF``), ``(4,), (3,)`` = R₄/₃.
+
+    Returns
+    -------
+    dict
+        ``R, R_lo, R_hi, m_num, m_den, n_exon, n_obs, n_boot``.
+    """
+
+    wide = (per_exon.filter(pl.col("block_size").is_in([*num, *den]))
+            .with_columns(pl.format("m{}_{}", "block_size", "site").alias("key"))
+            .pivot(on="key", index="exon_id", values="magnitude").sort("exon_id"))
+    cols = {k: [f"m{k}_{s}" for s in ("donor", "acceptor")] for k in (*num, *den)}
+    assert wide.select(sum(cols.values(), [])).null_count().sum_horizontal().item() == 0
+    # per exon x site mean over the ks, (n_exon, 2) each
+    m_num, m_den = (np.mean([wide.select(cols[k]).to_numpy() for k in ks], axis=0)
+                    for ks in (num, den))
+    n = wide.height
+    idx = np.random.default_rng(SEED).integers(0, n, size=(N_BOOT, n))
+    lo, hi = np.percentile(boot_ratios(m_num, m_den, idx)["R_mean"].to_numpy(), [2.5, 97.5])
+    return {"R": ratios(m_num, m_den)["mean"], "R_lo": float(lo), "R_hi": float(hi),
+            "m_num": float(m_num.mean()), "m_den": float(m_den.mean()),
+            "n_exon": n, "n_obs": m_num.size, "n_boot": N_BOOT}
+
+
 def run_rows(arm: str, margin: int = DEFAULT_MARGIN) -> pl.DataFrame:
     """``(exon_id, mode, replicate, seed)`` rows of ``arm``'s weight in its lncRNA run."""
 
-    path = (runs_for_margin(margin, "lncrna") / f"m{margin}.{RUNS[arm]}" / "tracks"
-            / "shuffle_scores.parquet")
-    return (pl.scan_parquet(path).filter(pl.col("member") == ARM_MEMBERS[arm])
-            .select("exon_id", "mode", "replicate", "seed").collect())
+    rows = read_scores(runs_for_margin(margin, "lncrna"), [ARM_MODELS[arm]])  # release table
+    mode = pl.when(pl.col("k") == 0).then(pl.lit("original")).otherwise(pl.format("k{}", "k"))
+    return rows.select("exon_id", mode.alias("mode"), "replicate", "seed")
 
 
 def check_run(arm: str, exons: list[str], margin: int = DEFAULT_MARGIN) -> None:
@@ -95,7 +137,7 @@
                 N_ROWS, n_same, rows.height, REF_ARM)
 
 
-def compute(arm: str, margin: int = DEFAULT_MARGIN) -> dict[str, pl.DataFrame]:
+def compute(arm: str, margin: int = DEFAULT_MARGIN, bias_dir: Path = BIAS_DIR) -> dict[str, pl.DataFrame]:
     """Pooled R_OF/IF and R₄/₃ of ``arm`` on mRNA, lncRNA and CPC2-free lncRNA exons.
 
     Parameters
@@ -111,18 +153,16 @@
         ``SCORES`` key -> one row per set (mrna, lncrna, cpc2free), ``pooled_r``'s columns.
     """
 
-    sfx = P3NT_SUFFIX + EXACT_SUFFIX
-    exons = pl.read_csv(COHORT / "manifest.tsv", separator="\t")["exon_id"].to_list()
-    cpc2free = pl.read_csv(COHORT / "cpc2free.exons.tsv", separator="\t")["exon_id"].to_list()
+    exons = manifest("lncrna")["exon_id"].to_list()
+    cpc2free = cpc2free_exons()
     check_run(arm, exons, margin)
     lnc = load_ladder([arm], margin=margin, value="raw",
                       src=runs_for_margin(margin, "lncrna"))["per_exon"]
     assert set(lnc["exon_id"]) == set(exons), (arm, lnc["exon_id"].n_unique())
-    mrna = (pl.read_csv(FIG1 / "data" / f"ladder_violin_raw_{arm.split('.')[0]}_sites{sfx}"
-                        / "per_exon.csv").filter(pl.col("arm") == arm))
+    mrna = load_ladder([arm], margin=margin, value="raw")["per_exon"]  # = ladder.py per_exon.csv
     sets = {"mrna": mrna, "lncrna": lnc,
             "cpc2free": lnc.filter(pl.col("exon_id").is_in(cpc2free))}
-    fig2b = pl.read_csv(FIG2 / "data" / f"compute_shuffle_bias{sfx}" / f"{arm}.tsv", separator="\t")
+    fig2b = pl.read_csv(Path(bias_dir) / f"{arm}.tsv", separator="\t")
     out = {}
     for name, (score, num, den) in SCORES.items():
         out[name] = pl.DataFrame([
@@ -145,18 +185,21 @@
         description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
     parser.add_argument("--arm", required=True, choices=list(RUNS))
     parser.add_argument("--outdir", default=None,
-                        help="default data/compute_rshuffle.p3nt.exact")
+                        help="default runs/shuffle_metrics/compute_rshuffle")
+    parser.add_argument("--bias-dir", default=str(BIAS_DIR),
+                        help="compute_shuffle_bias.py outputs <arm>.tsv (the mRNA gate)")
     add_margin_arg(parser)
+    add_data_arg(parser)
     args = parser.parse_args()
+    set_data_dir(args.data_dir)
     logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
     t0 = time.time()
     LOGGER.info("cmd: %s", " ".join(map(shlex.quote, sys.argv)))
     LOGGER.info("cwd: %s", os.getcwd())
     LOGGER.info("lncRNA runs: %s", runs_for_margin(args.margin, "lncrna"))
 
-    out = compute(args.arm, args.margin)
-    sfx = P3NT_SUFFIX + EXACT_SUFFIX
-    outdir = Path(os.path.expandvars(os.path.expanduser(args.outdir or f"{OUTDIR}{sfx}")))
+    out = compute(args.arm, args.margin, Path(os.path.expanduser(args.bias_dir)))
+    outdir = Path(os.path.expandvars(os.path.expanduser(args.outdir or OUTDIR)))
     outdir.mkdir(parents=True, exist_ok=True)
     for name, table in out.items():
         with pl.Config(tbl_rows=-1, tbl_cols=-1):
```

## `shuffle_test/metrics/compute_readingframe_bias.py`

imports: ladder.py / shuffle_data.py; manifests from data/exons/; R43 gate dirs = this folder's outputs (--stored-dir); SpliceAI2 removed; default outdir runs/shuffle_metrics/compute_readingframe_bias

```diff
--- /data1/Documents/cisplice/cisplice-manuscript/figures/fig2_readingframe_bias/compute_readingframe_bias.py
+++ shuffle_test/metrics/compute_readingframe_bias.py
@@ -41,6 +41,12 @@
 
 Usage: ``compute_readingframe_bias.py --arm spliceai.base --set mrna [--margin 3]``
 
+Release copy (loris-manuscript ``shuffle_test/metrics``): the magnitudes come from ``ladder.load`` on the release
+score tables (``shuffle_data``, ``--data-dir``; manifests ``data/exons/shuffle_{mrna,lncrna}.manifest.tsv``);
+the R₄/₃ gate reads ``--stored-dir`` (default: this folder's ``compute_shuffle_bias.py`` /
+``compute_rshuffle_models.py`` outputs); SpliceAI2 is not released; default outdir
+``runs/shuffle_metrics/compute_readingframe_bias``.
+
 Author: Ken Chen (chenkenbio@gmail.com)
 """
 
@@ -59,14 +65,12 @@
 import polars as pl
 
 HERE = Path(__file__).resolve().parent
-FIG2 = HERE.parent / "fig2_shuffle_bias"
-LNC = HERE.parent / "supp_lncRNA-shuffle-control"
-sys.path.insert(0, str(FIG2))  # compute_shuffle_bias puts FIG1 (its style.py) on sys.path
-from compute_shuffle_bias import N_BOOT, SEED, boot_ratios, ratios  # noqa: E402  (read-only)
-from panel_k_ladder import load as load_ladder  # noqa: E402  (FIG1's)
-from style import (  # noqa: E402  (FIG1's)
-    ARM_LABELS, ARM_MEMBERS, DEFAULT_MARGIN, EXACT_SUFFIX, P3NT_SUFFIX, add_margin_arg,
-    runs_for_margin,
+sys.path.insert(0, str(HERE))  # release copy: the folder's scripts + shuffle_data.py
+from compute_shuffle_bias import N_BOOT, SEED, boot_ratios, ratios  # noqa: E402
+from ladder import load as load_ladder  # noqa: E402
+from shuffle_data import (  # noqa: E402  (style.py names)
+    ARM_LABELS, ARM_MEMBERS, DEFAULT_MARGIN, OUT, add_data_arg, add_margin_arg, manifest_path,
+    runs_for_margin, set_data_dir,
 )
 
 LOGGER = logging.getLogger("compute_readingframe_bias")
@@ -80,26 +84,23 @@
 }
 K_NUM, K_DEN = 4, 3  # the R₄/₃ gate
 # set -> the stored R₄/₃ tables of the exact-site runs (the gate)
-STORED: dict[str, Path] = {
-    "mrna": FIG2 / "data" / f"compute_shuffle_bias{P3NT_SUFFIX}{EXACT_SUFFIX}",
-    "lncrna": LNC / "data" / f"compute_rshuffle{P3NT_SUFFIX}{EXACT_SUFFIX}",
+STORED: dict[str, Path] = {  # release copy: this folder's compute outputs
+    "mrna": OUT / "compute_shuffle_bias",
+    "lncrna": OUT / "compute_rshuffle",
 }
-LNC_MANIFEST = LNC / "data" / "cohort" / "manifest.tsv"  # csh020's 571 exons
-LNC_ARMS = ("spliceai.base", "spliceai2.base", "pangolin.base", "alphagenome.S16384",
+LNC_ARMS = ("spliceai.base", "pangolin.base", "alphagenome.S16384",
             "splicebert.base", "sptransformer")  # the lncRNA runs scored the base models only
-OUTDIR = HERE / "data" / f"compute{P3NT_SUFFIX}{EXACT_SUFFIX}"
+OUTDIR = OUT / "compute_readingframe_bias"
 
 
 def run_set(set_name: str, margin: int = DEFAULT_MARGIN) -> tuple[Path, Path, Path]:
     """Exact-site run root, exon manifest and ``STORED`` gate dir of one ``--set``.
 
-    mrna = csh019 (its ``manifest.margin<margin>.plain.tsv``), lncrna = csh020
-    (``LNC_MANIFEST``); roots from ``style.runs_for_margin`` (asserted present).
+    Release copy: the cohort tables of ``shuffle_data`` and their ``data/exons/`` manifests.
     """
 
     root = runs_for_margin(margin, set_name)
-    manifest = (root / f"manifest.margin{margin}.plain.tsv" if set_name == "mrna"
-                else LNC_MANIFEST)
+    manifest = manifest_path(set_name, margin)
     return root, manifest, STORED[set_name]
 
 
@@ -184,8 +185,13 @@
     parser.add_argument("--set", dest="set_name", required=True, choices=list(STORED),
                         help="mrna = csh019 coding cohort; lncrna = csh020 (base arms only)")
     add_margin_arg(parser)
-    parser.add_argument("--outdir", default=None, help="default data/compute.p3nt.exact")
+    add_data_arg(parser)
+    parser.add_argument("--outdir", default=None,
+                        help="default runs/shuffle_metrics/compute_readingframe_bias")
+    parser.add_argument("--stored-dir", default=None,
+                        help="R43 gate tables <arm>.tsv (default: STORED[--set])")
     args = parser.parse_args()
+    set_data_dir(args.data_dir)
     if args.set_name == "lncrna" and args.arm not in LNC_ARMS:
         parser.error(f"--set lncrna has the base arms only: {LNC_ARMS}")
     outdir = Path(os.path.expandvars(os.path.expanduser(args.outdir or OUTDIR)))
@@ -196,6 +202,7 @@
                         handlers=[logging.StreamHandler(), logging.FileHandler(log)])
     t0 = time.time()
     src, manifest, stored_dir = run_set(args.set_name, args.margin)
+    stored_dir = Path(os.path.expanduser(args.stored_dir)) if args.stored_dir else stored_dir
     LOGGER.info("cmd: %s", " ".join(map(shlex.quote, sys.argv)))
     LOGGER.info("cwd: %s; src: %s (margin %d); member: %s", os.getcwd(), src, args.margin,
                 ARM_MEMBERS[args.arm])
```

## `shuffle_test/metrics/compute_margin_sweep.py`

imports: build_inputs / style / panel_rshuffle_bars names from shuffle_data.py / compute_rshuffle_models.py; check_run on the release table; margin-3 gate vs compute_rshuffle output; --outdir / --data-dir

```diff
--- /data1/Documents/cisplice/cisplice-manuscript/figures/supp_margin_sweep/compute_margin_sweep.py
+++ shuffle_test/metrics/compute_margin_sweep.py
@@ -22,6 +22,14 @@
 
 Writes ``data/compute/<cohort>.m<M>.tsv`` (one row).
 
+Release copy (loris-manuscript ``shuffle_test/metrics``): reads the release tables (``shuffle_data``,
+``--data-dir``): margins 1 / 10 / 20 / 50 = ``scores.margin_sweep`` (manifests
+``data/exons/margin_sweep/``), margin 3 = ``scores.mrna`` / ``scores.lncrna`` on the common set;
+``build_inputs`` / ``style`` names from ``shuffle_data``; the margin-3 gate reads
+``compute_rshuffle_models.py``'s ``spliceai.base.rf_ge4.tsv`` (``--rshuffle-dir``; = the Fig. 1g
+bars); ``check_run`` checks the table's exons / rows (the scored span was checked at release
+build); default outdir ``runs/shuffle_metrics/compute_margin_sweep``.
+
 Author: Ken Chen (chenkenbio@gmail.com)
 """
 
@@ -39,21 +47,20 @@
 import polars as pl
 
 HERE = Path(__file__).resolve().parent
-FIG1 = HERE.parent / "fig1_shuffling_test"
-LNC = HERE.parent / "supp_lncRNA-shuffle-control"
-sys.path[:0] = [str(HERE), str(LNC), str(FIG1)]
-from build_inputs import MARGINS, common_exons, run_dir  # noqa: E402
-from panel_k_ladder import load as load_ladder  # noqa: E402  (FIG1's)
-from panel_k_ladder import RF_IF, RF_OF  # noqa: E402
-from panel_rshuffle_bars import pooled_r  # noqa: E402  (LNC's)
-from compute_shuffle_bias import N_BOOT, SEED, boot_ratios  # noqa: E402  (FIG2's, via LNC's path)
-from style import runs_for_margin  # noqa: E402  (FIG1's)
+sys.path.insert(0, str(HERE))  # release copy: the folder's scripts + shuffle_data.py
+from shuffle_data import (MARGINS, OUT, add_data_arg, common_exons, manifest, read_scores,  # noqa: E402
+                          run_dir, set_data_dir)  # (build_inputs names)
+from ladder import load as load_ladder  # noqa: E402
+from ladder import RF_IF, RF_OF  # noqa: E402
+from compute_rshuffle_models import pooled_r  # noqa: E402  (panel_rshuffle_bars.pooled_r)
+from compute_shuffle_bias import N_BOOT, SEED, boot_ratios  # noqa: E402
+from shuffle_data import runs_for_margin  # noqa: E402  (style name)
 
 LOGGER = logging.getLogger("compute_margin_sweep")
 
 ARM = "spliceai.base"
-FIG1F = LNC / "data" / "rshuffle_bars_mrna-lncrna.p3nt.exact" / "bars.csv"
-OUTDIR = HERE / "data" / "compute"
+FIG1F = OUT / "compute_rshuffle" / f"{ARM}.rf_ge4.tsv"  # compute_rshuffle_models.py (= Fig. 1g bars)
+OUTDIR = OUT / "compute_margin_sweep"
 N_REP = 10
 REF_MARGIN = 3  # the standard protocol (Fig. 1f)
 
@@ -96,19 +103,17 @@
 
 
 def check_run(root: Path, margin: int) -> None:
-    """Assert a csh021 run scored the manifest's exons on the manifest's span."""
+    """Assert a csh021 table holds the manifest's exons, 1 + 9 x 10 rows each, and the manifest
+    span is the margin's plain span (release copy: the scored span was checked at release build)."""
 
-    man = pl.read_csv(root / f"manifest.margin{margin}.plain.tsv", separator="\t")
-    path = root / f"m{margin}.spliceai_base" / "tracks" / "shuffle_scores.parquet"
-    got = (pl.scan_parquet(path).select("exon_id", "region_start", "region_len").unique()
-           .collect())
-    assert got.height == man.height, f"{path}: {got.height} exon rows != manifest {man.height}"
-    cmp = man.select("exon_id", "region_start", "region_len").join(got, on="exon_id",
-                                                                    suffix="_scored")
-    assert cmp.height == man.height
-    assert (cmp["region_start"] == cmp["region_start_scored"]).all()
-    assert (cmp["region_len"] == cmp["region_len_scored"]).all()
-    LOGGER.info("%s: %d exons on the manifest span (start %d)", path, man.height, margin)
+    man = manifest(root.cohort, margin)
+    got = read_scores(root, ["spliceai.base"]).group_by("exon_id").len()
+    assert got.height == man.height and set(got["exon_id"]) == set(man["exon_id"]), \
+        f"{root}: {got.height} exons != manifest {man.height}"
+    assert (got["len"] == 1 + 9 * N_REP).all(), f"{root}: not 1 + 9 x {N_REP} rows per exon"
+    assert (man["region_start"] == margin).all()
+    assert (man["region_len"] == 3 * ((man["exon_len"] - 2 * margin) // 3)).all()
+    LOGGER.info("%s: %d exons, plain span (start %d)", root, man.height, margin)
 
 
 def compute(cohort: str, margin: int) -> pl.DataFrame:
@@ -132,7 +137,7 @@
     if margin == 3:
         root = runs_for_margin(3, cohort)
         full = pooled_r(load_ladder([ARM], margin=3, src=root)["per_exon"])
-        ref = (pl.read_csv(FIG1F).filter((pl.col("arm") == ARM) & (pl.col("set") == cohort))
+        ref = (pl.read_csv(FIG1F, separator="\t").filter((pl.col("arm") == ARM) & (pl.col("set") == cohort))
                .row(0, named=True))
         for c in ("R", "R_lo", "R_hi"):
             assert abs(full[c] - ref[c]) < 1e-9, (cohort, c, full[c], ref[c])
@@ -159,15 +164,20 @@
         description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
     parser.add_argument("--cohort", required=True, choices=["mrna", "lncrna"])
     parser.add_argument("--margin", required=True, type=int, choices=MARGINS)
+    parser.add_argument("--outdir", default=str(OUTDIR),
+                        help="default runs/shuffle_metrics/compute_margin_sweep")
+    add_data_arg(parser)
     args = parser.parse_args()
+    set_data_dir(args.data_dir)
     logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
     t0 = time.time()
     LOGGER.info("cmd: %s", " ".join(map(shlex.quote, sys.argv)))
     LOGGER.info("cwd: %s", os.getcwd())
 
     out = compute(args.cohort, args.margin)
-    OUTDIR.mkdir(parents=True, exist_ok=True)
-    dst = OUTDIR / f"{args.cohort}.m{args.margin}.tsv"
+    outdir = Path(os.path.expanduser(args.outdir))
+    outdir.mkdir(parents=True, exist_ok=True)
+    dst = outdir / f"{args.cohort}.m{args.margin}.tsv"
     out.write_csv(dst, separator="\t")
     with pl.Config(tbl_cols=-1):
         LOGGER.info("wrote %s:\n%s", dst, out.drop("src"))
```

## `shuffle_test/metrics/margin_sweep_k.py`

compute-only extract: load_cohort / load verbatim (default ks 1-9 as panel_margin_sweep_k19), drawing code removed, new main writes the CSVs

```diff
--- /data1/Documents/cisplice/cisplice-manuscript/figures/supp_margin_sweep/panel_margin_sweep_k.py
+++ shuffle_test/metrics/margin_sweep_k.py
@@ -1,14 +1,20 @@
 #!/usr/bin/env python3
-"""csh021: SpliceAI ΔP at block size k = 2 / 3 / 4 against the protected exon-end size.
+"""COMPUTE (extract of ``supp_margin_sweep/panel_margin_sweep_k.py`` + ``panel_margin_sweep_k19.py``):
+SpliceAI ΔP (or |ΔP|) at every block size k against the protected exon-end size.
 
-x = bases held fixed at each exon end (1, 3, 10, 20, 50 nt; categorical, evenly spaced),
-hue = k (in-frame k = 3 between its off-frame neighbours 2 and 4), one axis per cohort (mRNA
-578 | lncRNA 426 exons, the common set at every margin). y = signed ΔP = P(shuffled) −
-P(reference), the Fig. 1 ladder's raw value: per exon the mean over the 10 shuffles of each
-site (``panel_k_ladder.load(value="raw")``), then the mean of donor and acceptor; point = mean
-over exons ± 95 % CI (1.96 × SEM). SpliceAI base (``spliceai.base.m1``), the runs of
-``compute_margin_sweep.py``. Writes ``margin_sweep_k234.{pdf,svg,png}`` and
-``data/margin_sweep_k234/{per_exon,points}.csv``.
+Per exon of the common set (mRNA 578 | lncRNA 426 exons, the same at every margin), margin
+(1, 3, 10, 20, 50 nt) and k: the donor and acceptor value of ``ladder.load`` (``--value raw``:
+mean signed ΔP = P(shuffled) − P(reference) over the 10 shuffles of each site; ``abs``: mean |ΔP|,
+R_PD/PP's m(k)) and their mean; ``points`` = mean over exons ± 95 % CI (1.96 × SEM) per cohort x
+margin x k. SpliceAI base (``spliceai.base.m1``).
+
+Inputs: the release score tables (``shuffle_data``, ``--data-dir``: margins 1 / 10 / 20 / 50 =
+``scores.margin_sweep``, margin 3 = ``scores.mrna`` / ``scores.lncrna`` on the common set).
+``load_cohort`` / ``load`` are the figure's; the drawing code is not copied. Writes
+``<outdir>/{per_exon,points}.csv`` (the figure's ``data/margin_sweep_k1-9[.abs]/``; Supp. Fig. 3
+a-d with the default k = 1-9).
+
+Usage: ``python margin_sweep_k.py --value abs --outdir <dir>``
 
 Author: Ken Chen (chenkenbio@gmail.com)
 """
@@ -24,30 +30,21 @@
 from pathlib import Path
 from typing import Sequence
 
-import numpy as np
 import polars as pl
-from matplotlib.figure import Figure, FigureBase
-from matplotlib.lines import Line2D
 
 HERE = Path(__file__).resolve().parent
-FIG1 = HERE.parent / "fig1_shuffling_test"
-sys.path[:0] = [str(HERE), str(FIG1)]
-from build_inputs import MARGINS, common_exons, run_dir  # noqa: E402
+sys.path.insert(0, str(HERE))  # release copy: the folder's scripts + shuffle_data.py
+from shuffle_data import (MARGINS, add_data_arg, common_exons, dump_data, run_dir,  # noqa: E402
+                          runs_for_margin, set_data_dir)  # (build_inputs / style names)
 from compute_margin_sweep import ARM, N_REP  # noqa: E402
-from panel_k_ladder import Y_LABELS, dodge  # noqa: E402  (FIG1's)
-from panel_k_ladder import load as load_ladder  # noqa: E402
-from style import (add_common_args, add_panel_label, dump_data, parse_figsize,  # noqa: E402
-                   place_legend, runs_for_margin, save_fig, set_style)
+from ladder import load as load_ladder  # noqa: E402
 
 LOGGER = logging.getLogger("panel_margin_sweep_k")
 
-STEM = "margin_sweep_k234"
 COHORTS: dict[str, str] = {"mrna": "mRNA", "lncrna": "lncRNA"}
 # k -> (legend label, colour), Okabe-Ito; in-frame k = 3 in black
 KS: dict[int, tuple[str, str]] = {2: ("k = 2", "#56B4E9"), 3: ("k = 3 (in frame)", "#000000"),
                                   4: ("k = 4", "#E69F00")}
-XLABEL = "protected bases at each exon end (nt)"
-YLABEL = Y_LABELS["raw"]
 # value kind -> per-exon column stem (panel_k_ladder.load(value=...))
 VALUE_COLS: dict[str, str] = {"raw": "dP", "abs": "absdP"}
 
@@ -107,57 +104,28 @@
     return {"per_exon": per_exon, "points": points}
 
 
-def draw(subfig: FigureBase, data: dict[str, pl.DataFrame], *, title: str | None = None,
-         xlabel: str | None = None, ylabel: str | None = None, label: str | None = None,
-         legend_pos: str = "right") -> None:
-    """ΔP against the margin (categorical), one line per k, one axis per cohort, shared y."""
-
-    pts = data["points"]
-    axes = subfig.subplots(1, len(COHORTS), sharey=True)
-    x = np.arange(len(MARGINS))
-    offs = dodge(len(KS), width=0.36)
-    for ax, (c, name) in zip(axes, COHORTS.items()):
-        d = pts.filter(pl.col("cohort") == c)
-        for off, (k, (_, color)) in zip(offs, KS.items()):
-            dk = d.filter(pl.col("k") == k).sort("margin")
-            assert dk["margin"].to_list() == list(MARGINS)
-            y = dk["mean"].to_numpy()
-            ax.errorbar(x + off, y, yerr=[y - dk["ci_lo"].to_numpy(), dk["ci_hi"].to_numpy() - y],
-                        color=color, marker="o", ms=3, lw=0.9, elinewidth=0.7, capsize=1.5,
-                        capthick=0.7)
-        ax.set_xticks(x, [str(m) for m in MARGINS])
-        ax.set_xlim(-0.5, len(MARGINS) - 0.5)
-        ax.set_title(f"{name} (n = {d['n_exon'][0]})")
-    axes[0].set_ylabel(ylabel or YLABEL)
-    subfig.supxlabel(xlabel or XLABEL, fontsize="medium")
-    subfig.suptitle(title if title is not None else "SpliceAI", fontsize="medium")
-    handles = [Line2D([], [], color=col, marker="o", ms=3, lw=0.9) for _, col in KS.values()]
-    place_legend(subfig, handles, [lab for lab, _ in KS.values()], legend_pos)
-    add_panel_label(subfig, label)
-
-
 def main() -> None:
     """CLI entry point."""
 
     parser = argparse.ArgumentParser(
         description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
-    add_common_args(parser, figsize="4.6,2.0", outdir=HERE, datadir=HERE / "data")
+    parser.add_argument("--value", choices=tuple(VALUE_COLS), default="raw",
+                        help="raw = signed ΔP (default), abs = |ΔP|")
+    parser.add_argument("--ks", default="1,2,3,4,5,6,7,8,9",
+                        help="block sizes (default 1-9 = panel_margin_sweep_k19.KS19)")
+    parser.add_argument("--outdir", required=True, help="output folder of the CSVs")
+    add_data_arg(parser)
     args = parser.parse_args()
     logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
-    logging.getLogger("fontTools").setLevel(logging.WARNING)
     t0 = time.time()
     LOGGER.info("cmd: %s", " ".join(map(shlex.quote, sys.argv)))
     LOGGER.info("cwd: %s", os.getcwd())
 
-    set_style()
-    data = load()
+    set_data_dir(args.data_dir)
+    data = load(ks=tuple(int(k) for k in args.ks.split(",")), value=args.value)
     with pl.Config(tbl_rows=-1, tbl_cols=-1, float_precision=4):
-        LOGGER.info("points:\n%s", data["points"])
-    LOGGER.info("data dir: %s", dump_data(data, Path(args.datadir) / STEM))
-    fig = Figure(figsize=parse_figsize(args.figsize), layout="constrained")
-    draw(fig, data, title=args.title, xlabel=args.xlabel, ylabel=args.ylabel)
-    for path in save_fig(fig, args.outdir, STEM, formats=args.formats.split(","), dpi=args.dpi):
-        LOGGER.info("wrote %s", path)
+        LOGGER.info("points (%d rows):\n%s", data["points"].height, data["points"])
+    LOGGER.info("data dir: %s", dump_data(data, args.outdir))
     LOGGER.info("done in %.1fs", time.time() - t0)
 
 
```

## `shuffle_test/metrics/compute_shuffle_codon_pwm.py`

imports: loris (shuffle core), vendored loris_core GenomeH5, shuffle_test/scripts scorer, BASE_ORDER inlined; defaults read the release data/ (--data-dir); default out-dir runs/shuffle_metrics/codon_pwm

```diff
--- /data1/Documents/cisplice/cisplice-manuscript/figures/fig1_shuffling_test/compute_shuffle_codon_pwm.py
+++ shuffle_test/metrics/compute_shuffle_codon_pwm.py
@@ -22,6 +22,13 @@
 pools them into the per-k PWM. The m20 (csh015) branch was removed 2026-11-19 (backup
 884351a).
 
+Release copy (loris-manuscript ``shuffle_test/metrics``): defaults read the release ``data/``
+(``exons/shuffle_mrna.manifest.tsv``, ``shuffle/perms.tsv.gz``; ``--data-dir``); the shuffle
+core is ``loris`` (``block_shuffle``, ``derive_seed``, ``inframe_stops``: the skill's
+``shuffle_sequence`` functions, verbatim), ``GenomeH5`` the vendored ``loris_core/`` at the repo
+root, the scorer replay check ``shuffle_test/scripts/run_shuffle_test.py``; ``BASE_ORDER``
+inlined from ``style``; default out-dir ``runs/shuffle_metrics/codon_pwm``.
+
 Author: Ken Chen (chenkenbio@gmail.com)
 """
 
@@ -39,14 +46,15 @@
 import polars as pl
 
 sys.path.insert(0, str(Path(__file__).resolve().parent))
-from style import (  # noqa: E402
-    BASE_ORDER, HERE, P3NT_SUFFIX, SKILL_SCRIPTS, add_margin_arg, runs_for_margin,
+from shuffle_data import (  # noqa: E402  (release copy: style names; puts the repo root on sys.path)
+    OUT, ROOT, add_data_arg, add_margin_arg, manifest_path, runs_for_margin, set_data_dir,
 )
 
-sys.path.insert(0, str(SKILL_SCRIPTS))  # skill shuffle core (read-only)
-sys.path.insert(0, str(SKILL_SCRIPTS.parents[3]))  # loris_core repo root (GenomeH5)
-from loris_core._io._genome import GenomeH5  # noqa: E402
-from shuffle_sequence import block_shuffle, derive_seed, inframe_stops  # noqa: E402
+BASE_ORDER: tuple[str, ...] = ("A", "C", "G", "U")  # style.BASE_ORDER (RNA alphabet)
+SKILL_SCRIPTS = ROOT / "shuffle_test" / "scripts"  # the scorer copy (run_shuffle_test.py)
+sys.path.insert(0, str(SKILL_SCRIPTS))  # run_shuffle_test (imported for the replay check)
+from loris_core._io._genome import GenomeH5  # noqa: E402  (vendored loris_core/ at the repo root)
+from loris import block_shuffle, derive_seed, inframe_stops  # noqa: E402  (= shuffle_sequence)
 
 LOGGER = logging.getLogger("compute_shuffle_codon_pwm")
 GENOME_H5 = "~/db/gencode/GRCh37/GRCh37.primary_assembly.genome.fa.h5"
@@ -160,22 +168,22 @@
                         help="plain seeded shuffles (may gain in-frame stops) instead of the "
                              "saved stop-free orders; k 1-9 only")
     add_margin_arg(parser)
+    add_data_arg(parser)
     parser.add_argument("--manifest", default=None,
-                        help="plain-span manifest TSV (default: the --margin run's "
-                             "manifest.margin<margin>.plain.tsv)")
+                        help="plain-span manifest TSV (default: <data-dir>/exons/shuffle_mrna.manifest.tsv)")
     parser.add_argument("--perms", default=None,
-                        help="stop-free chunk-order table (default: the --margin run's "
-                             "perms.tsv.gz)")
+                        help="stop-free chunk-order table (default: <data-dir>/shuffle/perms.tsv.gz)")
     parser.add_argument("--genome-h5", default=GENOME_H5, help="integer-encoded GenomeH5")
-    parser.add_argument("--out-dir", default=str(HERE / "data" / f"compute{P3NT_SUFFIX}"),
+    parser.add_argument("--out-dir", default=str(OUT / "codon_pwm"),
                         help="output directory for codon_pwm.k<K>.tsv (default: "
-                             "data/compute.p3nt)")
+                             "runs/shuffle_metrics/codon_pwm)")
     args = parser.parse_args()
     if args.unconstrained and args.k == 0:
         parser.error("--unconstrained needs a block size k = 1-9")
-    runs = runs_for_margin(args.margin)
-    args.manifest = args.manifest or str(runs / f"manifest.margin{args.margin}.plain.tsv")
-    args.perms = args.perms or str(runs / "perms.tsv.gz")
+    runs_for_margin(args.margin)  # margin 3 only
+    data = set_data_dir(args.data_dir)
+    args.manifest = args.manifest or str(manifest_path("mrna", args.margin))
+    args.perms = args.perms or str(data / "shuffle" / "perms.tsv.gz")
     logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
     t0 = time.time()
     LOGGER.info("cmd: %s", " ".join(map(shlex.quote, sys.argv)))
```

## `shuffle_test/metrics/codon_pwm_table.py`

compute-only extract: load verbatim (K_FRAME inlined), logo drawing removed, new main writes pwm.csv

```diff
--- /data1/Documents/cisplice/cisplice-manuscript/figures/fig1_shuffling_test/panel_shuffle_codon_pwm.py
+++ shuffle_test/metrics/codon_pwm_table.py
@@ -1,25 +1,20 @@
 #!/usr/bin/env python3
-"""PANEL: pooled codon-position PWM of the csh017 span, no shuffle + k = 1-9, two rows.
+"""COMPUTE (extract of ``fig1_shuffling_test/panel_shuffle_codon_pwm.py``): pooled codon-position PWM.
 
-Sequence only (no model scores). Every base of the plain margin-3 exon span (591 csh017 exons,
-10 replicates per k; the ``span mod k`` leftover held in place) is pooled by codon
-position (1 / 2 / 3 on the CDS grid). Each logo shows ``log2(F / F_span)``: ``F`` = the
-base's frequency at that codon position, ``F_span`` = its frequency over the whole span (the
-same for every k and row, since a shuffle only reorders bases). Rows:
-
-* **stop-codon-free shuffle** (top): csh017's stop-free orders, i.e. our shuffling test.
-* **unconstrained shuffle** (bottom): plain seeded shuffles that may gain in-frame stops.
-
-k in {3, 6, 9} (shaded) keeps every base at its codon position in both rows (counts = 10 x
-the reference span, asserted). The "no shuffle" column (the reference span, counted once per
-exon) is the same in both rows.
-
-Reads ``data/compute.p3nt/codon_pwm[.unconstrained].k<K>.tsv``
-(``compute_shuffle_codon_pwm.py``), dumps ``data/shuffle_codon_pwm.p3nt/pwm.csv`` and renders
-``shuffle_codon_pwm.p3nt.{pdf,svg,png}``. ``--stop-free-only`` draws the stop-codon-free row
-alone, wrapped into 2 x 5 logos, 81 mm wide (0.45 x the 180 mm Nature page):
-``shuffle_codon_pwm_stopfree.p3nt.*`` + ``data/shuffle_codon_pwm_stopfree.p3nt/``. The m20
-(csh015) counts are no longer read (2026-11-19, backup 884351a).
+Sequence only (no model scores). Every base of the plain margin-3 exon span (591 mRNA exons, 10
+replicates per k; the ``span mod k`` leftover held in place) is pooled by codon position (1 / 2 / 3
+on the CDS grid): ``F`` = the base's frequency at that codon position, ``F_span`` = its frequency
+over the whole span (the same for every k and row, asserted), ``log2_ratio = log2(F / F_span)``
+(ED Fig. 2a). Rows: ``stop-free`` (the saved stop-codon-free orders, the shuffling test) and
+``unconstrained`` (plain seeded shuffles that may gain in-frame stops); k = 0 = the reference span.
+k in {3, 6, 9} keeps every base at its codon position (counts = 10 x the reference span, asserted).
+
+Reads ``<src>/codon_pwm[.unconstrained].k<K>.tsv`` (``compute_shuffle_codon_pwm.py``). ``load`` is
+the figure's; the logo drawing is not copied. Writes ``<outdir>/pwm.csv`` (the figure's
+``data/shuffle_codon_pwm.p3nt/pwm.csv``); ``--stop-free-only``: the stop-free rows only (the
+figure's ``data/shuffle_codon_pwm_stopfree.p3nt/pwm.csv``, ED Fig. 2a).
+
+Usage: ``python codon_pwm_table.py --src <codon_pwm dir> --outdir <dir> [--stop-free-only]``
 
 Author: Ken Chen (chenkenbio@gmail.com)
 """
@@ -34,32 +29,18 @@
 import time
 from pathlib import Path
 
-import numpy as np
-import pandas as pd
 import polars as pl
-import sequence_logo
-from matplotlib.axes import Axes
-from matplotlib.figure import Figure, FigureBase
 
 sys.path.insert(0, str(Path(__file__).resolve().parent))
-from panel_k_ladder import K_FRAME, SHADE  # noqa: E402
-from style import (  # noqa: E402
-    BASE_COLORS, BASE_ORDER, HERE, P3NT_SUFFIX,
-    add_common_args, add_panel_label, dump_data, parse_figsize, save_fig, set_style,
-)
+from shuffle_data import OUT, dump_data  # noqa: E402  (release copy: style.dump_data)
 
+K_FRAME = (3, 6, 9)  # panel_k_ladder.K_FRAME
 LOGGER = logging.getLogger("panel_shuffle_codon_pwm")
-STEM = "shuffle_codon_pwm"
-SRC = HERE / "data" / f"compute{P3NT_SUFFIX}"  # compute_shuffle_codon_pwm.py outputs
+SRC = OUT / "codon_pwm"  # compute_shuffle_codon_pwm.py outputs
 KS = tuple(range(10))  # 0 = no shuffle (reference span), 1-9 = block size
 N_REP = 10  # csh017 replicates per k
 SHUFFLES = {"stop-free": "", "unconstrained": ".unconstrained"}  # row (top first) -> file infix
-ROW_TITLES = {"stop-free": "stop-codon-free shuffle", "unconstrained": "unconstrained shuffle"}
-FIGSIZE = "7.3,3.0"  # both rows, 1 x 10 logos each
-# --stop-free-only, 2 x 5: saved 81 x 47.9 mm (width = 0.45 x 180 mm Nature page); the canvas
-# is ~1 mm larger per side because the tight crop trims the constrained-layout padding.
-STOPFREE_FIGSIZE = f"{(0.45 * 180 + 0.9) / 25.4:.4f},{49.0 / 25.4:.4f}"
-STOPFREE_NCOLS = 5
+
 
 
 def load(src: str | Path = SRC) -> dict[str, pl.DataFrame]:
@@ -101,143 +82,27 @@
     return {"pwm": pwm}
 
 
-def codon_logo(ax: Axes, df: pl.DataFrame, values: str) -> pd.DataFrame:
-    """Draw a codon position x base logo of column ``values`` on ``ax``; return the matrix."""
-
-    mat = (df.pivot(on="base", index="codon_pos", values=values).sort("codon_pos")
-           .to_pandas().set_index("codon_pos")[list(BASE_ORDER)])
-    sequence_logo.Logo(mat, ax=ax, color_scheme=BASE_COLORS, font_name="Arial",
-                       flip_below=False)
-    ax.set_xticks([1, 2, 3])
-    return mat
-
-
-def draw(
-    subfig: FigureBase,
-    data: dict[str, pl.DataFrame],
-    *,
-    title: str | None = None,
-    xlabel: str | None = None,
-    ylabel: str | None = None,
-    label: str | None = None,
-    legend_pos: str = "right",
-    ylim: tuple[float, float] | None = None,
-    ncols: int | None = None,
-) -> np.ndarray:
-    """Draw one row of normalized codon-position logos per shuffle, one logo per k.
-
-    Parameters
-    ----------
-    subfig
-        Target (sub)figure.
-    data
-        ``{"pwm": table}`` from :func:`load` (or ``read_data``).
-    title
-        Optional suptitle.
-    xlabel
-        Shared x-label (default "codon position").
-    ylabel
-        y-label of each row's first logo.
-    label
-        Optional bold panel letter.
-    legend_pos
-        Unused (the letters label themselves); kept for the shared ``draw()`` contract.
-    ylim
-        Shared y-limits; default = tallest stacks above / below 0 over all logos, 5% padding.
-    ncols
-        Wrap each shuffle's logos into rows of ``ncols`` (every logo then gets its k title);
-        default = one row of all k.
-
-    Returns
-    -------
-    np.ndarray
-        ``(rows, k)`` logo axes; rows in ``SHUFFLES`` order.
-    """
-
-    df = data["pwm"]
-    shuffles = [sh for sh in SHUFFLES if sh in set(df["shuffle"])]
-    ks = sorted(df["k"].unique().to_list())
-    rows = np.atleast_1d(subfig.subfigures(len(shuffles), 1))
-    axes, mats = [], []
-    for i, (row, sh) in enumerate(zip(rows, shuffles)):
-        n_cols = ncols or len(ks)
-        grid = row.subplots(-(-len(ks) // n_cols), n_cols, sharey=True, squeeze=False)
-        row_axes = grid.ravel()[:len(ks)]
-        for ax in grid.ravel()[len(ks):]:
-            ax.remove()
-        for ax, k in zip(row_axes, ks):
-            mats.append(codon_logo(
-                ax, df.filter((pl.col("shuffle") == sh) & (pl.col("k") == k)), "log2_ratio"))
-            if i == 0 or grid.shape[0] > 1:
-                ax.set_title("no shuffle" if k == 0 else f"k = {k}")
-            if k in K_FRAME:
-                ax.set_facecolor(SHADE)
-        for ax in grid[:, 0]:
-            ax.set_ylabel(ylabel or r"log$_2$(F / F$_{\mathrm{span}}$)")
-        for ax in grid[:, 1:].ravel():
-            ax.tick_params(labelleft=False)
-        row.suptitle(ROW_TITLES[sh], x=0.01, ha="left", fontsize="medium")
-        axes.append(row_axes)
-    if ylim is None:  # tallest positive / negative stack over all logos, 5% padding
-        up = max(m.clip(lower=0).sum(axis=1).max() for m in mats)
-        down = min(m.clip(upper=0).sum(axis=1).min() for m in mats)
-        pad = 0.05 * (up - down)
-        ylim = (float(down - pad), float(up + pad))
-    for row_axes in axes:
-        row_axes[0].set_ylim(ylim)
-    rows[-1].supxlabel(xlabel or "codon position", fontsize="medium")
-    if title:
-        subfig.suptitle(title)
-    add_panel_label(subfig, label)
-    return np.array(axes)
-
-
 def main() -> None:
     """CLI entry point."""
 
     parser = argparse.ArgumentParser(
         description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
     parser.add_argument("--src", default=str(SRC),
-                        help="directory of codon_pwm[.unconstrained].k<K>.tsv "
-                             "(compute_shuffle_codon_pwm.py; default data/compute.p3nt)")
-    parser.add_argument("--ylim", default=None,
-                        help="shared y-limits 'lo,hi' (default: fit the stacks)")
-    parser.add_argument("--stop-free-only", action="store_true",
-                        help=f"stop-codon-free row only, {STOPFREE_NCOLS} logos per row, "
-                             f"figsize {STOPFREE_FIGSIZE} (-> {STEM}_stopfree)")
-    add_common_args(parser, figsize=FIGSIZE)
-    parser.set_defaults(figsize=None)  # resolved below: FIGSIZE or STOPFREE_FIGSIZE
+                        help="codon_pwm[.unconstrained].k<K>.tsv folder (default runs/shuffle_metrics/codon_pwm)")
+    parser.add_argument("--stop-free-only", action="store_true", help="stop-codon-free rows only")
+    parser.add_argument("--outdir", required=True, help="output folder of pwm.csv")
     args = parser.parse_args()
     logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
-    logging.getLogger("fontTools").setLevel(logging.WARNING)  # TrueType subsetting chatter
     t0 = time.time()
     LOGGER.info("cmd: %s", " ".join(map(shlex.quote, sys.argv)))
     LOGGER.info("cwd: %s", os.getcwd())
 
-    set_style()
-    ylim = parse_figsize(args.ylim) if args.ylim else None  # same "a,b" float pair
-    src = args.src
-    LOGGER.info("src: %s", src)
-    data = load(src)
-    stem, ncols, figsize = STEM, None, args.figsize or FIGSIZE
+    data = load(os.path.expanduser(args.src))
     if args.stop_free_only:
         data = {"pwm": data["pwm"].filter(pl.col("shuffle") == "stop-free")}
-        stem, ncols = f"{STEM}_stopfree", STOPFREE_NCOLS
-        figsize = args.figsize or STOPFREE_FIGSIZE
-    stem += P3NT_SUFFIX
-    LOGGER.info("counts for k in %s = %d x reference in both rows (codon positions kept)",
-                K_FRAME, N_REP)
-    total = (data["pwm"].group_by("shuffle", "k")
-             .agg(sum_abs_log2=pl.col("log2_ratio").abs().sum())
-             .pivot(on="shuffle", index="k", values="sum_abs_log2").sort("k"))
-    with pl.Config(tbl_rows=-1):
-        LOGGER.info("sum |log2(F / F_span)| per k and shuffle:\n%s", total)
-    LOGGER.info("data dir: %s", dump_data(data, Path(args.datadir) / stem))
-    fig = Figure(figsize=parse_figsize(figsize), layout="constrained")
-    draw(fig, data, title=args.title, xlabel=args.xlabel, ylabel=args.ylabel, ylim=ylim,
-         ncols=ncols)
-    for path in save_fig(fig, args.outdir, stem, formats=args.formats.split(","), dpi=args.dpi):
-        LOGGER.info("wrote %s", path)
+    with pl.Config(tbl_rows=-1, tbl_cols=-1):
+        LOGGER.info("pwm:\n%s", data["pwm"])
+    LOGGER.info("data dir: %s", dump_data(data, args.outdir))
     LOGGER.info("done in %.1fs", time.time() - t0)
 
 
```

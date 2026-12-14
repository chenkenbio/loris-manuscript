"""Unit tests of ``variant_effect/score_variants.py`` (no GPU, no genome file).

The window / site logic is checked against the analysis scorers that made the manuscript's
scores (imported read-only from ``variant_effect/``):

* ``variant`` geometry, SNVs + deletions: ``scorer/score_mpra_variants.py``
  (``compute_geometry``, ``MpraVariantDataset._alt_index``, its window construction);
* insertions: ``scorer/score_mpra_insertions.py`` (``_insert``, the shifted read index);
* SpliceBERT ``site`` geometry: ``splicebert/native_csp040/pipeline/score_native.py``
  (``ref_window``, ``alt_window``);

then the full scoring loop is run with a mock model on a random in-memory genome.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest

torch = pytest.importorskip("torch")

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "variant_effect"))
import score_variants as sv  # noqa: E402

CHROM = "chrT"
GENOME = np.random.default_rng(0).integers(1, 5, 60_000).astype(np.int64)   # A/C/G/T codes
DECODE = np.array(list("NACGT"))


def load(name: str, rel: str):
    """Import an analysis scorer from the release tree."""
    spec = importlib.util.spec_from_file_location(name, REPO / rel)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


SMV = load("smv_ref", "variant_effect/scorer/score_mpra_variants.py")
NATIVE = load("native_ref", "variant_effect/splicebert/native_csp040/pipeline/score_native.py")


def fetch(chrom: str, start: int, end: int) -> np.ndarray:
    """N-padded forward-strand codes of the test genome."""
    out = np.zeros(end - start, np.int64)
    lo, hi = max(start, 0), min(end, GENOME.size)
    if hi > lo:
        out[lo - start:hi - start] = GENOME[lo:hi]
    return out


def bases(start: int, n: int) -> str:
    """Reference bases of ``[start, start + n)`` (0-based)."""
    return "".join(DECODE[GENOME[start:start + n]])


def random_variant(rng: np.random.Generator, kind: str) -> tuple[int, str, str]:
    """A VCF-style variant (1-based pos, ref, alt) on the test genome."""
    p0 = int(rng.integers(20_000, 40_000))
    if kind == "snv":
        ref = bases(p0, 1)
        return p0 + 1, ref, rng.choice([b for b in "ACGT" if b != ref])
    if kind == "deletion":
        return p0 + 1, bases(p0, 1 + int(rng.choice([1, 3, 6, 21]))), bases(p0, 1)
    k = int(rng.integers(1, 6))
    return p0 + 1, bases(p0, 1), bases(p0, 1) + "".join(rng.choice(list("ACGT"), k))


def sites_near(rng: np.random.Generator, p0: int, span: int, strand: str) -> dict[str, int]:
    """Random acceptor / donor (0-based) around a variant, ordered by strand."""
    a, b = sorted(int(x) for x in rng.integers(p0 - span, p0 + span, 2))
    if a == b:
        b += 1
    return {"acceptor": a, "donor": b} if strand == "+" else {"acceptor": b, "donor": a}


# --------------------------------------------------------------------------- variant model

def test_normalize() -> None:
    assert sv.normalize(101, "C", "G") == sv.Change(100, "C", "G")
    assert sv.normalize(101, "CT", "GT") == sv.Change(100, "C", "G")          # padded MNV
    assert sv.normalize(101, "TC", "TG") == sv.Change(101, "C", "G")
    assert sv.normalize(101, "AXYZ", "A") == sv.Change(101, "XYZ", "")         # anchored deletion
    assert sv.normalize(101, "AAA", "A") == sv.Change(101, "AA", "")           # VCF repeat deletion
    assert sv.normalize(101, "A", "AXY") == sv.Change(101, "", "XY")           # insertion
    assert sv.normalize(101, "ACG", "TT") == sv.Change(100, "ACG", "TT")       # delins
    with pytest.raises(ValueError):
        sv.normalize(101, "A", "A")


def test_alt_coord() -> None:
    dele = sv.normalize(101, "AXYZ", "A")             # removes 101..103 (0-based)
    assert [sv.alt_coord(s, dele) for s in (99, 100, 101, 103, 104, 110)] == [99, 100, None, None, 101, 107]
    ins = sv.normalize(101, "A", "AXY")               # 2 bases after 100
    assert [sv.alt_coord(s, ins) for s in (99, 100, 101, 105)] == [99, 100, 103, 107]
    snv = sv.normalize(101, "C", "G")
    assert [sv.alt_coord(s, snv) for s in (99, 100, 101)] == [99, 100, 101]


def test_haplotype_matches_string_edit() -> None:
    rng = np.random.default_rng(1)
    for kind in ("snv", "deletion", "insertion"):
        for _ in range(50):
            pos, ref, alt = random_variant(rng, kind)
            c = sv.normalize(pos, ref, alt)
            hap = bases(0, GENOME.size)
            hap = hap[:pos - 1] + alt + hap[pos - 1 + len(ref):]
            start = pos - 1 - int(rng.integers(0, 300))
            got = sv.haplotype(fetch, CHROM, start, 600, c)
            assert "".join(DECODE[got]) == hap[start:start + 600], (pos, ref, alt)


# --------------------------------------------------------------------------- vs the analysis scorers

def oriented(codes: np.ndarray, strand: str) -> np.ndarray:
    return codes if strand == "+" else sv.RC[codes[::-1]]


@pytest.mark.parametrize("flank, window", [(5000, 5000), (0, 1024), (4096, 8192), (4000, 1000)])
def test_variant_geometry_matches_lab_scorer(flank: int, window: int) -> None:
    """SNVs + deletions: windows and read indices = score_mpra_variants.py (in-window sites)."""
    rng = np.random.default_rng(flank + window)
    length = 2 * flank + window
    n = 0
    for kind in ("snv", "deletion"):
        for _ in range(150):
            pos, ref, alt = random_variant(rng, kind)
            strand = rng.choice(["+", "-"])
            sites = sites_near(rng, pos - 1, window // 2, strand)
            p0 = pos - 1
            dist = {k: (p0 - s) if strand == "+" else (s - p0) for k, s in sites.items()}
            geo = SMV.compute_geometry(pos, strand, dist["donor"], dist["acceptor"], flank, window)
            jobs = sv.plan_row(0, pos, strand, sites, sv.normalize(pos, ref, alt), "variant", flank,
                               window)
            main = next(j for j in jobs if not j.recentred) if any(not j.recentred for j in jobs) else None
            # windows: lab scorer construction (5'-anchored ALT, 3' filled with genome)
            del_len = len(ref) - len(alt)
            ext = fetch(CHROM, geo["start"], geo["start"] + length + del_len)
            plus = geo["plus_idx"]
            lab_alt = np.concatenate([ext[:plus], sv.encode(alt), ext[plus + len(ref):]])
            for k in ("donor", "acceptor"):
                if geo[f"{k}_oow"]:
                    assert main is None or k not in main.reads
                    continue
                alt_in, deleted = SMV.MpraVariantDataset._alt_index(
                    geo[f"{k}_in"], strand == "-", plus + len(alt), del_len, length)
                if not 0 <= alt_in - flank < window:
                    continue                                      # lab scorer clamped: re-centred here
                assert main is not None and k in main.reads
                assert main.start == geo["start"] == main.start_alt
                assert main.reads[k] == (geo[f"{k}_out"], -1 if deleted else alt_in - flank)
                n += 1
            if main is not None:
                assert np.array_equal(fetch(CHROM, main.start, main.start + length), ext[:length])
                assert np.array_equal(sv.haplotype(fetch, CHROM, main.start_alt, length,
                                                   sv.normalize(pos, ref, alt)), lab_alt)
    assert n > 400


def test_insertions_match_insertion_scorer() -> None:
    """Insertions: ALT window and shifted read index = score_mpra_insertions.py."""
    ins = load("ins_ref", "variant_effect/scorer/score_mpra_insertions.py")
    rng = np.random.default_rng(7)
    flank, window = 5000, 5000
    length = 2 * flank + window
    for _ in range(200):
        pos, ref, alt = random_variant(rng, "insertion")
        strand = rng.choice(["+", "-"])
        sites = sites_near(rng, pos - 1, 2000, strand)
        p0 = pos - 1
        dist = {k: (p0 - s) if strand == "+" else (s - p0) for k, s in sites.items()}
        geo = SMV.compute_geometry(pos, strand, dist["donor"], dist["acceptor"], flank, window)
        (job,) = sv.plan_row(0, pos, strand, sites, sv.normalize(pos, ref, alt), "variant", flank, window)
        codes = fetch(CHROM, geo["start"], geo["start"] + length)
        want = ins._insert(codes, geo["plus_idx"], ref, alt, SMV)
        got = sv.haplotype(fetch, CHROM, job.start_alt, length, sv.normalize(pos, ref, alt))
        assert np.array_equal(got, want)
        k_ins = len(alt) - len(ref)
        for k in ("donor", "acceptor"):
            alt_in, _ = SMV.MpraVariantDataset._alt_index(
                geo[f"{k}_in"], strand == "-", geo["plus_idx"] + len(alt), -k_ins, length)
            assert job.reads[k] == (geo[f"{k}_out"], alt_in - flank)


def test_site_geometry_matches_native_splicebert() -> None:
    """SpliceBERT ``site`` windows (SNVs + deletions) = the native csp033 / csp040 scorer."""
    rng = np.random.default_rng(3)
    seg_start = 15_000
    seg = GENOME[seg_start:45_000].astype(np.int8)
    for kind in ("snv", "deletion"):
        for _ in range(150):
            pos, ref, alt = random_variant(rng, kind)
            strand = str(rng.choice(["+", "-"]))
            sites = sites_near(rng, pos - 1, 300, strand)
            c = sv.normalize(pos, ref, alt)
            jobs = sv.plan_row(0, pos, strand, sites, c, "site", 0, 0)
            assert len(jobs) == 2
            for job in jobs:
                (k, (ref_i, alt_i)), = job.reads.items()
                want_ref = NATIVE.ref_window(seg, seg_start, sites[k], strand)
                got_ref = oriented(fetch(CHROM, job.start, job.start + sv.SITE_LEN), strand)
                assert np.array_equal(got_ref, want_ref) and ref_i == sv.SITE_CENTER
                want_alt = NATIVE.alt_window(seg, seg_start, sites[k], strand, pos - 1,
                                             NATIVE.encode(ref), NATIVE.encode(alt))
                if want_alt is None:
                    assert alt_i == -1
                    continue
                got_alt = oriented(sv.haplotype(fetch, CHROM, job.start_alt, sv.SITE_LEN, c), strand)
                assert np.array_equal(got_alt, want_alt) and alt_i == sv.SITE_CENTER


def test_out_of_window_site_is_recentred() -> None:
    """A site outside the variant window gets its own window with the site at the centre."""
    flank, window = 4000, 1000
    pos = 30_001
    for strand in ("+", "-"):
        far = pos - 1 + 2378 if strand == "+" else pos - 1 - 2378
        sites = {"acceptor": pos - 1 - 10, "donor": far} if strand == "+" else \
            {"acceptor": pos - 1 + 10, "donor": far}
        jobs = sv.plan_row(0, pos, strand, sites, sv.normalize(pos, bases(pos - 1, 1), "A" if
                           bases(pos - 1, 1) != "A" else "C"), "variant", flank, window)
        assert [j.recentred for j in jobs] == [False, True]
        assert set(jobs[0].reads) == {"acceptor"} and set(jobs[1].reads) == {"donor"}
        ref_i, alt_i = jobs[1].reads["donor"]
        assert 0 <= ref_i < window and ref_i == alt_i
        # the variant is still inside the recentred input window (context 4,000 per side)
        assert jobs[1].start <= pos - 1 < jobs[1].start + jobs[1].length


# --------------------------------------------------------------------------- full loop, mock model

class MockModel(torch.nn.Module):
    """``already_prob`` model: P(site) at output j = f(2-mer of the transcript-oriented input at j)."""

    already_prob = True

    def __init__(self, flank: int, scale: float = 1.0) -> None:
        super().__init__()
        self.flanking_size = flank
        self.scale = scale

    def forward(self, x: torch.Tensor):
        codes = x.argmax(1) + 1 - (x.sum(1) == 0).long()               # A/C/G/T = 1..4, N = 0
        nxt = torch.roll(codes, -1, dims=1)
        v = (5 * codes + nxt + 1).float() / 30 * self.scale
        v = v[:, self.flanking_size:x.shape[2] - self.flanking_size]
        return type("Out", (), {"logits": torch.stack([1 - v, v, v], -1)})


def two_mer_value(seq: np.ndarray, s: int, strand: str, scale: float) -> float:
    """Mock-model value at forward coordinate ``s`` of a full forward-strand sequence."""
    if strand == "+":
        c0, c1 = seq[s], seq[s + 1]
    else:
        c0, c1 = sv.RC[seq[s]], sv.RC[seq[s - 1]]
    return (5 * c0 + c1 + 1) / 30 * scale


@pytest.mark.parametrize("geometry", ["variant", "site"])
def test_run_with_mock_model(monkeypatch: pytest.MonkeyPatch, geometry: str) -> None:
    monkeypatch.setattr(sv.WindowDataset, "fetch", lambda self, chrom, a, b: fetch(chrom, a, b))
    monkeypatch.setitem(sv.SPECS, "mock", sv.Spec(window=200, fp16=False, batch_size=7, model_class=""))
    rng = np.random.default_rng(11)
    rows = []
    for i in range(120):
        kind = ["snv", "deletion", "insertion"][i % 3] if geometry == "variant" else ["snv", "deletion"][i % 2]
        pos, ref, alt = random_variant(rng, kind)
        strand = str(rng.choice(["+", "-"]))
        span = 400 if geometry == "variant" else 150                    # some sites out of window
        st = sites_near(rng, pos - 1, span, strand)
        if i % 10 == 0:                                    # a site on the first changed base
            p = sv.normalize(pos, ref, alt).p
            st = {"donor": p, "acceptor": p - 50} if strand == "+" else {"acceptor": p, "donor": p - 50}
        rows.append({"key": f"v{i}", "chrom": CHROM, "pos": pos, "ref": ref, "alt": alt,
                     "strand": strand, "acceptor_pos": st["acceptor"] + 1, "donor_pos": st["donor"] + 1})
    table = pl.DataFrame(rows)
    flank = 20 if geometry == "variant" else 0          # site geometry reads the uncropped window
    members = [MockModel(flank=flank, scale=1.0), MockModel(flank=flank, scale=0.5)]
    out = sv.run(table, "key", "mock", members, ["m1", "m2"], flank, geometry, "unused", "cpu", 7, 0)
    full = GENOME
    for r, o in zip(table.iter_rows(named=True), out.iter_rows(named=True)):
        c = sv.normalize(r["pos"], r["ref"], r["alt"])
        hap = np.concatenate([full[:r["pos"] - 1], sv.encode(r["alt"]),
                              full[r["pos"] - 1 + len(r["ref"]):]])
        want = {}
        for k in ("donor", "acceptor"):
            s = r[f"{k}_pos"] - 1
            sa = sv.alt_coord(s, c)
            for scale in (1.0, 0.5):
                want.setdefault(f"{k}_ref", []).append(two_mer_value(full, s, r["strand"], scale))
                want.setdefault(f"{k}_alt", []).append(
                    0.0 if sa is None else two_mer_value(hap, sa, r["strand"], scale))
        for col, vals in want.items():
            assert o[col] == pytest.approx(np.mean(vals), abs=1e-6), (r, col)
        per_member = [(want["donor_alt"][i] - want["donor_ref"][i]) + (want["acceptor_alt"][i]
                      - want["acceptor_ref"][i]) for i in range(2)]
        assert o["score.m1"] == pytest.approx(per_member[0], abs=1e-6)
        assert o["score"] == pytest.approx(np.mean(per_member), abs=1e-6)
        assert o["score"] == pytest.approx(o["dP_donor"] + o["dP_acceptor"], abs=1e-12)

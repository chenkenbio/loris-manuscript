# `weights/` — git-ignored checkpoint copies

The 56 `.pt` files under this directory are **git-ignored** (see `../.gitignore`):
~160 MB total, consistent with keeping large artifacts out of the code repo (the
sibling `cisplice-data/` repo holds datasets/benchmarks). The committed
[`../manifest.json`](../manifest.json) is the source of truth — every entry records
the `rel_path`, `sha256`, arch `config`, and cluster `source_path`, so the release
stays documented and re-fetchable even when these files are absent.

## Layout (materialized by `build_release.py`)

```
weights/
├── init/
│   ├── spliceai_m{1..5}.init.pt              # spliceai.base.m{n}   (faithful published SpliceAI)
│   └── pangolin_r{1,2,3}_t{0,2,4,6}.init.pt  # pangolin.base.r{r}t{t} (⚠ random 3-class head)
├── spliceai/{lncrna,mrna}/m{1..5}/best.pt    # spliceai.{arm}.m{n}
├── spliceai/mrna-base/s{0..4}/best.pt        # spliceai.mrna-base.s{S} (repro2, selector mrna; bn_momentum key dropped)
└── pangolin/{lncrna,mrna}/{r}/best.pt        # pangolin.{arm}.{r}
```

## How to (re)materialize

**Preferred — re-run the packager** from the csp001 analysis dir (idempotent; copies
weights + regenerates the manifest):

```bash
$HOME/opt/miniforge3/envs/torch/bin/python \
    ../scripts/build_release.py            # defaults to <repo>/analysis/spliceai-pangolin_FT
```

This requires the analysis dir (`analysis/spliceai-pangolin_FT/{init,spliceai.ss-class.FT,pangolin.ss-class.FT}`)
and `dev/cisplice-bases/runs/repro2.s{0..4}/` (`--bases-runs`; local lab0 runs, the
per-seed `summary.json` names the selector-`mrna` checkpoint) to still hold the
checkpoints. If they do not, fetch from the cluster first.

**From the cluster** — the training runs live on `randi` / `midway` scratch (subject
to **~1-month retention**). Each manifest entry's `source_path` is the recorded
`best_ckpt` (fine-tunes) or the published-model source (inits). For fine-tunes the
scratch run dirs are, e.g.:

```
randi:/ess/scratch/scratch1/kenchen/Documents/cisplice/cisplice/analysis/spliceai-pangolin_FT/
    spliceai.ss-class.FT/{lncrna,mrna}/m{n}/best.pt
    pangolin.ss-class.FT/{lncrna,mrna}/{r}/best.pt
```

The `init/*.init.pt` are regenerated from the published SpliceAI/Pangolin weights via
`analysis/spliceai-pangolin_FT/pipeline/convert_spliceai_official.py` /
`convert_pangolin.py`. After fetching into `analysis/…`, re-run `build_release.py`.

## Verify integrity

```bash
# from the skill root, check every present file against the manifest sha256
$HOME/opt/miniforge3/bin/python - <<'PY'
import hashlib, json, pathlib
root = pathlib.Path(".")
man = json.load(open(root / "manifest.json"))
for h, e in man["models"].items():
    p = root / e["rel_path"]
    if not p.exists():
        print(f"MISSING {h}: {e['rel_path']}"); continue
    got = hashlib.sha256(p.read_bytes()).hexdigest()
    print(("OK  " if got == e["sha256"] else "FAIL") + f" {h}")
PY
```

"""Pre-computes compact per-dataset bundles for the static CuMiDaVis front end.

The raw CuMiDa CSVs are 80-140 MB each and the host sends no CORS headers, so
the browser cannot read them. For every dataset this script downloads the CSV
(one at a time, deleted afterwards), and writes public/data/<Cancer>/<name>.json
containing the sample metadata, 2D PCA / t-SNE / UMAP embeddings of the
standardised full gene matrix, per-sample QC summaries, differential expression
over all probes (top DE_N kept) and the expression of the EXPR_N most significant probes. Also writes public/data/index.json.

Usage: python scripts/preprocess.py [--only Breast] [--force]
"""
import argparse, json, os, re, sys, tempfile
from pathlib import Path
from urllib.parse import quote

import numpy as np
import pandas as pd
import requests
import umap
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler

BASE_URL = "https://sbcb.inf.ufrgs.br/data/cumida/Genes/"
OUT = Path(__file__).resolve().parent.parent / "public" / "data"
DE_N = 5000   # most significant probes kept in the differential expression table
EXPR_N = 500   # most significant probes whose per-sample expression is stored
TSNE_PERPLEXITY = 30
UMAP_NEIGHBORS = 15
UMAP_MIN_DIST = 0.1
PRE_PCA = 50  # t-SNE and UMAP run on the first 50 principal components


def links(url):
    r = requests.get(url, timeout=60)
    r.raise_for_status()
    return re.findall(r'href="([^"?]+)"', r.text)


def discover():
    found = {}
    for ct in [l.strip("/") for l in links(BASE_URL) if l.endswith("/") and not l.startswith("..")]:
        ds = {}
        url = f"{BASE_URL}{ct}/"
        for l in links(url):
            if l.startswith(".."):
                continue
            if l.endswith(".csv"):
                ds[l[:-4]] = url + l
            elif l.endswith("/"):
                for s in links(url + l):
                    if s.endswith(".csv"):
                        ds[s[:-4]] = url + l + s
        if ds:
            found[ct] = ds
    return found


def download(url, dest):
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        with open(dest, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)


def bh(p):
    o = np.argsort(p)
    q = np.empty_like(p)
    q[o] = np.minimum.accumulate((p[o] * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1]
    return np.clip(q, 0, 1)


def process(url):
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "d.csv")
        download(url, path)
        df = pd.read_csv(path)
    genes = np.array(df.columns[2:])
    X = df.iloc[:, 2:].to_numpy(dtype=np.float32)
    y = df["type"].astype(str).to_numpy()
    n = len(df)
    classes = sorted(set(y))

    # Per-sample QC over all probes.
    qc = {
        "median": np.nanmedian(X, axis=1),
        "iqr": np.nanpercentile(X, 75, axis=1) - np.nanpercentile(X, 25, axis=1),
        "missing": np.isnan(X).mean(axis=1),
    }

    Xf = np.nan_to_num(X, nan=float(np.nanmedian(X)))
    Z = StandardScaler().fit_transform(Xf)
    comps = min(PRE_PCA, n - 1, Z.shape[1])
    pca = PCA(n_components=comps, random_state=42)
    P = pca.fit_transform(Z)
    perp = min(TSNE_PERPLEXITY, max(2, (n - 1) // 3))
    tsne = TSNE(n_components=2, perplexity=perp, random_state=42).fit_transform(P)
    nn = min(UMAP_NEIGHBORS, n - 1)
    um = umap.UMAP(n_neighbors=nn, min_dist=UMAP_MIN_DIST, random_state=42).fit_transform(P)

    # Differential expression over ALL probes. Two classes: Welch t-test, effect = mean(b) - mean(a)
    # (a, b sorted alphabetically). More classes: one-way ANOVA, effect = mean of the highest class
    # minus mean of the remaining samples. Benjamini-Hochberg across all probes.
    groups = {c: Xf[y == c] for c in classes}
    if len(classes) == 2:
        a, b = classes
        _, pv = stats.ttest_ind(groups[b], groups[a], equal_var=False)
        effect = groups[b].mean(0) - groups[a].mean(0)
        contrast = {"mode": "pair", "a": a, "b": b}
        hi = np.full(len(genes), 1)
    else:
        valid = [g for g in groups.values() if len(g) > 1]
        _, pv = stats.f_oneway(*valid) if len(valid) > 1 else (None, np.ones(len(genes)))
        means = np.stack([groups[c].mean(0) for c in classes])
        hi = means.argmax(0)
        top_mean = means.max(0)
        tot = Xf.sum(0)
        cnt = np.array([len(groups[c]) for c in classes])[hi]
        rest = (tot - top_mean * cnt) / np.maximum(n - cnt, 1)
        effect = top_mean - rest
        contrast = {"mode": "anova", "classes": classes}
    pv = np.nan_to_num(pv, nan=1.0)
    q = bh(pv)
    order = np.lexsort((pv, q))  # by q, ties by p
    de = order[:DE_N]
    ex = order[:EXPR_N]

    r = lambda arr, d: np.round(arr, d).tolist()
    return {
        "samples": df["samples"].astype(str).tolist(),
        "types": y.tolist(),
        "nGenes": int(len(genes)),
        "explained": r(pca.explained_variance_ratio_[:2], 4),
        "qc": {k: r(v, 3) for k, v in qc.items()},
        "contrast": contrast,
        "nSignificant": int((q < 0.05).sum()),
        "de": {
            "probes": genes[de].tolist(),
            "effect": r(effect[de], 3),
            "q": [float(f"{v:.6g}") for v in q[de]],
            "hi": [int(v) for v in hi[de]],
            "hasExpr": [int(i < EXPR_N) for i in range(len(de))],
        },
        "exprGenes": genes[ex].tolist(),
        "expr": r(Xf[:, ex].T, 2),  # expr[g][sample], genes ranked by q
        "pca": r(P[:, :2], 3),
        "tsne": r(tsne, 3),
        "umap": r(um, 3),
        "params": {"perplexity": perp, "nNeighbors": nn, "minDist": UMAP_MIN_DIST, "prePca": comps},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    found = discover()
    index = {}
    for ct, ds in found.items():
        if a.only and ct != a.only:
            continue
        index[ct] = []
        for name, url in ds.items():
            dest = OUT / ct / f"{name}.json"
            if not dest.exists() or a.force:
                print(f"[{ct}] {name}", flush=True)
                try:
                    data = process(url)
                except Exception as e:
                    print(f"  FAILED: {e}", file=sys.stderr, flush=True)
                    continue
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text(json.dumps(data, separators=(",", ":")))
            index[ct].append(name)
    if a.only and (OUT / "index.json").exists():
        full = json.loads((OUT / "index.json").read_text())
        full.update(index)
        index = full
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "index.json").write_text(json.dumps(index, indent=1))


if __name__ == "__main__":
    main()

# CuMiDaVis

Interactive visualization of the [CuMiDa](https://sbcb.inf.ufrgs.br/cumida) curated cancer microarray datasets. Live at <https://kavinsky.net/CuMiDaVis/>.

The app is a static Vite site (vanilla JS and Plotly.js). The original Streamlit version is available in the git history before the Vite migration.

## Why the data is precomputed

The CuMiDa server sends no CORS headers and each raw CSV is 80 to 140 MB, so the browser cannot read them directly. `scripts/preprocess.py` downloads each dataset once (one at a time, nothing kept) and writes a compact bundle to `public/data/<Cancer>/<dataset>.json`:

- sample names and classes;
- 2D UMAP (15 neighbors, min_dist 0.1) of the standardised full gene matrix, run on the first 50 principal components with a fixed seed;
- raw expression of the 200 genes with the highest Random Forest importance (same procedure as the Streamlit version: 70% split, `random_state=42`).

Consequences relative to the Streamlit app: the UMAP parameters are no longer adjustable, and PCA and t-SNE views were dropped, and gene-level plots offer the top 200 genes rather than all of them. Embeddings do not change when the gene selection changes.

## Classifiers tab

The Classifiers tab merges the former GeneCancerPredictor project. It compares six models (SVM, Random Forest, KNN, Naive Bayes, a feed-forward network and a K-Means baseline) for hepatocellular carcinoma versus normal tissue on `Liver_GSE14520_U133A` only, under one nested cross-validation protocol, with mean and standard deviation over folds and an external validation on two other liver cohorts. The external validation shows that the models do not transfer across studies without recalibration. See `models/README.md` for the protocol and how to rerun it. The original repository, `zzFernando/GeneCancerPredictor`, remains available for its history.

## Development

```bash
npm install
npm run dev        # http://localhost:5173/CuMiDaVis/
npm run build      # outputs dist/
```

Regenerate the data (needs Python 3 and `pip install -r scripts/requirements.txt`; takes roughly 15 to 30 minutes for all datasets):

```bash
npm run preprocess                       # everything missing
python3 scripts/preprocess.py --only Breast --force
```

## Deploy to kavinsky.net

The app is served from `public/CuMiDaVis/` of the `kavinsky.net` repository, which deploys to Firebase Hosting (`dist/` of that repo, via its GitHub Action on merge to `main`).

```bash
npm run sync       # builds with base /CuMiDaVis/ and copies dist/ to ../kavinsky.net/public/CuMiDaVis
cd ../kavinsky.net && git add public/CuMiDaVis && git commit && git push
```

## License

MIT, see `LICENSE`.

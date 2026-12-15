"""Unified evaluation of all classifiers with nested cross-validation.

Outer loop: stratified 10-fold, used only for reporting.
Inner loop: stratified 5-fold grid search on the outer-training part only, so the
reported scores are not tuned on the folds they are measured on. Scaling and PCA
are fitted inside each training fold (Pipeline).

Reports pooled out-of-fold metrics, mean and standard deviation across the outer
folds, and ROC AUC computed from continuous scores (probabilities, decision
function or cluster distances), never from hard labels.

Usage: python3 models/evaluate.py [--csv path] [--out dir] [--only SVM,KNN]
       python3 models/evaluate.py --external Liver_GSE62232.csv,Liver_GSE22405.csv   (independent cohorts)
Writes <out>/<name>_nested.json for each model; scripts/preprocess_models.py merges them.
"""
import argparse, json, os, urllib.request
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, cohen_kappa_score, confusion_matrix, f1_score,
                             matthews_corrcoef, mean_absolute_error, mean_squared_error,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

URL = "https://sbcb.inf.ufrgs.br/data/cumida/Genes/Liver/GSE14520_U133A/Liver_GSE14520_U133A.csv"
SEED = 42
INNER_SCORING = "f1"  # chosen before seeing results; recall alone favours predicting everything positive
METRICS = ["Accuracy", "Precision", "Recall", "F1-Score", "MCC", "Kappa", "ROC AUC",
           "Mean Absolute Error", "Root Mean Squared Error"]


class TorchFNN(BaseEstimator, ClassifierMixin):
    """Feed-forward network with the architecture of FNN/train.py, as a sklearn estimator."""

    def __init__(self, hidden_dim1=64, hidden_dim2=32, dropout_rate=0.3, lr=1e-3, weight_decay=1e-4, epochs=20):
        self.hidden_dim1, self.hidden_dim2, self.dropout_rate = hidden_dim1, hidden_dim2, dropout_rate
        self.lr, self.weight_decay, self.epochs = lr, weight_decay, epochs

    def fit(self, X, y):
        torch.manual_seed(SEED)
        self.classes_ = np.unique(y)
        d = X.shape[1]
        self.net_ = nn.Sequential(
            nn.Linear(d, self.hidden_dim1), nn.BatchNorm1d(self.hidden_dim1), nn.ReLU(), nn.Dropout(self.dropout_rate),
            nn.Linear(self.hidden_dim1, self.hidden_dim2), nn.BatchNorm1d(self.hidden_dim2), nn.ReLU(), nn.Dropout(self.dropout_rate),
            nn.Linear(self.hidden_dim2, 2))
        opt = torch.optim.AdamW(self.net_.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        loss_fn = nn.CrossEntropyLoss()
        Xt, yt = torch.tensor(X, dtype=torch.float32), torch.tensor(np.asarray(y), dtype=torch.long)
        g = torch.Generator().manual_seed(SEED)
        self.net_.train()
        for _ in range(self.epochs):
            perm = torch.randperm(len(Xt), generator=g)
            for i in range(0, len(Xt), 64):
                b = perm[i:i + 64]
                if len(b) < 2:
                    continue  # BatchNorm needs more than one sample
                opt.zero_grad()
                loss_fn(self.net_(Xt[b]), yt[b]).backward()
                opt.step()
        return self

    def predict_proba(self, X):
        self.net_.eval()
        with torch.no_grad():
            return torch.softmax(self.net_(torch.tensor(X, dtype=torch.float32)), 1).numpy()

    def predict(self, X):
        return self.predict_proba(X).argmax(1)


class KMeansClassifier(BaseEstimator, ClassifierMixin):
    """Unsupervised baseline: 2 clusters on the training fold, each named after its majority class."""

    def __init__(self, init="k-means++", n_init=10, max_iter=300):
        self.init, self.n_init, self.max_iter = init, n_init, max_iter

    def fit(self, X, y):
        self.km_ = KMeans(2, init=self.init, n_init=self.n_init, max_iter=self.max_iter, random_state=SEED).fit(X)
        y = np.asarray(y)
        self.map_ = {c: int(np.bincount(y[self.km_.labels_ == c], minlength=2).argmax()) for c in (0, 1)}
        self.classes_ = np.array([0, 1])
        return self

    def decision_function(self, X):
        d = self.km_.transform(X)  # distance to each centroid
        c1 = [c for c, k in self.map_.items() if k == 1]
        c0 = [c for c, k in self.map_.items() if k == 0]
        if not c1 or not c0:  # both clusters share a majority class: score is uninformative
            return np.zeros(len(X))
        return d[:, c0[0]] - d[:, c1[0]]  # larger means closer to the cluster named class 1

    def predict(self, X):
        return np.array([self.map_[c] for c in self.km_.predict(X)])


def scaled(est, pca=None):
    steps = [("scaler", StandardScaler())]
    if pca:
        steps.append(("pca", PCA(random_state=SEED)))
    return Pipeline(steps + [("clf", est)])


MODELS = {
    "SVM": (scaled(SVC(kernel="rbf", class_weight="balanced", random_state=SEED)),
            {"clf__C": [0.1, 1, 10], "clf__gamma": ["scale", 0.001]}),
    "Random Forest": (scaled(RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=SEED, n_jobs=1)),
                      {"clf__max_depth": [10, None], "clf__max_features": ["sqrt", "log2"]}),
    "KNN": (scaled(KNeighborsClassifier(), pca=True),
            {"pca__n_components": [5, 10, 20], "clf__n_neighbors": [3, 5, 9]}),
    "Naive Bayes": (scaled(GaussianNB()), {"clf__var_smoothing": [1e-9, 1e-7, 1e-5]}),
    "FNN": (scaled(TorchFNN()), {"clf__hidden_dim1": [64, 128], "clf__dropout_rate": [0.3, 0.5], "clf__lr": [1e-3, 5e-4]}),
    "KMeans": (scaled(KMeansClassifier()), {"clf__n_init": [10, 20]}),
}


def score_of(model, X):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


def metrics(y, pred, score):
    return {
        "Accuracy": accuracy_score(y, pred), "Precision": precision_score(y, pred, zero_division=0),
        "Recall": recall_score(y, pred), "F1-Score": f1_score(y, pred), "MCC": matthews_corrcoef(y, pred),
        "Kappa": cohen_kappa_score(y, pred),
        "ROC AUC": roc_auc_score(y, score) if len(set(y)) > 1 else float("nan"),
        "Mean Absolute Error": mean_absolute_error(y, pred),
        "Root Mean Squared Error": float(np.sqrt(mean_squared_error(y, pred))),
    }


def evaluate(name, X, y):
    est, grid = MODELS[name]
    outer = StratifiedKFold(10, shuffle=True, random_state=SEED)
    inner = StratifiedKFold(5, shuffle=True, random_state=SEED)
    folds, picks, ys, preds, scores = [], [], [], [], []
    for k, (tr, te) in enumerate(outer.split(X, y)):
        gs = GridSearchCV(est, grid, cv=inner, scoring=INNER_SCORING, n_jobs=-1 if name != "FNN" else 1, refit=True)
        gs.fit(X[tr], y[tr])
        pred, sc = gs.predict(X[te]), score_of(gs.best_estimator_, X[te])
        folds.append(metrics(y[te], pred, sc))
        picks.append(json.dumps(gs.best_params_, sort_keys=True))
        ys.append(y[te]); preds.append(pred); scores.append(sc)
        print(f"{name} fold {k + 1}/10 acc={folds[-1]['Accuracy']:.3f} params={picks[-1]}", flush=True)
    yy, pp = np.concatenate(ys), np.concatenate(preds)
    out = {m: float(np.mean([f[m] for f in folds])) for m in METRICS}
    out["std"] = {m: float(np.std([f[m] for f in folds], ddof=1)) for m in METRICS}
    out["pooled"] = {m: v for m, v in metrics(yy, pp, np.concatenate(scores)).items()}
    out["Confusion Matrix"] = confusion_matrix(yy, pp).tolist()
    best = Counter(picks).most_common(1)[0]
    out["params"] = {**json.loads(best[0]), "selected_in_folds": f"{best[1]}/10"}
    out["protocol"] = "nested-cv10" if name != "KMeans" else "nested-cv10-unsupervised"
    return out


def positives(t):
    return t.isin(["HCC", "heptocarcinoma"]).astype(int).values  # CuMiDa spells GSE22405 "heptocarcinoma"


def external(name, X, y, tests):
    """Fits on the whole training cohort (hyperparameters from 5-fold CV) and scores independent cohorts.

    Each test cohort is scored twice: with the training scaler as is, and after standardising the
    cohort by its own mean and standard deviation, which removes a global batch shift between studies.
    """
    est, grid = MODELS[name]
    gs = GridSearchCV(est, grid, cv=StratifiedKFold(5, shuffle=True, random_state=SEED), scoring=INNER_SCORING,
                      n_jobs=-1 if name != "FNN" else 1).fit(X, y)
    out = {"params": gs.best_params_ and {k: v for k, v in gs.best_params_.items()}}
    for cohort, (Xt, yt) in tests.items():
        res = {}
        for variant, Xv in (("as_is", Xt), ("cohort_standardised", (Xt - Xt.mean(0)) / (Xt.std(0) + 1e-8))):
            pred, sc = gs.predict(Xv), score_of(gs.best_estimator_, Xv)
            m = metrics(yt, pred, sc)
            tn, fp, fn, tp = confusion_matrix(yt, pred, labels=[0, 1]).ravel()
            res[variant] = {**{k: float(v) for k, v in m.items()}, "Specificity": float(tn / (tn + fp)),
                            "Confusion Matrix": [[int(tn), int(fp)], [int(fn), int(tp)]]}
        out[cohort] = res
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv"); ap.add_argument("--out", default=str(Path(__file__).parent / "nested"))
    ap.add_argument("--only")
    ap.add_argument("--external", help="comma separated CuMiDa CSVs of independent cohorts (same probes)")
    a = ap.parse_args()
    csv = a.csv or "Liver_GSE14520_U133A.csv"
    if not os.path.exists(csv):
        urllib.request.urlretrieve(URL, csv)
    df = pd.read_csv(csv)
    X = df.drop(columns=["samples", "type"]).values.astype(np.float32)
    y = (df["type"] == "HCC").astype(int).values
    Path(a.out).mkdir(parents=True, exist_ok=True)
    names = a.only.split(",") if a.only else list(MODELS)
    if a.external:
        tests = {}
        for p in a.external.split(","):
            d = pd.read_csv(p)
            tests[Path(p).stem.replace("Liver_", "")] = (d[df.columns[2:]].values.astype(np.float32), positives(d["type"]))
        ext = {n: external(n, X, y, tests) for n in names}
        (Path(a.out) / "external.json").write_text(json.dumps(ext, indent=2))
        print("external validation written", flush=True)
        return
    for name in names:
        res = evaluate(name, X, y)
        (Path(a.out) / f"{name.replace(' ', '_')}_nested.json").write_text(json.dumps(res, indent=2))
        print(name, {m: round(res[m], 4) for m in ("Accuracy", "Recall", "ROC AUC")}, flush=True)


if __name__ == "__main__":
    main()

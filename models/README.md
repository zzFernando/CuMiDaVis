# Classifiers (Liver GSE14520_U133A)

`evaluate.py` is the single evaluation protocol for all models: nested cross-validation (stratified 10-fold outer, 5-fold inner grid search scored by F1), with scaling and PCA fitted inside each training fold, and ROC AUC computed from continuous scores. Models: SVM (RBF), Random Forest, KNN (with PCA), Gaussian Naive Bayes, a feed-forward network (PyTorch) and K-Means as an unsupervised baseline.

```bash
pip install -r requirements.txt
python3 models/evaluate.py                                   # writes models/nested/<model>_nested.json
python3 models/evaluate.py --external Liver_GSE62232.csv,Liver_GSE22405.csv   # independent cohorts
python3 scripts/preprocess_models.py                         # merges into public/data/models/
```

The external cohorts are other CuMiDa liver studies measured on the same 22,277 probes. This replaces the per-model `train.py` scripts of the former GeneCancerPredictor repository, which used different protocols (10-fold CV with hyperparameters chosen on the reported folds, a whole-cohort SVM and an FNN whose ROC AUC came from hard labels); they remain in that repository's history.

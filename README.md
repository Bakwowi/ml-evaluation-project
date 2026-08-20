# Fetal Health Classification

A machine learning project that predicts fetal health from cardiotocography (CTG) signals. The workflow compares several classifiers, applies class balancing inside cross-validation, and evaluates performance with macro-F1 as the primary metric.

![Fetal monitoring](assets/pngtree-fetal-heart-monitoring-machine-in-labor-ward-heart-spa-mother-photo-image_44362274.jpg)

## Overview

This project focuses on classifying fetal health into three categories:

- Normal
- Suspect
- Pathological

The dataset is based on CTG measurements and contains a class imbalance, so the notebook emphasizes leakage-safe preprocessing, stratified validation, and resampling using SMOTE inside the training pipeline.

## Models evaluated

The analysis compares four supervised learning pipelines:

- K-Nearest Neighbors (KNN)
- Logistic Regression
- Support Vector Classifier (SVC)
- Random Forest Classifier (RFC)

Each model is tuned with cross-validation and evaluated using macro-F1, which is more informative than raw accuracy under class imbalance.

## Dataset

The dataset comes from the UCI / Kaggle fetal health dataset and is stored in `datasets/fetal_health.csv`.

- Target: `fetal_health`
- Original labels: 1, 2, 3
- Remapped labels: 0, 1, 2
- Sample size: 2,126 recordings after initial cleaning
- Feature count: 21

The class distribution is highly imbalanced, with the majority of records belonging to the normal class.

## Repository structure

```text
.
├── assets/                 # Plots and supporting images
├── datasets/
│   └── fetal_health.csv    # CTG dataset
├── models/                 # Trained model artifacts
├── runs/                   # Experiment outputs and saved figures
├── script.ipynb            # Main analysis notebook
├── README.md               # Project overview and usage notes
└── .gitignore
```

## Setup

Create a Python environment and install the required dependencies:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn scipy
```

## Run the project

1. Open the notebook in Jupyter Lab or Jupyter Notebook.
2. Ensure the dataset is available at `datasets/fetal_health.csv`.
3. Run all cells in order.

The notebook is structured to:

- load and clean the data
- explore the feature distribution
- split into train and test sets with stratification
- train models with SMOTE and feature selection inside the pipeline
- compare cross-validation performance
- evaluate on the held-out test set

## Key pipeline design choices

The notebook follows a leakage-safe training pipeline:

- no EDA statistics are reused in model training
- the train/test split is stratified
- SMOTE is applied only on the training folds inside the pipeline
- feature selection is performed using training-fold validation
- the primary score is macro-F1 to reflect minority-class performance

## Results and evaluation

The project evaluates each model using a grid search over tuned hyperparameters and nested validation logic where needed. The final comparison focuses on generalization performance on the held-out test set and cross-validation stability.

The notebook also saves and displays several visual summaries, including:

- class distribution charts
- learning curves
- confusion matrices
- correlation analyses
- feature importance rankings

## Project visuals

### Class distribution

![Class distribution](assets/class_distribution.png)

### Learning curves for all models

![Learning curves](assets/learning_curves.png)

### Random forest confusion matrix

![Random forest confusion matrix](assets/output_rfc2_absolute.png)

### Feature importance

![Feature importance](assets/feature_importance.png)

## Notes

This project is designed for experimentation and educational use. It demonstrates practical ML workflow choices for medical tabular data, including class imbalance handling, model comparison, and reproducible evaluation.

## License

This project is intended for academic and portfolio use. Please check the repository settings and any associated dataset terms before reuse in publication or production contexts.

```python
cv_scores = cross_val_score(
    grid_search.best_estimator_,
    X_train, y_train,
    cv=cv_outer,
    scoring="f1_macro"
)
print(f"=> {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
```

`GridSearchCV.best_score_` already gives the mean CV F1 of the best parameter combination, but does not expose per-fold scores or the standard deviation. `cross_val_score` is called explicitly on the best estimator to get both. A low std indicates the model is stable across different training subsets.

#### Why macro-F1 and not accuracy
With 78% of samples being Normal, a model that always predicts Normal achieves 78% accuracy while completely missing Suspect and Pathological cases. Macro-F1 computes precision and recall for each class independently and averages them equally — regardless of class size. A model that ignores the Pathological class entirely would score 0.33 macro-F1 at best, making it the correct metric for this imbalanced problem.

#### Confusion matrix (combined absolute + relative)
Both absolute counts and row-normalised percentages are shown simultaneously in each cell. Row normalisation divides each cell by the true class count, showing what proportion of each actual class was correctly or incorrectly classified. This directly reveals which classes are confused with which others — the Suspect class consistently shows the most off-diagonal confusion.

#### Feature importance plot (RFC only)
```python
sns.barplot(x="importance", y="feature", data=importance_df[:10])
```

RFC's built-in Gini importance scores are extracted from the final fitted model and plotted as a horizontal bar chart. This is only possible for RFC — KNN, LogReg, and SVC do not produce equivalent importance scores in the same form.

---

### 7. Learning Curves

```python
train_sizes_abs, train_scores, val_scores = learning_curve(
    best_estimator, X_train, y_train,
    train_sizes=np.linspace(0.1, 1.0, 8),
    cv=cv, scoring="f1_macro", n_jobs=-1
)
```

Learning curves are plotted for all four models in a 2×2 grid. Each plot shows train F1 and validation F1 as a function of training set size, using the **best estimator** from each grid search.

**What to look for:**
- A large gap between train and validation → overfitting
- Both lines low and close together → underfitting / linear ceiling
- Validation line still rising at the right edge → more data could help
- Lines converging as data grows → model is approaching optimal capacity

---

## Key Design Decisions

| Decision | Reason |
|---|---|
| `imblearn.Pipeline` instead of `sklearn.Pipeline` | sklearn's Pipeline does not support `fit_resample` — SMOTE would be applied to validation folds, causing leakage |
| SMOTE inside the pipeline | Ensures synthetic samples never contaminate validation or test folds |
| SMOTE preferred over `class_weight` | Empirically outperformed `class_weight="balanced"` across all models — fills sparse minority regions rather than just reweighting the loss |
| SFS with fixed estimator inside | Tuning hyperparameters inside SFS at every step would be combinatorially expensive. A fixed, reasonable configuration is used for selection; the tuned model is a separate step |
| 3-fold inner CV for SFS / RFECV | Reduces computation inside the already expensive grid search without meaningfully sacrificing selection quality |
| 5-fold outer CV for GridSearchCV | Provides a reliable CV estimate while keeping total training time manageable |
| `random_state` fixed throughout | Ensures reproducibility. `random_state=42` is used for all CV strategies, SMOTE, and model estimators. `random_state=42` for `train_test_split`. Seeds are fixed once and never changed |
| Outliers retained | CTG extreme values likely represent genuine pathological states — removing them would delete the most clinically relevant signal |
| 13 duplicates removed | These are logging artefacts, not genuine repeated observations. Removal has negligible impact on class balance |
| Class remapping {1,2,3} → {0,1,2} | Zero-indexed classes are required by some sklearn utilities and produce cleaner classification reports |
| No scaler for RFC | Tree splits are threshold comparisons — scale invariant by definition. Adding StandardScaler for RFC adds computation with no benefit |
| RFECV for RFC, SFS for others | RFECV uses RFC's native feature importances, making it more principled and faster for tree models. SFS works generically with any scorer |

---

## How Each Step Influences the Next

```
Data loading
    │
    ▼
Data cleaning (drop duplicates, check outliers)
    │   Retaining outliers means all downstream models must handle
    │   extreme values. RFC does this naturally via threshold splits.
    │   KNN/SVC are affected but SMOTE and scaling mitigate the impact.
    ▼
EDA (class distribution, correlations, boxplots)
    │   Class imbalance observed → drives choice of macro-F1, SMOTE,
    │   and stratified splitting. Feature correlations show which
    │   features carry signal → motivates SFS/RFECV rather than
    │   using all 21 features. Non-linear scatter plots motivate
    │   non-linear models (RFC, SVC).
    ▼
Train / test split (stratified, random_state fixed)
    │   Stratification preserves the imbalance structure in both sets.
    │   The test set is locked away here — never seen again until
    │   final evaluation. Everything from here uses only X_train/y_train.
    ▼
Pipeline construction (scaler → SMOTE → selector → model)
    │   Scale first: ensures SMOTE interpolates in normalised space.
    │   SMOTE second: balances classes before feature selection, so
    │   SFS evaluates features on balanced data and does not
    │   undervalue features that discriminate minority classes.
    │   Selector third: reduces dimensionality, removes redundant
    │   features seen in the correlation heatmap.
    │   Model last: trained on clean, balanced, selected features.
    ▼
GridSearchCV (5-fold StratifiedKFold, macro-F1)
    │   Tunes all pipeline parameters simultaneously. Stratified folds
    │   ensure minority classes appear in every fold. Macro-F1 as
    │   the scoring metric penalises poor minority-class performance
    │   at every step of the search.
    ▼
CV mean ± std (cross_val_score on best estimator)
    │   Re-evaluates the best pipeline on the training set to expose
    │   per-fold scores and standard deviation — neither of which
    │   GridSearchCV.best_score_ provides directly.
    ▼
Test set evaluation (touched once, at the very end)
    │   Final, unbiased estimate of generalisation performance.
    │   Reports accuracy, macro precision/recall/F1, weighted F1,
    │   classification report, and confusion matrix.
    ▼
Learning curves
    │   Diagnoses each model's bias-variance tradeoff using the
    │   best estimator found by GridSearchCV. Answers two questions:
    │   (1) Is the model overfitting or underfitting?
    │   (2) Would more data improve performance?
    ▼
Feature importance (RFC only)
    Identifies which of the selected features RFC relied on most.
    Connects the model's internal decision process back to the
    clinical CTG features — grounding the results in the domain.
```

---

## Results Summary

| Model | CV F1 (mean ± std) | Test F1 | Notes |
|---|---|---|---|
| KNN | — ± — | — | Overfitting at low k visible in learning curve |
| Logistic Regression | — ± — | — | Linear ceiling — Suspect/Normal boundary is non-linear |
| SVC | — ± — | — | Strong generalisation despite overfitting train score |
| RFC | — ± — | — | Best overall — smallest train-val gap, highest val F1 |


**Main finding:** RFC outperformed all other models, attributed to its ability to model non-linear decision boundaries, capture feature interactions through recursive splits, and regularise implicitly through ensemble averaging — all properties that match the structure of this CTG dataset.

**Main challenge across all models:** The Suspect class had the highest inter-class confusion in every confusion matrix, consistent with significant feature-space overlap between Suspect and Normal recordings. This is likely approaching the Bayes error floor rather than a modelling limitation — meaning no classifier, however powerful, can perfectly separate these two classes given the available features.

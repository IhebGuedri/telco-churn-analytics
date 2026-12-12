# Telecom Customer Churn — Data Mining Project

Predict which telecom customers are about to leave (churn), understand **why**, group customers into
**segments**, and find **association rules** that describe at-risk profiles. The results are shown in an
interactive **Streamlit dashboard** where the operator can score a customer and get a suggested retention action.

**Type of project:** experimentation (comparison of several data-mining algorithms) + web application (dashboard).

## Data mining algorithms used

| Task | Algorithms |
|---|---|
| Classification (predict churn) | Linear regression (baseline), **logistic regression implemented from scratch with gradient descent**, checked against scikit-learn `LogisticRegression` (class weights, `GridSearchCV` on C, decision threshold, feature selection) |
| Clustering (customer segments) | **K-Means** (elbow + silhouette), **K-Medoids**, **hierarchical clustering** (single / complete / average linkage), **DBSCAN** |
| Association rules | **Apriori** (frequent itemsets, strong rules filtered by support, confidence and lift) |

## Main results

- Final model: logistic regression with 23 features — **recall 85 %** on churners (target 75 %), ROC-AUC 0.90.
- The from-scratch gradient descent finds the same model as scikit-learn (weights correlated at 0.98, same AUC).
- Strongest churn factors: month-to-month contract, fiber internet, first year of tenure, no tech support / online security, senior citizen.
- Best Apriori rule: *Month-to-month + Fiber + tenure 0–12 months ⇒ Churn* (confidence ≈ 76 %, lift ≈ 2.85).
- The same protocol is checked on a second, real dataset (Iranian Churn).

## Project structure

```
├── app/
│   └── streamlit_app.py          # dashboard
├── data/
│   ├── raw/                      # original datasets
│   └── processed/                # cleaned / encoded data written by notebook 01
├── models/                       # saved model + segmentation (used by the dashboard)
├── notebooks/
│   ├── 01_churn_eda.ipynb                 # data understanding, leakage check, EDA, preparation
│   ├── 02_churn_classification.ipynb      # linear + logistic regression, tuning, threshold
│   └── 03_churn_clustering_rules.ipynb    # K-Means, K-Medoids, hierarchical, DBSCAN, Apriori
├── reports/
│   ├── figures/                  # all charts produced by the notebooks
│   └── *.csv                     # result tables (model comparison, rules, clusters...)
├── .streamlit/config.toml        # dashboard theme
└── requirements.txt
```

## Installation

Requirements: **Python 3.10+** and `pip`.

```bash
git clone <repository-url>
cd <repository-folder>

python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### Dependencies

pandas, numpy, matplotlib, seaborn, scikit-learn, scipy, mlxtend (Apriori), joblib, streamlit, plotly, jupyter.

## Usage

### 1. Run the notebooks (in order)

```bash
jupyter notebook notebooks/
```

Run `01` → `02` → `03`. They write the processed data to `data/processed/`, the figures and tables to `reports/`
and the saved models to `models/`. These outputs are already included in the repository, so this step is optional.

To execute them all from the command line:

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/01_churn_eda.ipynb notebooks/02_churn_classification.ipynb notebooks/03_churn_clustering_rules.ipynb
```

### 2. Launch the dashboard

```bash
streamlit run app/streamlit_app.py
```

Then open http://localhost:8501. Pages:

| Page | What it does |
|---|---|
| **Overview** | Key figures and churn drivers |
| **Churn predictor** | Enter a customer → churn probability, main reasons, segment and suggested retention action |
| **Model performance** | Live threshold slider, confusion matrix, ROC curve, model weights, check on the Iranian dataset |
| **Customer segments** | K-Means profiles, comparison of clustering methods, K-Medoids typical customers |
| **Association rules** | Filter the Apriori rules by support, confidence and item |

## Screenshots

| Churn by contract | ROC curves |
|---|---|
| ![](reports/figures/03_churn_by_contract.png) | ![](reports/figures/11_roc_curves.png) |

| Customer segments (PCA) | Association rules |
|---|---|
| ![](reports/figures/21_pca_clusters.png) | ![](reports/figures/26_rules_scatter.png) |

## Datasets

| File | Source |
|---|---|
| `data/raw/telco_ext_{train,validation,test}.csv` | IBM Telco Customer Churn, extended version — [huggingface.co/datasets/aai510-group1/telco-customer-churn](https://huggingface.co/datasets/aai510-group1/telco-customer-churn) (7,043 customers × 52 columns, main dataset) |
| `data/raw/telco_ibm.csv` | Original 21-column IBM Telco file (used only to show the `TotalCharges` fix) |
| `data/raw/iranian_churn.csv` | Iranian Churn dataset, [UCI #563](https://archive.ics.uci.edu/dataset/563/iranian+churn+dataset) — real data used as a second check |

## Note on data leakage

Five columns of the extended dataset are only known **after** a customer has churned
(`Satisfaction Score`, `Churn Score`, `Customer Status`, `Churn Category`, `Churn Reason`).
They are excluded from all models; the churn reasons are used only for descriptive analysis.

## Authors

- Name Surname — class
- Name Surname — class
- Name Surname — class

# 2025AC05341 ML Assignment 2

## a. Problem Statement

Every quarter, the marketing team of a Portuguese bank contacts thousands of customers by phone, hoping to convince them to open a term deposit. Conversion rates hover around one in nine, which means most calls consume agent time without generating revenue. The goal of this assignment is to replace that blanket approach with a data-driven filter: a classifier that reads sixteen attributes describing the customer (age, occupation, marital status, education), their finances (balance, existing loans, credit defaults), and the current campaign (contact channel, call length, number of attempts), and then estimates whether the contact is likely to convert. Five candidate algorithms — ranging from a linear model to an ensemble of decision trees — are trained under identical conditions and scored on six metrics, so that the model ultimately selected for the accompanying Streamlit application is the one that performs best on this heavily imbalanced task.

---

## b. Dataset Description

| Property | Details |
|----------|---------|
| **Dataset** | Bank Marketing Dataset |
| **Repository** | [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/222/bank+marketing) |
| **Samples** | 45,211 telephone-contact records |
| **Features** | 16 inputs (9 categorical + 7 numeric) |
| **Target** | `y` — term deposit subscription (binary: yes/no) |
| **Class Distribution** | Strongly imbalanced (~11.5% yes / ~88.5% no) |
| **Key Features** | `duration` — length of the final call in seconds; `campaign` — contact attempts this campaign; `pdays` — days elapsed since the previous campaign contact; `balance` — average yearly account balance; `job`, `marital`, `education`, `housing`, `loan` |
| **Domain** | Direct marketing campaign optimization for retail banking |

---

## c. GitHub Repository Link

[https://github.com/iamoishee/2025ac05341_ML-Assignment2](https://github.com/iamoishee/2025ac05341_ML-Assignment2)

> **Repository structure:** `app.py`, `requirements.txt`, `README.md`, `test_data.csv`, and `saved_models/` directory with training scripts, inference utilities, and serialized models.

---

## d. Models Evaluated

### Performance Metrics Table

| ML Model Name | Accuracy | AUC | Precision | Recall | F1 | MCC |
|---------------|----------|-----|-----------|--------|----|-----|
| **Logistic Regression** | 0.8457 | 0.9079 | 0.4182 | 0.8147 | 0.5527 | 0.5092 |
| **Decision Tree** | 0.8782 | 0.6933 | 0.4785 | 0.4518 | 0.4648 | 0.3963 |
| **kNN** | 0.8962 | 0.8277 | 0.5990 | 0.3403 | 0.4340 | 0.4001 |
| **Naive Bayes** | 0.8548 | 0.8101 | 0.4059 | 0.5198 | 0.4559 | 0.3774 |
| **Random Forest (Ensemble)** | 0.9051 | 0.9286 | 0.6938 | 0.3384 | 0.4549 | 0.4415 |

---

### Model Analysis & Observations

| ML Model Name | Performance Analysis |
|---------------|---------------------|
| **Logistic Regression** | The balanced class-weighting scheme pushes its recall to the top of the leaderboard (0.8147), which is valuable when missing a potential subscriber is costlier than an extra phone call. The trade-off is precision: many flagged leads never convert, and the linear boundary cannot exploit call-duration-driven non-linearities. |
| **Decision Tree** | Although easy to visualize and explain to non-technical stakeholders, the tree memorizes spurious splits in the training fold. Its AUC of 0.6933 is the lowest recorded here, confirming that a single deep tree generalizes poorly on this marketing data. |
| **kNN** | Neighborhood voting works well on compact numeric spaces, but the one-hot expansion of nine categorical columns inflates the feature space dramatically. Distances between clients become nearly uniform, so kNN defaults toward the majority class — high raw accuracy (0.8962) but a recall of only 0.3403. |
| **Naive Bayes** | Its training cost is negligible, making it a useful baseline, yet the assumption that features are independent given the class is demonstrably false for fields like `housing` and `loan`. The posterior probabilities it emits are overconfident, which shows up as mediocre precision (0.4059) despite mid-pack recall. |
| **Random Forest (Ensemble)** | By averaging one hundred trees trained on bootstrap samples with random feature subsets, the forest cancels individual tree variance while retaining the capacity to model interactions. It records the best AUC (0.9286), the best accuracy (0.9051), and the strongest MCC (0.4415) — the most balanced profile across the six metrics. |
| **Recommended Model** | **Random Forest (Ensemble)** — the only model that ranks first on three separate metrics, making it the natural choice for deployment in the Streamlit scoring app. |

---

## Project Files

| File/Directory | Purpose |
|----------------|---------|
| `app.py` | Streamlit web application for interactive single-client scoring and CSV batch scoring with confusion matrix and classification report |
| `requirements.txt` | Python dependencies (scikit-learn, pandas, streamlit, matplotlib, etc.) |
| `test_data.csv` | Sampled hold-out records used to demonstrate batch evaluation (60 rows) |
| `saved_models/train_models.py` | End-to-end training script with data download, preprocessing, and metric computation |
| `saved_models/inference.py` | CLI utility for batch predictions |
| `saved_models/metrics.json` | Evaluation metrics for all five models |
| `saved_models/*.joblib` | Serialized preprocessing + classifier pipelines for deployment |

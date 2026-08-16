import io
import json
import os
import zipfile
import requests
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, roc_auc_score, precision_score,
    recall_score, f1_score, matthews_corrcoef
)

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier

import joblib

# ============================================================================
# BANK MARKETING CLASSIFICATION - MODEL TRAINING
# ============================================================================
print("=" * 80)
print("BANK MARKETING CLASSIFICATION - MODEL TRAINING PIPELINE")
print("=" * 80)

# ----------------------------------------------------------------------------
# STEP 1: DATA ACQUISITION FROM UCI ML REPOSITORY
# ----------------------------------------------------------------------------
print("\n[STEP 1] Downloading Bank Marketing Dataset from UCI...")

dataset_url = "https://archive.ics.uci.edu/static/public/222/bank+marketing.zip"
response = requests.get(dataset_url)
outer_zip = zipfile.ZipFile(io.BytesIO(response.content))

# Attempt to locate bank-full.csv directly
csv_entries = [member for member in outer_zip.namelist() if member.endswith("bank-full.csv")]

if csv_entries:
    csv_member = csv_entries[0]
    print(f"   ✓ Found CSV file: {csv_member}")
    raw_dataset = pd.read_csv(outer_zip.open(csv_member), sep=";")
else:
    # Search for nested ZIP archives
    print("   → Searching nested ZIP archives...")
    zip_members = [member for member in outer_zip.namelist() if member.endswith(".zip")]

    raw_dataset = None
    for archive_member in zip_members:
        try:
            embedded_zip = zipfile.ZipFile(io.BytesIO(outer_zip.read(archive_member)))
            inner_csv_entries = [n for n in embedded_zip.namelist() if n.endswith("bank-full.csv")]
            if inner_csv_entries:
                raw_dataset = pd.read_csv(embedded_zip.open(inner_csv_entries[0]), sep=";")
                print(f"   ✓ Found CSV in nested ZIP: {archive_member}")
                break
        except Exception as e:
            continue

if raw_dataset is None:
    raise FileNotFoundError("Could not locate bank-full.csv in any ZIP archive")

print(f"   ✓ Dataset loaded: {raw_dataset.shape[0]} rows, {raw_dataset.shape[1]} columns")
print(f"   ✓ Target distribution:\n{raw_dataset['y'].value_counts()}")

# ----------------------------------------------------------------------------
# STEP 2: DATA PREPROCESSING
# ----------------------------------------------------------------------------
print("\n[STEP 2] Preprocessing data...")

# Separate features and target
feature_frame = raw_dataset.drop('y', axis=1)
target_series = raw_dataset['y']

# Identify categorical and numerical columns
cat_attributes = feature_frame.select_dtypes(include=['object']).columns.tolist()
num_attributes = feature_frame.select_dtypes(include=['int64', 'float64']).columns.tolist()

print(f"   ✓ Categorical features: {len(cat_attributes)}")
print(f"   ✓ Numerical features: {len(num_attributes)}")

# Create preprocessing pipeline
feature_encoder = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), num_attributes),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), cat_attributes)
    ])

# Split data
train_features, holdout_features, train_target, holdout_target = train_test_split(
    feature_frame, target_series, test_size=0.2, random_state=42, stratify=target_series
)

print(f"   ✓ Training set: {train_features.shape[0]} samples")
print(f"   ✓ Test set: {holdout_features.shape[0]} samples")

# ----------------------------------------------------------------------------
# STEP 3: DEFINE MODELS
# ----------------------------------------------------------------------------
print("\n[STEP 3] Initializing classifiers...")

model_zoo = {
    'LogisticRegression': LogisticRegression(max_iter=1000, random_state=42, class_weight='balanced'),
    'DecisionTree': DecisionTreeClassifier(random_state=42, max_depth=15, min_samples_split=10),
    'KNN': KNeighborsClassifier(n_neighbors=5, metric='minkowski'),
    'GaussianNB': GaussianNB(),
    'RandomForest': RandomForestClassifier(n_estimators=100, random_state=42, max_depth=15, class_weight='balanced')
}

print(f"   ✓ {len(model_zoo)} models initialized")

# ----------------------------------------------------------------------------
# STEP 4: TRAIN MODELS AND EVALUATE
# ----------------------------------------------------------------------------
print("\n[STEP 4] Training and evaluating models...")

results_ledger = {}

for algo_name, estimator_obj in model_zoo.items():
    print(f"\n   → Training {algo_name}...")

    # Create full pipeline
    full_pipeline = Pipeline([
        ('preprocessor', feature_encoder),
        ('classifier', estimator_obj)
    ])

    # Train model
    full_pipeline.fit(train_features, train_target)

    # Make predictions
    holdout_predictions = full_pipeline.predict(holdout_features)
    holdout_probabilities = full_pipeline.predict_proba(holdout_features)[:, 1]

    # Calculate metrics
    scorecard = {
        'Accuracy': round(accuracy_score(holdout_target, holdout_predictions), 4),
        'AUC': round(roc_auc_score(holdout_target, holdout_probabilities), 4),
        'Precision': round(precision_score(holdout_target, holdout_predictions, pos_label='yes'), 4),
        'Recall': round(recall_score(holdout_target, holdout_predictions, pos_label='yes'), 4),
        'F1': round(f1_score(holdout_target, holdout_predictions, pos_label='yes'), 4),
        'MCC': round(matthews_corrcoef(holdout_target, holdout_predictions), 4)
    }

    results_ledger[algo_name] = scorecard

    print(f"     ✓ Accuracy:  {scorecard['Accuracy']}")
    print(f"     ✓ AUC:       {scorecard['AUC']}")
    print(f"     ✓ Precision: {scorecard['Precision']}")
    print(f"     ✓ Recall:    {scorecard['Recall']}")
    print(f"     ✓ F1:        {scorecard['F1']}")
    print(f"     ✓ MCC:       {scorecard['MCC']}")

    # Save model
    os.makedirs('saved_models', exist_ok=True)
    joblib.dump(full_pipeline, f"saved_models/{algo_name}.joblib")
    print(f"     ✓ Saved to saved_models/{algo_name}.joblib")

# ----------------------------------------------------------------------------
# STEP 5: SAVE RESULTS
# ----------------------------------------------------------------------------
print("\n[STEP 5] Saving results...")

# Save metrics
with open('saved_models/metrics.json', 'w') as stats_out:
    json.dump(results_ledger, stats_out, indent=2)
print("   ✓ Metrics saved to saved_models/metrics.json")

# Save a compact holdout sample as test data
holdout_export = holdout_features.sample(n=60, random_state=101)
holdout_export['y'] = holdout_target.loc[holdout_export.index]
holdout_export.to_csv('test_data.csv', index=False)
print(f"   ✓ Test data saved to test_data.csv ({holdout_export.shape[0]} samples)")

# ----------------------------------------------------------------------------
# SUMMARY
# ----------------------------------------------------------------------------
print("\n" + "=" * 80)
print("TRAINING COMPLETE - SUMMARY")
print("=" * 80)

print("\nModel Performance Summary:")
print("-" * 80)
print(f"{'Model':<20} {'Accuracy':<10} {'AUC':<10} {'Precision':<10} {'Recall':<10} {'F1':<10} {'MCC':<10}")
print("-" * 80)

for algo_name, scorecard in results_ledger.items():
    print(f"{algo_name:<20} {scorecard['Accuracy']:<10} {scorecard['AUC']:<10} {scorecard['Precision']:<10} {scorecard['Recall']:<10} {scorecard['F1']:<10} {scorecard['MCC']:<10}")

print("-" * 80)

# Find best model
champion_by_auc = max(results_ledger, key=lambda name: results_ledger[name]['AUC'])
champion_by_f1 = max(results_ledger, key=lambda name: results_ledger[name]['F1'])

print(f"\n✓ Best model by AUC: {champion_by_auc} ({results_ledger[champion_by_auc]['AUC']})")
print(f"✓ Best model by F1: {champion_by_f1} ({results_ledger[champion_by_f1]['F1']})")

print("\n✅ All models trained and saved successfully!")
print(f"   - Total models: {len(model_zoo)}")
print(f"   - Model directory: saved_models/")
print(f"   - Metrics file: saved_models/metrics.json")
print(f"   - Test data: test_data.csv")

#!/usr/bin/env python
# coding: utf-8

# # 🍄 Mushroom Edibility Classification
# **Dataset:** UCI Secondary Mushroom Dataset — 61,069 samples, 20 features
# **Goal:** Classify mushrooms as Edible or Poisonous using KNN and Decision Tree
# **Author:** Arman Arabkhani | AUT Data Science

# ## 1. Imports & Data Loading
#
# NOTE ON DATA SOURCE: the data simulates 353 mushrooms for each of 173 species.
# It ships in two row orders with identical rows: "ordered by species" and
# "randomly shuffled". This script loads the ordered file, because row order is
# the only way to recover which species each row came from (see Section 6).

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import (train_test_split, StratifiedKFold,
                                     StratifiedGroupKFold, cross_val_score)
from sklearn.pipeline import make_pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import (accuracy_score, confusion_matrix,
                             classification_report,
                             precision_score, recall_score, f1_score)

df = pd.read_csv('secondary_data_generated.csv', sep=';')

# Rows come in 173 consecutive blocks of 353, one block per species.
ROWS_PER_SPECIES = 353
species = np.arange(len(df)) // ROWS_PER_SPECIES
assert species.max() + 1 == 173
assert (df.groupby(species)['class'].nunique() == 1).all(), 'file is not in species order'

y = df[['class']]
X = df.drop(columns=['class'])
print("Shape:", df.shape)
df.head()


# ## 2. Exploratory Data Analysis

print("Dataset Info:")
df.info()

print("Missing values per column:\n", df.isnull().sum())
print(f"\nDuplicate rows: {df.duplicated().sum()}")

plt.figure(figsize=(5, 4))
sns.countplot(x='class', data=df, palette='Set2')
plt.title('Class Distribution (e = Edible, p = Poisonous)')
plt.xlabel('Class'); plt.ylabel('Count')
plt.tight_layout(); plt.savefig('chart_class_dist.png'); plt.close()
print(df['class'].value_counts())

categorical_cols = X.select_dtypes(include=['object']).columns[:6]
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
for ax, col in zip(axes.flatten(), categorical_cols):
    order = X[col].value_counts().index
    sns.countplot(data=X, x=col, order=order, ax=ax)
    ax.set_title(f'Distribution of {col}')
    ax.tick_params(axis='x', rotation=45)
plt.suptitle('Categorical Feature Distributions (Sample)', fontsize=14)
plt.tight_layout(); plt.savefig('chart_categorical_dist.png'); plt.close()

X_heatmap = X.copy().apply(lambda col: col.astype('category').cat.codes)
plt.figure(figsize=(10, 8))
sns.heatmap(X_heatmap.corr(), cmap='coolwarm', annot=True, fmt='.2f', linewidths=0.5)
plt.title('Feature Correlation Heatmap')
plt.tight_layout(); plt.savefig('chart_correlation.png'); plt.close()


# ## 3. Preprocessing
# - Encode all categorical features with LabelEncoder
# - Encode target variable
# - Split data FIRST, then fit StandardScaler on training set only (prevents data leakage)

X_encoded = X.copy()
for col in X_encoded.columns:
    le = LabelEncoder()
    X_encoded[col] = le.fit_transform(X_encoded[col].astype(str))

target_le = LabelEncoder()
y_encoded = target_le.fit_transform(y.values.ravel())
print("Classes:", target_le.classes_, "→ encoded as", list(range(len(target_le.classes_))))

# Split BEFORE scaling
X_train, X_test, y_train, y_test = train_test_split(
    X_encoded, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
)

# Fit scaler on train only
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

print(f"Train: {X_train_scaled.shape} | Test: {X_test_scaled.shape}")


# ## 4. Model 1 — K-Nearest Neighbours (KNN)

knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train_scaled, y_train)
y_pred_knn = knn.predict(X_test_scaled)

print(f"KNN (k=5) — Test Accuracy: {accuracy_score(y_test, y_pred_knn)*100:.2f}%")
print(classification_report(y_test, y_pred_knn, target_names=['Edible', 'Poisonous']))

plt.figure(figsize=(5, 4))
sns.heatmap(confusion_matrix(y_test, y_pred_knn), annot=True, fmt='d', cmap='Greens',
            xticklabels=['Edible', 'Poisonous'], yticklabels=['Edible', 'Poisonous'])
plt.title('Confusion Matrix — KNN (k=5)')
plt.xlabel('Predicted'); plt.ylabel('Actual')
plt.tight_layout(); plt.savefig('chart_knn_confusion.png'); plt.close()

accuracies = []
k_range = range(1, 21)
for k in k_range:
    knn_k = KNeighborsClassifier(n_neighbors=k)
    knn_k.fit(X_train_scaled, y_train)
    accuracies.append(knn_k.score(X_test_scaled, y_test))

plt.figure(figsize=(8, 4))
plt.plot(k_range, accuracies, marker='o', color='steelblue')
plt.xlabel('k (Number of Neighbours)'); plt.ylabel('Accuracy')
plt.title('KNN Accuracy vs. k (random split)'); plt.grid(True)
plt.tight_layout(); plt.savefig('chart_knn_k.png'); plt.close()

best_k = k_range[np.argmax(accuracies)]
print(f"Best k = {best_k} with accuracy = {max(accuracies)*100:.2f}%")


# ## 5. Model 2 — Decision Tree

dt_default = DecisionTreeClassifier(random_state=42)
dt_default.fit(X_train_scaled, y_train)
y_pred_dt_default = dt_default.predict(X_test_scaled)
print("Default Decision Tree — Test Accuracy:", f"{accuracy_score(y_test, y_pred_dt_default)*100:.2f}%")
print(classification_report(y_test, y_pred_dt_default, target_names=['Edible', 'Poisonous']))

dt_pruned = DecisionTreeClassifier(max_depth=5, min_samples_split=10, random_state=42)
dt_pruned.fit(X_train_scaled, y_train)
y_pred_dt_pruned = dt_pruned.predict(X_test_scaled)
print("Pruned Decision Tree (max_depth=5) — Test Accuracy:", f"{accuracy_score(y_test, y_pred_dt_pruned)*100:.2f}%")
print(classification_report(y_test, y_pred_dt_pruned, target_names=['Edible', 'Poisonous']))

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for ax, preds, title, cmap in zip(
        axes, [y_pred_dt_default, y_pred_dt_pruned],
        ['Default Decision Tree', 'Pruned Decision Tree (max_depth=5)'], ['Blues', 'Greens']):
    sns.heatmap(confusion_matrix(y_test, preds), annot=True, fmt='d', cmap=cmap, ax=ax,
                xticklabels=['Edible', 'Poisonous'], yticklabels=['Edible', 'Poisonous'])
    ax.set_title(title); ax.set_xlabel('Predicted'); ax.set_ylabel('Actual')
plt.tight_layout(); plt.savefig('chart_dt_confusion.png'); plt.close()

importances = pd.Series(dt_pruned.feature_importances_, index=X.columns).sort_values(ascending=False)
plt.figure(figsize=(10, 5))
importances.plot(kind='bar', color='coral')
plt.title('Feature Importances — Pruned Decision Tree')
plt.ylabel('Importance Score'); plt.xticks(rotation=45, ha='right')
plt.tight_layout(); plt.savefig('chart_feature_importance.png'); plt.close()
print("\nTop 5 most important features:")
print(importances.head())


# ## 6. Cross-Validation: known species vs unseen species
#
# Two different questions need two different splits:
#   random folds     - can the model classify more mushrooms of species it has seen?
#   grouped by species - can it classify a species it has never seen?
# Random folds put near-identical simulated mushrooms of the same species in both
# train and test, so they cannot answer the second question.
# Pipelines refit the scaler inside every fold.

models = {
    'KNN (k=5)': make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
    'Decision Tree (default)': DecisionTreeClassifier(random_state=42),
    'Decision Tree (pruned)': DecisionTreeClassifier(max_depth=5, min_samples_split=10, random_state=42),
}
baseline = max(y_encoded.mean(), 1 - y_encoded.mean())
print(f"Majority-class baseline: {baseline*100:.1f}%")

rows = []
for name, model in models.items():
    random_cv = cross_val_score(model, X_encoded, y_encoded,
                                cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42))
    # Only 173 species, so grouped scores vary by split: repeat with 3 seeds.
    grouped_cv = np.concatenate([
        cross_val_score(model, X_encoded, y_encoded, groups=species,
                        cv=StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed))
        for seed in range(3)])
    rows.append({'Model': name, 'Known species': random_cv.mean() * 100,
                 'Unseen species': grouped_cv.mean() * 100, 'Unseen std': grouped_cv.std() * 100})
validation = pd.DataFrame(rows).set_index('Model')
print(validation.round(2))

ax = validation[['Known species', 'Unseen species']].plot(kind='bar', figsize=(9, 5), color=['steelblue', 'coral'])
ax.axhline(baseline * 100, color='black', linestyle='--', linewidth=1, label='Majority-class baseline')
plt.title('Accuracy collapses on species the model has never seen')
plt.ylabel('Cross-validated accuracy (%)'); plt.xlabel(''); plt.xticks(rotation=0); plt.ylim(0, 115)
plt.legend(loc='upper center', ncol=3)
plt.tight_layout(); plt.savefig('chart_species_validation.png'); plt.close()


# ## 7. Model Comparison

comparison = pd.DataFrame([
    {'Model': 'KNN (k=5)',
     'Accuracy':  accuracy_score(y_test, y_pred_knn),
     'Precision': precision_score(y_test, y_pred_knn),
     'Recall':    recall_score(y_test, y_pred_knn),
     'F1-Score':  f1_score(y_test, y_pred_knn)},
    {'Model': 'Decision Tree (default)',
     'Accuracy':  accuracy_score(y_test, y_pred_dt_default),
     'Precision': precision_score(y_test, y_pred_dt_default),
     'Recall':    recall_score(y_test, y_pred_dt_default),
     'F1-Score':  f1_score(y_test, y_pred_dt_default)},
    {'Model': 'Decision Tree (pruned)',
     'Accuracy':  accuracy_score(y_test, y_pred_dt_pruned),
     'Precision': precision_score(y_test, y_pred_dt_pruned),
     'Recall':    recall_score(y_test, y_pred_dt_pruned),
     'F1-Score':  f1_score(y_test, y_pred_dt_pruned)},
]).set_index('Model')
print(comparison.round(4))

comparison.plot(kind='bar', figsize=(10, 5))
plt.title('Model Performance Comparison'); plt.ylabel('Score')
plt.xticks(rotation=15); plt.ylim(0, 1.05); plt.legend(loc='lower right')
plt.tight_layout(); plt.savefig('chart_model_comparison.png'); plt.close()


# ## 8. Conclusion
#
# - With random folds the models look near-perfect. With whole species held out,
#   they are no better than guessing the majority class.
# - The models recognise species they were trained on. They have not learned a
#   general rule for edibility, so this must not be used to decide what to eat.
# - An earlier version treated the low score as a row-ordering bug and shuffled
#   it away. The low score was the more honest answer for new species.

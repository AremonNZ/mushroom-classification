# 🍄 Mushroom Edibility Classification

A machine learning project classifying mushrooms as **edible or poisonous** using the
real UCI Secondary Mushroom Dataset. Two classification algorithms — K-Nearest
Neighbours (KNN) and Decision Tree — are implemented, evaluated, and compared.

---

## 📁 Dataset

- **Source:** [UCI Machine Learning Repository — Secondary Mushroom Dataset](https://archive.ics.uci.edu/dataset/848/secondary+mushroom+dataset)
- **Size:** 61,069 samples × 20 features
- **Target:** Binary classification — `e` (edible) or `p` (poisonous)

The data is simulated: 353 mushrooms for each of 173 species. That structure decides
what a test score means, as shown below.

---

## 🔍 Project Workflow

1. **Data Exploration** — shape, column types, class distribution, missing values,
   duplicate check, categorical feature distributions, correlation heatmap
2. **Preprocessing** — label-encoded categorical features, split into train/test
   *before* fitting `StandardScaler` (fit on training data only, to avoid leakage)
3. **Model 1 — KNN** — trained at k=5, evaluated with a classification report and
   confusion matrix; swept k=1–20 to find the optimum
4. **Model 2 — Decision Tree** — trained both a default (unpruned) tree and a pruned
   version (`max_depth=5`, `min_samples_split=10`), compared, and visualised feature
   importances
5. **Validation** — random 5-fold cross-validation vs folds that hold out whole species
   (`StratifiedGroupKFold`, repeated with 3 seeds), with scaling inside a `Pipeline`

---

## 🔎 The main finding: 99.9% accuracy that doesn't hold up

| Model | Known species (random folds) | Unseen species (grouped folds) |
|---|---|---|
| KNN (k=5) | 99.90% | 51.8% ± 6.0% |
| Decision Tree (default) | 99.83% | 50.0% ± 5.9% |
| Decision Tree (pruned, max_depth=5) | 66.99% | 49.3% ± 7.0% |
| *Always guess "poisonous"* | *55.5%* | *55.5%* |

![Accuracy on known vs unseen species](chart_species_validation.png)

Random folds put near-identical mushrooms of the same species in both train and test, so
the models only have to recognise species they have already seen. With whole species held
out, they do no better than always guessing the majority class.

**I got this wrong at first.** An early version ran unshuffled cross-validation on
species-ordered data and scored about 52%. I treated that as a row-ordering bug and
shuffled the data, which brought the score back to 99.9%. The low score was the more honest
answer to the question that matters: can this classify a mushroom it has never seen?

**Do not use this model to decide whether a mushroom is safe to eat.**

---

## ▶️ How to Run

1. Download the [Secondary Mushroom Dataset](https://archive.ics.uci.edu/dataset/848/secondary+mushroom+dataset) and save `secondary_data_generated.csv` (the species-ordered file, needed to recover each row's species) in this folder. The [authors' repository](https://github.com/ghattab/secondarydata) also has it.
2. Install the dependencies:
   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn
   ```
3. Run the analysis:
   ```bash
   python Mushroom_Classification.py
   ```
   The script prints the evaluation results and saves the `chart_*.png` files.

---

## 🛠️ Technologies Used

Python 3 · Pandas, NumPy · Scikit-learn (KNN, Decision Tree, StandardScaler,
LabelEncoder, Pipeline, StratifiedKFold, StratifiedGroupKFold) · Matplotlib, Seaborn

---

## 📊 Other results

- On a single random 80/20 split, KNN reaches 99.87% and the default tree 99.91%. As above,
  these only describe species the models were trained on.
- Pruning the tree to depth 5 cuts that to 67.07%: too shallow to memorise 173 species.
- The scores come from simulated data based on one field guide, so real mushrooms would be
  harder still.

---

## 👤 Author

**Arman Arabkhani**
Final-year Computer Science (Data Science) student @ Auckland University of Technology
📧 armanarabkhani.nz@yahoo.com
🔗 [LinkedIn](https://www.linkedin.com/in/arman-arabkhani-95903a384/) | [GitHub](https://github.com/AremonNZ)

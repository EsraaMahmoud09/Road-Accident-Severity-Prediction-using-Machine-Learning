# Road-Accident-Severity-Prediction-using-Machine-Learning
# 🚦 Road Accident Severity Prediction

A machine learning project that predicts the severity of road accidents (slight, serious, or fatal) using a Random Forest classifier trained on UK road accident data.

---

## 📋 Table of Contents

- [Project Overview](#project-overview)
- [Dataset](#dataset)
- [Features](#features)
- [Exploratory Data Analysis](#exploratory-data-analysis)
- [Model](#model)
- [Results](#results)
- [Installation](#installation)
- [Usage](#usage)
- [Project Structure](#project-structure)
- [Contributing](#contributing)

---

## 📌 Project Overview

Road accidents are a leading cause of injury and death worldwide. This project uses historical UK road accident records to build a classification model that predicts the **severity** of an accident into one of three categories:

| Label | Class |
|-------|-------|
| 0 | Fatal |
| 1 | Serious |
| 2 | Slight |

The pipeline includes data preprocessing, exploratory data analysis (EDA), feature engineering, hyperparameter tuning via `GridSearchCV`, cross-validation, and final model evaluation.

---

## 📂 Dataset

The dataset contains road accident records with the following characteristics:

- **Total samples (test set):** 60,099
- **Class distribution (test set):**
  - Slight: 51,283
  - Serious: 8,039
  - Fatal: 777

> ⚠️ **Note:** The dataset is heavily imbalanced, with "slight" accidents being the dominant class (~85%). This affects model performance on minority classes.

---

## 🧩 Features

The following features are used for training:

| Feature | Type |
|---|---|
| Year | Numerical |
| Latitude / Longitude | Numerical |
| Number_of_Casualties | Numerical |
| Number_of_Vehicles | Numerical |
| Speed_limit | Numerical |
| Month | Categorical |
| Day_of_Week | Categorical |
| Junction_Control | Categorical |
| Junction_Detail | Categorical |
| Light_Conditions | Categorical |
| Road_Surface_Conditions | Categorical |
| Road_Type | Categorical |
| Urban_or_Rural_Area | Categorical |
| Weather_Conditions | Categorical |
| Vehicle_Type | Categorical |

Categorical features are label-encoded before training.

---

## 📊 Exploratory Data Analysis

### Feature Correlation Heatmap

A correlation heatmap was generated for all numerical and encoded categorical features. Key observations:

- **Latitude & Longitude** show a moderate negative correlation (−0.37), reflecting geographic clustering.
- **Number_of_Casualties & Number_of_Vehicles** are positively correlated (0.24), as expected.
- **Speed_limit & Urban_or_Rural_Area** are strongly negatively correlated (−0.69), since rural roads tend to have higher speed limits.
- **Road_Surface_Conditions & Weather_Conditions** show a moderate positive correlation (0.61).
- **Speed_limit & Road_Type** show a moderate negative correlation (−0.34), suggesting dual carriageways and motorways have higher speed limits.

### Countplots vs. Accident Severity

The following categorical features were analysed against `Accident_Severity`:

#### 📅 Month
- Slight accidents peak in **October and November**.
- Serious and fatal accidents remain relatively stable throughout the year.
- **December and February** have the lowest overall accident counts.

#### 📆 Day of Week
- **Friday** sees the highest number of slight accidents (~42,000).
- **Sunday** has the fewest accidents overall (~27,000 slight), likely due to reduced commuter traffic.
- Serious accidents are distributed relatively evenly across all days (~5,500–6,500).

#### 💡 Light Conditions
- The vast majority of accidents occur in **daylight** (~190,000 slight, ~28,000 serious).
- **Darkness with lit roads** is the second most common condition.
- Fatal accidents are proportionally higher in darkness conditions compared to slight accidents.

#### 🛣️ Road Surface Conditions
- **Dry** roads account for the most accidents (~170,000 slight, ~28,000 serious).
- **Wet or damp** roads are second (~68,000 slight, ~11,000 serious).
- **Frost/ice** and **snow** have a noticeably higher proportion of serious accidents relative to slight.

#### 🚦 Road Type
- **Single carriageway** roads dominate accident counts by a large margin (~190,000 slight, ~33,000 serious).
- **Dual carriageways** are second, with proportionally fewer serious accidents.
- Fatal accidents are notably more common on single carriageways.

#### 🏙️ Urban or Rural Area
- **Urban areas** have significantly more slight accidents (~165,000) compared to rural (~88,000).
- However, **rural areas** have a higher proportion of serious and fatal accidents, consistent with higher speed limits.

#### 🌦️ Weather Conditions
- **Fine with no high winds** is the dominant weather condition for all severity levels.
- Adverse weather (rain, snow, fog) is associated with a disproportionately higher rate of serious accidents.

#### 🔀 Junction Control
- **Give way or uncontrolled** junctions account for the most accidents (~127,000 slight).
- **Data missing or out of range** is the second largest category (~79,000 slight).
- Accidents at locations *not at a junction* carry a notably higher fatal proportion.

#### 🔗 Junction Detail
- Accidents **not at a junction or within 20 metres** of one make up the largest group (~99,000 slight).
- **T or staggered junctions** and **crossroads** are significant contributors to serious accidents.

---

## 🤖 Model

### Algorithm

A **Random Forest Classifier** was used, chosen for its robustness to imbalanced data and ability to handle mixed numerical/categorical features.

### Hyperparameter Tuning

`GridSearchCV` with 5-fold cross-validation was applied over 12 candidate configurations (60 total fits).

**Best Parameters Found:**

```
classifier__max_depth:        10
classifier__min_samples_split: 5
classifier__n_estimators:     100
```

**Best CV Score:** `0.8537`

---

## 📈 Results

### Cross-Validation Accuracy per Fold

| Fold | Accuracy |
|------|----------|
| 1 | 0.8539 |
| 2 | **0.8557** ✅ |
| 3 | 0.8530 |
| 4 | 0.8513 |
| 5 | 0.8545 |
| **Average** | **0.8537** |

> **Best Fold: Fold 2** with a score of **0.8557**

### Evaluation Report (Test Set)

**Overall Accuracy: 85.33%**

| Class | Precision | Recall | F1-Score | Support |
|-------|-----------|--------|----------|---------|
| 0 (Fatal) | 0.00 | 0.00 | 0.00 | 777 |
| 1 (Serious) | 0.47 | 0.00 | 0.00 | 8,039 |
| 2 (Slight) | 0.85 | 1.00 | 0.92 | 51,283 |
| **Macro avg** | 0.44 | 0.33 | 0.31 | 60,099 |
| **Weighted avg** | 0.79 | 0.85 | 0.79 | 60,099 |

### Confusion Matrix

```
Predicted →      Fatal   Serious   Slight
True Fatal  [       0,       1,      776 ]
True Serious[       0,      14,     8025 ]
True Slight [       0,      15,    51268 ]
```

### ⚠️ Key Observations

- The model achieves high overall accuracy (85.33%) but is **dominated by the majority class** (Slight).
- **Fatal accidents (Class 0)** are entirely misclassified — the model fails to predict any fatal case correctly.
- **Serious accidents (Class 1)** are almost entirely predicted as Slight (8,025 out of 8,039 misclassified).
- This is a classic **class imbalance problem**. The model is biased toward predicting the majority class.

### 🔧 Suggested Improvements

- Apply **SMOTE** or other oversampling techniques to address class imbalance.
- Use **class_weight='balanced'** in the Random Forest.
- Experiment with models better suited to imbalanced data (e.g., **XGBoost with scale_pos_weight**, or **LightGBM**).
- Evaluate using **macro F1-score** or **ROC-AUC** instead of accuracy as the primary metric.
- Consider **threshold tuning** on predicted probabilities.

---

## ⚙️ Installation

```bash
# Clone the repository
git clone https://github.com/your-username/road-accident-severity.git
cd road-accident-severity

# Create and activate a virtual environment
python -m venv venv
source venv/bin/activate   # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Requirements

```
pandas
numpy
scikit-learn
matplotlib
seaborn
imbalanced-learn  # optional, for SMOTE
```

---

## 🚀 Usage

```bash
# Run the full pipeline (EDA + training + evaluation)
python main.py

# Run only EDA
python eda.py

# Run only model training
python train.py
```

---

## 🗂️ Project Structure

```
road-accident-severity/
│
├── data/
│   └── accidents.csv            # Raw dataset
│
├── notebooks/
│   └── exploration.ipynb        # Jupyter notebook for EDA
│
├── outputs/
│   ├── confusion_matrix.png
│   ├── cv_accuracy_per_fold.png
│   ├── correlation_heatmap.png
│   └── countplots/
│
├── eda.py                       # Exploratory data analysis script
├── train.py                     # Model training & evaluation script
├── main.py                      # Full pipeline runner
├── requirements.txt
└── README.md
```

---

## 🤝 Contributing

Contributions are welcome! Please open an issue or submit a pull request.

1. Fork the repository
2. Create a feature branch: `git checkout -b feature/your-feature`
3. Commit your changes: `git commit -m 'Add your feature'`
4. Push to the branch: `git push origin feature/your-feature`
5. Open a Pull Request

---

## 📄 License

This project is licensed under the MIT License. See `LICENSE` for details.

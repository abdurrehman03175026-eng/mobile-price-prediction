Mobile Price Range Classification

A machine learning project that predicts a mobile phone's price range (budget to premium) based on its hardware specifications, using a Random Forest classifier.

Overview

Given specs like battery power, RAM, screen size, camera resolution, and connectivity features, this project trains a model to classify phones into one of four price categories (0 = low cost, 1 = medium cost, 2 = high cost, 3 = very high cost).

Dataset
File: train.csv
Rows: 2,000 phones
Columns: 21 (20 features + price_range target)

Features include:

battery_power, clock_speed, ram, int_memory
px_height, px_width, sc_h, sc_w (screen/resolution specs)
fc, pc (front/primary camera megapixels)
blue, dual_sim, four_g, three_g, touch_screen, wifi (binary connectivity/feature flags)
mobile_wt, n_cores, talk_time, m_dep

No missing values or duplicate rows are present in the dataset.

Approach
Preprocessing — checked for and removed duplicates/missing values, then scaled all features with StandardScaler.
Exploratory Data Analysis — correlation heatmap across all features and a count plot of the target class distribution.
Modeling — an 80/20 train-test split, with a RandomForestClassifier (100 estimators) trained on the scaled features.
Evaluation — accuracy score, classification report, and a confusion matrix on the held-out test set.
Persistence — the trained model and scaler are serialized with joblib for reuse (mobile_model.pkl, scaler.pkl).
Results
Accuracy: ~89.25%
Strongest performance on classes 0 and 3 (low and very high cost), with class 2 (high cost) showing more confusion with neighboring classes.
Class	Precision	Recall	F1-score
0	0.95	0.96	0.96
1	0.89	0.87	0.88
2	0.78	0.87	0.82
3	0.94	0.87	0.90
Tech Stack
Python
pandas, numpy
scikit-learn
matplotlib, seaborn
joblib
Getting Started
bash
# Install dependencies
pip install pandas numpy scikit-learn matplotlib seaborn joblib

# Run the notebook / script
jupyter notebook

Make sure train.csv is in the project directory before running.

Project Structure
.
├── train.csv              # Dataset
├── notebook.ipynb          # Main analysis & modeling notebook
├── mobile_model.pkl         # Saved trained model
├── scaler.pkl               # Saved feature scaler
└── README.md
Future Improvements
Hyperparameter tuning (e.g. GridSearchCV) to improve class 1/2 separation
Feature importance analysis to identify the strongest price predictors
Try additional models (XGBoost, SVM) for comparison
Build a simple inference script/API using the saved .pkl files

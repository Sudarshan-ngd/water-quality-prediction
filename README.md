Warning: fs was declared with const; use let for reassignable variables.
# Water Quality Prediction and Analysis

A reproducible educational machine-learning project that classifies the supplied water-quality dataset labels using nine measurements. The project includes an executed Jupyter notebook, evaluated scikit-learn pipelines, a reusable prediction function, model artifacts, visualizations, and a presentation prepared from the official VOIS template.

**GitHub repository:** https://github.com/Sudarshan-ngd/water-quality-prediction

**Student:** Sudarshan S.
**College:** PES College of Engineering, Mandya
**Degree:** B.E. Computer Science and Business Systems (CSBS)

> This model predicts a dataset label for educational analysis. It is not laboratory evidence and must not be used to establish that water is safe to drink.

## Problem

The workflow predicts the Potability label from pH, hardness, solids, chloramines, sulfate, conductivity, organic carbon, trihalomethanes, and turbidity.

- 0 = non-potable
- 1 = potable

The goal is to inspect and prepare the data, explore patterns, train the three classifiers required by the brief, compare their results, examine Random Forest feature importance, and demonstrate a sample prediction.

## Dataset

The supplied CSV contains **3,276 rows and 10 columns**: nine numeric features and one binary target. It has no duplicate rows. Missing values occur in ph (491), Sulfate (781), and Trihalomethanes (162), for 1,434 missing feature cells in total. Target counts are 1,998 non-potable and 1,278 potable samples.

The file is included locally in data/water_potability.csv. The matching Kaggle dataset record reports a total size of 525,187 bytes and a CC0: Public Domain license. The project identifies the source in [data/README.md](data/README.md).

## Technologies

Python, Jupyter Notebook, Pandas, NumPy, Matplotlib, Seaborn, scikit-learn, and joblib.

## Reproduce the analysis

Use Python 3.11 or newer. From the repository root:

    py -m venv .venv
    .\.venv\Scripts\Activate.ps1
    python -m pip install --upgrade pip
    pip install -r requirements.txt
    jupyter notebook

Open notebooks/Water_Quality_Prediction.ipynb and run all cells from top to bottom. The notebook reads data/water_potability.csv using a path relative to the repository root and writes figures, metrics, and model artifacts to outputs/ and models/.

## Method

- Use a stratified 80/20 train/test split with random_state=42.
- Fit median imputation inside each scikit-learn pipeline so the held-out test set does not influence preprocessing.
- Standardize features for Logistic Regression. Decision Tree and Random Forest use median imputation without scaling.
- Tune each required classifier with five-fold stratified cross-validation on the training split. Select using F1 for the potable class (1).
- Report accuracy, potable-class precision, recall and F1, balanced accuracy, classification reports, and confusion matrices on the same held-out test set.
- Keep test results separate from model selection. The test set was not used to choose hyperparameters or the selected model.

## Test-set results

Precision, recall, and F1 below refer to the potable class. Values are rounded to three decimals.

| Model | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.526 | 0.416 | 0.535 | 0.468 |
| Decision Tree | 0.590 | 0.477 | 0.523 | 0.499 |
| Random Forest | 0.659 | 0.601 | 0.371 | 0.459 |

The **Decision Tree** was selected because it had the highest mean five-fold training CV F1 for potable samples (0.511; Random Forest 0.491; Logistic Regression 0.416). This selection uses the training data only. On the held-out test set, Decision Tree also had the highest potable-class F1 (0.499), while Random Forest had the highest accuracy (0.659). Random Forest's higher accuracy comes with lower potable-class recall, so accuracy alone does not describe the tradeoff.

The Random Forest impurity-importance ranking places Sulfate (0.151), pH (0.146), and Hardness (0.123) among the most influential features. These scores describe how this fitted forest used the columns; they do not establish causal effects.

## Sample prediction

outputs/sample_prediction.json records an actual prediction for a row in the held-out test split. That sample's true dataset label is potable (1), while the selected model predicts non-potable (0) with a potable-class probability of 0.393. The example makes the model's limitations visible; it is not presented as a safety result.

Run the reusable CLI with nine readings:

    python src/predict.py --ph 7.2 --Hardness 200 --Solids 12000 --Chloramines 6.5 --Sulfate 330 --Conductivity 400 --Organic_carbon 12 --Trihalomethanes 70 --Turbidity 3

The function can also be imported from Python and accepts None for unavailable numeric measurements; the saved pipeline's fitted median imputer handles them. It returns the predicted dataset label, probability for label 1, a plain-language interpretation, and a safety disclaimer.

## Project structure

    water-quality-prediction/
    ├── assets/
    │   └── course-certificate.png
    ├── data/
    │   ├── README.md
    │   └── water_potability.csv
    ├── models/
    │   └── best_model.joblib
    ├── notebooks/
    │   └── Water_Quality_Prediction.ipynb
    ├── outputs/
    │   ├── visualizations/
    │   ├── evaluation_results.json
    │   ├── model_comparison.csv
    │   ├── random_forest_feature_importance.csv
    │   └── sample_prediction.json
    ├── presentation/
    │   └── VOIS_Major_Project_WaterQualityPrediction.pptx
    ├── src/
    │   └── predict.py
    ├── .gitignore
    ├── README.md
    └── requirements.txt

## Limitations

- The dataset has missing values in three measurements and more non-potable than potable labels.
- It contains 3,276 samples; this split and cross-validation do not establish performance on new locations, seasons, treatment systems, sensors, or populations.
- Decision Tree, Random Forest, and Logistic Regression results vary with the sample split and parameter grid.
- Impurity-based feature importance is descriptive, not causal.
- Predicted probabilities and labels are model outputs, not calibrated regulatory determinations or laboratory results.
- Do not use this educational model to certify water safety or replace qualified laboratory testing and applicable standards.

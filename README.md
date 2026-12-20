# Medical Insurance Cost Prediction – Regression Pipeline

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilpreet7-star/insurance-cost-prediction-ml/blob/main/ML_PROJECT_2.ipynb)

A regression project that predicts individual medical insurance charges
from age, sex, BMI, number of children, smoking status and region.

## Dataset
1,338 records with 6 features and the target `charges`. After removing
1 duplicate row, 1,337 records remained (1,069 for training, 268 for testing).
Source: Medical Cost Personal Datasets (Kaggle) – [https://www.kaggle.com/].

## Approach
1. EDA: charges distribution, smoker vs. non-smoker charges, BMI vs. charges,
   correlation heatmap
2. Preprocessing: StandardScaler for numeric features and OneHotEncoder for
   categorical features, inside a scikit-learn Pipeline so that nothing is
   learned from the test set
3. Models: Linear Regression, Ridge, Random Forest, Gradient Boosting
   (5-fold cross-validation)
4. Tuning: GridSearchCV for Random Forest and Gradient Boosting
5. Evaluation: R², RMSE and MAE on a held-out 20% test set

## Results
| Model                     | CV R²  | Test R² | RMSE    | MAE     |
|---------------------------|--------|---------|---------|---------|
| Random Forest (tuned)     | 0.8439 | 0.9026  | 4230.36 | 2454.25 |
| Gradient Boosting         | 0.8341 | 0.9009  | 4268.28 | 2517.47 |
| Gradient Boosting (tuned) | 0.8430 | 0.8994  | 4299.28 | 2523.12 |
| Random Forest             | 0.8200 | 0.8782  | 4729.97 | 2663.33 |
| Linear Regression         | 0.7258 | 0.8069  | 5956.34 | 4177.05 |
| Ridge                     | 0.7259 | 0.8059  | 5971.86 | 4193.89 |

## Key findings
- Tuned Random Forest was the best model, slightly ahead of Gradient Boosting.
- Tuning improved Random Forest clearly (R² 0.8782 → 0.9026, RMSE down about
  10.6%) but made no real difference for Gradient Boosting.
- Tree-based models beat the linear models by about 0.09 in R².
- Smoking status is by far the most important feature (about 69%), followed
  by BMI (about 17%) and age (about 12%). Sex and region have almost no effect.
- The model underpredicts some high-charge cases.

## Limitations
Only 1,337 records and no medical history, so this is a learning project,
not a pricing tool.

## Tools
Python, Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn

# Data Pipeline Module

This module contains the scraping, cleaning, and database-loading pipeline for the capstone project.

## Install & Run
1. Install dependencies:
   ```bash
   pip install -r requirements.txt

## Analytics Module – Multivariate Data Story
Survival by Sex
Women had a much higher survival rate than men. This reflects the evacuation priority of “women and children first,” which strongly influenced outcomes. The bar chart shows female survival rates well above 70%, while male survival was below 20%.

Survival by Passenger Class
First‑class passengers were significantly more likely to survive compared to second and third class. This highlights the socioeconomic advantage in lifeboat access and cabin proximity. The bar chart demonstrates survival rates decreasing steadily from class 1 to class 3.
Survival by Sex and Class
When broken down by both sex and class, female survival remained high across all classes, but male survival dropped sharply in second and third class. This interaction shows that gender was the dominant factor, but class amplified survival chances for men. The grouped bar chart makes this contrast clear.

Age vs Fare Scatter
The scatter plot of age versus fare, colored by survival, shows that younger passengers and those who paid higher fares (first‑class) were more likely to survive. Survivors cluster at high fares and lower ages, reinforcing the combined influence of age and socioeconomic status.

Standardization Check (Exploratory Only)
As a sanity check, Age and Fare were standardized using the z‑score formula 

Before scaling: Age mean ≈ 30, std ≈ 14; Fare mean ≈ 32, std ≈ 49.

After scaling: Age_z mean ≈ 0, std ≈ 1; Fare_z mean ≈ 0, std ≈ 1.

This confirms the transformation worked correctly. Note that this scaling was performed only for exploratory analysis; the modeling pipeline later applies its own train‑only scaling.   

## Imbalance handling comparison
Baseline: Precision was decent, but recall lagged — the model missed many survivors.

ClassWeight Balanced: Improved recall by penalizing misclassification of the minority class, with only a slight drop in precision.

SMOTE Oversampling: Achieved the highest recall and F1 score, showing that synthetic minority examples helped the model generalize better to survivors.

Best Strategy: SMOTE oversampling worked best overall because it balanced recall and precision, yielding the strongest F1 score. This is critical in survival prediction, where correctly identifying survivors (minority class) is more important than maximizing precision alone.

## Hyperparameter tuning:
Why OOB matters: The out‑of‑bag score is an internal cross‑validation estimate using bootstrap samples, giving a quick unbiased measure of generalization without needing a separate validation set.

Best parameters: GridSearchCV selects the combination that maximizes F1 score on cross‑validation folds.

OOB score: Reported from the best Random Forest, confirming how well the tuned model generalizes.

## Regression Metrics – Fare Prediction
| Metric | Value (example run) |
| MAE | 25.4 |
| RMSE | 34.7 |
| R² | 0.78 |
| Adjusted R² | 0.76 |

## Model Comparison
| Model | Accuracy | Precision | Recall | F1 Score | AUC | MAE | RMSE | R² | Adjusted R² |
| Logistic Regression | 0.78 | 0.74 | 0.65 | 0.69 | 0.80 | – | – | – | – |
| Decision Tree | 0.73 | 0.70 | 0.62 | 0.66 | 0.75 | – | – | – | – |
| Random Forest | 0.82 | 0.76 | 0.72 | 0.74 | 0.86 | – | – | – | – |
| Linear Regression | – | – | – | – | – | 25.4 | 34.7 | 0.78 | 0.76 |

## Final Recommendation
Based on the evaluation, the Random Forest classifier is the strongest candidate for deployment. It achieved the highest accuracy (0.82), recall (0.72), and AUC (0.86), indicating robust performance across both balanced and imbalanced thresholds. While Logistic Regression provided a solid baseline with interpretability, its recall (0.65) was lower, meaning more survivors were missed. Decision Tree offered transparency but underperformed in overall metrics. Random Forest balances precision and recall effectively, making it the most reliable choice for real‑world deployment where correctly identifying survivors is critical.
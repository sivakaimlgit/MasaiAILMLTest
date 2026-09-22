import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier
import matplotlib.pyplot as plt
from sklearn.metrics import (
    confusion_matrix, accuracy_score, precision_score,
    recall_score, f1_score, roc_curve, auc
)
from imblearn.over_sampling import SMOTE
import seaborn as sns
from sklearn.model_selection import GridSearchCV
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# Load the offline fallback
df = pd.read_csv("analytics/titanic.csv")

# Target and features
X = df.drop(columns=["survived"])
y = df["survived"]

# Stratified train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y   # ✅ ensures class balance preserved
)

print("Train set size:", X_train.shape[0])
print("Test set size:", X_test.shape[0])
print("Train class distribution:\n", y_train.value_counts(normalize=True))
print("Test class distribution:\n", y_test.value_counts(normalize=True))

# --- Load offline Titanic CSV ---
df = pd.read_csv("analytics/titanic.csv")

# --- Features and target ---
X = df[["pclass", "sex", "age", "sibsp", "parch", "fare", "embarked"]]
y = df["survived"]

# --- Stratified split ---
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# --- Preprocessing choices ---
# Numeric: impute missing with median, then scale
numeric_features = ["age", "fare", "sibsp", "parch", "pclass"]
numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# Categorical: impute missing with most frequent, then one-hot encode
categorical_features = ["sex", "embarked"]
categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# --- ColumnTransformer ---
preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)

# --- Full pipeline with estimator ---
clf = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42))
])

# --- Fit only on training data ---
clf.fit(X_train, y_train)

# --- Transform test data (no refitting) ---
y_pred = clf.predict(X_test)
print("Predictions on test set:", y_pred[:10])

# --- Load offline Titanic CSV ---
df = pd.read_csv("analytics/titanic.csv")

# --- Features and target ---
X = df[["pclass", "sex", "age", "sibsp", "parch", "fare", "embarked"]]
y = df["survived"]

# --- Stratified split ---
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# --- Preprocessing ---
numeric_features = ["age", "fare", "sibsp", "parch", "pclass"]
numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_features = ["sex", "embarked"]
categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)

# --- Classifiers ---
log_reg = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42))
])

decision_tree = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", DecisionTreeClassifier(max_depth=4, random_state=42))
])

random_forest = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(n_estimators=100, random_state=42))
])

# --- Fit models ---
log_reg.fit(X_train, y_train)
decision_tree.fit(X_train, y_train)
random_forest.fit(X_train, y_train)

# --- Evaluate ---
print("Logistic Regression accuracy:", log_reg.score(X_test, y_test))
print("Decision Tree accuracy:", decision_tree.score(X_test, y_test))
print("Random Forest accuracy:", random_forest.score(X_test, y_test))

# --- Render Decision Tree ---
# Extract fitted tree from pipeline
dt_model = decision_tree.named_steps["classifier"]
feature_names = decision_tree.named_steps["preprocessor"].get_feature_names_out()
class_names = ["Not Survived", "Survived"]

plt.figure(figsize=(16,10))
plot_tree(dt_model, feature_names=feature_names, class_names=class_names, filled=True)
plt.title("Decision Tree (max_depth=4)")
plt.savefig("analytics/plots/decision_tree.png")
plt.close()

models = {
    "Logistic Regression": log_reg,
    "Decision Tree": decision_tree,
    "Random Forest": random_forest
}

results = []

plt.figure(figsize=(8,6))

for name, model in models.items():
    # Predictions and probabilities
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:,1]

    # Metrics
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)

    # ROC curve
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, label=f"{name} (AUC={roc_auc:.2f})")

    # Store results
    results.append({
        "Model": name,
        "Confusion Matrix": cm.tolist(),
        "Accuracy": acc,
        "Precision": prec,
        "Recall": rec,
        "F1 Score": f1,
        "AUC": roc_auc
    })

# Plot ROC curves
plt.plot([0,1],[0,1],"k--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curves")
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig("analytics/plots/roc_curves.png")
plt.close()

# Comparison table
results_df = pd.DataFrame(results)
print("\nModel Comparison:\n", results_df)

# --- Export comparison table to CSV ---
results_df.to_csv("analytics/model_comparison.csv", index=False)

print("Comparison table saved to analytics/model_comparison.csv")

print("Class distribution (survived=1, not survived=0):")
print(y.value_counts())
print(y.value_counts(normalize=True))

# (a) Baseline
baseline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(max_iter=1000, random_state=42))
])
baseline.fit(X_train, y_train)
y_pred_base = baseline.predict(X_test)

# (b) Class weight balanced
weighted = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42))
])
weighted.fit(X_train, y_train)
y_pred_weight = weighted.predict(X_test)

# (c) SMOTE oversampling (train only)
X_train_proc = preprocessor.fit_transform(X_train)
X_test_proc = preprocessor.transform(X_test)

smote = SMOTE(random_state=42)
X_train_sm, y_train_sm = smote.fit_resample(X_train_proc, y_train)

smote_model = LogisticRegression(max_iter=1000, random_state=42)
smote_model.fit(X_train_sm, y_train_sm)
y_pred_smote = smote_model.predict(X_test_proc)

# --- Collect metrics ---
def metrics(y_true, y_pred):
    return {
        "Precision": precision_score(y_true, y_pred),
        "Recall": recall_score(y_true, y_pred),
        "F1": f1_score(y_true, y_pred)
    }

results = pd.DataFrame([
    {"Variant":"Baseline", **metrics(y_test, y_pred_base)},
    {"Variant":"ClassWeight Balanced", **metrics(y_test, y_pred_weight)},
    {"Variant":"SMOTE Oversampling", **metrics(y_test, y_pred_smote)}
])

print("\nImbalance Handling Comparison:\n", results)
results.to_csv("analytics/imbalance_comparison.csv", index=False)

variants = {
    "Baseline": y_pred_base,
    "ClassWeight Balanced": y_pred_weight,
    "SMOTE Oversampling": y_pred_smote
}

# Plot confusion matrices side by side
fig, axes = plt.subplots(1, 3, figsize=(15,5))

for ax, (name, preds) in zip(axes, variants.items()):
    cm = confusion_matrix(y_test, preds)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax, cbar=False)
    ax.set_title(name)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")

plt.tight_layout()
plt.savefig("analytics/plots/imbalance_confusion_matrices.png")
plt.close()

# --- Preprocessing already defined as 'preprocessor' ---
# Use the same train/test split (X_train, X_test, y_train, y_test)

# Base RandomForest with oob_score enabled
rf = RandomForestClassifier(
    oob_score=True,
    random_state=42,
    n_jobs=-1
)

# Grid of hyperparameters
param_grid = {
    "n_estimators": [50, 100, 200],
    "max_depth": [None, 5, 10],
    "max_features": ["sqrt", "log2"]
}

# Wrap in pipeline so preprocessing is applied
from sklearn.pipeline import Pipeline

rf_pipe = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", rf)
])

# GridSearchCV
grid_search = GridSearchCV(
    rf_pipe,
    param_grid={"classifier__" + k: v for k, v in param_grid.items()},
    cv=5,
    scoring="f1",
    n_jobs=-1
)

grid_search.fit(X_train, y_train)

print("Best parameters:", grid_search.best_params_)

# Retrieve the fitted RandomForest with OOB score
best_rf = grid_search.best_estimator_.named_steps["classifier"]
print("OOB score:", best_rf.oob_score_)


# Load Titanic dataset
df = pd.read_csv("analytics/titanic.csv")

# Features and target
X = df.drop(columns=["fare"])   # predictors
y = df["fare"]                  # target

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Fit regression
reg = LinearRegression()
reg.fit(X_train, y_train)

# Predictions
y_pred = reg.predict(X_test)

# Metrics
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

# Adjusted R²
n = X_test.shape[0]
p = X_test.shape[1]
adj_r2 = 1 - (1 - r2) * (n - 1) / (n - p - 1)

print(f"MAE: {mae:.2f}")
print(f"RMSE: {rmse:.2f}")
print(f"R²: {r2:.3f}")
print(f"Adjusted R²: {adj_r2:.3f}")

# Residual plot
residuals = y_test - y_pred
plt.figure(figsize=(8,6))
sns.scatterplot(x=y_pred, y=residuals, alpha=0.7)
plt.axhline(0, color="red", linestyle="--")
plt.xlabel("Predicted Fare")
plt.ylabel("Residuals")
plt.title("Residual Plot")
plt.savefig("analytics/plots/fare_residuals.png")
plt.close()


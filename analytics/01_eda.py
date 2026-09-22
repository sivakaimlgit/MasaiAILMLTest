import seaborn as sns
import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression

# Ensure output folder exists
os.makedirs("analytics/plots", exist_ok=True)

# --- Load dataset once ---
df = sns.load_dataset("titanic")

# --- Save offline fallback ---
os.makedirs("analytics", exist_ok=True)
df.to_csv("analytics/titanic.csv", index=False)

# --- Profile the dataset ---
print("DataFrame info:")
print(df.info())

print("\nDataFrame describe:")
print(df.describe(include="all"))

print("\nShape of DataFrame:")
print(df.shape)

# --- Missing value percentages ---
missing_percent = df.isna().mean() * 100
missing_percent = missing_percent[missing_percent > 0]

print("\nPercentage of missing values per column:")
print(missing_percent)

df = pd.read_csv("analytics/titanic.csv")

missing_percent = df.isna().mean() * 100
missing_percent = missing_percent[missing_percent > 0]
print(missing_percent)

# Histogram and boxplot for Age
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
df["age"].dropna().hist(ax=axes[0], bins=30)
axes[0].set_title("Age Histogram")
df.boxplot(column="age", ax=axes[1])
axes[1].set_title("Age Boxplot")
plt.tight_layout()
plt.savefig("analytics/plots/age_plots.png")   # ✅ save instead of show
plt.close()

# Histogram and boxplot for Fare
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
df["fare"].dropna().hist(ax=axes[0], bins=30)
axes[0].set_title("Fare Histogram")
df.boxplot(column="fare", ax=axes[1])
axes[1].set_title("Fare Boxplot")
plt.tight_layout()
plt.savefig("analytics/plots/fare_plots.png")  # ✅ save instead of show
plt.close()

#Outlier Detection (IQR Rule)
def iqr_outliers(series):
    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)
    iqr = q3 - q1
    lower = q1 - 1.5*iqr
    upper = q3 + 1.5*iqr
    outliers = series[(series < lower) | (series > upper)]
    return len(outliers), lower, upper

age_outliers, age_lower, age_upper = iqr_outliers(df["age"].dropna())
fare_outliers, fare_lower, fare_upper = iqr_outliers(df["fare"].dropna())

print(f"Age outliers: {age_outliers} (bounds {age_lower:.2f}, {age_upper:.2f})")
print(f"Fare outliers: {fare_outliers} (bounds {fare_lower:.2f}, {fare_upper:.2f})")

#Fare Distribution Shape
fare_mean = df["fare"].mean()
fare_median = df["fare"].median()
fare_mode = df["fare"].mode()[0]

print(f"Fare mean: {fare_mean:.2f}")
print(f"Fare median: {fare_median:.2f}")
print(f"Fare mode: {fare_mode:.2f}")

df = pd.read_csv("analytics/titanic.csv")

# (a) Survival rate by sex
survival_by_sex = df.groupby("sex")["survived"].mean()
print("\nSurvival rate by sex:\n", survival_by_sex)

# (b) Survival rate by pclass
survival_by_pclass = df.groupby("pclass")["survived"].mean()
print("\nSurvival rate by pclass:\n", survival_by_pclass)

# (c) Survival rate by sex and pclass together
survival_by_sex_pclass = df.groupby(["sex", "pclass"])["survived"].mean()
print("\nSurvival rate by sex and pclass:\n", survival_by_sex_pclass)

numeric_cols = ["survived", "pclass", "age", "sibsp", "parch", "fare"]
corr_matrix = df[numeric_cols].corr()

plt.figure(figsize=(8,6))
sns.heatmap(corr_matrix, annot=True, cmap="coolwarm", center=0)
plt.title("Correlation Matrix (6 numeric features)")
plt.tight_layout()
plt.savefig("analytics/plots/correlation_heatmap.png")
plt.close()

print("\nCorrelation matrix:\n", corr_matrix)

# Flatten matrix, exclude diagonal
mask = ~np.eye(len(corr_matrix), dtype=bool)
corr_pairs = (
    corr_matrix.where(mask)
    .stack()
    .reset_index()
)
corr_pairs.columns = ["feature1", "feature2", "correlation"]
corr_pairs["abs_corr"] = corr_pairs["correlation"].abs()

top2 = corr_pairs.sort_values("abs_corr", ascending=False).head(2)
print("\nTop 2 strongest correlations:\n", top2)

#Multivariate Data Story (4 Charts + Interpretations)
df = pd.read_csv("analytics/titanic.csv")
os.makedirs("analytics/plots", exist_ok=True)

# 1. Survival by Sex (bar plot)
plt.figure(figsize=(6,4))
sns.barplot(x="sex", y="survived", data=df, ci=None)
plt.title("Survival Rate by Sex")
plt.savefig("analytics/plots/survival_by_sex.png")
plt.close()

# 2. Survival by Pclass (bar plot)
plt.figure(figsize=(6,4))
sns.barplot(x="pclass", y="survived", data=df, ci=None)
plt.title("Survival Rate by Passenger Class")
plt.savefig("analytics/plots/survival_by_pclass.png")
plt.close()

# 3. Survival by Sex and Pclass (grouped bar plot)
plt.figure(figsize=(8,5))
sns.barplot(x="pclass", y="survived", hue="sex", data=df, ci=None)
plt.title("Survival Rate by Sex and Class")
plt.savefig("analytics/plots/survival_by_sex_pclass.png")
plt.close()

# 4. Age vs Fare scatter, colored by survival
plt.figure(figsize=(8,6))
sns.scatterplot(x="age", y="fare", hue="survived", data=df, alpha=0.7)
plt.title("Age vs Fare Colored by Survival")
plt.savefig("analytics/plots/age_fare_scatter.png")
plt.close()

#Z‑Score Standardization (EDA Check)
scaler = StandardScaler()
df[["age_z", "fare_z"]] = scaler.fit_transform(df[["age", "fare"]])

# Before/after summary
print("\nOriginal Age/Fare summary:")
print(df[["age","fare"]].agg(["mean","std"]))

print("\nStandardized Age/Fare summary:")
print(df[["age_z","fare_z"]].agg(["mean","std"]))

import pandas as pd
import joblib

# --- Assume you already have your best pipeline fitted ---
# For example, from GridSearchCV:
# best_pipeline = grid_search.best_estimator_

# Save the pipeline to disk
joblib.dump(best_pipeline, "analytics/models/best_pipeline.pkl")
print("Pipeline saved to analytics/models/best_pipeline.pkl")

# --- Reload the pipeline ---
loaded_pipeline = joblib.load("analytics/models/best_pipeline.pkl")

# Test on raw Titanic-like input (no manual preprocessing needed)
sample = pd.DataFrame([{
    "pclass": 3,
    "sex": "male",
    "age": 22,
    "sibsp": 1,
    "parch": 0,
    "fare": 7.25,
    "embarked": "S"
}])

# Predict using the reloaded pipeline
prediction = loaded_pipeline.predict(sample)
print("Prediction for sample passenger:", prediction)

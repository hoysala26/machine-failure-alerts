from pathlib import Path

import joblib
import pandas as pd

model_path = Path(__file__).with_name("machine_failure_model.joblib")
saved_model = joblib.load(model_path)

reading = pd.DataFrame([{
    "Air temperature [K]": 305.0,
    "Process temperature [K]": 315.0,
    "Rotational speed [rpm]": 1350,
    "Torque [Nm]": 55.0,
    "Tool wear [min]": 210,
}])

reading = reading[saved_model["feature_columns"]]

model = saved_model["model"]
threshold = saved_model["threshold"]
failure_score = model.predict_proba(reading)[0, 1]

print(f"Failure score: {failure_score:.2%}")
print(f"Alert threshold: {threshold:.2%}")

if failure_score >= threshold:
    print("Result: Send a maintenance alert")
else:
    print("Result: No alert")
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
data = pd.read_csv("ai4i2020.csv")
failure_counts = data["Machine failure"].value_counts()

print(failure_counts)
total_readings = len(data)
normal_readings = failure_counts[0]
baseline_accuracy = normal_readings / total_readings

print(f"Always predict no failure — accuracy: {baseline_accuracy:.2%}")

feature_columns = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]

X = data[feature_columns]
y = data["Machine failure"]
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y,
)

print("Training readings:", len(X_train))
print("Test readings:", len(X_test))
print("\nTest label counts:")
print(y_test.value_counts())

print("Feature table shape:", X.shape)
print("Number of labels:", len(y))

model = DecisionTreeClassifier(max_depth=3, random_state=42)
model.fit(X_train, y_train)

predictions = model.predict(X_test)
print("First five predictions:", predictions[:5])

caught = ((y_test == 1) & (predictions == 1)).sum()
missed = ((y_test == 1) & (predictions == 0)).sum()
false_alarms = ((y_test == 0) & (predictions == 1)).sum()

recall = caught / (caught + missed)

print("Failures caught:", caught)
print("Failures missed:", missed)
print("False alarms:", false_alarms)
print(f"Recall: {recall:.2%}")

total_alerts = caught + false_alarms
precision = caught / total_alerts
accuracy = (len(y_test) - missed - false_alarms) / len(y_test)

print(f"Precision: {precision:.2%}")
print(f"Accuracy: {accuracy:.2%}")

X_fit, X_val, y_fit, y_val = train_test_split(
    X_train, y_train,
    test_size=0.20,
    random_state=42,
    stratify=y_train,
)

validation_model = DecisionTreeClassifier(max_depth=3, random_state=42)
validation_model.fit(X_fit, y_fit)

failure_scores = validation_model.predict_proba(X_val)[:, 1]

for threshold in [0.50, 0.30, 0.20, 0.10]:
    alerts = failure_scores >= threshold
    caught = ((y_val == 1) & alerts).sum()
    false_alarms = ((y_val == 0) & alerts).sum()

    print(f"Threshold {threshold:.2f} | Caught: {caught} | False alarms: {false_alarms}")

    new_alerts = (failure_scores >= 0.10) & (failure_scores < 0.50)
print("Readings that became alerts:", new_alerts.sum())

forest = RandomForestClassifier(n_estimators=100, random_state=42)
forest.fit(X_fit, y_fit)

forest_scores = forest.predict_proba(X_val)[:, 1]

for threshold in [0.50, 0.20, 0.10]:
    alerts = forest_scores >= threshold
    caught = ((y_val == 1) & alerts).sum()
    false_alarms = ((y_val == 0) & alerts).sum()

    print(
        f"Forest {threshold:.2f} | Caught: {caught} | "
        f"False alarms: {false_alarms}"
    )

    chosen_threshold = 0.20
test_scores = forest.predict_proba(X_test)[:, 1]
test_alerts = test_scores >= chosen_threshold

test_caught = ((y_test == 1) & test_alerts).sum()
test_missed = (y_test == 1).sum() - test_caught
test_false_alarms = ((y_test == 0) & test_alerts).sum()

test_recall = test_caught / (test_caught + test_missed)
total_test_alerts = test_caught + test_false_alarms

print("\nRandom Forest test results at threshold 0.20")
print("Failures caught:", test_caught)
print("Failures missed:", test_missed)
print("False alarms:", test_false_alarms)
print(f"Recall: {test_recall:.2%}")

if total_test_alerts:
    test_precision = test_caught / total_test_alerts
    print(f"Precision: {test_precision:.2%}")
else:
    print("Precision: undefined because no alerts were sent")

saved_model = {
    "model": forest,
    "threshold": chosen_threshold,
    "feature_columns": feature_columns,
}

joblib.dump(saved_model, "machine_failure_model.joblib")
print("Saved machine_failure_model.joblib")
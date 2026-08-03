# ==========================================
# FINAL STABLE TRAIN MODEL
# ==========================================

import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import accuracy_score, mean_squared_error
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor


# ==========================================
# 1️⃣ LOAD DATA
# ==========================================
data = pd.read_csv("training_data_utf8.csv")

print("Dataset Loaded Successfully")


# ==========================================
# 2️⃣ REMOVE ID COLUMN IF EXISTS
# ==========================================
if "Student_ID" in data.columns:
    data = data.drop("Student_ID", axis=1)


# ==========================================
# 3️⃣ CREATE TARGETS
# ==========================================
data["Average_Score"] = (
    data["Exam_Score"] +
    data["Assignment_Score"] +
    data["Quiz_Score"]
) / 3


def classify(score):
    if score < 50:
        return "Low"
    elif score < 75:
        return "Medium"
    else:
        return "High"


data["Performance_Level"] = data["Average_Score"].apply(classify)


# ==========================================
# 4️⃣ HANDLE MISSING VALUES
# ==========================================
data = data.dropna()


# ==========================================
# 5️⃣ FEATURES & TARGETS
# ==========================================
X = data.drop(["Average_Score", "Performance_Level"], axis=1)

# One-hot encoding if any categorical columns exist
X = pd.get_dummies(X, drop_first=True)

y_class = data["Performance_Level"]
y_reg = data["Average_Score"]


# Save feature column names
feature_columns = X.columns


# ==========================================
# 6️⃣ TRAIN TEST SPLIT
# ==========================================
X_train, X_test, y_class_train, y_class_test, y_reg_train, y_reg_test = train_test_split(
    X, y_class, y_reg,
    test_size=0.2,
    random_state=42
)


# ==========================================
# 7️⃣ SCALING (IMPORTANT FIX)
# ==========================================
scaler = MinMaxScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Convert back to DataFrame to keep column names
X_train_scaled = pd.DataFrame(X_train_scaled, columns=feature_columns)
X_test_scaled = pd.DataFrame(X_test_scaled, columns=feature_columns)


# ==========================================
# 8️⃣ TRAIN MODELS
# ==========================================
clf = RandomForestClassifier(n_estimators=200, random_state=42)
reg = RandomForestRegressor(n_estimators=200, random_state=42)

clf.fit(X_train_scaled, y_class_train)
reg.fit(X_train_scaled, y_reg_train)

print("Models Trained Successfully")


# ==========================================
# 9️⃣ EVALUATION
# ==========================================
class_preds = clf.predict(X_test_scaled)
reg_preds = reg.predict(X_test_scaled)

accuracy = accuracy_score(y_class_test, class_preds)
rmse = np.sqrt(mean_squared_error(y_reg_test, reg_preds))
hit_rate = np.mean(np.abs(reg_preds - y_reg_test) <= 5)

print("\n===== MODEL PERFORMANCE =====")
print("Accuracy:", round(accuracy * 100, 2), "%")
print("RMSE:", round(rmse, 2))
print("Hit Rate (±5 Marks):", round(hit_rate * 100, 2), "%")


# ==========================================
# 🔟 SAVE MODELS
# ==========================================
joblib.dump(clf, "classifier_model.pkl")
joblib.dump(reg, "regressor_model.pkl")
joblib.dump(scaler, "scaler.pkl")
joblib.dump(feature_columns, "feature_columns.pkl")

print("\nModels Saved Successfully ✅")

# ================= IMPORTS =================
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

RANDOM_STATE = 42

# ================= LOAD DATA =================
df = pd.read_csv("/content/realistic_resume_dataset_3000.csv")

# ================= PREPROCESSING =================

# Create Skill Count
df["Skill Count"] = df["Skills"].apply(lambda x: len(x.split(",")) if isinstance(x,str) and x!="none" else 0)

# Columns to encode
cat_cols = [
    "Education Level",
    "Job Type",
    "Primary Skill",
    "Internship Experience",
    "Previous Job Title"
]

# Apply Label Encoding
encoders = {}
for col in cat_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col].astype(str))
    encoders[col] = le

# Numerical columns
num_cols = [
    "Experience (Years)",
    "Project Count",
    "Project Complexity",
    "CGPA",
    "Certifications Count",
    "Skill Match Score",
    "Role Match Score",
    "LinkedIn Score",
    "Years Since Graduation",
    "Skill Count"
]

# Scale numerical features
scaler = StandardScaler()
df[num_cols] = scaler.fit_transform(df[num_cols])

# Encode target
target_le = LabelEncoder()
df["Final Decision"] = target_le.fit_transform(df["Final Decision"])

# Drop Skills and Name for training
df = df.drop(columns=["Skills", "Name"])

# ================= TRAIN/TEST SPLIT =================
X = df.drop(columns=["Final Decision"])
y = df["Final Decision"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
)

# ================= FAST RANDOM FOREST TUNING =================
param_grid = {
    "n_estimators": [150],
    "max_depth": [8, 10],
    "min_samples_leaf": [2, 4],
    "max_features": ["sqrt"]
}

cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)

rf = RandomForestClassifier(class_weight="balanced", random_state=RANDOM_STATE)

gs = GridSearchCV(rf, param_grid, cv=cv, scoring="accuracy", n_jobs=-1)
gs.fit(X_train, y_train)

best = gs.best_estimator_

# ================= FEATURE IMPORTANCE =================
importances = pd.Series(best.feature_importances_, index=X.columns).sort_values(ascending=False)
top_feats = list(importances.head(10).index)

# Retrain with top features only
rf2 = RandomForestClassifier(
    n_estimators=150,
    max_depth=gs.best_params_["max_depth"],
    min_samples_leaf=gs.best_params_["min_samples_leaf"],
    max_features="sqrt",
    class_weight="balanced",
    random_state=RANDOM_STATE,
    n_jobs=-1
)

rf2.fit(X_train[top_feats], y_train)

train_pred2 = rf2.predict(X_train[top_feats])
test_pred2  = rf2.predict(X_test[top_feats])

print("\n=== FINAL MODEL (TOP FEATURES) ===")
print("TRAIN ACCURACY:", round(accuracy_score(y_train, train_pred2),4))
print("TEST ACCURACY :", round(accuracy_score(y_test, test_pred2),4))
print("\nFinal Confusion Matrix:\n", confusion_matrix(y_test, test_pred2))
print("\nFinal Report:\n", classification_report(y_test, test_pred2))

# ================= CLEAN FINAL OUTPUT =================

df_raw = pd.read_csv("/content/realistic_resume_dataset_3000.csv")

test_results = pd.DataFrame(index=X_test.index)
test_results["Actual"] = target_le.inverse_transform(y_test)
test_results["Predicted"] = target_le.inverse_transform(test_pred2)

# Short reason logic
def short_reason(idx):
    r = df_raw.loc[idx]
    if r["Skill Match Score"] > 75:
        return "High Skill Match"
    if r["Role Match Score"] > 75:
        return "High Role Match"
    if r["Experience (Years)"] > 5:
        return "Experienced"
    if r["CGPA"] > 8.0:
        return "High CGPA"
    return "Low Fit"

# Add readable columns
test_results["Resume_ID"] = test_results.index
test_results["Job Role"] = test_results.index.map(lambda i: df_raw.loc[i]["Previous Job Title"])
test_results["Experience (Years)"] = test_results.index.map(lambda i: df_raw.loc[i]["Experience (Years)"])
test_results["Primary Skills"] = test_results.index.map(lambda i: df_raw.loc[i]["Primary Skill"])
test_results["Skills"] = test_results.index.map(lambda i: df_raw.loc[i]["Skills"])
test_results["Project Count"] = test_results.index.map(lambda i: df_raw.loc[i]["Project Count"])
test_results["Internship Experience"] = test_results.index.map(lambda i: df_raw.loc[i]["Internship Experience"])
test_results["Skill Match Score"] = test_results.index.map(lambda i: df_raw.loc[i]["Skill Match Score"])
test_results["Role Match Score"] = test_results.index.map(lambda i: df_raw.loc[i]["Role Match Score"])
test_results["Reason"] = test_results.index.map(short_reason)

# Final column order
final_cols = [
    "Resume_ID",
    "Job Role",
    "Experience (Years)",
    "Primary Skills",
    "Skills",
    "Project Count",
    "Internship Experience",
    "Skill Match Score",
    "Role Match Score",
    "Reason",
    "Predicted",
    "Actual"
]

final_output = test_results[final_cols]

# ================= SAVE CSV =================
final_output.to_csv("final_predictions_output.csv", index=False)
print("\nSaved file: final_predictions_output.csv")

# ---------------- SHORTLISTED ----------------
print("\n--- TOP 20 SHORTLISTED (Clean Table) ---")
print(
    test_results[test_results["Predicted"]=="Hire"]
        .head(20)[final_cols]
        .to_string(index=False)
)

# ---------------- REJECTED ----------------
print("\n--- TOP 20 REJECTED (Clean Table) ---")
print(
    test_results[test_results["Predicted"]=="Reject"]
        .head(20)[final_cols]
        .to_string(index=False)
)
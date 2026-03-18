import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import os


csv_path = "creditcard.csv"

if not os.path.exists(csv_path):
    print("creditcard.csv not found!")
    print("Download it from: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud")
    exit()

print("loading data...")
df = pd.read_csv(csv_path)

print(f"dataset shape: {df.shape}")
print(f"columns: {df.columns.tolist()}")
print(f"\nclass distribution:")
print(df["Class"].value_counts())
print(f"\nfraud percentage: {df['Class'].mean() * 100:.3f}%")


print("\nfirst few rows:")
print(df.head(3))

print("\nany missing values?")
print(df.isnull().sum().sum())



scaler = StandardScaler()
df["Amount_scaled"] = scaler.fit_transform(df[["Amount"]])
df["Time_scaled"] = scaler.fit_transform(df[["Time"]])

df = df.drop(columns=["Amount", "Time"])


X = df.drop(columns=["Class"])
y = df["Class"]

print(f"\nfeature count: {X.shape[1]}")


X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print(f"\ntrain size: {X_train.shape}")
print(f"test size: {X_test.shape}")
print(f"fraud in train: {y_train.sum()} out of {len(y_train)}")
print(f"fraud in test: {y_test.sum()} out of {len(y_test)}")


print("\n--- METHOD 1: Isolation Forest ---")

iso_forest = IsolationForest(
    n_estimators=100,
    contamination=0.002, 
    random_state=42,
    n_jobs=-1
)


iso_forest.fit(X_train)

iso_preds_raw = iso_forest.predict(X_test)

iso_preds = np.where(iso_preds_raw == -1, 1, 0)

print(f"\nIsolation Forest flagged {iso_preds.sum()} transactions as fraud")
print(f"Actual fraud in test: {y_test.sum()}")

print("\nconfusion matrix:")
print(confusion_matrix(y_test, iso_preds))

print("\nclassification report:")
print(classification_report(y_test, iso_preds, target_names=["normal", "fraud"]))

print("\n using Logistic Regression (supervised baseline)")

lr = LogisticRegression(
    class_weight="balanced",
    max_iter=1000,
    random_state=42
)

lr.fit(X_train, y_train)

lr_preds = lr.predict(X_test)
lr_proba = lr.predict_proba(X_test)[:, 1]

print("\nconfusion matrix:")
cm = confusion_matrix(y_test, lr_preds)
print(cm)

tn, fp, fn, tp = cm.ravel()
print(f"\nTrue Positives (fraud caught): {tp}")
print(f"False Positives (false alarms): {fp}")
print(f"False Negatives (missed fraud): {fn}")
print(f"True Negatives (correctly cleared): {tn}")

print("\nclassification report:")
print(classification_report(y_test, lr_preds, target_names=["normal", "fraud"]))

auc = roc_auc_score(y_test, lr_proba)
print(f"AUC-ROC: {auc:.4f}")

accuracy_always_normal = (y_test == 0).mean()
print(f"\nif we just predicted everything as normal:")
print(f"accuracy would be: {accuracy_always_normal:.4f}")
print(f"but we'd catch 0 fraud cases")
print(f"this is why accuracy is useless for imbalanced data")


# comparing both methos
print("\n--- COMPARISON ---")
print(f"{'method':<30} {'recall (fraud)':<20} {'precision (fraud)':<20} {'AUC'}")
print("-" * 75)

from sklearn.metrics import recall_score, precision_score

iso_recall = recall_score(y_test, iso_preds)
iso_precision = precision_score(y_test, iso_preds, zero_division=0)
iso_auc = roc_auc_score(y_test, -iso_forest.score_samples(X_test))

lr_recall = recall_score(y_test, lr_preds)
lr_precision = precision_score(y_test, lr_preds, zero_division=0)

print(f"{'Isolation Forest (unsupervised)':<30} {iso_recall:<20.4f} {iso_precision:<20.4f} {iso_auc:.4f}")
print(f"{'Logistic Regression (supervised)':<30} {lr_recall:<20.4f} {lr_precision:<20.4f} {auc:.4f}")

print("\nkey takeaway:")
print("isolation forest needs no labels - useful when you don't have labeled fraud data")
print("logistic regression is stronger when you have labels but needs class_weight='balanced'")
print("in fraud detection, recall matters most - missing fraud is expensive")

print("\n--- looking at fraud cases in detail ---")
test_results = X_test.copy()
test_results["actual"] = y_test.values
test_results["lr_predicted"] = lr_preds
test_results["lr_probability"] = lr_proba

fraud_cases = test_results[test_results["actual"] == 1]
caught = fraud_cases[fraud_cases["lr_predicted"] == 1]
missed = fraud_cases[fraud_cases["lr_predicted"] == 0]

print(f"total fraud in test: {len(fraud_cases)}")
print(f"fraud we caught: {len(caught)}")
print(f"fraud we missed: {len(missed)}")

if len(missed) > 0:
    print(f"\nmissed fraud - average probability scores:")
    print(f"mean fraud probability for missed cases: {missed['lr_probability'].mean():.4f}")
    print("these cases looked 'normal' to the model")
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score


df_cleaned = pd.read_csv("cleaned_loan_data.csv")


X = df_cleaned.drop(columns=['Default', 'LoanID', 'Education'], errors='ignore')
y = df_cleaned['Default']


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)


rf_model = RandomForestClassifier( n_estimators=100,  max_depth=12,  class_weight='balanced',random_state=42, n_jobs=-1
)
rf_model.fit(X_train, y_train)
y_pred = rf_model.predict(X_test)
y_prob = rf_model.predict_proba(X_test)[:, 1]

print("RANDOM FOREST EVALUATION:")
print(classification_report(y_test, y_pred))
print(f"ROC-AUC Score: {roc_auc_score(y_test, y_prob):.4f}\n")


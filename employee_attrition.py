
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


df = pd.read_csv("major project csv file ,exl (1).csv")

print("Dataset Loaded Successfully")
print("Dataset Shape:", df.shape)
print(df.head())


df['Attrition'] = df['Attrition'].map({'Yes':1, 'No':0})


drop_cols = ['EmployeeCount','EmployeeNumber','Over18','StandardHours']
df.drop(columns=[col for col in drop_cols if col in df.columns], inplace=True)

df.fillna(df.median(numeric_only=True), inplace=True)

print("\nData Cleaning Completed")



plt.figure(figsize=(6,4))
sns.countplot(x='Attrition', data=df)
plt.title("Employee Attrition Distribution")
plt.show()


plt.figure(figsize=(6,4))
sns.histplot(df['Age'], bins=20, kde=True)
plt.title("Employee Age Distribution")
plt.show()


plt.figure(figsize=(6,4))
sns.histplot(df['MonthlyIncome'], bins=20, kde=True)
plt.title("Monthly Income Distribution")
plt.show()


if 'Department' in df.columns:
    plt.figure(figsize=(6,4))
    sns.countplot(x='Department', hue='Attrition', data=df)
    plt.title("Department-wise Attrition")
    plt.xticks(rotation=30)
    plt.show()



plt.figure(figsize=(12,8))
sns.heatmap(df.corr(numeric_only=True), cmap='coolwarm')
plt.title("Correlation Heatmap")
plt.show()


df = pd.get_dummies(df, drop_first=True)

print("\nCategorical Columns Converted to Numeric")


X = df.drop('Attrition', axis=1)
y = df['Attrition']



X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)



log_model = LogisticRegression(max_iter=5000)

log_model.fit(X_train, y_train)

y_pred_log = log_model.predict(X_test)

print("\n===== LOGISTIC REGRESSION RESULTS =====")

print("Accuracy:", accuracy_score(y_test, y_pred_log))

print("\nConfusion Matrix:")
cm_log = confusion_matrix(y_test, y_pred_log)
print(cm_log)

print("\nClassification Report:")
print(classification_report(y_test, y_pred_log))

# Confusion Matrix Graph - Logistic Regression
plt.figure(figsize=(6,4))
sns.heatmap(cm_log, annot=True, fmt='d', cmap='Blues',
            xticklabels=['No Attrition','Attrition'],
            yticklabels=['No Attrition','Attrition'])
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.title("Confusion Matrix - Logistic Regression")
plt.show()



rf_model = RandomForestClassifier(
    n_estimators=200,
    random_state=42
)

rf_model.fit(X_train, y_train)

y_pred_rf = rf_model.predict(X_test)

print("\n===== RANDOM FOREST RESULTS =====")

print("Accuracy:", accuracy_score(y_test, y_pred_rf))

print("\nConfusion Matrix:")
cm_rf = confusion_matrix(y_test, y_pred_rf)
print(cm_rf)

print("\nClassification Report:")
print(classification_report(y_test, y_pred_rf))

# Confusion Matrix Graph - Random Forest
plt.figure(figsize=(6,4))
sns.heatmap(cm_rf, annot=True, fmt='d', cmap='Greens',
            xticklabels=['No Attrition','Attrition'],
            yticklabels=['No Attrition','Attrition'])
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.title("Confusion Matrix - Random Forest")
plt.show()



importances = rf_model.feature_importances_

feature_importance = pd.DataFrame({
    'Feature': X.columns,
    'Importance': importances
}).sort_values(by='Importance', ascending=False)

print("\nTop 10 Important Features Affecting Attrition")
print(feature_importance.head(10))


plt.figure(figsize=(8,6))
sns.barplot(
    x='Importance',
    y='Feature',
    data=feature_importance.head(10)
)
plt.title("Top 10 Features Influencing Attrition")
plt.show()



print("\n=======================================")
print("HR ANALYTICS PROJECT COMPLETED")
print("Employee Attrition Prediction Done")
print("=======================================")
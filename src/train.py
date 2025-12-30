import pandas as pd
import mlflow
import mlflow.sklearn
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

#load dataset
data = pd.read_csv("data/student.csv")

#Split features and label
X = data.drop("pass",axis = 1)
y = data["pass"]

#Train-test-split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.2, random_state = 42)

'''#Model 1: Logistic Regression
lr = LogisticRegression()
lr.fit(X_train, y_train)
lr_preds = lr.predict(X_test)
lr_accuracy = accuracy_score(y_test, lr_preds)

#Model 2: Random Forest
rf = RandomForestClassifier(random_state = 42)
rf.fit(X_train, y_train)
rf_preds = rf.predict(X_test)
rf_accuracy = accuracy_score(y_test, rf_preds)

#Print results
print("Logistic Regression Accuracy: ", lr_accuracy)
print("Random Forest Accuracy: ", rf_accuracy)'''

# ---------- Logistic Regression Experiment ----------
with mlflow.start_run(run_name = "Logistic_Regression"):
    lr = LogisticRegression()
    lr.fit(X_train, y_train)
    lr_preds = lr.predict(X_test)
    lr_accuracy = accuracy_score(y_test, lr_preds)

    mlflow.log_param("model","Logistic Regression")
    mlflow.log_metric("accuracy", lr_accuracy)
    mlflow.sklearn.log_model(lr, "model")

# --------- Random Forest Experiment ------------
with mlflow.start_run(run_name = "Random Forest"):
    rf = RandomForestClassifier(random_state = 42)
    rf.fit(X_train, y_train)
    rf_preds = rf.predict(X_test)
    rf_accuracy = accuracy_score(y_test, rf_preds)

    mlflow.log_param("model", "Random Forest")
    mlflow.log_metric("accuracy", rf_accuracy)
    mlflow.sklearn.log_model(rf, "model")

print("Training started...")
print(f"Logistic Regression Accuracy: {lr_accuracy}")
print(f"Random Forest Accuracy: {rf_accuracy}")
print("Training completed.")

print("Experiments Logged in MLflow")
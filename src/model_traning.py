'''Importing library'''

import pandas as pd

# model 
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

# Evaluation
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)


from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# MLflow
import mlflow
import mlflow.sklearn


'''Load split data'''


X_train = pd.read_csv("/Users/siddharthaganguli/Desktop/Habit-tracker-main/data/splits/X_train.csv")
X_test = pd.read_csv("/Users/siddharthaganguli/Desktop/Habit-tracker-main/data/splits/X_test.csv")

y_train = pd.read_csv("/Users/siddharthaganguli/Desktop/Habit-tracker-main/data/splits/y_train.csv")["skip_habit_tomorrow"]
y_test = pd.read_csv("/Users/siddharthaganguli/Desktop/Habit-tracker-main/data/splits/y_test.csv")["skip_habit_tomorrow"]

print("Shape of Data")
print("X_train shape:", X_train.shape)
print("X_test shape:", X_test.shape)


# ml flow setup

mlflow.set_experiment("Habit_Failure_Prediction")

with mlflow.start_run(run_name="Logistic_Regression"):

    log_reg_pipeline = Pipeline(
    steps=[
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=1000))
    ]
)
    
    log_reg_pipeline.fit(X_train, y_train)

    y_pred = log_reg_pipeline.predict(X_test)


    # evaluation matrixes
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    mlflow.log_param("model_type", "LogisticRegression")
    mlflow.log_metric("accuracy", accuracy)
    mlflow.log_metric("precision", precision)
    mlflow.log_metric("recall", recall)
    mlflow.log_metric("f1_score", f1)

    mlflow.sklearn.log_model(log_reg_pipeline, "logistic_regression_model")



with mlflow.start_run(run_name="Random_Forest"):

    rf_model = RandomForestClassifier(
    n_estimators=200,
    max_depth=None,
    random_state=42,
    n_jobs=-1
)
    rf_model.fit(X_train, y_train)

    y_pred = rf_model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    mlflow.log_param("model_type", "RandomForest")
    mlflow.log_param("n_estimators", 200)
    mlflow.log_param("max_depth", "None")

    mlflow.log_metric("accuracy", accuracy)
    mlflow.log_metric("precision", precision)
    mlflow.log_metric("recall", recall)
    mlflow.log_metric("f1_score", f1)

    mlflow.sklearn.log_model(
        rf_model,
        artifact_path="random_forest_model"
    )



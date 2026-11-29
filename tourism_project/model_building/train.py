import os
import pandas as pd
import joblib
import mlflow
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import make_column_transformer
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import classification_report
import xgboost as xgb

# Connect to the MLflow server started by the GitHub Actions workflow
mlflow.set_tracking_uri("http://127.0.0.1:5000")
mlflow.set_experiment("Tourism_MLOps_experiment")

# Load train and test splits downloaded from the workflow artifact
Xtrain = pd.read_csv("Xtrain.csv")
Xtest = pd.read_csv("Xtest.csv")
ytrain = pd.read_csv("ytrain.csv").values.ravel()
ytest = pd.read_csv("ytest.csv").values.ravel()
print("Train and test splits loaded from artifact.")

# Define numerical and categorical features
numeric_features = [
    "Age", "CityTier", "DurationOfPitch", "NumberOfPersonVisiting",
    "NumberOfFollowups", "PreferredPropertyStar", "NumberOfTrips",
    "Passport", "PitchSatisfactionScore", "OwnCar",
    "NumberOfChildrenVisiting", "MonthlyIncome",
]

categorical_features = [
    "TypeofContact", "Occupation", "Gender",
    "ProductPitched", "MaritalStatus", "Designation",
]

# Handle class imbalance
class_weight = (ytrain == 0).sum() / (ytrain == 1).sum()

# Preprocessing pipeline
preprocessor = make_column_transformer(
    (StandardScaler(), numeric_features),
    (OneHotEncoder(handle_unknown="ignore"), categorical_features),
)

# Define XGBoost classifier
xgb_model = xgb.XGBClassifier(
    scale_pos_weight=class_weight,
    random_state=42,
    eval_metric="logloss",
)

# Define hyperparameter grid
param_grid = {
    "xgbclassifier__n_estimators": [100, 150],
    "xgbclassifier__max_depth": [3, 5, 7],
    "xgbclassifier__learning_rate": [0.05, 0.1],
    "xgbclassifier__colsample_bytree": [0.7, 0.8],
}

model_pipeline = make_pipeline(preprocessor, xgb_model)

with mlflow.start_run(run_name="XGBoost_Tuning_Prod"):
    grid_search = GridSearchCV(
        model_pipeline,
        param_grid,
        cv=5,
        scoring="f1",
        n_jobs=-1,
    )
    grid_search.fit(Xtrain, ytrain)

    # Log each parameter combination as a nested run
    results = grid_search.cv_results_
    for i in range(len(results["params"])):
        with mlflow.start_run(run_name=f"trial_{i+1}", nested=True):
            mlflow.log_params(results["params"][i])
            mlflow.log_metric("mean_cv_f1", results["mean_test_score"][i])
            mlflow.log_metric("std_cv_f1", results["std_test_score"][i])

    # Log best parameters and evaluate best model
    best_model = grid_search.best_estimator_
    mlflow.log_params(grid_search.best_params_)
    mlflow.log_metric("best_cv_f1", grid_search.best_score_)

    y_pred_train = best_model.predict(Xtrain)
    y_pred_test = best_model.predict(Xtest)

    train_report = classification_report(ytrain, y_pred_train, output_dict=True)
    test_report = classification_report(ytest, y_pred_test, output_dict=True)

    mlflow.log_metrics({
        "train_accuracy": train_report["accuracy"],
        "train_f1_class1": train_report["1"]["f1-score"],
        "test_accuracy": test_report["accuracy"],
        "test_precision_class1": test_report["1"]["precision"],
        "test_recall_class1": test_report["1"]["recall"],
        "test_f1_class1": test_report["1"]["f1-score"],
    })

    print("\nBest Parameters:", grid_search.best_params_)
    print("\nTrain Classification Report:")
    print(classification_report(ytrain, y_pred_train))
    print("\nTest Classification Report:")
    print(classification_report(ytest, y_pred_test))

    # Save the best model into tourism_project/deployment/ for git commit & push
    os.makedirs("tourism_project/deployment", exist_ok=True)
    model_path = "tourism_project/deployment/best_tourism_model_v1.joblib"
    joblib.dump(best_model, model_path)
    mlflow.log_artifact(model_path, artifact_path="model")
    print(f"Best model saved to {model_path}")

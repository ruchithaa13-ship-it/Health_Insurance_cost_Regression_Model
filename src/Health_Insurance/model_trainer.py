import os
import joblib
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    mean_absolute_percentage_error
)
from sklearn.pipeline import Pipeline

from src.data_preprocessing import create_preprocessor
from src.logger import logger


def train_model(X, y):
    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42
    )

    # Create preprocessing pipeline
    preprocessor = create_preprocessor(X_train)

    # Create complete model pipeline
    model = Pipeline([
        ("preprocessor", preprocessor),
        ("regressor", LinearRegression())
    ])

    # Train model
    model.fit(X_train, y_train)

    logger.info("Model training completed")

    # Predict
    y_pred = model.predict(X_test)

    # Evaluation
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)

    print("\nMODEL EVALUATION")
    print("-------------------------")
    print("MAE:", mae)
    print("MSE:", mse)
    print("RMSE:", rmse)
    print("R2 Score:", r2)

    if (y_test != 0).all():
        mape = mean_absolute_percentage_error(
            y_test, y_pred
        ) * 100
        print("MAPE:", mape, "%")

    # Save model
    os.makedirs("artifacts", exist_ok=True)

    joblib.dump(
        model,
        "artifacts/health_insurance_model.joblib"
    )

    logger.info("Model saved successfully")

    return model, X_test, y_test, y_pred
# ============================================================
# HEALTH INSURANCE COST PREDICTION
# TRAINING PIPELINE
# ============================================================

import os
import logging
import time
import warnings

import joblib
import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    mean_absolute_percentage_error
)


warnings.filterwarnings("ignore")


# ============================================================
# 1. PROJECT PATH
# ============================================================

PROJECT_ROOT = os.path.dirname(
    os.path.abspath(__file__)
)


# ============================================================
# 2. FOLDER PATHS
# ============================================================

MODEL_DIR = os.path.join(
    PROJECT_ROOT,
    "artifacts",
    "models"
)

VISUAL_DIR = os.path.join(
    PROJECT_ROOT,
    "artifacts",
    "visuals"
)

LOG_DIR = os.path.join(
    PROJECT_ROOT,
    "logs"
)


# Create folders if they don't exist
os.makedirs(
    MODEL_DIR,
    exist_ok=True
)

os.makedirs(
    VISUAL_DIR,
    exist_ok=True
)

os.makedirs(
    LOG_DIR,
    exist_ok=True
)


# ============================================================
# 3. DATASET PATH
# ============================================================

# ------------------------------------------------------------
# IMPORTANT:
# Put your actual CSV filename here.
# ------------------------------------------------------------

# ============================================================
# DATASET PATH
# ============================================================

DATA_PATH = os.path.join(
    PROJECT_ROOT,
    "artifacts",
    "data",
    "raw",
    "health_insurance_cost_raw.csv"
)

# Check whether dataset exists
if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(
        f"\nDataset file was not found:\n{DATA_PATH}"
    )

print("\nDataset found at:")
print(DATA_PATH)


# ============================================================
# 4. TARGET AND DROP COLUMNS
# ============================================================

TARGET_COLUMN = "Annual_Insurance_Cost"


DROP_COLUMNS = [
    "Customer_ID",
    "Customer_Reference_Code"
]


# ============================================================
# 5. MODEL PATH
# ============================================================

MODEL_PATH = os.path.join(
    MODEL_DIR,
    "health_insurance_cost_regression_model.joblib"
)


# ============================================================
# 6. LOGGER
# ============================================================

LOG_FILE = os.path.join(
    LOG_DIR,
    "health_insurance_model.log"
)

logging.Formatter.converter = time.localtime

logging.basicConfig(
    filename=LOG_FILE,
    level=logging.INFO,
    format=(
        "%(asctime)s - "
        "%(levelname)s - "
        "%(message)s"
    )
)

logger = logging.getLogger(
    "HealthInsurancePipeline"
)


# ============================================================
# 7. LOAD DATA
# ============================================================

def load_data():

    logger.info(
        f"Loading dataset from: {DATA_PATH}"
    )

    df = pd.read_csv(
        DATA_PATH
    )

    print("\n==========================================")
    print("DATASET LOADED")
    print("==========================================")

    print(
        "Dataset Shape:",
        df.shape
    )

    print("\nColumns:")

    print(
        df.columns.tolist()
    )

    logger.info(
        f"Dataset shape: {df.shape}"
    )

    return df


# ============================================================
# 8. CLEAN DATA
# ============================================================

def clean_data(df):

    logger.info(
        "Starting data cleaning"
    )

    # --------------------------------------------------------
    # Remove duplicates
    # --------------------------------------------------------

    initial_rows = len(df)

    df = df.drop_duplicates()

    removed_rows = (
        initial_rows - len(df)
    )

    print(
        f"\nDuplicate rows removed: "
        f"{removed_rows}"
    )

    logger.info(
        f"Duplicate rows removed: "
        f"{removed_rows}"
    )

    # --------------------------------------------------------
    # Handle missing values
    # --------------------------------------------------------

    for column in df.columns:

        if pd.api.types.is_numeric_dtype(
            df[column]
        ):

            median_value = (
                df[column].median()
            )

            df[column] = (
                df[column].fillna(
                    median_value
                )
            )

        else:

            mode_value = (
                df[column].mode()
            )

            if not mode_value.empty:

                df[column] = (
                    df[column].fillna(
                        mode_value.iloc[0]
                    )
                )

            else:

                df[column] = (
                    df[column].fillna(
                        "Missing"
                    )
                )

    print(
        "Missing values handled."
    )

    logger.info(
        "Missing values handled"
    )

    return df


# ============================================================
# 9. EDA - NUMERICAL VARIABLES
# ============================================================

def plot_numerical_distributions(df):

    logger.info(
        "Creating numerical distribution plots"
    )

    numeric_df = df.select_dtypes(
        include=["int64", "float64"]
    )

    numeric_columns = [
        column
        for column in numeric_df.columns
        if "id" not in column.lower()
    ]

    if len(numeric_columns) == 0:

        return

    numeric_df[
        numeric_columns
    ].hist(
        figsize=(15, 12),
        bins=30,
        edgecolor="black"
    )

    plt.suptitle(
        "Health Insurance - Numerical Distributions",
        fontsize=15,
        fontweight="bold"
    )

    plt.tight_layout()

    save_path = os.path.join(
        VISUAL_DIR,
        "numerical_distributions.png"
    )

    plt.savefig(
        save_path,
        bbox_inches="tight"
    )

    plt.close("all")

    print(
        f"Saved: {save_path}"
    )


# ============================================================
# 10. EDA - CATEGORICAL VARIABLES
# ============================================================

def plot_categorical_distributions(df):

    logger.info(
        "Creating categorical distribution plots"
    )

    categorical_df = df.select_dtypes(
        include=["object", "category"]
    )

    categorical_columns = [
        column
        for column in categorical_df.columns
        if "id" not in column.lower()
    ]

    if len(categorical_columns) == 0:

        return

    selected_columns = (
        categorical_columns[:9]
    )

    fig, axes = plt.subplots(
        3,
        3,
        figsize=(15, 12)
    )

    axes = axes.flatten()

    for index, column in enumerate(
        selected_columns
    ):

        counts = (
            df[column]
            .value_counts()
        )

        axes[index].pie(
            counts.values,
            labels=counts.index,
            autopct="%1.1f%%",
            startangle=90
        )

        axes[index].set_title(
            column
        )

    # Remove unused plots
    for index in range(
        len(selected_columns),
        len(axes)
    ):

        fig.delaxes(
            axes[index]
        )

    plt.suptitle(
        "Health Insurance - Categorical Distributions",
        fontsize=15,
        fontweight="bold"
    )

    plt.tight_layout()

    save_path = os.path.join(
        VISUAL_DIR,
        "categorical_distributions.png"
    )

    plt.savefig(
        save_path,
        bbox_inches="tight"
    )

    plt.close("all")

    print(
        f"Saved: {save_path}"
    )


# ============================================================
# 11. EDA - CORRELATION HEATMAP
# ============================================================

def plot_correlation(df):

    logger.info(
        "Creating correlation heatmap"
    )

    numeric_df = df.select_dtypes(
        include=["int64", "float64"]
    )

    numeric_df = numeric_df[
        [
            column
            for column in numeric_df.columns
            if "id" not in column.lower()
        ]
    ]

    if numeric_df.empty:

        return

    correlation = (
        numeric_df.corr()
    )

    plt.figure(
        figsize=(12, 8)
    )

    sns.heatmap(
        correlation,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        linewidths=0.5
    )

    plt.title(
        "Health Insurance - Correlation Heatmap",
        fontsize=15,
        fontweight="bold"
    )

    plt.tight_layout()

    save_path = os.path.join(
        VISUAL_DIR,
        "correlation_heatmap.png"
    )

    plt.savefig(
        save_path,
        bbox_inches="tight"
    )

    plt.close()

    print(
        f"Saved: {save_path}"
    )


# ============================================================
# 12. PREPARE FEATURES
# ============================================================

def prepare_features(df):

    logger.info(
        "Preparing features and target"
    )

    # --------------------------------------------------------
    # Check target
    # --------------------------------------------------------

    if TARGET_COLUMN not in df.columns:

        print("\nAvailable columns:")

        print(
            df.columns.tolist()
        )

        raise ValueError(
            f"\nTarget column "
            f"'{TARGET_COLUMN}' "
            f"was not found."
        )

    # --------------------------------------------------------
    # Target
    # --------------------------------------------------------

    y = df[
        TARGET_COLUMN
    ]

    # --------------------------------------------------------
    # Features
    # --------------------------------------------------------

    columns_to_drop = [
        TARGET_COLUMN
    ]

    for column in DROP_COLUMNS:

        if column in df.columns:

            columns_to_drop.append(
                column
            )

    X = df.drop(
        columns=columns_to_drop
    )

    # --------------------------------------------------------
    # One-hot encoding
    # --------------------------------------------------------

    X = pd.get_dummies(
        X,
        drop_first=True
    )

    # Convert boolean columns to numeric
    X = X.astype(float)

    logger.info(
        f"Feature shape: {X.shape}"
    )

    return X, y


# ============================================================
# 13. TRAIN MODEL
# ============================================================

def train_model(X, y):

    logger.info(
        "Starting train-test split"
    )

    X_train, X_test, y_train, y_test = (
        train_test_split(
            X,
            y,
            test_size=0.20,
            random_state=42
        )
    )

    print("\n==========================================")
    print("TRAIN TEST SPLIT")
    print("==========================================")

    print(
        "X_train:",
        X_train.shape
    )

    print(
        "X_test :",
        X_test.shape
    )

    print(
        "y_train:",
        y_train.shape
    )

    print(
        "y_test :",
        y_test.shape
    )

    # --------------------------------------------------------
    # Standard Scaling
    # --------------------------------------------------------

    logger.info(
        "Applying StandardScaler"
    )

    scaler = StandardScaler()

    X_train_scaled = (
        scaler.fit_transform(
            X_train
        )
    )

    X_test_scaled = (
        scaler.transform(
            X_test
        )
    )

    # --------------------------------------------------------
    # Linear Regression
    # --------------------------------------------------------

    logger.info(
        "Training Linear Regression"
    )

    model = LinearRegression()

    model.fit(
        X_train_scaled,
        y_train
    )

    # --------------------------------------------------------
    # Prediction
    # --------------------------------------------------------

    y_pred = model.predict(
        X_test_scaled
    )

    # --------------------------------------------------------
    # Evaluation
    # --------------------------------------------------------

    mae = mean_absolute_error(
        y_test,
        y_pred
    )

    mse = mean_squared_error(
        y_test,
        y_pred
    )

    rmse = np.sqrt(
        mse
    )

    r2 = r2_score(
        y_test,
        y_pred
    )

    mape = (
        mean_absolute_percentage_error(
            y_test,
            y_pred
        ) * 100
    )

    print("\n==========================================")
    print("MODEL EVALUATION")
    print("==========================================")

    print(
        f"MAE  : {mae:.2f}"
    )

    print(
        f"MSE  : {mse:.2f}"
    )

    print(
        f"RMSE : {rmse:.2f}"
    )

    print(
        f"MAPE : {mape:.2f}%"
    )

    print(
        f"R²   : {r2:.4f}"
    )

    print(
        "=========================================="
    )

    logger.info(
        f"MAE: {mae:.2f}"
    )

    logger.info(
        f"MSE: {mse:.2f}"
    )

    logger.info(
        f"RMSE: {rmse:.2f}"
    )

    logger.info(
        f"MAPE: {mape:.2f}%"
    )

    logger.info(
        f"R2: {r2:.4f}"
    )

    return (
        model,
        scaler,
        X_train.columns.tolist()
    )


# ============================================================
# 14. SAVE MODEL
# ============================================================

def save_model(
    model,
    scaler,
    feature_names
):

    logger.info(
        f"Saving model to: {MODEL_PATH}"
    )

    artifact = {

        "model": model,

        "scaler": scaler,

        "features": feature_names
    }

    joblib.dump(
        artifact,
        MODEL_PATH
    )

    print("\n==========================================")
    print("MODEL SAVED SUCCESSFULLY")
    print("==========================================")

    print(
        MODEL_PATH
    )

    logger.info(
        "Model saved successfully"
    )


# ============================================================
# 15. MAIN PIPELINE
# ============================================================

def run_pipeline():

    print("\n")
    print("==========================================")
    print("HEALTH INSURANCE COST PREDICTION")
    print("TRAINING PIPELINE")
    print("==========================================")

    logger.info(
        "Pipeline started"
    )

    # --------------------------------------------------------
    # STEP 1
    # --------------------------------------------------------

    print(
        "\n[1/7] Loading dataset..."
    )

    df = load_data()

    # --------------------------------------------------------
    # STEP 2
    # --------------------------------------------------------

    print(
        "\n[2/7] Cleaning data..."
    )

    df = clean_data(
        df
    )

    # --------------------------------------------------------
    # STEP 3
    # --------------------------------------------------------

    print(
        "\n[3/7] Generating EDA..."
    )

    plot_numerical_distributions(
        df
    )

    plot_categorical_distributions(
        df
    )

    plot_correlation(
        df
    )

    print(
        "EDA completed successfully."
    )

    # --------------------------------------------------------
    # STEP 4
    # --------------------------------------------------------

    print(
        "\n[4/7] Preparing features..."
    )

    X, y = prepare_features(
        df
    )

    print(
        "Feature shape:",
        X.shape
    )

    print(
        "Target shape:",
        y.shape
    )

    # --------------------------------------------------------
    # STEP 5
    # --------------------------------------------------------

    print(
        "\n[5/7] Training model..."
    )

    (
        model,
        scaler,
        feature_names
    ) = train_model(
        X,
        y
    )

    # --------------------------------------------------------
    # STEP 6
    # --------------------------------------------------------

    print(
        "\n[6/7] Saving model..."
    )

    save_model(
        model,
        scaler,
        feature_names
    )

    # --------------------------------------------------------
    # STEP 7
    # --------------------------------------------------------

    print(
        "\n[7/7] Pipeline completed."
    )

    logger.info(
        "Pipeline completed successfully"
    )

    print("\n==========================================")
    print("PIPELINE COMPLETED SUCCESSFULLY")
    print("==========================================")


# ============================================================
# PROGRAM ENTRY POINT
# ============================================================

if __name__ == "__main__":

    run_pipeline()
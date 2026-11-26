import pandas as pd
from src.logger import logger

def load_data(file_path):
    try:
        df = pd.read_csv(file_path)

        logger.info("Dataset loaded successfully")
        logger.info(f"Dataset shape: {df.shape}")

        df = df.drop_duplicates()

        target = "Annual_Insurance_Cost"

        if target not in df.columns:
            raise ValueError(
                f"Target column {target} not found"
            )

        # Drop identifier columns
        df = df.drop(
            columns=[
                "Customer_ID",
                "Customer_Reference_Code"
            ],
            errors="ignore"
        )

        df[target] = pd.to_numeric(
            df[target], errors="coerce"
        )
        df = df.dropna(subset=[target])

        X = df.drop(columns=[target])
        y = df[target]

        logger.info("Data ingestion completed")

        return X, y, df

    except Exception as e:
        logger.exception("Error in data ingestion")
        raise e
import os
import matplotlib.pyplot as plt
import seaborn as sns
from src.logger import logger

def perform_eda(df):
    os.makedirs("artifacts/plots", exist_ok=True)

    logger.info("Starting EDA")

    # Dataset information
    print("\nDataset information:")
    print(df.info())

    print("\nStatistical summary:")
    print(df.describe(include="all"))

    print("\nMissing values:")
    print(df.isnull().sum())

    # Numerical histograms
    num_cols = df.select_dtypes(
        include="number"
    ).columns

    df[num_cols].hist(
        figsize=(15, 12),
        bins=30,
        edgecolor="black"
    )

    plt.tight_layout()
    plt.savefig(
        "artifacts/plots/numerical_analysis.png"
    )
    plt.close()

    # Numerical correlation
    plt.figure(figsize=(12, 8))
    sns.heatmap(
        df[num_cols].corr(),
        annot=True,
        cmap="coolwarm",
        fmt=".2f"
    )

    plt.title("Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(
        "artifacts/plots/correlation_heatmap.png"
    )
    plt.close()

    # Target distribution
    if "Annual_Insurance_Cost" in df.columns:
        plt.figure(figsize=(8, 5))
        sns.histplot(
            df["Annual_Insurance_Cost"],
            kde=True
        )
        plt.title("Insurance Cost Distribution")
        plt.tight_layout()
        plt.savefig(
            "artifacts/plots/target_distribution.png"
        )
        plt.close()

    logger.info("EDA completed")
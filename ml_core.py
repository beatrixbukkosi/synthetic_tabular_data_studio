import os
import warnings
import numpy as np
import pandas as pd
from sdv.metadata import Metadata
from sdv.single_table import GaussianCopulaSynthesizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from ucimlrepo import fetch_ucirepo

warnings.filterwarnings("ignore")


def load_adult_dataset(csv_path: str = "adult_dataset_clean.csv") -> pd.DataFrame:
    """Load the cleaned UCI Adult dataset from disk, or fetch it if missing."""
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
    else:
        adult = fetch_ucirepo(id=2)
        df = pd.concat([adult.data.features, adult.data.targets], axis=1).dropna()
        df.to_csv(csv_path, index=False)

    df["income"] = (
        df["income"].astype(str).str.replace(".", "", regex=False).str.strip()
    )
    return df


def get_candidate_target_columns(df: pd.DataFrame) -> list[str]:
    """Return columns suitable for classification (2 to 25 unique classes)."""
    candidates = []
    for col in df.columns:
        n_unique = df[col].nunique(dropna=True)
        if 2 <= n_unique <= 25:
            candidates.append(col)
    return candidates


def evaluate_classifier(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    target_column: str,
) -> dict:
    """Train a Random Forest on train_df and evaluate Accuracy & Weighted F1 on test_df."""
    X_train = pd.get_dummies(train_df.drop(columns=[target_column]))
    y_train = train_df[target_column].astype(str)

    X_test = pd.get_dummies(test_df.drop(columns=[target_column]))
    y_test = test_df[target_column].astype(str)

    X_train, X_test = X_train.align(X_test, join="left", axis=1, fill_value=0)

    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train, y_train)
    preds = clf.predict(X_test)

    return {
        "accuracy": float(accuracy_score(y_test, preds)),
        "f1": float(f1_score(y_test, preds, average="weighted")),
    }


def calculate_dcr_distribution(
    real_data: pd.DataFrame, synthetic_data: pd.DataFrame
) -> dict:
    """Compute Distance to Closest Record (DCR) across mixed numerical & categorical features.

    Returns summary statistics, full distance array, and indices of nearest real neighbors.
    """
    num_cols = real_data.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = real_data.select_dtypes(exclude=[np.number]).columns.tolist()

    real_parts = []
    syn_parts = []

    if num_cols:
        scaler = StandardScaler()
        real_num = scaler.fit_transform(real_data[num_cols].fillna(0))
        syn_num = scaler.transform(synthetic_data[num_cols].fillna(0))
        real_parts.append(real_num)
        syn_parts.append(syn_num)

    if cat_cols:
        real_cat = pd.get_dummies(real_data[cat_cols].fillna("Missing"), dtype=float)
        syn_cat = pd.get_dummies(synthetic_data[cat_cols].fillna("Missing"), dtype=float)
        real_cat, syn_cat = real_cat.align(syn_cat, join="left", axis=1, fill_value=0.0)
        real_parts.append(real_cat.to_numpy())
        syn_parts.append(syn_cat.to_numpy())

    real_matrix = np.hstack(real_parts)
    syn_matrix = np.hstack(syn_parts)

    nn = NearestNeighbors(n_neighbors=1, metric="euclidean")
    nn.fit(real_matrix)
    distances, indices = nn.kneighbors(syn_matrix)
    flat_distances = distances.flatten()
    flat_indices = indices.flatten()

    return {
        "mean": float(np.mean(flat_distances)),
        "median": float(np.median(flat_distances)),
        "p05": float(np.percentile(flat_distances, 5)),
        "distances": flat_distances,
        "nearest_indices": flat_indices,
    }


def compute_correlation_drift(
    real_df: pd.DataFrame, synthetic_df: pd.DataFrame
) -> dict:
    """Compute Pearson correlation matrices for numerical columns and mean absolute drift."""
    num_cols = real_df.select_dtypes(include=[np.number]).columns.tolist()
    if len(num_cols) < 2:
        return {"real_corr": None, "syn_corr": None, "mae": 0.0}

    real_corr = real_df[num_cols].corr().fillna(0)
    syn_corr = synthetic_df[num_cols].corr().fillna(0)
    mae = float(np.abs(real_corr - syn_corr).values.mean())

    return {
        "real_corr": real_corr,
        "syn_corr": syn_corr,
        "mae": mae,
    }


def run_benchmark(
    df: pd.DataFrame,
    target_column: str = "income",
    sample_size: int = 1000,
    ctgan_epochs: int = 50,
    random_state: int = 42,
) -> dict:
    """Run Gaussian Copula and CTGAN synthesis and compute full utility & privacy diagnostics."""
    from sdv.single_table import CTGANSynthesizer

    clean_df = df.dropna().reset_index(drop=True)
    if len(clean_df) < 40:
        raise ValueError("Dataset must contain at least 40 complete rows after dropping missing values.")
    if clean_df[target_column].nunique() < 2:
        raise ValueError(f"Target column '{target_column}' must have at least 2 distinct classes.")

    sampled_df = clean_df.sample(
        n=min(sample_size, len(clean_df)), random_state=random_state
    ).reset_index(drop=True)

    train_size = int(0.7 * len(sampled_df))
    real_train = sampled_df.iloc[:train_size].reset_index(drop=True)
    real_test = sampled_df.iloc[train_size:].reset_index(drop=True)

    table_name = "dataset"
    metadata = Metadata.detect_from_dataframes(data={table_name: real_train})

    # Real data baseline (TRTR)
    trtr_metrics = evaluate_classifier(real_train, real_test, target_column)

    # 1. Gaussian Copula
    gc_model = GaussianCopulaSynthesizer(metadata)
    gc_model.fit({table_name: real_train})
    gc_raw = gc_model.sample(num_rows=len(real_train))
    gc_syn = gc_raw[table_name] if isinstance(gc_raw, dict) else gc_raw

    gc_tstr = evaluate_classifier(gc_syn, real_test, target_column)
    gc_dcr = calculate_dcr_distribution(real_train, gc_syn)
    gc_corr = compute_correlation_drift(real_train, gc_syn)

    # 2. CTGAN
    ctgan_model = CTGANSynthesizer(metadata, epochs=ctgan_epochs, enable_gpu=False)
    ctgan_model.fit({table_name: real_train})
    ctgan_raw = ctgan_model.sample(num_rows=len(real_train))
    ctgan_syn = ctgan_raw[table_name] if isinstance(ctgan_raw, dict) else ctgan_raw

    ctgan_tstr = evaluate_classifier(ctgan_syn, real_test, target_column)
    ctgan_dcr = calculate_dcr_distribution(real_train, ctgan_syn)
    ctgan_corr = compute_correlation_drift(real_train, ctgan_syn)

    return {
        "target_column": target_column,
        "real_train": real_train,
        "real_test": real_test,
        "trtr": trtr_metrics,
        "gaussian_copula": {
            "data": gc_syn,
            "tstr": gc_tstr,
            "dcr": gc_dcr,
            "corr": gc_corr,
        },
        "ctgan": {
            "data": ctgan_syn,
            "tstr": ctgan_tstr,
            "dcr": ctgan_dcr,
            "corr": ctgan_corr,
        },
    }

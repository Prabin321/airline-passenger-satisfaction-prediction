"""Shared definitions for the airline satisfaction notebooks.

Used by submission.ipynb (and mirrored step by step in airline_satisfaction.ipynb) so the
submitted model uses exactly the features, preprocessing and settings that were validated.
"""
from pathlib import Path

from scipy.sparse import hstack
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_DIR = Path("data")
FIG_DIR = Path("figures")

ID_COL = "id"
TARGET = "satisfaction"
RANDOM_STATE = 42
VALID_SIZE = 0.2

IMPUTE_COL = "Arrival Delay in Minutes"  # the only column with missing values
CATEGORICAL_COLUMNS = ["Gender", "Customer Type", "Type of Travel", "Class"]
NUMERICAL_COLUMNS = [
    "Age", "Flight Distance", "Inflight wifi service", "Departure/Arrival time convenient",
    "Ease of Online booking", "Gate location", "Food and drink", "Online boarding", "Seat comfort",
    "Inflight entertainment", "On-board service", "Leg room service", "Baggage handling",
    "Checkin service", "Cleanliness", "Departure Delay in Minutes", "Arrival Delay in Minutes",
]
LOGREG_PARAMS = dict(max_iter=1000, C=1.0)


def split_train_valid(df):
    """Stratified 80/20 split of the labeled data (same as airline_satisfaction.ipynb, section 5)."""
    x = df.drop(columns=[TARGET, ID_COL])
    y = df[TARGET]
    return train_test_split(x, y, test_size=VALID_SIZE, random_state=RANDOM_STATE, stratify=y)


def fit_preprocessing(x_train):
    """Learn the imputation median, the one-hot categories and the scaling from training rows only."""
    x = x_train.copy()
    median = x[IMPUTE_COL].median()
    x[IMPUTE_COL] = x[IMPUTE_COL].fillna(median)
    encoder = OneHotEncoder(handle_unknown="ignore").fit(x[CATEGORICAL_COLUMNS])
    scaler = StandardScaler().fit(x[NUMERICAL_COLUMNS])
    return {"median": median, "encoder": encoder, "scaler": scaler}


def transform_features(x, prep):
    """Apply the learned preprocessing: 17 scaled numerical + 9 indicator columns = 26 inputs."""
    x = x.copy()
    x[IMPUTE_COL] = x[IMPUTE_COL].fillna(prep["median"])
    scaled = prep["scaler"].transform(x[NUMERICAL_COLUMNS])
    encoded = prep["encoder"].transform(x[CATEGORICAL_COLUMNS])
    return hstack([scaled, encoded], format="csr")


def train_model(features, y):
    return LogisticRegression(**LOGREG_PARAMS).fit(features, y)

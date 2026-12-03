"""
Shared pre-processing for Phase 2 Data Mining  -  Used-Car (Egypt) dataset.

Every member imports this file, so all algorithms use the same cleaned data,
the same encoding and the same train/test split.
Fill in the SETTINGS block once (as a group), then do not change it alone.

This project uses CLASSIFICATION: the target is a 3-class price band
(Budget / Mid / Premium) derived from the continuous Price column, so the
"is the dataset multi-class?" check from the spec is answered YES (3 classes).
Frequent-pattern-mining helpers are included because each member also
implements one FPM algorithm (Apriori / FP-Growth / ECLAT).
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

# ===========================================================================
# SETTINGS - the only part you edit (agree on it as a group)
# ===========================================================================
DATA_PATH = Path(__file__).resolve().parent.parent / "Data" / "used_cars.csv"

# "Unnamed: 0" is the exported row index; "Model" has 566 values (too many to
# one-hot and largely redundant with Brand) so both are dropped.
ID_COLS = ["Unnamed: 0", "Model"]

# --- Classification target -------------------------------------------------
# Price is continuous, so we bin it into 3 balanced bands and classify that.
CLASS_TARGET = "PriceBand"            # the label you classify (categorical)
POSITIVE_CLASS = None                 # None => multi-class (3 classes here)
CLASS_LABEL_FROM = "Price"            # derive the label by binning this column
CLASS_BANDS = 3                       # number of price bands (quantile cut)
CLASS_BAND_NAMES = ["Budget", "Mid", "Premium"]
CLASS_LEAK_COLS = ["Price"]           # raw Price would make the band trivial

NUMERIC_AS_TEXT = []                  # numbers stored as text in the CSV (none here)

# --- Clustering ------------------------------------------------------------
# The meaningful numeric columns to cluster on (avoids one-hot columns
# dominating the distance; see guide pitfall "one-hot columns dominate").
CLUSTER_COLS = ["Year", "Engine_CC", "Kilometers_Driven", "Price"]

# --- Frequent Pattern Mining ----------------------------------------------
# Categorical columns turned into market-basket "items" (each value an item).
FPM_ITEM_COLS = ["Brand", "Body", "Transmission", "Fule", "Color", "PriceBand"]

RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5


# ===========================================================================
# Step 1 - load and clean
# ===========================================================================
def load_raw() -> pd.DataFrame:
    """Read the CSV exactly as it is on disk."""
    return pd.read_csv(DATA_PATH)


def _text_cols(df):
    return list(df.select_dtypes(include=["object", "string", "category"]).columns)


def add_class_label(df: pd.DataFrame) -> pd.DataFrame:
    """Create the categorical CLASS_TARGET by quantile-binning CLASS_LABEL_FROM.
    If the label already exists in the CSV, this leaves it untouched."""
    if CLASS_TARGET not in df.columns and CLASS_LABEL_FROM in df.columns:
        src = pd.to_numeric(df[CLASS_LABEL_FROM], errors="coerce")
        df[CLASS_TARGET] = pd.qcut(src, q=CLASS_BANDS, labels=CLASS_BAND_NAMES)
        df[CLASS_TARGET] = df[CLASS_TARGET].astype("object")
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Missing values, duplicates, wrong types. The label stays as text here."""
    df = df.copy()
    for col in _text_cols(df):                       # " " or "" -> missing
        df[col] = df[col].str.strip().replace("", np.nan)
    for col in NUMERIC_AS_TEXT:                      # "29.85" -> 29.85
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.drop_duplicates()                        # exact copies, BEFORE dropping the ID
    df = df.drop(columns=[c for c in ID_COLS if c in df.columns])
    df = add_class_label(df)                         # build PriceBand from Price
    df = df.dropna(subset=[CLASS_TARGET])            # a row without a label is useless
    for col in df.columns:                           # fill the remaining gaps
        if df[col].isna().any():
            if pd.api.types.is_numeric_dtype(df[col]):
                df[col] = df[col].fillna(df[col].median())
            else:
                df[col] = df[col].fillna(df[col].mode()[0])
    return df.reset_index(drop=True)


# ===========================================================================
# Step 2 - encode
# ===========================================================================
def encode_label(y: pd.Series) -> pd.Series:
    """Binary label -> 1/0 (POSITIVE_CLASS = 1). Multi-class -> 0..k-1."""
    if POSITIVE_CLASS is not None and y.nunique() == 2:
        return (y == POSITIVE_CLASS).astype(int)
    return pd.Series(LabelEncoder().fit_transform(y), index=y.index, name=y.name)


def encode_features(X: pd.DataFrame) -> pd.DataFrame:
    """Text columns -> numbers. 2 values become one 0/1 column, 3+ values are
    one-hot encoded; drop_first=True removes the redundant column."""
    return pd.get_dummies(X, columns=_text_cols(X), drop_first=True, dtype=int)


# ===========================================================================
# Step 3 - split and scale (one function per task)
# ===========================================================================
def _scale(X_train, X_test):
    """StandardScaler fitted on the training set only (no information leak)."""
    scaler = StandardScaler().fit(X_train)
    to_df = lambda a, ref: pd.DataFrame(a, columns=ref.columns, index=ref.index)
    return to_df(scaler.transform(X_train), X_train), to_df(scaler.transform(X_test), X_test)


def get_classification_data(scale: bool = True):
    """Target = CLASS_TARGET (3 price bands). Stratified split keeps the class
    balance equal. scale=False for tree models.
    Returns X_train, X_test, y_train, y_test."""
    df = clean(load_raw())
    y = encode_label(df[CLASS_TARGET])
    X = encode_features(df.drop(columns=[CLASS_TARGET, *CLASS_LEAK_COLS]))
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)
    if scale:
        X_train, X_test = _scale(X_train, X_test)
    return X_train, X_test, y_train, y_test


def get_clustering_data(numeric_only: bool = False):
    """All features except the label, scaled. No split (unsupervised).
    numeric_only=True clusters on CLUSTER_COLS only (recommended: avoids the
    one-hot columns dominating the distance).
    Returns X_scaled, label (only for profiling AFTER clustering), cleaned raw data."""
    df = clean(load_raw())
    label = encode_label(df[CLASS_TARGET])
    base = df.drop(columns=[CLASS_TARGET])           # Price kept: legit here (unsupervised)
    X = base[CLUSTER_COLS].copy() if numeric_only else encode_features(base)
    X_scaled = pd.DataFrame(StandardScaler().fit_transform(X), columns=X.columns, index=df.index)
    return X_scaled, label, df


# ===========================================================================
# Step 4 - frequent-pattern-mining transactions (one-hot "items")
# ===========================================================================
def _bin_numeric(df: pd.DataFrame) -> pd.DataFrame:
    """Turn the numeric columns into readable categorical bands ("items")."""
    out = pd.DataFrame(index=df.index)
    out["Age"] = pd.cut(df["Year"],
                        bins=[-np.inf, 2009, 2015, 2019, np.inf],
                        labels=["Year<=2009", "Year_2010_2015",
                                "Year_2016_2019", "Year_2020+"]).astype(str)
    out["Engine"] = pd.cut(df["Engine_CC"],
                           bins=[-np.inf, 1400, 2000, np.inf],
                           labels=["Engine_Small", "Engine_Mid", "Engine_Large"]).astype(str)
    out["Km"] = pd.cut(df["Kilometers_Driven"],
                       bins=[-np.inf, 50000, 150000, np.inf],
                       labels=["Km_Low", "Km_Mid", "Km_High"]).astype(str)
    return out


def get_fpm_data() -> pd.DataFrame:
    """Build a market-basket boolean matrix: one column per item
    (e.g. 'Brand=Toyota', 'Body=SUV', 'PriceBand=Premium', 'Km_High').
    Ready for mlxtend apriori / fpgrowth, or a custom ECLAT."""
    df = clean(load_raw())
    parts = []
    for col in FPM_ITEM_COLS:                        # categorical values -> items
        vals = col + "=" + df[col].astype(str)
        parts.append(pd.get_dummies(vals, prefix="", prefix_sep=""))
    binned = _bin_numeric(df)                        # numeric bands -> items
    for col in binned.columns:
        parts.append(pd.get_dummies(binned[col], prefix="", prefix_sep=""))
    trans = pd.concat(parts, axis=1)
    trans = trans.loc[:, ~trans.columns.str.contains("nan", case=False)]
    return trans.astype(bool)


# ===========================================================================
# The four pre-processing checks from the module spec (put this in the report)
# ===========================================================================
def summary() -> None:
    raw = load_raw()
    probe = raw.copy()
    for col in _text_cols(probe):
        probe[col] = probe[col].str.strip().replace("", np.nan)
    missing = probe.isna().sum()
    print(f"Raw shape: {raw.shape}")
    print(f"1) Missing values: {int(missing.sum())} cells "
          f"-> {missing[missing > 0].to_dict() or 'none'}")
    print(f"   Duplicate rows: {int(raw.duplicated().sum())}")
    cleaned = clean(raw)
    counts = cleaned[CLASS_TARGET].value_counts(normalize=True).round(3)
    kind = "binary" if len(counts) == 2 else f"MULTI-CLASS ({len(counts)} classes)"
    print(f"2) Label '{CLASS_TARGET}' (from {CLASS_LABEL_FROM}) is {kind}: {counts.to_dict()}")
    cats = [c for c in _text_cols(cleaned) if c != CLASS_TARGET]
    print(f"3) Categorical attributes ({len(cats)}): {cats}")
    num = cleaned.select_dtypes("number")
    print("4) Numeric ranges (why normalization is needed):")
    print(num.describe().loc[["min", "max"]].round(2).T.to_string())
    Xtr, Xte, _, _ = get_classification_data()
    print(f"Encoded features: {Xtr.shape[1]} | train={len(Xtr)}, test={len(Xte)}")


if __name__ == "__main__":
    summary()

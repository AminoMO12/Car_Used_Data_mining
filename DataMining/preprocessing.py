"""
Shared pre-processing for Phase 2 Data Mining  -  Used-Car warehouse dataset.

Every member imports this file, so all algorithms use the same cleaned data,
the same encoding and the same train/test split.
Fill in the SETTINGS block once (as a group), then do not change it alone.

Dataset: Data/used_cars.csv = the 47,362 harmonized listings of the Phase 1
warehouse (38,531 Belarus listings priced in USD + 8,831 Egypt listings priced
in EGP), built by Data/build_dataset.py.

Prices are in two currencies and two markets, so price is always used
RELATIVE TO THE CAR'S OWN COUNTRY:
  - PriceBand (classification target): Budget / Mid / Premium = the cheapest,
    middle and most expensive third of listings *in that country*  -> 3 classes
  - PricePct (used for clustering): the car's price percentile in its country (0-1)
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

# ListingID is a surrogate key (no meaning); Model has 1,428 values (too many to
# one-hot, largely redundant with Brand); Currency is identical to Country.
ID_COLS = ["ListingID", "Model", "Currency"]
DUPLICATE_IGNORE = ["ListingID"]      # two listings equal on everything else = duplicate

# --- Classification target -------------------------------------------------
CLASS_TARGET = "PriceBand"            # the label you classify (categorical)
POSITIVE_CLASS = None                 # None => multi-class (3 classes here)
CLASS_LABEL_FROM = "Price"            # derive the label by binning this column ...
CLASS_GROUP_COL = "Country"           # ... separately inside each country
CLASS_BANDS = 3                       # number of price bands (quantile cut)
CLASS_BAND_NAMES = ["Budget", "Mid", "Premium"]
PRICE_PCT_COL = "PricePct"            # price percentile inside the country (0-1)
CLASS_LEAK_COLS = ["Price", PRICE_PCT_COL]   # both would make the band trivial

NUMERIC_AS_TEXT = []                  # numbers stored as text in the CSV (none here)

# --- Clustering ------------------------------------------------------------
# Meaningful numeric columns (avoids one-hot columns dominating the distance).
# PricePct instead of Price, so USD and EGP prices are comparable.
CLUSTER_COLS = ["Year", "Engine_CC", "Kilometers_Driven", PRICE_PCT_COL]

# --- Frequent Pattern Mining ----------------------------------------------
# Categorical columns turned into market-basket "items" (each value an item).
FPM_ITEM_COLS = ["Country", "Brand", "Body", "Transmission", "Fuel", "Color", "PriceBand"]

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
    """PricePct = price percentile inside the car's country; PriceBand = its
    quantile band (Budget / Mid / Premium) inside the country."""
    if CLASS_TARGET in df.columns or CLASS_LABEL_FROM not in df.columns:
        return df
    price = pd.to_numeric(df[CLASS_LABEL_FROM], errors="coerce")
    groups = df[CLASS_GROUP_COL] if CLASS_GROUP_COL else pd.Series("all", index=df.index)
    df[PRICE_PCT_COL] = price.groupby(groups).rank(pct=True)
    df[CLASS_TARGET] = price.groupby(groups).transform(
        lambda s: pd.qcut(s, q=CLASS_BANDS, labels=CLASS_BAND_NAMES).astype("object"))
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Missing values, duplicates, wrong types. The label stays as text here."""
    df = df.copy()
    for col in _text_cols(df):                       # " " or "" -> missing
        df[col] = df[col].str.strip().replace("", np.nan)
    for col in NUMERIC_AS_TEXT:                      # "29.85" -> 29.85
        df[col] = pd.to_numeric(df[col], errors="coerce")
    keys = [c for c in df.columns if c not in DUPLICATE_IGNORE]
    df = df.drop_duplicates(subset=keys)             # identical listings (ID ignored)
    df = df.drop(columns=[c for c in ID_COLS if c in df.columns])
    df = add_class_label(df)                         # PricePct + PriceBand per country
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
    """Features except the label, scaled. No split (unsupervised).
    numeric_only=True clusters on CLUSTER_COLS only (recommended: avoids the
    one-hot columns dominating the distance).
    Returns X_scaled, label (only for profiling AFTER clustering), cleaned raw data."""
    df = clean(load_raw())
    label = encode_label(df[CLASS_TARGET])
    base = df.drop(columns=[CLASS_TARGET, "Price"])  # raw price: two currencies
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
                        bins=[-np.inf, 1999, 2009, 2015, np.inf],
                        labels=["Year<2000", "Year_2000_2009",
                                "Year_2010_2015", "Year_2016+"]).astype(str)
    out["Engine"] = pd.cut(df["Engine_CC"],
                           bins=[-np.inf, 1400, 2000, np.inf],
                           labels=["Engine_Small", "Engine_Mid", "Engine_Large"]).astype(str)
    out["Km"] = pd.cut(df["Kilometers_Driven"],
                       bins=[-np.inf, 100000, 250000, np.inf],
                       labels=["Km_Low", "Km_Mid", "Km_High"]).astype(str)
    return out


def get_fpm_data() -> pd.DataFrame:
    """Build a market-basket boolean matrix: one column per item
    (e.g. 'Brand=Toyota', 'Body=SUV', 'PriceBand=Premium', 'Km_High').
    Ready for mlxtend apriori or the hand-written Apriori."""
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
def outlier_table(df: pd.DataFrame) -> pd.DataFrame:
    """IQR rule (below Q1 - 1.5*IQR or above Q3 + 1.5*IQR) per country.
    Only reports the outliers; they are kept (reasons in the report)."""
    rows = []
    for country, g in df.groupby(CLASS_GROUP_COL):
        for col in ["Year", "Engine_CC", "Kilometers_Driven", "Price"]:
            q1, q3 = g[col].quantile([0.25, 0.75])
            low, high = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
            n = int(((g[col] < low) | (g[col] > high)).sum())
            rows.append({"Country": country, "Attribute": col, "low": round(low, 1),
                         "high": round(high, 1), "outliers": n, "percent": round(100 * n / len(g), 1)})
    return pd.DataFrame(rows)


def summary() -> None:
    raw = load_raw()
    probe = raw.copy()
    for col in _text_cols(probe):
        probe[col] = probe[col].str.strip().replace("", np.nan)
    missing = probe.isna().sum()
    keys = [c for c in raw.columns if c not in DUPLICATE_IGNORE]
    print(f"Raw shape: {raw.shape}  ->  {raw['Country'].value_counts().to_dict()}")
    print(f"1) Missing values: {int(missing.sum())} cells "
          f"-> {missing[missing > 0].to_dict() or 'none'} (filled with the median)")
    print(f"   Duplicate listings (identical except ListingID): {int(raw.duplicated(subset=keys).sum())} (removed)")
    cleaned = clean(raw)
    print(f"   Rows after cleaning: {len(cleaned):,}")
    counts = cleaned[CLASS_TARGET].value_counts(normalize=True).round(3)
    kind = "binary" if len(counts) == 2 else f"MULTI-CLASS ({len(counts)} classes)"
    print(f"2) Label '{CLASS_TARGET}' (price tertiles inside each {CLASS_GROUP_COL}) is {kind}: {counts.to_dict()}")
    edges = cleaned.groupby(CLASS_GROUP_COL)[CLASS_LABEL_FROM].quantile([1 / 3, 2 / 3]).unstack().round(0)
    print("   Band limits per country (local currency):"); print(edges.to_string())
    cats = [c for c in _text_cols(cleaned) if c != CLASS_TARGET]
    print(f"3) Categorical attributes ({len(cats)}): "
          f"{ {c: int(cleaned[c].nunique()) for c in cats} } (number of values)")
    num = cleaned.select_dtypes("number").drop(columns=[PRICE_PCT_COL])
    print("4) Numeric ranges (why normalization is needed):")
    print(num.describe().loc[["min", "max"]].round(2).T.to_string())
    print("5) Outliers (IQR rule inside each country, reported but kept):")
    print(outlier_table(cleaned).to_string(index=False))
    km, by = cleaned["Kilometers_Driven"], cleaned["Country"] == "Belarus"
    print(f"   0 km: {int((km == 0).sum())} cars | Belarus km >= 999,999: {int((by & (km >= 999_999)).sum())}"
          f" | Belarus price < $100: {int((by & (cleaned['Price'] < 100)).sum())}")
    Xtr, Xte, _, _ = get_classification_data()
    print(f"Encoded features: {Xtr.shape[1]} | train={len(Xtr):,}, test={len(Xte):,}")


if __name__ == "__main__":
    summary()

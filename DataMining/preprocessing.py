"""
Shared pre-processing for Phase 2 Data Mining  -  Used-Car Data Warehouse.

The input is the output of Phase 1: the star schema (FactCarListing joined with
DimSource, DimVehicle and DimLocation) exported from UsedCarWarehouseDB to
Data/carswarehouse.csv. It combines two sources:
    - Cars.csv                  -> Belarus listings, prices in USD
    - Egypt-Used-Car-Price.csv  -> Egypt listings,   prices in EGP

Every member imports this file, so all algorithms use the same cleaned data,
the same encoding and the same train/test split.
Fill in the SETTINGS block once (as a group), then do not change it alone.

Target: a 3-class price band (Budget / Mid / Premium) derived from the price.
Because the two markets use different currencies (and different years), the
bands are computed INSIDE each market, so "Premium" means "top third of its
own market" and no exchange rate has to be assumed.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

# ===========================================================================
# SETTINGS - the only part you edit (agree on it as a group)
# ===========================================================================
DATA_PATH = Path(__file__).resolve().parent.parent / "Data" / "carswarehouse.csv"

# Surrogate keys / IDs from the warehouse carry no information about a car.
KEY_COLS = ["FactListingKey", "SourceListingID", "SourceRecordID",
            "VehicleKey", "LocationKey", "SourceKey"]
# Dropped on purpose: ModelName has ~1,400 values (too many to one-hot and
# mostly repeats the brand); SourceName / CurrencyCode say the same thing as
# CountryName.
EXTRA_DROP = ["ModelName", "SourceName", "CurrencyCode"]
# A column that is (almost) completely empty for one market only exists in one
# source; filling it would invent data for a whole market, so it is dropped.
STRUCTURAL_MISSING = 0.90

# Warehouse column -> short name used in the notebooks
RENAME = {"MakeName": "Brand", "BodyType": "Body", "Transmission": "Transmission",
          "FuelType": "Fuel", "EngineCapacityCC": "Engine_CC", "ModelYear": "Year",
          "Color": "Color", "OdometerValue": "Kilometers_Driven",
          "PriceAmount": "Price", "CountryName": "Market"}
MARKET_COL = "Market"

# The two sources write the same thing in different ways -> one spelling each.
BRAND_MAP = {"mercedes": "mercedes-benz", "citro�n": "citroen", "citroën": "citroen",
             "ssang yong": "ssangyong", "ваз": "lada", "газ": "gaz", "заз": "zaz",
             "уаз": "uaz", "москвич": "moskvich"}
BODY_MAP = {"4x4": "suv", "minivans": "minivan", "pick_up": "pickup",
            "mini_pick_up": "pickup", "microbus": "minibus",
            "medium_truck_jumbo": "van", "universal": "wagon"}
TRANSMISSION_MAP = {"mechanical": "manual"}
# In the Egyptian data "Gas" means petrol and "Natural Gas" means gas (CNG);
# in the Belarus data "gas" already means gas (LPG/CNG).
FUEL_MAP_EGYPT = {"gas": "gasoline", "natural gas": "gas"}
FUEL_MAP = {"hybrid-petrol": "hybrid", "hybrid-diesel": "hybrid"}
COLOR_MAP = {"gray": "grey", "light grey": "grey", "dark red": "red",
             "dark blue": "blue", "cyan": "blue", "petroleum": "blue",
             "dark green": "green", "olive": "green", "gold": "yellow",
             "mocha": "brown", "bronze": "brown", "beige": "brown",
             "champagne": "brown", "eggplant": "violet", "purple": "violet"}

MIN_PRICE = {"belarus": 100}          # USD prices of 1-95 are placeholders, not real prices
MIN_ENGINE_CC = 600                   # 200 cc on a Ford Mondeo is a typing error
PLACEHOLDER_KM = 999999               # 999,999 / 1,000,000 km = "unknown", typed as a maximum

# --- Classification target -------------------------------------------------
CLASS_TARGET = "PriceBand"
CLASS_BANDS = 3
CLASS_BAND_NAMES = ["Budget", "Mid", "Premium"]
CLASS_LEAK_COLS = ["Price", "PricePosition"]     # the band is made from these

# --- Clustering ------------------------------------------------------------
# PricePosition = percentile of the price inside its own market (0 = cheapest,
# 1 = most expensive); it makes USD and EGP prices comparable.
CLUSTER_COLS = ["Year", "Engine_CC", "Kilometers_Driven", "PricePosition"]

# --- Frequent Pattern Mining ----------------------------------------------
FPM_ITEM_COLS = ["Market", "Brand", "Body", "Transmission", "Fuel", "Color", "PriceBand"]

RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5


# ===========================================================================
# Step 1 - load and clean
# ===========================================================================
def load_raw() -> pd.DataFrame:
    """Read the warehouse export exactly as it is on disk ('NULL' = missing)."""
    return pd.read_csv(DATA_PATH, na_values=["NULL", ""], encoding="utf-8-sig",
                       low_memory=False)


def _text_cols(df):
    return list(df.select_dtypes(include=["object", "string", "category"]).columns)


def structural_missing_cols(df: pd.DataFrame) -> list:
    """Columns that are (almost) completely empty in at least one market."""
    share = df.isna().groupby(df["CountryName"]).mean()
    return [c for c in df.columns if (share[c] >= STRUCTURAL_MISSING).any()]


def _standardise_text(df: pd.DataFrame) -> pd.DataFrame:
    for col in _text_cols(df):
        df[col] = df[col].str.strip().str.lower().replace("", np.nan)
    egypt = df[MARKET_COL] == "egypt"
    df.loc[egypt, "Fuel"] = df.loc[egypt, "Fuel"].replace(FUEL_MAP_EGYPT)
    df["Fuel"] = df["Fuel"].replace(FUEL_MAP)
    df["Brand"] = df["Brand"].replace(BRAND_MAP)
    df["Body"] = df["Body"].replace(BODY_MAP)
    df["Transmission"] = df["Transmission"].replace(TRANSMISSION_MAP)
    df["Color"] = df["Color"].replace(COLOR_MAP)
    return df


def add_class_label(df: pd.DataFrame) -> pd.DataFrame:
    """PriceBand = tertile of the price INSIDE each market; PricePosition = its percentile."""
    df[CLASS_TARGET] = (df.groupby(MARKET_COL)["Price"]
                          .transform(lambda p: pd.qcut(p, q=CLASS_BANDS, labels=CLASS_BAND_NAMES))
                          .astype("object"))
    df["PricePosition"] = df.groupby(MARKET_COL)["Price"].rank(pct=True)
    return df


def clean(df: pd.DataFrame, verbose: bool = False) -> pd.DataFrame:
    """Duplicates, structurally missing columns, inconsistent text, invalid
    values, remaining missing values, and the price-band label."""
    log = {}
    df = df.copy()
    n0 = len(df)
    df = df.drop_duplicates(subset=[c for c in df.columns if c not in KEY_COLS])
    log["duplicates"] = n0 - len(df)

    log["structural_missing"] = [c for c in structural_missing_cols(df) if c not in KEY_COLS]
    drop = set(KEY_COLS) | set(EXTRA_DROP) | set(log["structural_missing"])
    df = df.drop(columns=[c for c in df.columns if c in drop]).rename(columns=RENAME)
    df = _standardise_text(df)

    n1 = len(df)                                       # invalid prices
    for market, low in MIN_PRICE.items():
        df = df[~((df[MARKET_COL] == market) & (df["Price"] < low))]
    log["bad_price"] = n1 - len(df)

    electric = df["Fuel"] == "electric"                # an electric motor has no cylinder volume
    log["electric_no_cc"] = int((electric & df["Engine_CC"].isna()).sum())
    df.loc[electric & df["Engine_CC"].isna(), "Engine_CC"] = 0
    bad_cc = ~electric & (df["Engine_CC"] < MIN_ENGINE_CC)
    log["bad_cc"] = int(bad_cc.sum())
    df.loc[bad_cc, "Engine_CC"] = np.nan               # typing errors -> treated as missing
    bad_km = df["Kilometers_Driven"] >= PLACEHOLDER_KM
    log["bad_km"] = int(bad_km.sum())
    df.loc[bad_km, "Kilometers_Driven"] = np.nan       # placeholders -> treated as missing

    log["filled"] = {c: int(n) for c, n in df.isna().sum().items() if n}
    for col in df.columns:                             # fill per market
        if df[col].isna().any():
            if pd.api.types.is_numeric_dtype(df[col]):
                df[col] = df[col].fillna(df.groupby(MARKET_COL)[col].transform("median"))
            else:
                df[col] = df[col].fillna(df.groupby(MARKET_COL)[col]
                                           .transform(lambda s: s.mode().iloc[0]))
    df["Year"] = df["Year"].astype(int)
    df = add_class_label(df).reset_index(drop=True)
    if verbose:
        return df, log
    return df


# ===========================================================================
# Step 2 - encode
# ===========================================================================
def encode_label(y: pd.Series) -> pd.Series:
    """Budget / Mid / Premium -> 0 / 1 / 2 (alphabetical = the band order)."""
    return pd.Series(LabelEncoder().fit_transform(y), index=y.index, name=y.name)


def encode_features(X: pd.DataFrame) -> pd.DataFrame:
    """Text columns -> one-hot 0/1 columns; drop_first=True removes the redundant one."""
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
    """Target = PriceBand (3 classes). The split is stratified on band AND market,
    so train and test keep the same mix. scale=False for tree models.
    Returns X_train, X_test, y_train, y_test."""
    df = clean(load_raw())
    y = encode_label(df[CLASS_TARGET])
    X = encode_features(df.drop(columns=[CLASS_TARGET, *CLASS_LEAK_COLS]))
    strata = df[CLASS_TARGET] + "_" + df[MARKET_COL]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=strata, random_state=RANDOM_STATE)
    if scale:
        X_train, X_test = _scale(X_train, X_test)
    return X_train, X_test, y_train, y_test


def get_clustering_data(numeric_only: bool = True):
    """CLUSTER_COLS standardised (mean 0, std 1). No split (unsupervised).
    Returns X_scaled, label (only for profiling AFTER clustering), cleaned data."""
    df = clean(load_raw())
    label = encode_label(df[CLASS_TARGET])
    base = df.drop(columns=[CLASS_TARGET, "Price"])
    X = base[CLUSTER_COLS].copy() if numeric_only else encode_features(base)
    X_scaled = pd.DataFrame(StandardScaler().fit_transform(X), columns=X.columns, index=df.index)
    return X_scaled, label, df


# ===========================================================================
# Step 4 - frequent-pattern-mining transactions (one-hot "items")
# ===========================================================================
def _bin_numeric(df: pd.DataFrame) -> pd.DataFrame:
    """Turn the numeric columns into readable categorical bands ("items")."""
    out = pd.DataFrame(index=df.index)
    out["Age"] = pd.cut(df["Year"], bins=[-np.inf, 1999, 2009, 2015, np.inf],
                        labels=["Year<=1999", "Year_2000_2009",
                                "Year_2010_2015", "Year_2016+"]).astype(str)
    out["Engine"] = pd.cut(df["Engine_CC"], bins=[-np.inf, 1399, 2000, np.inf],
                           labels=["Engine_Small", "Engine_Mid", "Engine_Large"]).astype(str)
    out["Km"] = pd.cut(df["Kilometers_Driven"], bins=[-np.inf, 99999, 250000, np.inf],
                       labels=["Km_Low", "Km_Mid", "Km_High"]).astype(str)
    return out


def get_fpm_data() -> pd.DataFrame:
    """Market-basket boolean matrix: one column per item
    (e.g. 'Market=egypt', 'Body=suv', 'PriceBand=Premium', 'Km_High')."""
    df = clean(load_raw())
    parts = []
    for col in FPM_ITEM_COLS:                        # categorical values -> items
        vals = col + "=" + df[col].astype(str)
        parts.append(pd.get_dummies(vals, prefix="", prefix_sep=""))
    binned = _bin_numeric(df)                        # numeric bands -> items
    for col in binned.columns:
        parts.append(pd.get_dummies(binned[col], prefix="", prefix_sep=""))
    trans = pd.concat(parts, axis=1)
    return trans.astype(bool)


# ===========================================================================
# The pre-processing checks from the module spec (put this in the report)
# ===========================================================================
def summary() -> None:
    raw = load_raw()
    print(f"Warehouse export: {raw.shape[0]:,} rows x {raw.shape[1]} columns")
    print("Rows per source:", raw.groupby(["SourceName", "CurrencyCode"]).size().to_dict())
    cleaned, log = clean(raw, verbose=True)

    print(f"\n1) Duplicates: {log['duplicates']} duplicate listings removed")
    print("   Missing values - share of empty cells per market (columns with any gap):")
    miss = raw.isna().groupby(raw["CountryName"]).mean()
    miss = miss.loc[:, (miss > 0).any()].T.round(3)
    print(miss.to_string())
    print(f"   -> {len(log['structural_missing'])} columns exist in only one source and are dropped:")
    print("     ", log["structural_missing"])
    print(f"   Invalid values: {log['bad_price']} placeholder prices (< 100 USD) removed; "
          f"{log['electric_no_cc']} electric cars without engine size set to 0 cc; "
          f"{log['bad_cc']} engine sizes < {MIN_ENGINE_CC} cc and {log['bad_km']} odometer "
          f"placeholders (>= 999,999 km) treated as missing")
    print("   Remaining gaps filled with the median of the same market:", log["filled"] or "none")

    counts = cleaned[CLASS_TARGET].value_counts(normalize=True).round(3)
    print(f"\n2) Label '{CLASS_TARGET}' is MULTI-CLASS ({len(counts)} classes): {counts.to_dict()}")
    edges = cleaned.groupby(MARKET_COL)["Price"].quantile([1 / 3, 2 / 3]).unstack().round(0)
    edges.columns = ["Budget/Mid limit", "Mid/Premium limit"]
    print("   Bands are cut inside each market (own currency):"); print(edges.to_string())

    cats = [c for c in _text_cols(cleaned) if c != CLASS_TARGET]
    print(f"\n3) Categorical attributes ({len(cats)}):",
          {c: cleaned[c].nunique() for c in cats}, "(after unifying the spellings)")
    num = cleaned[["Year", "Engine_CC", "Kilometers_Driven", "Price"]]
    print("\n4) Numeric ranges (why normalization is needed):")
    print(num.describe().loc[["min", "max"]].round(0).T.to_string())
    Xtr, Xte, _, _ = get_classification_data()
    print(f"\nCleaned: {len(cleaned):,} cars | {cleaned[MARKET_COL].value_counts().to_dict()}")
    print(f"Encoded features: {Xtr.shape[1]} | train={len(Xtr):,}, test={len(Xte):,}")


if __name__ == "__main__":
    summary()

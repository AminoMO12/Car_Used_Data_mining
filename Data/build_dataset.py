"""
Build Data/used_cars.csv: the harmonized listing table of the Phase 1 warehouse
(the same 47,362 listings as UsedCarSourceDB.dbo.AllCarListings / FactCarListing).

Sources (Data/raw/):
  - cars.csv                  38,531 listings, Belarus, price in USD (2019)
  - Egypt-Used-Car-Price.csv   8,831 listings, Egypt,   price in EGP (2023)

Both files are mapped to one common structure (same column names, same value
spelling). Nothing is removed here: every source listing is kept, exactly like
the warehouse. Cleaning (duplicates, missing values) happens in preprocessing.py.

Run:  .venv\\Scripts\\python.exe Data\\build_dataset.py
"""
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
RAW = HERE / "raw"
OUT = HERE / "used_cars.csv"

COLUMNS = ["ListingID", "Country", "Brand", "Model", "Body", "Transmission", "Year", "Fuel",
           "Engine_CC", "Kilometers_Driven", "Color", "Location", "Price", "Currency"]

# ---------------------------------------------------------------------------
# value maps (lower-case source value -> common value)
# ---------------------------------------------------------------------------
BRAND = {"mercedes-benz": "Mercedes", "citroën": "Citroen", "ssang yong": "SsangYong",
         "ssangyong": "SsangYong", "ваз": "Lada", "газ": "GAZ", "заз": "ZAZ",
         "москвич": "Moskvich", "уаз": "UAZ"}

BODY = {"sedan": "Sedan", "limousine": "Sedan",
        "hatchback": "Hatchback", "liftback": "Hatchback",
        "universal": "Wagon",
        "suv": "SUV", "4x4": "SUV",
        "minivan": "Minivan", "minivans": "Minivan",
        "minibus": "Minibus", "microbus": "Minibus",
        "van": "Van", "medium truck jumbo": "Van",
        "coupe": "Coupe", "cabriolet": "Coupe",
        "pickup": "Pickup", "pick up": "Pickup", "mini pick up": "Pickup"}

TRANSMISSION = {"automatic": "Automatic", "manual": "Manual", "mechanical": "Manual"}

# In the Egyptian listings "Gas" means petrol (gasoline); "Natural Gas" is CNG.
FUEL = {"gas": "Petrol", "gasoline": "Petrol", "natural gas": "Gas (LPG/CNG)",
        "diesel": "Diesel", "hybrid": "Hybrid", "hybrid-petrol": "Hybrid",
        "hybrid-diesel": "Hybrid", "electric": "Electric"}
BELARUS_FUEL = {"gas": "Gas (LPG/CNG)"}          # in cars.csv "gas" is LPG/CNG

COLOR = {"silver": "Silver", "black": "Black", "white": "White",
         "gray": "Grey", "grey": "Grey", "light grey": "Grey",
         "red": "Red", "dark red": "Red",
         "blue": "Blue", "dark blue": "Blue", "cyan": "Blue", "petroleum": "Blue",
         "green": "Green", "dark green": "Green", "olive": "Green",
         "brown": "Brown", "mocha": "Brown", "bronze": "Brown",
         "gold": "Beige", "champagne": "Beige", "beige": "Beige",
         "violet": "Violet", "purple": "Violet", "eggplant": "Violet",
         "yellow": "Yellow", "orange": "Orange", "other": "Other"}

REGION = {"Минская обл.": "Minsk Region", "Гомельская обл.": "Gomel Region",
          "Витебская обл.": "Vitebsk Region", "Брестская обл.": "Brest Region",
          "Могилевская обл.": "Mogilev Region", "Гродненская обл.": "Grodno Region"}


def _map(series, mapping, keep_unknown=True):
    low = series.astype(str).str.strip().str.lower()
    out = low.map(mapping)
    return out.fillna(series.astype(str).str.strip()) if keep_unknown else out


def load_egypt() -> pd.DataFrame:
    e = pd.read_csv(RAW / "Egypt-Used-Car-Price.csv", index_col=0)
    return pd.DataFrame({
        "ListingID": "EG-" + e.index.astype(str),
        "Country": "Egypt",
        "Brand": _map(e["Brand"], BRAND),
        "Model": e["Model"].astype(str).str.strip(),
        "Body": _map(e["Body"], BODY),
        "Transmission": _map(e["Transmission"], TRANSMISSION),
        "Year": e["Year"],
        "Fuel": _map(e["Fule"], FUEL),
        "Engine_CC": e["Engine_CC"],
        "Kilometers_Driven": e["Kilometers_Driven"],
        "Color": _map(e["Color"], COLOR),
        "Location": e["City"].astype(str).str.strip(),
        "Price": e["Price"].astype(float),
        "Currency": "EGP"})


def load_belarus() -> pd.DataFrame:
    c = pd.read_csv(RAW / "cars.csv")
    fuel = _map(c["engine_fuel"], {**FUEL, **BELARUS_FUEL})
    return pd.DataFrame({
        "ListingID": "BY-" + c.index.astype(str),
        "Country": "Belarus",
        "Brand": _map(c["manufacturer_name"], BRAND),
        "Model": c["model_name"].astype(str).str.strip(),
        "Body": _map(c["body_type"], BODY),
        "Transmission": _map(c["transmission"], TRANSMISSION),
        "Year": c["year_produced"],
        "Fuel": fuel,
        "Engine_CC": (c["engine_capacity"] * 1000).round(),   # litres -> cc (NaN stays NaN)
        "Kilometers_Driven": c["odometer_value"],
        "Color": _map(c["color"], COLOR),
        "Location": c["location_region"].map(REGION).fillna(c["location_region"]),
        "Price": c["price_usd"].astype(float),
        "Currency": "USD"})


def build() -> pd.DataFrame:
    df = pd.concat([load_belarus(), load_egypt()], ignore_index=True)[COLUMNS]
    # keep brand spelling consistent across sources (e.g. "BMW" vs "bmw")
    canon = df.groupby(df["Brand"].str.lower())["Brand"].agg(lambda s: s.value_counts().index[0])
    df["Brand"] = df["Brand"].str.lower().map(canon)
    return df


if __name__ == "__main__":
    data = build()
    data.to_csv(OUT, index=False, encoding="utf-8")
    print(f"wrote {OUT.name}: {data.shape[0]:,} listings x {data.shape[1]} columns")
    print(data["Country"].value_counts().to_string())
    for col in ["Body", "Transmission", "Fuel", "Color"]:
        print(f"\n{col}: {data[col].value_counts().to_dict()}")
    print(f"\nBrands: {data['Brand'].nunique()} | Locations: {data['Location'].nunique()}")
    print("Missing:", data.isna().sum()[data.isna().sum() > 0].to_dict())

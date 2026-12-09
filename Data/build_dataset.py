"""
Build Data/used_cars.csv from the Phase 1 data warehouse.

Input: Data/carswarehouse.csv = the export of the warehouse fact table
FactCarListing joined with its dimensions (DimVehicle, DimLocation, DimSource,
DimCurrency): 47,362 listings
  - SourceName = Cars.csv                  38,531 listings, Belarus, USD (2019)
  - SourceName = Egypt-Used-Car-Price.csv   8,831 listings, Egypt,   EGP (2023)

The warehouse keeps the source spelling of each value (e.g. "automatic" vs
"Automatic", Russian region names, "Gas" = petrol in Egypt but LPG in Belarus),
so this script maps both sources to one common structure (same column names,
same value spelling) for data mining. Nothing is removed here: every warehouse
listing is kept. Cleaning (duplicates, missing values) happens in preprocessing.py.

Run:  .venv\\Scripts\\python.exe Data\\build_dataset.py
"""
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
WAREHOUSE = HERE / "carswarehouse.csv"
OUT = HERE / "used_cars.csv"

COLUMNS = ["ListingID", "Country", "Brand", "Model", "Body", "Transmission", "Year", "Fuel",
           "Engine_CC", "Kilometers_Driven", "Color", "Location", "Price", "Currency"]

# ---------------------------------------------------------------------------
# value maps (lower-case source value -> common value)
# ---------------------------------------------------------------------------
BRAND = {"mercedes-benz": "Mercedes", "citroën": "Citroen",
         "citroã«n": "Citroen",          # "Citroën" stored with a broken encoding in the warehouse
         "ssang yong": "SsangYong", "ssangyong": "SsangYong", "ваз": "Lada", "газ": "GAZ", "заз": "ZAZ",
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
    low = series.astype(str).str.strip().str.lower().str.replace("_", " ")  # "Pick_up" -> "pick up"
    out = low.map(mapping)
    return out.fillna(series.astype(str).str.strip()) if keep_unknown else out


def load_warehouse() -> pd.DataFrame:
    return pd.read_csv(WAREHOUSE, encoding="utf-8-sig", na_values=["NULL"], low_memory=False)


def load_egypt(w: pd.DataFrame) -> pd.DataFrame:
    e = w[w["SourceName"] == "Egypt-Used-Car-Price.csv"]
    return pd.DataFrame({
        "ListingID": "EG-" + e["FactListingKey"].astype(int).astype(str),   # warehouse key
        "Country": "Egypt",
        "Brand": _map(e["MakeName"], BRAND),
        "Model": e["ModelName"].astype(str).str.strip(),
        "Body": _map(e["BodyType"], BODY),
        "Transmission": _map(e["Transmission"], TRANSMISSION),
        "Year": e["ModelYear"].astype(int),
        "Fuel": _map(e["FuelType"], FUEL),
        "Engine_CC": e["EngineCapacityCC"],
        "Kilometers_Driven": e["OdometerValue"].astype(int),
        "Color": _map(e["Color"], COLOR),
        "Location": e["CityName"].astype(str).str.strip(),
        "Price": e["PriceAmount"].astype(float),
        "Currency": e["CurrencyCode"]})


def load_belarus(w: pd.DataFrame) -> pd.DataFrame:
    c = w[w["SourceName"] == "Cars.csv"]
    return pd.DataFrame({
        "ListingID": "BY-" + c["FactListingKey"].astype(int).astype(str),   # warehouse key
        "Country": "Belarus",
        "Brand": _map(c["MakeName"], BRAND),
        "Model": c["ModelName"].astype(str).str.strip(),
        "Body": _map(c["BodyType"], BODY),
        "Transmission": _map(c["Transmission"], TRANSMISSION),
        "Year": c["ModelYear"].astype(int),
        "Fuel": _map(c["FuelType"], {**FUEL, **BELARUS_FUEL}),
        "Engine_CC": c["EngineCapacityCC"],                    # already cc in the warehouse
        "Kilometers_Driven": c["OdometerValue"].astype(int),
        "Color": _map(c["Color"], COLOR),
        "Location": c["RegionName"].map(REGION).fillna(c["RegionName"]),
        "Price": c["PriceAmount"].astype(float),
        "Currency": c["CurrencyCode"]})


def build() -> pd.DataFrame:
    w = load_warehouse().sort_values("FactListingKey")      # warehouse order (key 1..47,362)
    df = pd.concat([load_belarus(w), load_egypt(w)], ignore_index=True)[COLUMNS]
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

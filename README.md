# Car Used — Phase 2 (Data Mining)

Data-mining phase of the used-car project. Phase 1 (Data Warehousing) integrated two sources — `Cars.csv`
(Belarus, USD) and `Egypt-Used-Car-Price.csv` (Egypt, EGP) — with an SSIS package into the
`UsedCarWarehouseDB` star schema (`FactCarListing` + `DimSource`, `DimVehicle`, `DimLocation`). The joined star
schema was exported to `Data/carswarehouse.csv`, and every Phase 2 algorithm mines that file.

## Structure

```
Car_Used_Data_mining/
├── Data/
│   └── carswarehouse.csv        # Phase 1 star schema (fact + 3 dimensions) exported from UsedCarWarehouseDB (47,362 rows)
├── DataMining/
│   ├── preprocessing.py         # SHARED: clean, derive PriceBand, encode, scale, split, FPM transactions
│   ├── evaluation.py            # SHARED: identical metrics for everyone (classification / clustering / FPM)
│   ├── requirements.txt
│   ├── Pola_DM.ipynb            # Frequent Pattern Mining: Apriori (hand-written, checked with mlxtend)
│   ├── Amin_DM.ipynb            # Clustering: K-Means vs AGNES (agglomerative)
│   ├── Mazen_DM.ipynb           # Classification: Decision Tree vs KNN
│   └── *_trials.csv             # trial log written by each notebook
├── Phase2_Report.md             # group report (results from the executed notebooks)
└── README.md
```

Each member owns **one category**, using the algorithms taught in the labs:

| Member | Category | Algorithms |
|---|---|---|
| Pola Emad | Frequent Pattern Mining | Apriori |
| Amin Mohamed | Clustering | K-Means vs AGNES |
| Mazen Moatazbellah | Classification | Decision Tree vs KNN |

The notebooks are saved **with outputs** (already executed).

## Setup & run (Windows PowerShell)

```powershell
cd "C:\Users\mazen\OneDrive\Desktop\dataaaaaaaaaaaaaaaaaa\Car_Used_Data_mining"
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r DataMining\requirements.txt
```

Check the shared pre-processing prints the four spec checks:

```powershell
.venv\Scripts\python.exe DataMining\preprocessing.py
```

Then open a notebook in VS Code, pick the `.venv` kernel, and **Restart & Run All**.

## ⚠️ Python environment note (Windows Smart App Control)

If Smart App Control is **On**, brand-new package builds are blocked
(`ImportError: DLL load failed ... An Application Control policy has blocked this file`).
That is why:

- use **Python 3.12** (not 3.15) to create the `.venv`:
  `py -3.12 -m venv .venv`
- `requirements.txt` **pins older, widely used versions** (numpy 2.1.3, pandas 2.2.3, scikit-learn 1.5.2, …)
  — don't upgrade them.
- if `jupyter nbconvert` is blocked, call it through Python: `.venv\Scripts\python.exe -m nbconvert ...`

## What's shared vs individual

- **Shared, do not edit alone:** `preprocessing.py`, `evaluation.py`. Agree on the `SETTINGS` block in
  `preprocessing.py` as a group. The target is `PriceBand` (3-class: the price tertile inside each market, because the two sources use different currencies); raw `Price` is
  dropped from the classification features to avoid leakage.
- **Individual:** your own `*_DM.ipynb` and the `*_trials.csv` it writes.

## Hand-in checklist (per member)

- [x] Notebook runs top-to-bottom without errors, saved **with outputs**
- [x] Every trial (default + tuned) in the notebook and the trial-log CSV
- [x] Comparison table, plots, evaluation-metric justification, critical analysis
- [ ] Re-read your notebook and **rewrite the explanations / analysis in your own words**
- [ ] Be able to explain every step and hyperparameter in the discussion
- [ ] Paste your plots into the Word/PDF version of `Phase2_Report.md`

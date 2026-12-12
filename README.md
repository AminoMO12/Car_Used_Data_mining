# Car Used — Phase 2 (Data Mining)

Data-mining phase of the used-car project. Phase 1 (Data Warehousing, SSIS star schema) feeds a single
dataset CSV that every algorithm here shares.

## Structure

```
Car_Used_Data_mining/
├── Data/
│   ├── raw/                     # the two original source files loaded by Phase 1 (cars.csv, Egypt-Used-Car-Price.csv), for reference
│   ├── carswarehouse.csv        # export of FactCarListing + dimensions from the Phase 1 SQL Server warehouse = INPUT of Phase 2
│   ├── build_dataset.py         # carswarehouse.csv -> used_cars.csv (aligns the values of both sources)
│   └── used_cars.csv            # all 47,362 warehouse listings in one flat table (38,531 Belarus + 8,831 Egypt)
├── DataMining/
│   ├── preprocessing.py         # SHARED: clean, derive PriceBand, encode, scale, split, FPM transactions
│   ├── evaluation.py            # SHARED: identical metrics for everyone (classification / clustering / FPM)
│   ├── requirements.txt
│   ├── Pola_DM.ipynb            # Frequent Pattern Mining: Apriori (hand-written, checked with mlxtend)
│   ├── Amin_DM.ipynb            # Clustering: K-Means vs AGNES (agglomerative)
│   ├── Mazen_DM.ipynb           # Classification: Decision Tree vs KNN
│   └── *_trials.csv             # trial log written by each notebook
├── figures/                     # every plot of the three notebooks as PNG, for the Word/PDF report
├── Phase2_Report.docx           # the report to hand in (Word, with all figures)
├── Phase2_Report.md             # short version of the report (results from the executed notebooks)
├── Discussion_Prep.md           # questions and answers for the discussion
└── README.md
```

Each member owns **one category**, using the algorithms taught in the labs:

| Member | Category | Algorithms |
|---|---|---|
| Pola Emad | Frequent Pattern Mining | Apriori |
| Amin Mohamed | Clustering | K-Means vs AGNES |
| Mazen Moatazbellah | Classification | Decision Tree vs KNN |

All algorithms use the **47,362 warehouse listings** (47,185 after removing 177 duplicate listings).
Prices are in USD (Belarus) and EGP (Egypt), so the price level is measured **inside each country**
(`PriceBand` = cheapest / middle / most expensive third of that country). The notebooks are saved **with
outputs** (already executed). Approximate Run All times (depends on the machine): Pola ≈ 30 s, Amin ≈ 2–5 min, Mazen ≈ 2–8 min.

## Tools used

### Software

| Tool | Version | What it is used for |
|---|---|---|
| **Python** | **3.12** (tested on 3.12.10) | the language of all the code. ⚠️ Do **not** use 3.14 / 3.15: the pinned libraries have no ready-made builds for them, so installing fails |
| **venv** (built into Python) | – | a separate environment in `.venv/` that holds exactly the library versions below |
| **pip** (built into Python) | – | installs the libraries from `DataMining/requirements.txt` |
| **VS Code** + extensions **Python** and **Jupyter** (both by Microsoft) | latest | opening and running the notebooks (`.ipynb`) |
| **Git** | latest | cloning / pulling / pushing this repository |

### Python libraries (pinned in `DataMining/requirements.txt`)

| Library | Version | What it is used for |
|---|---|---|
| **pandas** | 2.2.3 | reading the CSV, cleaning, tables |
| **numpy** | 2.1.3 | numerical work |
| **scikit-learn** | 1.5.2 | K-Means, Decision Tree, KNN, `StandardScaler`, train/test split, `GridSearchCV`, metrics (F1, silhouette, …) |
| **scipy** | 1.14.1 | AGNES (`linkage`, `fcluster`) and the dendrograms; also required by scikit-learn |
| **mlxtend** | 0.23.1 | reference Apriori used to verify the hand-written Apriori |
| **matplotlib** | 3.9.2 | all plots |
| **pyparsing** | 3.1.4 | pinned only so matplotlib does not print deprecation warnings |
| **jupyter**, **ipykernel** | latest | running the notebooks |

The versions are pinned on purpose: on Windows with **Smart App Control** turned on, the newest package
builds are blocked (`ImportError: DLL load failed ... An Application Control policy has blocked this file`).
These older, widely used versions are allowed. **Do not upgrade them.**

## Setup & run (Windows PowerShell)

1. Install **Python 3.12** from [python.org](https://www.python.org/downloads/release/python-31210/) and tick
   **"Add python.exe to PATH"**.
2. Clone the repository and enter it:

   ```powershell
   git clone https://github.com/AminoMO12/Car_Used_Data_mining.git
   cd Car_Used_Data_mining
   ```

3. Create the virtual environment **with Python 3.12** and install the libraries:

   ```powershell
   py -3.12 -m venv .venv
   .venv\Scripts\python.exe -m pip install -r DataMining\requirements.txt
   ```

   *(Optional)* rebuild `used_cars.csv` from the warehouse export:

   ```powershell
   .venv\Scripts\python.exe Data\build_dataset.py
   ```

4. Check that everything works — this prints the pre-processing checks (the four required ones and the outliers):

   ```powershell
   .venv\Scripts\python.exe DataMining\preprocessing.py
   ```

5. In VS Code use **File → Open Folder** on the whole `Car_Used_Data_mining` folder (not a single notebook),
   open your notebook, click the kernel name at the top right → **Select Another Kernel → Python
   Environments → `.venv (Python 3.12.x)`**, then **Run All**.

## Troubleshooting

| Error | Cause → fix |
|---|---|
| `pip install` fails while building numpy / pandas | the venv was made with Python 3.14+ → delete `.venv` and recreate it with `py -3.12 -m venv .venv` |
| `DLL load failed ... Application Control policy has blocked this file` | Smart App Control blocks new builds → use Python 3.12 and the pinned versions exactly; do not upgrade packages |
| `ModuleNotFoundError: No module named 'preprocessing'` or `'pandas'` | wrong kernel (not `.venv`), or the notebook was opened outside the project folder → open the whole folder and select the `.venv` kernel |
| `FileNotFoundError: ... used_cars.csv` | `Data/` and `DataMining/` must stay side by side exactly as in the repository |
| kernel still shows an old Python version | **Ctrl+Shift+P → Developer: Reload Window**, then select the `.venv` kernel again |
| `jupyter nbconvert` is blocked | call it through Python: `.venv\Scripts\python.exe -m nbconvert ...` |

## What's shared vs individual

- **Shared, do not edit alone:** `preprocessing.py`, `evaluation.py`. Agree on the `SETTINGS` block in
  `preprocessing.py` as a group. The target is `PriceBand` (3-class: price tertiles inside each country);
  `Price` and `PricePct` are dropped from the classification features to avoid leakage.
- **Individual:** your own `*_DM.ipynb` and the `*_trials.csv` it writes.

## Hand-in checklist (per member)

- [x] Notebook runs top-to-bottom without errors, saved **with outputs**
- [x] Every trial (default + tuned) in the notebook and the trial-log CSV
- [x] Comparison table, plots, evaluation-metric justification, critical analysis
- [ ] Re-read your notebook and **rewrite the explanations / analysis in your own words**
- [ ] Be able to explain every step and hyperparameter in the discussion
- [x] Plots embedded in the Word version of the report (`Phase2_Report.docx`)

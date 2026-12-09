# Data Mining & Warehousing — Phase 2 (Data Mining) Report

**Module:** 26CSIS01H — Data Mining and Warehouse
**Dataset:** all 47,362 used-car listings of the Phase 1 data warehouse (Belarus + Egypt)
**Group:** Pola Emad (239571) · Amin Mohamed (247525) · Mazen Moatazbellah (244979)

> All numbers below come from the executed notebooks in `DataMining/`. For the Word/PDF version, paste the
> plots from each notebook where a figure is mentioned, and paraphrase the explanations in your own words.

---

## 1. Introduction

Phase 1 integrated two used-car sources into a SQL Server star schema (47,362 fact rows). In Phase 2 we mine
the same 47,362 listings to answer three questions:

1. **Which car attributes occur together, and what goes with each price level?** — Frequent Pattern Mining
2. **What natural market segments exist?** — Clustering
3. **Can we predict a car's price level from its attributes?** — Classification

### Work split

| Member | Category | Algorithm(s) | Source in the course |
|---|---|---|---|
| **Pola Emad** | Frequent Pattern Mining | **Apriori** (hand-written, verified with mlxtend) | Lab 5, Association Rules lecture |
| **Amin Mohamed** | Clustering | **K-Means** vs **AGNES** (agglomerative hierarchical) | Clustering lab, Lecture 7 |
| **Mazen Moatazbellah** | Classification | **Decision Tree** vs **K-Nearest Neighbours** | Lab 4, Lectures 8–9 |

The dataset build (`Data/build_dataset.py`), the pre-processing (`preprocessing.py`), the evaluation helpers
(`evaluation.py`) and this report are group work; each notebook (`<Name>_DM.ipynb`) and its trial log
(`<Name>_trials.csv`) is individual work.

### The algorithms in brief

- **Apriori** finds frequent itemsets level by level: frequent 1-itemsets → *join* into candidate
  k-itemsets → *prune* candidates that have an infrequent (k−1)-subset (Apriori property) → count support →
  repeat. Strong rules A ⇒ B are then generated from the frequent itemsets with a confidence threshold.
- **K-Means** chooses k centres, assigns every object to its nearest centre, moves each centre to the mean of
  its objects, and repeats until the centres stop moving.
- **AGNES** starts with every object as its own cluster and repeatedly merges the two closest clusters; the
  linkage (single, complete, average, Ward) defines "closest". Cutting the dendrogram gives k clusters.
- **Decision Tree** splits the data recursively on the attribute with the highest information gain (lowest
  impurity) until the leaves are pure or a stopping rule applies; a car is classified by following the tests
  to a leaf.
- **KNN** stores the training data and labels a new car by the (weighted) majority class of its k nearest
  neighbours under a distance measure (Euclidean or Manhattan).

---

## 2. Dataset

Phase 2 mines the **Phase 1 data warehouse**. `Data/carswarehouse.csv` is the export of the fact table
`FactCarListing` joined with its dimensions (vehicle, location, source, currency): 47,362 listings from the
two source files loaded by the SSIS ETL. `Data/build_dataset.py` reads this export and turns it into one flat,
mining-ready table, `Data/used_cars.csv` (one row per warehouse listing, `ListingID` = warehouse key):

| Source (`SourceName` in the warehouse) | Listings | Country | Price currency | Years |
|---|---|---|---|---|
| `cars.csv` | 38,531 | Belarus (6 regions) | USD | 1942–2019 |
| `Egypt-Used-Car-Price.csv` | 8,831 | Egypt (98 cities) | EGP | 1964–2023 |
| **`Data/used_cars.csv`** | **47,362** | | | |

**Common columns:** `ListingID, Country, Brand, Model, Body, Transmission, Year, Fuel, Engine_CC,
Kilometers_Driven, Color, Location, Price, Currency`.

**Harmonization:** the warehouse keeps the spelling of each source (e.g. `automatic` vs `Automatic`, Russian
region names, `Gas` meaning petrol in Egypt but LPG in Belarus, a broken `CitroÃ«n` encoding), so the build
step aligns the values; columns that exist for only one source (photos, warranty, features …) are left out: (e.g. `mechanical` → Manual, `4X4`/`suv` → SUV,
`universal` → Wagon, `gasoline`/Egyptian `Gas` → Petrol, colour shades → 13 base colours, Cyrillic brand and
region names → English, engine litres → cc). The result has 88 brands and **104 locations — the same 104
members as DimLocation in the Phase 1 warehouse**, which confirms the mapping matches Phase 1.

---

## 3. Data Flow

```mermaid
flowchart TD
    A["Source CSVs<br/>cars.csv (38,531, USD) + Egypt-Used-Car-Price.csv (8,831, EGP)"] --> B["SSIS ETL"]
    B --> C["Data Warehouse — star schema (Phase 1), 47,362 listings"]
    C --> X["Data/carswarehouse.csv<br/>FactCarListing + dimensions export"]
    X --> D["Data/build_dataset.py<br/>align values · keep the common columns"]
    D --> E["Data/used_cars.csv — 47,362 rows"]
    E --> F["preprocessing.py<br/>duplicates · missing values · PriceBand per country · encode · scale"]
    F --> G["Pola — Frequent Pattern Mining<br/>47,185 transactions → Apriori"]
    F --> H["Amin — Clustering<br/>47,185 cars, 4 numeric attributes → K-Means / AGNES"]
    F --> I["Mazen — Classification<br/>80/20 stratified split → Decision Tree / KNN"]
    G --> J["support · confidence · lift"]
    H --> K["silhouette · Davies-Bouldin · Calinski-Harabasz"]
    I --> L["macro-F1 · accuracy · ROC-AUC · confusion matrix"]
    J --> M["comparison → critical analysis → report"]
    K --> M
    L --> M
```

*(Redraw this in draw.io / PowerPoint for the Word version.)*

---

## 4. Pre-processing (the four required checks)

Output of `python DataMining/preprocessing.py`:

1. **Missing values / duplicates.**
   - `Engine_CC` is missing for **10** listings (electric cars in `cars.csv`) → filled with the **median**
     (numbers) / most frequent value (text).
   - **177** listings are exact duplicates of another listing (identical in every field except the ID) →
     removed. **47,362 → 47,185 cars** are used by every algorithm.
2. **Multi-class?** **Yes.** Prices are in two currencies (USD 2019, EGP 2023) and two markets, so a common
   price threshold would just separate the countries. The price level is therefore measured **inside each
   country**: `PriceBand` = the cheapest / middle / most expensive third of that country's listings →
   **Budget / Mid / Premium** (33.5 % / 33.4 % / 33.1 %), a balanced 3-class problem.

   | Country | Budget | Mid | Premium |
   |---|---|---|---|
   | Belarus | ≤ $2,999 | $2,999–7,300 | > $7,300 |
   | Egypt | ≤ 230,000 EGP | 230,000–430,000 | > 430,000 |

   `PricePct` (the car's price percentile in its country, 0–1) is the currency-free price used for
   clustering. `Price` and `PricePct` are removed from the classification inputs to avoid leakage.
3. **Categorical attributes:** `Country` (2 values), `Brand` (88), `Body` (9), `Transmission` (2), `Fuel` (5),
   `Color` (13), `Location` (104) → **one-hot encoding** (`drop_first=True`), giving **219 features**
   (216 dummies + `Year, Engine_CC, Kilometers_Driven`). `Model` (≈ 1,100 values), `ListingID` and `Currency`
   (identical to Country) are dropped. For frequent pattern mining each value becomes an item.
4. **Normalization:** Year 1942–2023, Engine_CC 200–8,000, Kilometers_Driven 0–1,000,000 — very different
   ranges, so distance-based methods (K-Means, AGNES, KNN) use **StandardScaler** (fitted on the training data
   only for classification). The Decision Tree uses unscaled data (splits are scale-invariant); KNN without
   scaling dropped from macro-F1 0.692 to 0.663, which confirms the need.

**Split for classification:** stratified 80/20 → **train 37,748 / test 9,437**, `random_state = 42`,
5-fold CV for tuning.

**Per-category data:**
- *Frequent pattern mining:* 47,185 transactions × 132 items (categorical values, `PriceBand`, and numeric
  attributes in bands: `Year<2000 / 2000_2009 / 2010_2015 / 2016+`, `Engine_Small (<1400cc) / Mid / Large
  (>2000cc)`, `Km_Low (<100k) / Mid / High (>250k)`).
- *Clustering:* the 4 numeric attributes `Year, Engine_CC, Kilometers_Driven, PricePct`, standardised.

---

## 5. Evaluation metrics and why

| Category | Main metric | Also reported | Justification |
|---|---|---|---|
| Frequent patterns | **Lift** (with support & confidence thresholds) | number of itemsets/rules, itemset size | support = how common, confidence = how reliable; lift is needed because very common items (`Country=Belarus` 81 %, `Fuel=Petrol` 69 %) give high confidence with no real association |
| Clustering | **Silhouette** | Davies-Bouldin, Calinski-Harabasz, smallest cluster, Adjusted Rand Index | no labels → internal measures of cohesion and separation; cluster size guards against "clusters" of 1–2 outliers |
| Classification | **Macro-F1** | accuracy, macro precision/recall, one-vs-rest ROC-AUC, confusion matrix, train-vs-test gap | treats the three bands equally; confusion matrix shows *which* bands are mixed; the gap reveals overfitting |

**Computational notes (47,185 cars).** All algorithms run on all cars, with two documented exceptions in
clustering: (1) AGNES needs the full distance matrix (≈ 8.9 GB), so its hierarchy is built on a random sample
of 10,000 cars and then every car is assigned to the nearest AGNES cluster centre; (2) while searching for k
and the linkage, the silhouette is estimated on 10,000 cars (exact silhouette ≈ 50 s per score); the **final
scores of both clustering models are exact on all 47,185 cars**. For KNN tuning the neighbours are found once
per fold and every k/weighting is evaluated from that list (same predictions as separate KNN runs, ≈ 10×
faster).

---

## 6. Member chapters

### 6.1 Frequent Pattern Mining — Apriori (Pola Emad)

**Implementation.** Apriori was written step by step as in Lab 5 (L₁ → join → prune → count → Lₖ, then rule
generation). It reproduces the lab's worked example exactly and returns the **same 1,243 itemsets with
identical supports** as `mlxtend`, and runs faster than it on the 47,185 transactions (≈ 0.1 s vs ≈ 1 s).

**Effect of the thresholds** (rules at min confidence 0.6):

| min_support | itemsets | rules |
|---|---|---|
| 0.03 | 2,706 | 8,231 |
| **0.05 (chosen)** | **1,243** | **3,480** |
| 0.10 | 374 | 898 |
| 0.20 | 82 | 116 |

Pruning at work: at k = 3, 991 joined candidates are cut to 730 before counting; at k = 4, 1,145 → 536.

**Lift filter.** 315 rules have lift ≤ 1.05 (consequents mostly `Fuel=Petrol`, `Country=Belarus`,
`Engine_Mid`) and are removed; **3,165 rules** remain, **2,696 with lift > 1.2**.

**Patterns per price band:**

| Rule | Support | Confidence | Lift |
|---|---|---|---|
| Hatchback + Year<2000 ⇒ **Budget** | 0.069 | **0.963** | 2.87 |
| Engine_Mid + Year<2000 ⇒ **Budget** | 0.173 | 0.874 | 2.61 |
| Belarus + Automatic + Year 2010–2015 ⇒ **Premium** | 0.079 | **0.950** | 2.87 |
| SUV + Automatic ⇒ **Premium** | 0.090 | 0.844 | 2.55 |
| Engine_Mid + Km_High + Year 2000–2009 ⇒ **Mid** | 0.062 | 0.693 | 2.08 |

Budget has 103 rules, Premium 73, **Mid 26 with confidence ≤ 71 %**. Market difference: `Country=Egypt ⇒
Automatic` (74 %) and `⇒ Sedan` (76 %); highest lift overall: `Egypt + Premium ⇒ Petrol + Automatic + Year
2016+` (confidence 82 %, lift 7.9).

*Figures: item support bar chart, candidates/pruned/frequent per level, thresholds vs rules,
support–confidence–lift scatter, per-band confidence bars, lift heat-map.*

### 6.2 Clustering — K-Means vs AGNES (Amin Mohamed)

| Model (scored on all 47,185 cars) | k | Silhouette ↑ | Davies-Bouldin ↓ | Calinski-Harabasz ↑ | Smallest cluster |
|---|---|---|---|---|---|
| **K-Means** | 3 | 0.390 | 0.932 | **27,905** | 5,856 |
| AGNES, Ward (built on 10,000, extended to all) | 3 | **0.392** | **0.911** | 27,672 | 4,799 |

- **k:** silhouette peaks at k = 3 (0.389 estimated, 0.390 exact) and falls quickly after; Davies-Bouldin is also lowest at k = 3.
- **Linkages (sample):** single and average link reach silhouettes of 0.51–0.67 but their smallest cluster is
  **1 car** (k = 3 single link: 9,998 + 1 + 1 — the chaining effect); complete link isolates 21–29 cars. Only
  Ward gives usable segments.
- **Extension:** 94.0 % of the sample cars keep their tree cluster after assigning all cars to the nearest
  Ward centre.
- **Agreement:** Adjusted Rand Index **0.89** — both methods find the same structure.
- **Segments (K-Means):** old high-mileage cheap cars (22,171; ≈ 1998, 302k km, 65 % Budget), newer mainstream
  cars (19,158; ≈ 2013, 130k km, 59 % Premium / 35 % Mid, 34 % Egyptian) and large-engine cars (5,856;
  3.3 L, 82 % automatic, 42 % SUV, 71 % Premium).

*Figures: elbow/silhouette/Davies-Bouldin vs k, dendrograms (4 linkages), silhouette & smallest cluster by
linkage, metric bars, PCA scatter, price-band mix per cluster, boxplots per cluster.*

### 6.3 Classification — Decision Tree vs KNN (Mazen Moatazbellah)

| Model | Train acc | Test acc | Macro-precision | Macro-recall | **Macro-F1** | ROC-AUC |
|---|---|---|---|---|---|---|
| Decision Tree (default, entropy, no limit) | 0.999 | 0.835 | 0.835 | 0.835 | 0.835 | 0.876 |
| **Decision Tree (tuned: Gini, max_depth 16)** | 0.922 | **0.849** | 0.851 | 0.849 | **0.850** | **0.914** |
| KNN (default, k = 5, Euclidean) | 0.798 | 0.691 | 0.695 | 0.691 | 0.692 | 0.853 |
| KNN (tuned: k = 51, Manhattan, distance) | – | 0.752 | 0.751 | 0.752 | 0.752 | 0.901 |

- 5-fold CV macro-F1: Decision Tree **0.837 ± 0.001**, KNN **0.738 ± 0.008**.
- Tuning: the tree's depth limit more than halved the train/test gap (16 → 7 points) and improved test F1; KNN gained
  6 points from Manhattan distance, distance weighting and a large k.
- Per band (tree F1): Budget 0.89, Premium 0.88, **Mid 0.78** (KNN: 0.79 / 0.81 / 0.66). Budget ↔ Premium
  confusions: tree 22, KNN 187 (of 9,437).
- Per country: tree macro-F1 0.842 (Egypt) and 0.852 (Belarus); KNN 0.690 (Egypt) vs 0.766 (Belarus).
- Tree's root split: **Year ≤ 2000**; importance: Year 47 %, Engine_CC 14 %, Country 7 %, Kilometers 5.5 %.
- Prediction time for the 9,437 test cars: tree 0.02 s, KNN ≈ 4 s.

*Figures: depth vs performance, top of the tree, feature importance, k vs CV-F1 per distance/weighting,
metric bars, confusion matrices, one-vs-rest ROC curves, CV box-plot.*

---

## 7. Critical analysis

**Which algorithm suits the data — and why**

- **Clustering → K-Means.** Tied with AGNES-Ward on quality (silhouette 0.390 vs 0.392, Davies-Bouldin
  slightly better for AGNES, Calinski-Harabasz for K-Means; ARI 0.89), but it clusters all 47,185 cars directly in about a second, while AGNES needs ≈ 9 GB for the full
  distance matrix and had to be built on a sample. AGNES was valuable for exploration: the linkage comparison
  showed that single/average/complete link only isolate outliers.
- **Classification → Decision Tree.** 10 macro-F1 points above KNN, stable across folds, good in both
  countries (0.842 / 0.852), about 200 times faster at prediction, and readable. KNN is hurt by the 219-dimensional one-hot
  space and by the smaller Egyptian market.
- **Frequent patterns → Apriori judged by lift.** Clear rules for Budget (old cars, ≤ 2000) and Premium
  (recent automatics, SUVs); lift was essential because two items cover 69–81 % of all cars.

**Consistent finding across the three categories:** the **Mid price band is the hardest to characterise** —
only 26 weak association rules, the lowest classification F1 for both models, and a cluster that mixes Mid
with Premium. Mid cars sit between two thresholds, so small price differences move them across a band.

**The two markets:** Egyptian listings are much newer and mostly automatic, Belarusian ones older and mostly
manual. Measuring price *within* each country made the two comparable: the same attributes (age, engine size,
mileage, transmission) explain the price level in both, and the tree is almost equally accurate for both.

**Failures and limitations**

- Overlapping clusters (silhouette ≈ 0.39); very skewed mileage (up to 1,000,000 km).
- AGNES built on a 21 % sample (memory); silhouette estimated on 10,000 cars during the search (final scores
  exact).
- Quantile price bands are artificial and balanced by construction; one 80/20 split (supported by 5-fold CV).
- Association rules depend on the chosen bands and thresholds, show co-occurrence not causation, and miss
  patterns of the smaller Egyptian market that fall below 5 % support.

---

## 8. Conclusion

Across all 47,362 warehouse listings, a used car's price level in its own market is driven mainly by **age,
engine size, mileage and transmission**. All three analyses agree: cars built before 2000 form the budget end
(rules up to 96 % confidence; a 65 %-Budget cluster; Budget F1 0.89), recent automatics and large-engine cars
form the premium end (rules 84–95 %; a 71 %-Premium cluster), and the middle of the market is the least
distinct. The most suitable algorithms are **K-Means** for segmentation, the **Decision Tree** for predicting
the price band (macro-F1 0.850), and **Apriori evaluated by lift** for describing attribute combinations.

---

## References

[1] J. Han, M. Kamber, and J. Pei, *Data Mining: Concepts and Techniques*, 3rd ed. Waltham, MA, USA: Morgan
Kaufmann, 2011.

[2] R. Agrawal and R. Srikant, "Fast algorithms for mining association rules," in *Proc. 20th Int. Conf. Very
Large Data Bases (VLDB)*, Santiago, Chile, 1994, pp. 487–499.

[3] F. Pedregosa *et al.*, "Scikit-learn: Machine learning in Python," *J. Mach. Learn. Res.*, vol. 12,
pp. 2825–2830, 2011.

[4] S. Raschka, "MLxtend: Providing machine learning and data science utilities and extensions to Python's
scientific computing stack," *J. Open Source Softw.*, vol. 3, no. 24, p. 638, 2018.

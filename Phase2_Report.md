# Data Mining & Warehousing — Phase 2 (Data Mining) Report

**Module:** 26CSIS01H — Data Mining and Warehouse
**Dataset:** Egyptian used-car listings, exported from the Phase 1 data warehouse
**Group:** Pola Emad (239571) · Amin Mohamed (247525) · Mazen Moatazbellah (244979)

> All numbers below come from the executed notebooks in `DataMining/`. For the Word/PDF version, paste the
> plots from each notebook where a figure is mentioned, and paraphrase the explanations in your own words.

---

## 1. Introduction

Phase 1 integrated two used-car sources into a SQL Server star schema. In Phase 2 we mine the Egyptian
listings to answer three questions:

1. **Which car attributes occur together, and what goes with each price level?** — Frequent Pattern Mining
2. **What natural market segments exist?** — Clustering
3. **Can we predict a car's price band from its attributes?** — Classification

### Work split (one category per member)

| Member | Category | Algorithm(s) | Source in the course |
|---|---|---|---|
| **Pola Emad** | Frequent Pattern Mining | **Apriori** (hand-written, verified with mlxtend) | Lab 5, Association Rules lecture |
| **Amin Mohamed** | Clustering | **K-Means** vs **AGNES** (agglomerative hierarchical) | Clustering lab, Lecture 7 |
| **Mazen Moatazbellah** | Classification | **Decision Tree** vs **K-Nearest Neighbours** | Lab 4, Lectures 8–9 |

The pre-processing (`preprocessing.py`), the evaluation helpers (`evaluation.py`) and this report are group
work; each notebook (`<Name>_DM.ipynb`) and its trial log (`<Name>_trials.csv`) is individual work.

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
- **KNN** stores the training data and labels a new car by the majority class of its k nearest neighbours
  under a distance measure (Euclidean or Manhattan).

---

## 2. Dataset

| Property | Value |
|---|---|
| Rows × columns | 8,831 × 12 |
| Attributes used | `Brand, Body, Transmission, Year, Fule, Engine_CC, Kilometers_Driven, Color, City, Price` |
| Dropped | exported row index (no meaning); `Model` (566 distinct values, redundant with `Brand`) |
| Currency | EGP only |

**Why only the Egyptian listings?** The Phase 1 warehouse holds two sources in two currencies (USD and EGP).
Mining a price-related target across mixed currencies would be meaningless without a conversion, so the
single-currency Egyptian listings were exported. At 8.8k rows every algorithm — including AGNES, which needs
the full distance matrix — runs on the complete data without sampling.

---

## 3. Data Flow

```mermaid
flowchart TD
    A["Source CSVs<br/>cars.csv (USD) + Egypt-Used-Car-Price.csv (EGP)"] --> B["SSIS ETL"]
    B --> C["Data Warehouse — star schema (Phase 1)"]
    C --> D["Data/used_cars.csv<br/>Egyptian listings, 8,831 rows"]
    D --> E["preprocessing.py<br/>clean · derive PriceBand · encode · scale"]
    E --> F["Pola — Frequent Pattern Mining<br/>items = attribute values → Apriori"]
    E --> G["Amin — Clustering<br/>4 numeric attributes, standardised → K-Means / AGNES"]
    E --> H["Mazen — Classification<br/>80/20 stratified split → Decision Tree / KNN"]
    F --> I["support · confidence · lift"]
    G --> J["silhouette · Davies-Bouldin · Calinski-Harabasz"]
    H --> K["macro-F1 · accuracy · ROC-AUC · confusion matrix"]
    I --> L["comparison → critical analysis → report"]
    J --> L
    K --> L
```

*(Redraw this in draw.io / PowerPoint for the Word version.)*

---

## 4. Pre-processing (the four required checks)

Output of `python DataMining/preprocessing.py`:

1. **Missing values / duplicates:** 0 missing cells, 0 duplicate rows. The code still handles both
   (text blanks → missing; numbers filled with the median, text with the most frequent value; exact
   duplicates dropped) so it is safe if the data changes.
2. **Multi-class?** **Yes.** `Price` is continuous, so it is cut at its tertiles into
   `PriceBand` = **Budget** (≤ 230,000 EGP, 34.0 %), **Mid** (230,000–435,000, 32.7 %), **Premium**
   (> 435,000, 33.3 %) — a balanced 3-class problem. The raw `Price` is removed from the classification
   inputs to avoid leakage.
3. **Categorical attributes:** `Brand, Body, Transmission, Fule, Color, City` → **one-hot encoding**
   (`drop_first=True`), giving **212 features** (209 dummies + `Year, Engine_CC, Kilometers_Driven`).
   For frequent pattern mining each value becomes an item instead (e.g. `Brand=Toyota`).
4. **Normalization:** ranges differ enormously — Year 1964–2023, Engine_CC 800–6,000,
   Kilometers_Driven 0–520,000, Price 14,000–6,200,000. Distance-based methods (K-Means, AGNES, KNN) use
   **StandardScaler** (fitted on the training data only for classification). The Decision Tree uses the
   unscaled data because its splits are scale-invariant; KNN without scaling dropped from macro-F1 0.660
   to 0.633, which confirms the need.

**Split for classification:** stratified 80/20 → train 7,064 / test 1,767, `random_state = 42`, 5-fold CV
for tuning.

**Per-category data:**
- *Frequent pattern mining:* 8,831 transactions × 130 items (categorical values, `PriceBand`, and the numeric
  attributes cut into bands: `Year<=2009 / 2010_2015 / 2016_2019 / 2020+`, `Engine_Small (<1400cc) / Mid /
  Large (>2000cc)`, `Km_Low (<50k) / Mid / High (>150k)`).
- *Clustering:* the 4 numeric attributes `Year, Engine_CC, Kilometers_Driven, Price`, standardised. Using all
  212 one-hot columns would let sparse brand/city dummies dominate the distances.

---

## 5. Evaluation metrics and why

| Category | Main metric | Also reported | Justification |
|---|---|---|---|
| Frequent patterns | **Lift** (with support & confidence thresholds) | number of itemsets/rules, itemset size | support = how common, confidence = how reliable; lift is needed because near-constant items (`Fule=Gas`, 98 %) give high confidence but no information (lift ≈ 1) |
| Clustering | **Silhouette** | Davies-Bouldin, Calinski-Harabasz, smallest cluster size, Adjusted Rand Index | no labels → internal measures of cohesion and separation; cluster size guards against "clusters" of 1–2 outliers |
| Classification | **Macro-F1** | accuracy, macro precision/recall, one-vs-rest ROC-AUC, confusion matrix, train-vs-test gap | treats the three bands equally; confusion matrix shows *which* bands are mixed; the gap reveals overfitting |

---

## 6. Member chapters

### 6.1 Frequent Pattern Mining — Apriori (Pola Emad)

**Implementation.** Apriori was written step by step as in Lab 5 (L₁ → join → prune → count → Lₖ, then rule
generation). It reproduces the lab's worked example exactly and returns the **same 1,057 itemsets with
identical supports** as `mlxtend`.

**Effect of the thresholds** (rules at min confidence 0.6):

| min_support | itemsets | rules |
|---|---|---|
| 0.03 | 1,933 | 8,112 |
| **0.05 (chosen)** | **1,057** | **4,496** |
| 0.10 | 439 | 1,695 |
| 0.20 | 125 | 364 |

The level table shows the pruning at work: at k = 3, 582 joined candidates are cut to 330 before counting;
at k = 4, 762 → 355.

**Redundancy.** 3,138 of the 4,496 rules only add/remove `Fule=Gas` (present in 98 % of cars) and 1,212 rules
have lift ≤ 1.05. After removing them, **1,358 rules** remain, **800 with lift > 1.2**.

**Patterns per price band:**

| Rule | Support | Confidence | Lift |
|---|---|---|---|
| Engine_Small + Manual + Year≤2009 ⇒ **Budget** | 0.051 | **0.991** | 2.92 |
| Sedan + Manual + Year≤2009 ⇒ **Budget** | 0.120 | 0.979 | 2.88 |
| SUV + Automatic ⇒ **Premium** | 0.079 | 0.775 | 2.33 |
| Km_Low + Automatic + Year 2020+ ⇒ **Premium** | 0.133 | 0.771 | 2.31 |
| Sedan + Automatic + Year 2010–2015 ⇒ **Mid** | 0.079 | 0.605 | 1.85 |

Budget has 61 rules, Premium 31, **Mid only 3** — the middle band has no distinctive attribute combination.
Highest-lift rule overall: `Engine_Small + Budget ⇒ Manual + Year≤2009` (lift 4.77).

*Figures: item support bar chart, candidates/pruned/frequent per level, thresholds vs rules,
support–confidence–lift scatter, per-band confidence bars, lift heat-map.*

### 6.2 Clustering — K-Means vs AGNES (Amin Mohamed)

| Model | k | Silhouette ↑ | Davies-Bouldin ↓ | Calinski-Harabasz ↑ | Smallest cluster |
|---|---|---|---|---|---|
| **K-Means** (k by silhouette) | 4 | **0.401** | **0.846** | **4,369** | 255 |
| AGNES, Ward (best usable) | 3 | 0.358 | 0.948 | 3,894 | 306 |
| AGNES, Ward at same k | 4 | 0.347 | 0.893 | 3,796 | 306 |

- **Linkages:** single and average link score silhouettes of 0.82–0.83 but their smallest "cluster" is
  **1–2 cars** (they only cut off outliers — the chaining effect); complete link isolates 25 cars. Only Ward
  gives usable segments, so solutions with a cluster < 2 % of the data were excluded.
- **Agreement:** Adjusted Rand Index 0.55 at the same k — both find the same main structure.
- **K-Means segments:** old high-mileage budget cars (3,253; ≈ 2006, 197k km, median 154k EGP, 72 % Budget),
  recent mainstream cars (4,904; ≈ 2018, 75k km, median 415k), new luxury cars (419; ≈ 2020, 41k km,
  median 1.55M, 100 % Premium) and large-engine cars (255; 3.8 L, median 620k, 70 % Premium).

*Figures: elbow/silhouette/Davies-Bouldin vs k, dendrograms (4 linkages), silhouette & smallest cluster by
linkage, metric bars, PCA scatter, price-band mix per cluster, boxplots per cluster.*

### 6.3 Classification — Decision Tree vs KNN (Mazen Moatazbellah)

| Model | Train acc | Test acc | Macro-precision | Macro-recall | **Macro-F1** | ROC-AUC |
|---|---|---|---|---|---|---|
| Decision Tree (default, entropy) | 0.999 | 0.868 | 0.869 | 0.867 | 0.868 | 0.901 |
| **Decision Tree (tuned: Gini, no depth limit)** | 0.999 | **0.880** | 0.880 | 0.879 | **0.880** | **0.910** |
| KNN (default, k = 5, Euclidean) | 0.792 | 0.658 | 0.670 | 0.658 | 0.660 | 0.822 |
| KNN (tuned: k = 51, Manhattan, distance) | 0.999 | 0.759 | 0.767 | 0.758 | 0.761 | 0.906 |

- 5-fold CV macro-F1: Decision Tree **0.872 ± 0.012**, KNN **0.764 ± 0.005**.
- Per band (tree F1): Budget 0.93, Premium 0.89, **Mid 0.82** (KNN: 0.82 / 0.79 / 0.67). The tree confuses
  Budget with Premium only 4 times in 1,767 cars, KNN 28 times.
- Tree's most important attributes: Transmission (root split), Year, Kilometers_Driven, Engine_CC, then brands.
- Tuning mattered far more for KNN (+10 F1 points: Manhattan distance and large k) than for the tree (+1.2).
- Prediction time for the test set: tree ≈ 6 ms, KNN ≈ 178 ms.

*Figures: depth vs performance, top of the tree, feature importance, k vs CV-F1 per distance/weighting,
metric bars, confusion matrices, one-vs-rest ROC curves, CV box-plot.*

---

## 7. Critical analysis

**Which algorithm suits the data — and why**

- **Clustering → K-Means.** Best on all three internal metrics and gives four interpretable market segments.
  AGNES confirmed the structure (ARI 0.55) and the dendrograms were useful for exploration, but the classic
  linkages from the lab mostly isolate outliers, Ward is weaker than K-Means, and AGNES costs O(n²) memory.
- **Classification → Decision Tree.** 12 macro-F1 points above KNN, stable across folds, fast and readable.
  KNN is hurt by the 212-dimensional one-hot space and needs heavy tuning.
- **Frequent patterns → Apriori with lift.** Clear, actionable rules for Budget and Premium; the method
  showed that confidence alone is misleading when one item is almost always present.

**Consistent finding across the three categories:** the **Mid price band is the hardest to characterise** —
only 3 association rules, the lowest classification F1 for both models, and the mainstream cluster mixes Mid
and Premium cars. Mid cars sit between two thresholds, so small price differences move them across a band.

**Failures and their meaning**

- The fully grown tree still has a 12-point train/test gap; it works here because many listings are
  near-duplicates, but it may generalise worse to listings from another period.
- Silhouettes around 0.4 mean reasonable but overlapping clusters; skewed `Price`/`Kilometers` values pull
  K-Means centres and create small luxury groups (a log-transform could help).
- Association rules show co-occurrence, not causation, and depend on the chosen bands and thresholds.

**Limitations:** quantile price bands are artificial and balanced by construction; one 80/20 split (supported
by 5-fold CV); clustering on numeric attributes only; Egyptian listings only (single currency).

---

## 8. Conclusion

The used-car market in this data is driven mainly by **age, mileage, transmission and engine size**. All
three analyses agree: old, manual, small-engine cars form a clear budget segment (rules with up to 99 %
confidence; 72 %-Budget cluster; Budget F1 0.93), new low-mileage automatics and SUVs form the premium end
(rules ≈ 77 %; a 100 %-Premium luxury cluster), and the middle of the market is the least distinct.
The most suitable algorithms are **K-Means** for segmentation, the **Decision Tree** for predicting the price
band (macro-F1 0.880), and **Apriori evaluated by lift** for describing attribute combinations.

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

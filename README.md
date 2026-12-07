# Predictive Maintenance of Transformers Using Machine Learning

An end-to-end machine learning and time-series sensor analytics pipeline for detecting early fault conditions and magnetic oil gauge anomalies in power distribution transformers using multi-sensor thermal, oil-level, and three-phase electrical telemetry.

---

## 1. Problem Statement & Project Goal

Power distribution transformers are critical grid assets whose unexpected failures lead to costly outages, equipment damage, and safety hazards. Traditional scheduled maintenance often misses sudden thermal or electrical anomalies between inspection intervals.

This project leverages historical IoT sensor telemetry from an operational distribution transformer to:
- Fuse thermal/oil indicators with three-phase voltage and current measurements on aligned timestamps.
- Visualize temporal trends across Oil Temperature (`OTI`), Winding Temperature (`WTI`), Ambient Temperature (`ATI`), and Oil Level (`OLI`).
- Train and benchmark supervised classification models to predict Magnetic Oil Gauge Alarm (`MOG_A`) fault states with high recall and precision.

---

## 2. Dataset Overview & Feature Schema

The repository includes two raw IoT telemetry CSV logs merged via an inner join on `DeviceTimeStamp`, yielding **20,465 aligned records across 18 columns** (16 input features + timestamp + binary target `MOG_A`):

### A. `Overview.csv` (20,316 rows × 8 columns)
| Feature | Description |
| :--- | :--- |
| **`DeviceTimeStamp`** | Timestamp of the sensor reading (`YYYY-MM-DD HH:MM:SS`) |
| **`OTI`** | Oil Temperature Indicator (°C) |
| **`WTI`** | Winding Temperature Indicator (°C) |
| **`ATI`** | Ambient Temperature Indicator (°C) |
| **`OLI`** | Oil Level Indicator (height) |
| **`OTI_A`** | Oil Temperature Indicator Alarm flag |
| **`OTI_T`** | Oil Temperature Indicator Trip flag |
| **`MOG_A`** | **Target Label:** Magnetic Oil Gauge Indicator Alarm (`0` = Normal, `1` = Fault) |

### B. `Current_Voltage.csv` (19,352 rows × 11 columns)
| Feature | Description |
| :--- | :--- |
| **`DeviceTimeStamp`** | Timestamp join key matching `Overview.csv` |
| **`VL1`, `VL2`, `VL3`** | Phase-to-neutral voltages across Lines 1, 2, and 3 (V) |
| **`IL1`, `IL2`, `IL3`** | Phase currents across Lines 1, 2, and 3 (A) |
| **`VL12`, `VL23`, `VL31`** | Line-to-line voltages across phases (V) |
| **`INUT`** | Neutral current (A) |

---

## 3. Data Pipeline & Methodology

```text
[Overview.csv (20,316 rows)]     [Current_Voltage.csv (19,352 rows)]
             │                                    │
             └──────────────┬─────────────────────┘
                            ▼
        [Datetime Parsing & Inner Join on DeviceTimeStamp]
                    (20,465 rows × 18 columns)
                            │
                            ▼
        [Exploratory Time-Series Visualization (OTI, WTI, ATI, OLI)]
                            │
                            ▼
        [80/20 Train-Test Split (random_state=30) + StandardScaler]
                            │
                            ▼
        [Model Training & Confusion Matrix Evaluation]
         ├── Logistic Regression
         ├── Support Vector Machine (SVC)
         ├── K-Nearest Neighbors (KNN)
         └── Random Forest Classifier (n_estimators=200)
```

---

## 4. Model Performance Comparison

Evaluated on the held-out 20% test split using confusion matrix metrics (`Accuracy`, `Precision`, `Recall`, and `Specificity`):

| Classifier | Accuracy | Precision | Recall (Sensitivity) | Specificity |
| :--- | :---: | :---: | :---: | :---: |
| **Random Forest (`n_estimators=200`)** | **98.51%** | **92.06%** | **93.59%** | **99.07%** |
| **Logistic Regression** | 97.31% | 85.42% | 89.07% | 98.26% |
| **Support Vector Machine (SVC)** | 95.06% | 88.97% | 59.38% | 99.16% |
| **K-Nearest Neighbors (`k=5`)** | 95.06% | 88.97% | 59.38% | 99.16% |

> **Key Takeaway:** **Random Forest** achieved the strongest overall performance (**98.51% accuracy** and **93.59% fault recall**), capturing non-linear interactions between winding/oil thermal behavior and three-phase load fluctuations while minimizing missed fault alerts.

---

## 5. Repository Contents

| File | Description |
| :--- | :--- |
| **`predictive_maintenance_transformer.ipynb`** | Complete Jupyter Notebook containing data ingestion, timestamp merging, time-series exploratory plots, feature scaling, model training, and confusion matrix evaluation. |
| **`Overview.csv`** | Transformer thermal, oil-level, and alarm/trip telemetry dataset. |
| **`Current_Voltage.csv`** | Transformer three-phase voltage and current telemetry dataset. |

---

## 6. How to Run Locally

1. **Clone the Repository:**
   ```bash
   git clone [https://github.com/JAISRIHARI/Predictive-Maintenance-of-Transformers-Using-Machine-Learning.git](https://github.com/JAISRIHARI/Predictive-Maintenance-of-Transformers-Using-Machine-Learning.git)
   cd Predictive-Maintenance-of-Transformers-Using-Machine-Learning
   ```
2. **Install Required Libraries:**
   ```bash
   pip install numpy pandas matplotlib seaborn scikit-learn jupyter
   ```
3. **Execute the Notebook:**
   Ensure `Overview.csv` and `Current_Voltage.csv` are in the same directory as `predictive_maintenance_transformer.ipynb`, then open and run all cells in Jupyter Notebook or VS Code.

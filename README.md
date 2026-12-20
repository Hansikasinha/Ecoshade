# 🎨 EcoShade AI

### Real-Time Wet-to-Dry Color Prediction in Industrial Textile Dyeing Using Pressure-Informed Machine Learning

EcoShade AI is a machine learning framework that predicts the **final dry-state color** of fabric directly from its **wet-state color** and the **squeeze-roll pressure** at the padder stage of a continuous pad-dyeing line. Predicting the shade *before* the fabric enters the stenter oven allows early process intervention, which can reduce off-shade production and thermal drying energy.

---

## 📌 Problem

In continuous pad-dyeing, fabric color changes noticeably as it goes from wet to dry. Quality checks are usually done **offline** on dry fabric, so hundreds or thousands of meters of off-shade fabric may already be produced (line speeds up to 80 m/min) before a mismatch is detected. Fixing it means re-dyeing, stripping, or discarding fabric, which wastes energy, water, and chemicals.

## 💡 Approach

A **multi-output Random Forest regressor** maps four inputs to three outputs:

| | Features |
|---|---|
| **Input (4)** | `W-L*`, `W-a*`, `W-b*` (wet CIELAB) + squeeze-roll pressure `P` (0.5, 1.0, 2.0, 4.0 bar) |
| **Output (3)** | `D-L*`, `D-a*`, `D-b*` (predicted dry CIELAB) |

```
Inline Spectrophotometer  →  Pressure Sensors  →  Edge Random Forest  →  Closed-Loop Stenter Control
   (wet L*, a*, b*)            (0.5 – 4.0 bar)        Inference               (PLC via Modbus TCP)
```

## 📊 Results

Evaluated on the held-out test set (80/20 group-wise split by production batch, N<sub>test</sub> = 610):

| Model | MAE | RMSE | Mean ΔE76 | Pass Rate (ΔE ≤ 1.0) |
|---|---|---|---|---|
| Linear Regression | 3.23 | 4.23 | 6.66 | 0.8% |
| MLP Neural Network | 1.38 | 1.92 | 2.77 | 13.3% |
| Gradient Boosting | 1.23 | 1.77 | 2.50 | 14.9% |
| **Random Forest (proposed)** | **0.86** | **1.47** | **1.73** | **39.7%** |

- Over 80% of predictions fall within ΔE ≤ 2.2
- Paired t-test vs. linear regression: t(609) = 33.89, p < 0.0001
- **Feature importance:** W-L\* 48.2%, squeeze pressure 27.4%, W-a\* 13.1%, W-b\* 11.3%

### ⚡ Edge deployment

- Hardware: ARM Cortex-A72 (1.5 GHz, 4 GB RAM)
- Mean inference latency: **12 ms** per sample (target window: 100 ms)
- Power draw: under 2.1 W
- Estimated thermal drying energy reduction: **12–18%**

---

## 🗂️ Repository Structure

> Update this to match your actual files.

```
Ecoshade/
├── README.md
├── ecoshade.ipynb          # Training, evaluation, and plots
├── data/
│   └── ecoshade_dataset.csv   # 3,048 textile samples

```

## 🧾 Dataset

- **3,048** physical textile samples collected from an operating mill, across varying yarn thicknesses and weave tightness
- Wet CIELAB values measured by an inline spectrophotometer after padding
- Squeeze-roll pressure at four levels: 0.5, 1.0, 2.0, 4.0 bar
- Dry CIELAB values measured after conditioning (65% RH, 20 °C, 24 h) under a D65 illuminant, 10° observer
- Outliers removed with Isolation Forest (edge-curl, short line stops)

| Target | Range |
|---|---|
| L\* | 34.86 – 82.90 |
| a\* | −32.89 – 59.35 |
| b\* | −43.12 – 74.22 |

> If the dataset cannot be shared publicly, describe how to request access here.

## 🚀 Getting Started

### 1. Clone the repo

```bash
git clone https://github.com/Hansikasinha/Ecoshade.git
cd Ecoshade
```

### 2. Install dependencies

```bash
pip install numpy pandas scikit-learn matplotlib jupyter
```

### 3. Run the notebook

```bash
jupyter notebook ecoshade.ipynb
```

Or open it in Google Colab and upload the dataset into the session.

### Minimal example

> Column names below are placeholders. Match them to your dataset.

```python
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupShuffleSplit

df = pd.read_csv("data/ecoshade_dataset.csv")

X = df[["W_L", "W_a", "W_b", "Pressure"]]
y = df[["D_L", "D_a", "D_b"]]

# Group-wise split so no production batch appears in both train and test
splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
train_idx, test_idx = next(splitter.split(X, y, groups=df["batch_id"]))

model = RandomForestRegressor(
    n_estimators=100,
    max_features="sqrt",   # 2 of 4 features per split
    criterion="squared_error",
    random_state=42,
)
model.fit(X.iloc[train_idx], y.iloc[train_idx])

pred = model.predict(X.iloc[test_idx])
```

Color difference (CIE76):

```python
import numpy as np
delta_e = np.sqrt(((y.iloc[test_idx].values - pred) ** 2).sum(axis=1))
print("Mean ΔE76:", delta_e.mean())
print("Pass rate (ΔE ≤ 1.0):", (delta_e <= 1.0).mean() * 100, "%")
```

## 🔁 Closed-Loop Control (concept)

When predicted dry color deviates from target by more than ΔE > 0.8, the edge engine sends a PD-style correction to the stenter PLC over Modbus TCP, adjusting squeeze pressure and line speed before the fabric enters the heating zones:

```
ΔP = Kp · (D-L* − L̂*) + Kd · d/dt (D-L* − L̂*)
```

## 🔮 Future Work

- Additional fibres, blends, and dye classes
- More process variables and operating conditions
- Batch-independent validation
- Pressure-setpoint optimization under constrained pressure shifts
- Improving the ΔE ≤ 1.0 pass rate for commercial use

```


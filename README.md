# Airline Passenger Satisfaction Prediction

An end-to-end machine learning project predicting airline passenger satisfaction (`satisfied` vs. `neutral or dissatisfied`) using **Keras 3** with a **PyTorch** backend. The model achieves **96.40% accuracy** on validation data through careful statistical feature analysis, leakage-free preprocessing, and a regularized deep neural network.

---

## Highlights

- **Statistical Feature Screening:** Chi-Square / Cramér's V analysis identified `Online boarding` ($V = 0.62$) and `Inflight wifi service` ($V = 0.53$) as the strongest satisfaction drivers.
- **Leakage-Free Pipeline:** Imputation (median) and scaling (`StandardScaler` + min-max normalization) fitted strictly on training data.
- **Deep Architecture:** 3-layer MLP (128 → 64 → 32) with Batch Normalization, Dropout, $L_2$ regularization, and learning rate scheduling.
- **Optimized Performance:** Achieved **96.40% validation accuracy** after decision-threshold tuning ($\tau = 0.436$).

---

## Dataset

- **Source:** Airline Passenger Satisfaction Survey (`train.csv`: 103,904 rows | `test.csv`: 25,976 rows)
- **Features:** 23 predictors including passenger demographics, flight distance, delay metrics, and 14 onboard service ratings (0–5 scale).
- **Target:** Binary classification (`satisfied`: 1, `neutral or dissatisfied`: 0).

---

## Model & Results

| Metric | Score |
|---|---|
| **Validation Accuracy (threshold = 0.50)** | **96.34%** |
| **Validation Accuracy (tuned $\tau = 0.436$)** | **96.40%** |
| **Course Benchmark Target** | $\ge 96.20\%$ |

---

## Project Structure
```text
├── data/
│   ├── train.csv          
│   └── test.csv           
├── satisfaction.ipynb     # EDA, statistical analysis & model training
├── requirements.txt       # Python dependencies
└── README.md

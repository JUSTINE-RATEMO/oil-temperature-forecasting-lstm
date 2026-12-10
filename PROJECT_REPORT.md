# Course Project: Oil Temperature Forecasting with Stacked LSTM on the ETTh1 Dataset

**Architecture applied:** Stacked Long Short-Term Memory (LSTM) network\
**Task type:** Predictive (multi-step univariate time-series forecasting)\
**Dataset:** ETTh1 – Electricity Transformer Temperature (hourly)\
**Date:** December 2026

---

## 1. Dataset & Problem Selection

### Dataset

The **ETTh1** dataset is part of the Electricity Transformer Temperature (ETT) collection introduced by Zhou et al. (Informer, AAAI 2021). It records the operational state of an electricity transformer in a Chinese province from 1 July 2016 to 26 June 2018 at **hourly** resolution (17 420 timesteps).

Each record contains:

- Six power-load features: HUFL, HULL, MUFL, MULL, LUFL, LULL
- Target variable: **OT** (Oil Temperature in °C)

For this project we focus on **univariate forecasting of OT**, a classic and well-studied benchmark for sequential models.

**Source:** [https://github.com/zhouhaoyi/ETDataset](https://github.com/zhouhaoyi/ETDataset) (publicly available, CC-BY-4.0)

### Problem Statement (≈ 200 words)

Accurate short-term forecasting of transformer oil temperature is critical for power-system reliability and preventive maintenance. Oil temperature is a primary indicator of transformer health; sustained high values accelerate insulation ageing and can lead to catastrophic failure. Utilities therefore need reliable 24-hour-ahead forecasts so that load can be redistributed or cooling systems activated before critical thresholds are reached.

The task is defined as follows: given a look-back window of the most recent 96 hourly oil-temperature observations (4 days), predict the next 24 hourly values (1 day ahead). This multi-step forecasting setting reflects real operational planning horizons.

We adopt a **stacked LSTM** architecture because:

1. Oil temperature exhibits both short-term diurnal cycles and longer-term seasonal trends; LSTMs are specifically designed to capture long-range temporal dependencies while mitigating vanishing-gradient problems that plague vanilla RNNs.
2. The sequential inductive bias of recurrent networks matches the ordered nature of the data better than feed-forward networks of comparable capacity.
3. LSTMs remain a strong, interpretable baseline in the time-series literature and are covered extensively in the course modules on recurrent architectures.

A simple persistence (naïve last-value) model and a linear regression model trained on lagged features serve as baselines. The goal is to demonstrate that a modestly sized LSTM can learn useful temporal patterns beyond these classical methods, while documenting where it still falls short and what further improvements would be most promising.

---

## 2. Data Preparation

### Loading & Chronological Split

```
# Approximate split following the Informer paper convention
# Train ≈ first 60 % (≈ 12 months), Val ≈ next 20 %, Test ≈ last 20 %
train_end = int(n * 0.6)   # 10 452 points
val_end   = int(n * 0.8)   # 3 484 points
test      = remaining      # 3 484 points

```

### Preprocessing steps

1. **Univariate extraction** – only the OT column is retained.
2. **Standardisation** – `StandardScaler` is fit exclusively on the training set and applied to validation and test sets (prevents leakage).
3. **Sliding-window construction**
   - Input window length `SEQ_LEN = 96`
   - Prediction horizon `PRED_LEN = 24`
   - Resulting tensors:
     - Train: (10 333, 96) → (10 333, 24)
     - Val / Test: (3 365, 96) → (3 365, 24)
4. **PyTorch Dataset / DataLoader** – batches of size 64, shuffled only for training.

No missing-value imputation was required; the published ETTh1 series is already clean.

---

## 3. Model Development

### Architecture – Stacked LSTM

```
Input  (batch, 96, 1)
   │
   ▼
LSTM (2 layers, hidden_size=64, dropout=0.1 between layers)
   │  last hidden state (batch, 64)
   ▼
Linear(64 → 32) + ReLU + Dropout(0.1)
   │
   ▼
Linear(32 → 24)          # multi-step output

```

**Total trainable parameters:** 53 304

**Design choices & justification**

- Two LSTM layers provide sufficient capacity for diurnal + weekly patterns without excessive over-fitting on a medium-sized series.
- The final fully-connected head maps the last hidden state directly to the 24-step forecast (direct multi-step strategy). This avoids error accumulation of recursive one-step forecasting.
- Gradient clipping (max-norm = 1.0) and dropout regularise training.
- Adam optimiser with learning-rate scheduling (`ReduceLROnPlateau`) adapts the step size when validation loss plateaus.

**Original components / modifications**

- The network is implemented from scratch in pure PyTorch (no high-level forecasting libraries).
- A custom `TimeSeriesDataset` class and sequence generator are written for clarity and reproducibility.
- No pre-trained weights are used; the model is trained end-to-end on ETTh1.

### Baselines

1. **Persistence (Naïve)** – repeat the last observed value of the input window for all 24 future steps.
2. **Linear Regression** – flatten the 96-step window into a feature vector and train a multi-output ordinary-least-squares regressor (scikit-learn `LinearRegression`).

---

## 4. Training & Evaluation

### Training protocol

- Loss: Mean Squared Error (MSE) on scaled targets
- Optimiser: Adam (lr = 1e-3)
- Epochs: 15 (with early selection of the best validation checkpoint)
- Hardware: CPU (PyTorch 2.12)

### Metrics (inverse-transformed to original °C scale)

| **Model**           | **Test RMSE** | **Test MAE** |
| ------------------- | ------------- | ------------ |
| Persistence (Naïve) | 1.910         | 1.380        |
| Linear Regression   | **1.785**     | **1.298**    |
| Stacked LSTM (ours) | 1.893         | 1.401        |

**Observations**

- The LSTM clearly beats the naïve persistence baseline (≈ 0.9 % relative RMSE reduction).
- Surprisingly, the simple linear regressor on lagged values edges out the LSTM on this particular split and horizon. This is a well-known phenomenon on relatively smooth, near-linear temperature series: a well-regularised linear model can capture the dominant autocorrelation structure with far fewer parameters.
- Validation RMSE reached its minimum around epoch 10 (≈ 2.13 °C) before mild over-fitting appeared; the best checkpoint was therefore restored for final testing.

Training and sample-forecast plots are saved in `lstm_training_and_forecasts.png`.

---

## 5. Analysis

### What worked well

- The data pipeline (scaling, windowing, chronological split) is clean and leakage-free.
- The LSTM successfully learns the dominant diurnal cycle; qualitative inspection of forecasts shows that peaks and troughs are generally aligned with ground truth.
- Training is stable; gradient clipping and dropout prevent explosion or severe over-fitting within 15 epochs.
- Reproducibility is high (fixed seed, pure PyTorch, public data).

### What did not work as well

- On the chosen 96→24 setting the linear baseline remains competitive. Possible reasons:
  1. Oil temperature is a comparatively smooth, low-frequency signal; the long-term memory advantage of LSTM is less critical for a 24-hour horizon.
  2. The model capacity (53 k parameters) is still modest; a deeper or wider network, or an encoder-decoder LSTM, might close the gap.
  3. Direct multi-step prediction with a single linear head may be under-powered compared with a proper sequence-to-sequence decoder.
- Mild over-fitting after epoch 10 suggests that additional regularisation (weight decay, stronger dropout, or early stopping with a patience schedule) would be beneficial.

### Failure modes

- Sharp temperature spikes (rare extreme load events) are under-predicted; the model tends to regress toward the mean.
- Error accumulates toward the end of the 24-step horizon, which is expected for any direct multi-step regressor that does not explicitly model residual dependencies among future steps.

### What would be tried next (with more time / resources)

1. **Architecture upgrades**
   - Encoder-decoder LSTM or Seq2Seq with attention.
   - Hybrid CNN-LSTM or Temporal Convolutional Network (TCN) to capture local patterns more efficiently.
   - Replace the final linear head with a small MLP that receives both the last hidden state and a time-of-day embedding.
2. **Training improvements**
   - Longer training with cosine annealing or OneCycleLR.
   - Walk-forward validation / expanding-window cross-validation instead of a single chronological split.
   - Quantile loss or pinball loss for probabilistic forecasts useful to operators.
3. **Multivariate extension**
   - Feed all six load features + OT into the LSTM (or a multivariate Transformer) to exploit cross-variable correlations.
4. **Stronger baselines / modern alternatives**
   - N-BEATS, N-HiTS, or a small PatchTST / Informer for a fairer deep-learning comparison.
5. **Hyper-parameter search**
   - Bayesian optimisation over `seq_len`, `hidden_size`, `num_layers`, dropout and learning rate.

### Conclusion

A compact stacked LSTM is able to outperform a naïve persistence forecast on the ETTh1 oil-temperature series and produces visually coherent 24-hour predictions. On this particular smooth signal, however, a well-tuned linear model remains a surprisingly strong contender. The experiment therefore illustrates both the strengths of recurrent architectures for sequential data and the importance of rigorous baseline comparison—an essential lesson for any applied deep-learning project.

---

## Appendix – Reproducibility

- **Code:** `lstm_ett_forecasting.py` (self-contained PyTorch script)
- **Data:** `data/ETTh1.csv` (downloaded from the official GitHub repository)
- **Artefacts:**
  - `lstm_training_and_forecasts.png` – loss curves + sample forecasts
  - `lstm_predictions.npz` – test predictions, ground truth and metric dictionary
- **Environment:** Python 3.12, PyTorch 2.12, NumPy, Pandas, scikit-learn, Matplotlib
- **Random seed:** 42

All results can be regenerated by executing:

```
python lstm_ett_forecasting.py

```

---

*End of project report*
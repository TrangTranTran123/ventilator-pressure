# Ventilator Pressure Prediction — LightGBM vs Bi-LSTM

Predicting airway pressure during mechanical-ventilator breaths
(Kaggle: Google Brain – Ventilator Pressure Prediction). Physics-based
features, LightGBM vs a bidirectional LSTM, a multi-seed ablation of an
idea from the 3rd-place solution, and a one-shot hold-out evaluation:
**MAE 0.823 cmH2O**.

## Problem

- **Data:** 75,450 breaths × 80 time steps (~6M rows), recorded from a
  ventilator connected to an artificial test lung.
- **Inputs:** control signals `u_in` (inspiratory valve, 0–100) and `u_out`
  (expiratory valve, 0/1), plus lung parameters R (resistance) and C (compliance).
- **Target:** airway pressure (cmH2O).
- **Metric:** MAE on the inspiratory phase only (`u_out == 0`).
- **Split:** by `breath_id`. Hold-out = `breath_id % 10 == 0`;
  validation = `% 10 == 1`; training = the rest. An assert checks that no
  hold-out breath is in the training data.

## Results

| Model | Training data | MAE (cmH2O) |
|---|---|---|
| Lookup-table baseline (median per R, C, time step) | training breaths | 6.061 (validation) |
| 3-layer Bi-LSTM (1.09M params, masked loss) | 10% of training breaths | 0.933 ± [std] (validation) |
| LightGBM + physics features | 10% of training breaths | 0.908 ± [std] (validation) |
| **LightGBM (final)** | all development breaths | **0.823 (hold-out, evaluated once)** |

The hold-out MAE is lower than the validation MAE, mainly because the final
model was trained on about 10× more data.

## Highlights

- **Physics-based features:** cumulative `u_in` (≈ lung volume), lags and
  differences of `u_in`, `R*u_in`, `cumsum(u_in)/C`, based on
  pressure ≈ R·flow + volume/C. They cut MAE by 85% vs the baseline
  (6.06 → 0.91).
- **Masked loss (LSTM):** `u_out` is an input, but `u_out == 1` steps are
  excluded from the loss and the metric. LightGBM was trained on
  [all rows / only `u_out == 0` rows].
- **Model choice before the hold-out run:** at 10% data the two models are
  within seed noise (0.908 vs 0.933). LightGBM was chosen by a rule fixed in
  advance: it improved more with data (MAE −0.168 vs −0.035 from 3% to 10%)
  and trained about 4× faster (21 s vs 85 s).
- **Testing a top-solution idea:** an auxiliary pressure-difference loss
  from the 3rd-place solution first lowered MAE by 0.151. With a cosine
  learning-rate schedule the effect dropped to 0.006, smaller than the
  seed-to-seed spread. The early "gain" came from unstable training without
  a schedule, not from the idea itself.
- **Physics-feature ablation (extension):** with vs without physics
  features at 1%, 3% and 10% of the training breaths:
  [1%: X → Y, 3%: X → Y, 10%: X → Y; seed 0, so small differences may be noise].

## How to run

1. Open `Ventilator_Project1.ipynb` in Google Colab (a T4 GPU is enough).
2. Add your own Kaggle API key and accept the competition rules.
   The notebook downloads `train.csv` into `/content`.
3. Run all cells from top to bottom.

## Data

The competition data is not included, because Kaggle's rules do not allow
sharing it. Download it from the
[competition page](https://www.kaggle.com/competitions/ventilator-pressure-prediction/data).

## Tools

Python, PyTorch, LightGBM, pandas, NumPy, Matplotlib, Google Colab.

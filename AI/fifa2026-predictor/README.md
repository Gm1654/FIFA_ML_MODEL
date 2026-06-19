# FIFA World Cup 2026 — Match Prediction & Tournament Simulator

Predict match outcomes and simulate the full 2026 FIFA World Cup using historical international results, Elo ratings, squad statistics, and machine learning.

## Project structure

```
fifa2026-predictor/
├── data/                  # Match results, Elo ratings, team stats
├── src/                   # Core Python modules
├── models/                # Trained model (best_model.pkl)
├── train.py               # Train and save the best model
└── app.py                 # Streamlit dashboard (3 pages)
```

## Setup

```bash
pip install -r requirements.txt
python train.py
streamlit run app.py
```

## Features

- **Match Predictor** — Home win / draw / away win probabilities for any two of the 48 World Cup teams
- **Tournament Simulator** — Full group stage (12 groups × 4 teams) + knockout bracket using the official 2026 draw
- **Championship Odds** — 10,000 Monte Carlo simulations with probability tables and Plotly charts

## Model

Three classifiers are trained on matches from 1990–2021 and evaluated on 2022+ data:

- Logistic Regression
- Random Forest
- XGBoost

The best model (lowest log loss) is isotonically calibrated and saved to `models/best_model.pkl`.

## Data

| File | Description |
|------|-------------|
| `results.csv` | International match results (1990+ used for training) |
| `elo_ratings_wc2026.csv` | Historical Elo ratings for all 48 WC 2026 teams |
| `train.csv` | Team features for WC 2006–2022 |
| `test.csv` | Team features for WC 2026 (48 teams) |

## 2026 Group Draw

Official groups A–L from the December 2025 Final Draw (USA / Canada / Mexico 2026).

## License

Data sources are documented in `data/elo_ratings_wc2026.README.md`.

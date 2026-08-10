# Booking Cancellation Forecast

ML project for predicting hotel booking cancellations (UrbanStay) and evaluating model economic impact.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env  # fill DB credentials
```

Data can be loaded from PostgreSQL (see `.env.example`) or from local CSVs in `data/` (gitignored).

## Contents

- `main.ipynb` — full pipeline: EDA, preprocessing, models, calibration, business metrics
- `Task.md` — project brief

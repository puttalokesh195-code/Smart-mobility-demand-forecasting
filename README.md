# Smart Mobility Demand Forecasting (`SDC-Simple`)

Simplified rewrite of the Smart Mobility Demand Forecasting system with the same functionality and cleaner, shorter code.

## Stack

- **Backend & UI Host:** Node.js + Express (`server/`)
- **Database:** MySQL (`users`, `predictions` — auto-created and seeded on startup)
- **Frontend:** Vanilla HTML/CSS/JS + Leaflet (`client/`)
- **ML Inference Service:** Python FastAPI + scikit-learn (`main.py`)

## Quick Start

1. Configure `.env` (copy `.env.example` to `.env` and set `DB_PASSWORD`).
2. Install dependencies:
   ```powershell
   npm install
   pip install -r requirements.txt
   ```
3. Start the Python ML service (Terminal 1):
   ```powershell
   npm run ml
   ```
4. Start the Node.js server (Terminal 2):
   ```powershell
   npm start
   ```
5. Open `http://127.0.0.1:3000/` in your browser.

## Tests

```powershell
npm test
python -m pytest tests -v
```

## Retraining (Optional)

Pre-trained artifacts live in `artifacts/`. To retrain from the dataset CSV (`data/a.csv` or `../SDC/data/a.csv`):

```powershell
python train_model.py
python export_station_heatmap.py
```

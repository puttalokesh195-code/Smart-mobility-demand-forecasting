# Smart Mobility Demand Forecasting (`SDC-Simple`) — Complete Project Study Guide

> **Purpose of This Document:** This is a ground-up, comprehensive technical study guide covering the entire **`SDC-Simple`** (`smart-mobility-demand-forecasting-simple`) application. It is written so any developer or team member can read it from start to finish and understand **what** the project is, **how** it simplifies the original `SDC` codebase while keeping 100% of its core functionality, **every** library, dataset column, feature, and API contract used, and **how every code file works** line by line.

---

## Table of Contents

- [Part 1 — Project Identity, Purpose & Simplification Philosophy](#part-1--project-identity-purpose--simplification-philosophy)
- [Part 2 — Everything Used to Build This Project (Tech Stack & File Map)](#part-2--everything-used-to-build-this-project-tech-stack--file-map)
- [Part 3 — System Architecture & Request Lifecycle](#part-3--system-architecture--request-lifecycle)
- [Part 4 — Complete Feature Catalog & REST API Reference](#part-4--complete-feature-catalog--rest-api-reference)
- [Part 5 — Data Engineering & Machine Learning Pipeline (`train_model.py` & `export_station_heatmap.py`)](#part-5--data-engineering--machine-learning-pipeline-train_modelpy--export_station_heatmappy)
- [Part 6 — Python FastAPI ML Inference Service (`main.py`)](#part-6--python-fastapi-ml-inference-service-mainpy)
- [Part 7 — Node.js / Express Backend Walkthrough (`server/`)](#part-7--nodejs--express-backend-walkthrough-server)
- [Part 8 — Simplified MySQL Database & Auto-Bootstrap (`server/db.js`)](#part-8--simplified-mysql-database--auto-bootstrap-serverdbjs)
- [Part 9 — Frontend UI & Leaflet HSL Heatmap (`client/`)](#part-9--frontend-ui--leaflet-hsl-heatmap-client)
- [Part 10 — Testing, Security Tradeoffs & `SDC` vs. `SDC-Simple` Comparison](#part-10--testing-security-tradeoffs--sdc-vs-sdc-simple-comparison)
- [Part 11 — Deep Understanding Check (Concept & Code Mastery Q&A)](#part-11--deep-understanding-check-concept--code-mastery-qa)

---

## Part 1 — Project Identity, Purpose & Simplification Philosophy

### 1.1 What Is `SDC-Simple`?

`SDC-Simple` is a **full-stack urban bike-sharing operations and machine learning decision-support web application**. Given a target date, hour of day, and weather forecast (temperature, daily min/max temperature, wind speed, precipitation, humidity, sunshine, weather code, season, and holiday flag), the system:

1. **Classifies** the weather-and-time conditions into one of four unsupervised **contextual demand profiles** using K-Means clustering (`Contextual demand profile 1–4`).
2. **Predicts** the total number of shared bicycles that will be checked out city-wide ($\hat{Y}$) during that hour using a `HistGradientBoostingRegressor` pipeline.
3. **Benchmarks** that ML prediction against a historical `(day_of_week, hour)` average to detect whether demand is unusually high or low.
4. **Calculates** how many physical bicycles must be active concurrently on the street (using Little's Law with mean trip duration $14.68\text{ min}$ and a $20\%$ safety buffer) and issues an actionable fleet recommendation (`Increase`, `Maintain`, or `Reduce bicycle availability`).
5. **Allocates** the city-wide forecast down to individual docking stations across **Bergen, Norway** (122 stations) using historical pickup shares, rendered visually on an interactive green-to-red OpenStreetMap demand heat map.
6. **Persists** every forecast, optional location pin, warning, and station breakdown in **MySQL** (`smart_mobility_simple`) for historical filtering, annotation, and fleet user administration.

### 1.2 Project Identifiers

| Identifier | Value | Where Used |
|---|---|---|
| **Official Project Title** | **Smart Mobility Demand Forecasting** | `main.py`, `README.md`, HTML page titles |
| **Package Name** | `smart-mobility-demand-forecasting-simple` (`v1.0.0`) | `package.json` |
| **UI Brand Badge** | `SM` — **Smart Mobility** | `client/js/common.js` (`renderHeader`) |
| **Database Name** | `smart_mobility_simple` | `.env`, `.env.example`, `server/db.js` |

Every phrase in the title maps directly to a concrete module:
1. **"Smart Mobility"** — Urban shared micro-mobility operations powered by historical Bergen Bysykkel 2023 trip records combined with meteorological observations (explicitly filtering out electric scooters to focus solely on shared bicycles).
2. **"Demand Forecasting"** — Predicting hourly bicycle departures ($\hat{Y}$) from non-linear weather + cyclic calendar interactions rather than static averages.
3. **"and Capacity Allocation"** — Translating hourly departures into concurrent active bicycles, actionable inventory alerts ($\pm 15\%$ vs. baseline), and station-level pickup distributions across 122 Bergen stations.

### 1.3 Why `SDC-Simple` Exists (What Was Simplified from `SDC`)

The original `SDC` project accumulated heavy enterprise and deployment boilerplate (8 nested backend directories, 9 custom `AppError` subclasses, a 485-line manual validation middleware, a 39-column SQL schema with migration versioning, a 140-line custom HTML5 Canvas RGBA pixel shader, Kaggle publishing scripts, and CI/Render blueprints).

`SDC-Simple` keeps **100% of the user-facing and ML functionality** while rewriting the codebase so every file is flat, concise, and easy to follow:

- **Backend (`server/`):** Consolidated from 17 nested files (`config/`, `controllers/`, `services/`, `models/`, `middleware/`, `routes/`, `db/`, `scripts/`, `utils/`) into **5 flat modules** (`db.js`, `ml.js`, `validate.js`, `routes.js`, `server.js` — `974` lines total).
- **Database Schema:** Simplified from 3 relational tables (39-column `prediction_history` + `prediction_station_allocations` + `schema_migrations`) and separate CLI `migrate`/`seed` scripts down to **2 clean tables** (`users` and `predictions` combining indexed query columns with `JSON` columns), **created and seeded automatically** on startup.
- **Python ML API (`main.py`):** Streamlined from `407` lines to `284` clean lines while keeping the exact same validation, warnings, model pipeline, and JSON response contract.
- **Frontend (`client/`):** Replaced IIFEs across 10 JS files, verbose `ui.el()` node-builder trees, and the 140-line `Uint8ClampedArray` pixel LUT canvas loop with **8 clean JS files** using safe `escapeHtml()` templates and standard Leaflet `L.circleMarker` layers colored via CSS `hsl()`.

### 1.4 The Real-World Problem Being Solved

Shared bicycle operators face **spatial and temporal imbalance**:
- **Under-supply during surges:** On sunny spring/summer commute peaks, central and university stations (such as *Møllendalsplass*) empty out quickly, leaving riders stranded.
- **Over-supply during slumps:** On cold, rainy, or holiday hours, hundreds of bicycles sit idle across docks.
- **Naive baselines fail on weather:** A calendar-only average `(day_of_week, hour)` explains only $24.6\%$ of demand variance ($R^2 = 0.246$, MAE $= 15.050$ trips/hr) on the held-out late-2023 test set. Incorporating weather and K-Means contextual clustering cuts error in half (**MAE $= 7.225$ trips/hr, $R^2 = 0.818$**).

---

## Part 2 — Everything Used to Build This Project (Tech Stack & File Map)

### 2.1 Complete Technology & Dependency Inventory

#### A. Core Languages & Runtimes
| Technology | Version / Constraint | Purpose in `SDC-Simple` | Files |
|---|---|---|---|
| **Python** | `3.14.0` (`>=3.10`) | ML training, station heatmap JSON export, FastAPI inference API, pytest suite | `main.py`, `train_model.py`, `export_station_heatmap.py`, `tests/test_ml.py` |
| **Node.js** | `>=20.0.0` (tested on `v24.10.0`) | Express REST API, static UI & Leaflet host, MySQL auto-bootstrap, Node test runner | `server/`, `package.json` |
| **MySQL** | **MySQL 8.x** | Persistent relational + JSON storage for `users` and `predictions` | `server/db.js`, `server/routes.js` |
| **HTML5 / CSS3 / ES6+ JS** | Browser-native (no bundler) | 6-page Admin UI + Leaflet map coordinate picker & HSL heatmap | `client/` |

#### B. Python Packages (`requirements.txt`)
| Package | Exact Version | What It Does & Why We Used It |
|---|---|---|
| **`pandas`** | `3.0.5` | Reads `a.csv`, builds continuous hourly grids, runs 3-tier weather imputation, creates 1-row inference DataFrames. |
| **`numpy`** | `2.5.1` | Fast cyclic `np.sin`/`np.cos`, non-negative clipping (`np.maximum(0, ...)`), RMSE/percentile evaluation. |
| **`scipy`** | `1.17.1` | Scientific math backend required by `scikit-learn`. |
| **`scikit-learn`** | `1.8.0` | Provides `ColumnTransformer`, `StandardScaler`, `OneHotEncoder`, `KMeans`, `HistGradientBoostingRegressor`, `Pipeline`, and metrics (`MAE`, `MSE`, `R2`). |
| **`joblib`** | `1.5.3` | Serializes and loads the complete trained dictionary bundle (`artifacts/bike_demand_model.pkl`, ~734 KB). |
| **`fastapi`** | `0.141.1` | REST API framework powering `main.py` with automatic OpenAPI/Swagger UI (`/docs`) and dependency injection. |
| **`pydantic`** | `2.12.5` | Strict types, numeric bounds (`ge=0`, `le=100`), finite checks, date validation, and temperature consistency (`min <= temp <= max`). |
| **`uvicorn`** | `0.52.4` | ASGI web server running FastAPI (`uvicorn main:app --host 127.0.0.1 --port 8000`). |
| **`matplotlib`** | `3.10.7` | Included in `requirements.txt` for optional training/exploratory chart parity. |
| **`pytest`** *(test)* | `9.1.1` | Runs `tests/test_ml.py` via FastAPI `TestClient` (`httpx`). |

#### C. Node.js Packages (`package.json`)
| Package | Version | What It Does & Why We Used It |
|---|---|---|
| **`express`** | `^4.21.2` | Web framework serving `/api/*`, self-hosted Leaflet assets, CSS/JS, and HTML pages. |
| **`mysql2`** | `^3.26.1` | Promise-based MySQL driver (`mysql2/promise`) supporting pooling, database creation, and parameterized queries. |
| **`cors`** | `^2.8.5` | Simple CORS middleware for Express (`app.use(cors())`). |
| **`dotenv`** | `^16.4.7` | Loads `.env` environment variables when `NODE_ENV !== 'test'`. |
| **`leaflet`** | `^1.9.4` | Interactive map library self-hosted from `node_modules/leaflet/dist` at `/vendor/leaflet` so no external CDN is required. |
| **`supertest`** *(devDependency)* | `^7.1.0` | Executes HTTP assertions directly against `createApp()` inside `server/tests/app.test.js`. |

#### D. External Services
| Tool / Service | Role in Project | Files |
|---|---|---|
| **OpenStreetMap Tile Server** | Provides Bergen map tiles (`https://tile.openstreetmap.org/{z}/{x}/{y}.png`). | `client/js/map.js` |

### 2.2 Complete `SDC-Simple` File Map

```text
SDC-Simple/
├── .env                          # Local config (DB_NAME=smart_mobility_simple)
├── .env.example                  # Template environment variables
├── .gitignore                    # Excludes node_modules/, .env, __pycache__/, *.pyc
├── package.json                  # Scripts (start, dev, ml, test) & 5 runtime deps
├── requirements.txt              # Pinned Python ML & FastAPI dependencies
├── README.md                     # Quick-start, test, and retraining instructions
│
├── main.py                       # (284 lines) FastAPI ML inference service
├── train_model.py                # (239 lines) K-Means + HistGradientBoosting trainer
├── export_station_heatmap.py     # (100 lines) Exports 122 Bergen stations & 146 slots
│
├── artifacts/
│   ├── bike_demand_model.pkl     # (751,155 B) Trained v2 model + lookup bundle
│   └── bergen_stations.json      # (228,796 B) 122 Bergen stations & 146 slot shares
│
├── server/                       # (974 physical lines across 5 backend modules)
│   ├── db.js                     # (140 lines) MySQL pool, auto-schema & default user seed
│   ├── ml.js                     # (94 lines)  HTTP fetch bridge to FastAPI + timeouts
│   ├── validate.js               # (221 lines) HttpError + input/patch/user validators
│   ├── routes.js                 # (416 lines) All REST handlers (/api/health, etc.)
│   ├── server.js                 # (103 lines) Express app, Leaflet static host & exit
│   └── tests/
│       └── app.test.js           # (256 lines) Node + MySQL + mock ML integration suite
│
├── tests/
│   └── test_ml.py                # (63 lines)  FastAPI TestClient ML & auth suite
│
├── docs/
│   ├── PROJECT_STUDY_GUIDE.md    # This comprehensive study guide
│   └── PROJECT_STUDY_GUIDE.pdf   # Styled PDF version of this guide
│
└── client/                       # Vanilla HTML / CSS / JS Admin UI
    ├── dashboard.html            # (110 lines) Health, 5 KPIs, Bergen heatmap & recent
    ├── predict.html              # (155 lines) 12 ML fields + Bergen pin picker
    ├── results.html              # (87 lines)  KPIs, capacity, heatmap & station bars
    ├── history.html              # (73 lines)  Filterable, paginated history table
    ├── prediction-details.html   # (65 lines)  Immutable details + editable title/notes
    ├── admin-users.html          # (128 lines) Create/edit/filter/toggle user accounts
    ├── css/styles.css            # (267 lines) Clean responsive styles
    └── js/
        ├── common.js             # (155 lines) api(), escapeHtml(), header, coords
        ├── map.js                # (143 lines) Bounded Bergen map & HSL circle markers
        └── pages/
            ├── dashboard.js      # (106 lines) Dashboard init & heatmap filter logic
            ├── predict.js        # (140 lines) Pin sync, validation & submit
            ├── results.js        # (125 lines) Result KPIs, bars & forecast heatmap
            ├── history.js        # (114 lines) Search, filters, pagination & delete
            ├── prediction-details.js # (122 lines) KV audit grids, PATCH & delete
            └── admin-users.js    # (195 lines) User CRUD, role select & status toggle
```

---

## Part 3 — System Architecture & Request Lifecycle

### 3.1 High-Level 3-Tier Architecture

`SDC-Simple` separates the **Browser UI**, **Node.js/Express Gateway + MySQL**, and **Stateless Python FastAPI ML Service**:

```mermaid
flowchart LR
    Browser["Browser UI (client/)<br/>6 HTML Pages + Leaflet 1.9.4"]
    Express["Node.js / Express (server/)<br/>server.js • routes.js • validate.js • ml.js"]
    MySQL[("MySQL 8.x: smart_mobility_simple<br/>users • predictions")]
    FastAPI["Python FastAPI (main.py)<br/>GET /health • POST /predict"]
    PKL[("bike_demand_model.pkl<br/>KMeans + HistGradientBoosting")]
    HMJSON[("bergen_stations.json<br/>122 Stations • 146 Slot Shares")]

    Browser <-->|"HTTP / JSON (/api/*)"| Express
    Express <-->|"mysql2/promise Pool (db.js)"| MySQL
    Express -->|"Reads & caches JSON"| HMJSON
    Express <-->|"Internal POST /predict"| FastAPI
    FastAPI -->|"Loaded at startup"| PKL
```

### 3.2 Why Split Into Two Backends (Node.js + Python FastAPI)?

1. **Right Tool for Each Job:** Python excels at data science (`pandas`, `scikit-learn`, `joblib`), whereas Node.js/Express provides a fast web server, static asset host (serving self-hosted Leaflet), REST orchestrator, and MySQL pool manager.
2. **Stateless ML Microservice:** `main.py` holds zero database connections and stores no state. It loads `bike_demand_model.pkl` once at startup and maps 12 validated inputs to a JSON forecast.
3. **Browser Isolation & Secret Protection:** The browser only communicates with Node.js (`/api/*`). It never connects to MySQL directly and never receives `ML_SERVICE_TOKEN`.

### 3.3 End-to-End Prediction Lifecycle (`POST /api/predictions`)

```mermaid
sequenceDiagram
    actor User as Admin / Operator (Browser)
    participant UI as client/js/pages/predict.js
    participant Routes as server/routes.js + validate.js
    participant DB as server/db.js (MySQL)
    participant Bridge as server/ml.js
    participant ML as main.py (FastAPI)

    User->>UI: Picks Bergen pin (or enters coords) + 12 weather/date inputs
    UI->>UI: parseCoordinatePair() + temp consistency check
    UI->>Routes: POST /api/predictions (12 ML fields + coords + title/notes/userId)
    Routes->>Routes: validatePredictionBody() splits 12 ML fields from coords/metadata
    Routes->>DB: Verify selected user is active (or pick primary active Admin)
    Routes->>Bridge: predictDemand(payload) — ONLY the 12 ML fields
    Bridge->>ML: POST /predict (12 fields) + optional X-ML-Service-Token + AbortController
    ML->>ML: PredictRequest -> build_features() -> check_warnings()
    ML->>ML: KMeans (demand_profile) -> HistGradientBoostingRegressor -> capacity + top 8 stations
    ML-->>Bridge: 200 OK JSON forecast
    Bridge-->>Routes: Validated ML response
    Routes->>DB: INSERT INTO predictions (indexed columns + input_json + response_json)
    DB-->>Routes: Saved row joined with owner user info
    Routes-->>UI: 201 Created { success: true, data: { prediction } }
    UI->>User: Redirect to /results?id=<id> (KPIs + 122-station Forecast Heatmap)
```

### 3.4 Key Architectural Guarantees

1. **Coordinate Transparency (`location_influences_model: false`):**
   Even though `/predict` provides an interactive Bergen map and saves `latitude`/`longitude` in MySQL, `bike_demand_model.pkl` forecasts **city-wide** hourly Bergen trips strictly from the 12 weather and calendar fields. Therefore, `validatePredictionBody()` isolates `latitude`/`longitude` into `coords` so `ml.predictDemand(payload)` forwards **strictly 12 keys** to FastAPI (verified in `server/tests/app.test.js`), and `serializePrediction()` sets `location_influences_model: false`.
2. **Zero-Config Startup (`initDB()`):**
   Unlike `SDC`, which requires separate `npm run migrate` and `npm run seed` steps, `SDC-Simple` automatically creates the `smart_mobility_simple` database, creates the `users` and `predictions` tables, and seeds default accounts on startup.

---

## Part 4 — Complete Feature Catalog & REST API Reference

### 4.1 Complete Feature Catalog

| # | Feature | What It Does | How It Works Under the Hood |
|---|---|---|---|
| **1** | **Operations Dashboard & Live Health Monitoring** | Landing page (`/`, `/dashboard`) showing live MySQL & Python ML readiness badges, 5 system-wide KPI cards, a Bergen historical demand heatmap, and the 5 most recent predictions. | `dashboard.js` runs requests to `GET /api/health` (`SELECT 1` + FastAPI `/health`), `GET /api/predictions/heatmap`, and `GET /api/predictions/dashboard-summary` (SQL `COUNT`, `AVG`, `MAX`, `SUM` aggregates + user active/inactive counts). |
| **2** | **Interactive 122-Station Bergen Demand Heatmap** | Renders a green-to-red spatial heat overlay across Bergen's 122 stations on OpenStreetMap, filterable by **Overall Training Period** or any **(Day of Week, Hour)** slot with station hover tooltips. | `routes.js` reads and caches `artifacts/bergen_stations.json`; `map.js` renders translucent outer halos (`L.circleMarker`) + crisp inner station dots colored via CSS `hsl()`. |
| **3** | **Prediction Form & Bergen Coordinate Picker** | Lets operators enter the 12 weather/calendar fields, pick an active owner, add title/notes, and optionally click the bounded Bergen map or type any global coordinates. | `predict.js` uses `map.createBergenMap()` (without heatmap clutter) and `common.parseCoordinatePair()`. Coordinates outside Bergen remove the local pin while preserving manual coordinates in MySQL. |
| **4** | **Forecast Results & Spatial Forecast Heatmap** | Displays predicted hourly trips, recommended concurrent capacity, % difference vs. baseline, K-Means profile, advisory warnings, top-8 station bars, and a 122-station **Forecast Heatmap**. | `results.js` multiplies `predicted_hourly_bicycle_trips` by each station's `(day_of_week, hour)` empirical share across all 122 stations and overlays the user's pin if within Bergen bounds. |
| **5** | **Prediction History (Search, Filter, Pagination & Delete)** | Browse all saved predictions newest-first (`10`/page) filtered by title substring, date, date range (via API), demand profile, recommendation, or `userId`, plus single-record deletion. | `GET /api/predictions` builds parameterized `WHERE` clauses (`escapeLike()` prevents wildcard injection), runs `COUNT(*)` + `LIMIT ? OFFSET ?`, and `DELETE` removes only that record. |
| **6** | **Immutable Forecast Audit & Metadata Editing** | `/prediction-details?id=...` and `/predictions/:id` display all original inputs, coordinates, `location_influences_model: false`, outputs, and stations read-only while letting operators edit `title` and `notes`. | `validatePatchBody()` in `server/validate.js` rejects any `PATCH /api/predictions/:id` body containing keys other than `title` or `notes` (`400 Bad Request`). |
| **7** | **Passwordless Admin User Management** | Create, search, filter, edit (`name`, `email`, `role`), switch roles inline, and deactivate/reactivate accounts on `/admin/users` without deleting historical predictions. | `routes.js` enforces unique emails (`409 Conflict`), blocks assigning new predictions to deactivated users (`400`), keeps historical predictions intact (`ON DELETE RESTRICT`), and protects the **last active Administrator** (`400`). |
| **8** | **ML Sanity Checks, Extrapolation Warnings & Holiday Guard** | Warns when a query falls outside 2023 or inside the `Oct 20 – Dec 31` held-out test period, warns on unseen weather/season codes, and rejects contradictory holiday flags. | `check_warnings()` in `main.py` compares the timestamp against `dataset_start/end` and `training_start/end`, checks known codes, and raises HTTP `422` if `req.is_holiday` contradicts `holiday_lookup[req.date]`. |

### 4.2 Node.js REST API Reference

All endpoints live under `/api` and return uniform JSON envelopes:
- **Success:** `{ "success": true, "data": ... }` (plus `"pagination": { page, limit, total, totalPages, hasNextPage, hasPrevPage }` on lists)
- **Error:** `{ "success": false, "error": { "code": "...", "message": "...", "details": [...] } }`

| Method & Path | Purpose | Query / Body / Validation Notes | Status Codes |
|---|---|---|---|
| `GET /api/health` | Check MySQL (`SELECT 1`) & Python ML (`/health`) | Never exposes DB credentials or tokens | `200` (`healthy` or `degraded`) |
| `GET /api/predictions/heatmap` | Serve cached 122-station Bergen JSON | Reads `artifacts/bergen_stations.json` once | `200`, `404` |
| `GET /api/predictions/dashboard-summary` | Aggregate KPIs, user counts & latest 5 predictions | `totalPredictions`, `averagePredictedDemand`, `peakPredictedDemand`, `increaseRecommendations` | `200` |
| `POST /api/predictions` | Validate 12 ML fields + optional coords/meta, call FastAPI, save in MySQL | Strips coords/meta before FastAPI; rejects unpaired coords or `min > max` temp (`400`), unknown `userId` (`404`), inactive user (`400`), ML holiday mismatch (`422`), bad ML payload (`502`), ML down (`503`), timeout (`504`) | `201`, `400`, `404`, `422`, `502`, `503`, `504` |
| `GET /api/predictions` | Paginated history newest-first | Query: `page`, `limit` (`1..100`), `date`, `startDate`, `endDate`, `demandProfile`, `recommendation`, `search`, `userId` | `200`, `400` |
| `GET /api/predictions/:id` | Fetch full saved prediction record | Validates positive integer ID | `200`, `400`, `404` |
| `PATCH /api/predictions/:id` | Update **only** `title` and/or `notes` | Rejects edits to `input`, `response`, `coords`, or `userId` | `200`, `400`, `404` |
| `DELETE /api/predictions/:id` | Delete a single prediction record | Never deletes the owning user | `200`, `400`, `404` |
| `GET /api/admin/users` | Paginated user list | Query: `page`, `limit` (`1..100`), `role`, `isActive` (`true`/`false`), `search` | `200` |
| `POST /api/admin/users` | Create passwordless user (`name`, `email`, `role`, `isActive`) | Rejects duplicate email (`409`) | `201`, `400`, `409` |
| `PATCH /api/admin/users/:id` | Update `name`, `email`, and/or `role` | Last active Admin protection (`400`), duplicate email (`409`) | `200`, `400`, `404`, `409` |
| `PATCH /api/admin/users/:id/role` | Update user `role` (`Admin \| Operator \| Rider`) | Blocks demoting last active Admin (`400`) | `200`, `400`, `404` |
| `PATCH /api/admin/users/:id/status` | Activate or deactivate user (`{ isActive: bool }`) | Blocks deactivating last active Admin (`400`); preserves history | `200`, `400`, `404` |

---

## Part 5 — Data Engineering & Machine Learning Pipeline (`train_model.py` & `export_station_heatmap.py`)

Both training scripts preserve the exact preprocessing, clustering, regression, and evaluation pipeline of `SDC`, searching `data/a.csv` first and falling back to `../SDC/data/a.csv` (`find_dataset()` in `train_model.py`, lines 51–55) so the `102.7 MB` dataset does not need to be duplicated.

### 5.1 Raw Dataset (`a.csv`) & Target Statistics

The source dataset (`a.csv`) contains **467,861 raw trip records** from Bergen, Norway spanning `2023-01-01 04:14:20` to `2023-12-31 22:35:40`, with **29 columns**:
- **Timestamps:** `start_time`, `end_time`, `start_clock_time`, `end_clock_time`
- **Trip Attributes:** `duration` (seconds), `vehicle_type`
- **Station Geometry:** `start_station_id`, `start_station_name`, `start_station_latitude`, `start_station_longitude`, plus `end_station_*`
- **Meteorological Observations:** `temperature`, `max_temperature`, `min_temperature`, `wind_speed`, `precipitation`, `humidity`, `weather` (integer code), `sunshine` (minutes)
- **Calendar Signals:** `season` (`0–3`), `is_holiday`, `is_weekend`, `date`, `hour`, `day_of_week`, `month`

#### Modal Breakdown & Target (`bike_demand`)
- `electric_bike`: **200,015** trips (`42.75%`) — **included**
- `classic_bike`: **69,037** trips (`14.76%`) — **included**
- `electric_scooter`: **198,809** trips (`42.49%`) — **excluded** (different trip behavior and docking rules)
- **Total Bicycle Trips Included:** **269,052** across **8,755** continuous hourly intervals (`1,882` zero-demand hours).
- **Training Target Stats (`7,004` hours):** Mean = **`32.98`**, Median = **`21.0`**, Std = **`34.62`**, Min = **`0`**, Max = **`206`** trips/hour.

### 5.2 Preprocessing, Zero-Hour Grid & 3-Tier Weather Imputation (`train_model.py`, lines 58–86)

```python
def build_hourly_frame(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    raw = raw.dropna(subset=["start_time", "vehicle_type"]).copy()
    raw["hour_start"] = raw["start_time"].dt.floor("h")
    raw["service_date"] = raw["start_time"].dt.normalize()

    bike_rows = raw[raw["vehicle_type"].isin(BIKE_TYPES)].copy()
    full_hours = pd.date_range(raw["hour_start"].min(), raw["hour_start"].max(), freq="h", name="hour_start")
    hourly = pd.DataFrame(index=full_hours)
    hourly["bike_demand"] = bike_rows.groupby("hour_start").size().reindex(full_hours, fill_value=0).astype(int)

    hourly_weather = raw.groupby("hour_start")[WEATHER_NUMERIC].median()
    daily_weather = raw.groupby("service_date")[WEATHER_NUMERIC].median()
    for col in WEATHER_NUMERIC:
        fallback = pd.Series([daily_weather.loc[t.normalize(), col] for t in full_hours], index=full_hours)
        hourly[col] = hourly_weather[col].reindex(full_hours).fillna(fallback).interpolate(method="time").ffill().bfill()
```
**Key Engineering Insights:**
1. **Preventing Survivorship Bias:** Calling `.groupby("hour_start").size()` alone drops quiet overnight/winter hours where zero bikes departed (`1,882` hours). Reindexing onto `full_hours` with `fill_value=0` ensures the model learns when demand genuinely drops to `0`.
2. **Weather Aggregation Uses All `467,861` Trips:** Even if zero bicycles departed during a given hour, scooter trips in that hour still carry valid sensor weather readings. Missing hours fall back through 3 tiers: **hourly median $\rightarrow$ same-day median $\rightarrow$ time interpolation (`interpolate(method="time")`) + `ffill().bfill()`**.
3. **Categorical Codes Known in Training:**
   - **`season` (`0–3`):** `0` = Winter, `1` = Spring, `2` = Summer, `3` = Autumn *(note: `predict.html` and `MODEL_CARD.md` consistently use `0–3`)*.
   - **`weather` (`15` integer codes observed):** `[1, 2, 3, 4, 5, 8, 9, 10, 12, 13, 15, 22, 42, 46, 49]`.

### 5.3 Cyclic Trigonometric Feature Engineering (`train_model.py`, lines 87–98)

```python
    hourly["hour"] = hourly.index.hour
    hourly["day_of_week"] = hourly.index.dayofweek
    hourly["is_weekend"] = (hourly["day_of_week"] >= 5).astype(int)
    hourly["hour_sin"] = np.sin(2 * np.pi * hourly["hour"] / 24)
    hourly["hour_cos"] = np.cos(2 * np.pi * hourly["hour"] / 24)
    hourly["dow_sin"] = np.sin(2 * np.pi * hourly["day_of_week"] / 7)
    hourly["dow_cos"] = np.cos(2 * np.pi * hourly["day_of_week"] / 7)
    hourly["month_sin"] = np.sin(2 * np.pi * (hourly.index.month - 1) / 12)
    hourly["month_cos"] = np.cos(2 * np.pi * (hourly.index.month - 1) / 12)
    hourly["day_of_year_sin"] = np.sin(2 * np.pi * (hourly.index.dayofyear - 1) / 365.25)
    hourly["day_of_year_cos"] = np.cos(2 * np.pi * (hourly.index.dayofyear - 1) / 365.25)
```
Why encode as `(sin, cos)` pairs? Raw integers treat `hour = 23` and `hour = 0` as 23 units apart, distorting Euclidean distance in K-Means. Mapping onto the unit circle places `23:00` right next to `00:00` (and Dec 31 next to Jan 1) while preserving uniqueness:
$$\text{hour\_sin} = \sin\left(\frac{2\pi \cdot \text{hour}}{24}\right), \quad \text{hour\_cos} = \cos\left(\frac{2\pi \cdot \text{hour}}{24}\right)$$
$$\text{dow\_sin} = \sin\left(\frac{2\pi \cdot \text{dow}}{7}\right), \quad \text{dow\_cos} = \cos\left(\frac{2\pi \cdot \text{dow}}{7}\right)$$
$$\text{month\_sin} = \sin\left(\frac{2\pi \cdot (\text{month}-1)}{12}\right), \quad \text{month\_cos} = \cos\left(\frac{2\pi \cdot (\text{month}-1)}{12}\right)$$
$$\text{day\_of\_year\_sin} = \sin\left(\frac{2\pi \cdot (\text{doy}-1)}{365.25}\right), \quad \text{day\_of\_year\_cos} = \cos\left(\frac{2\pi \cdot (\text{doy}-1)}{365.25}\right)$$

### 5.4 Chronological Split & Two-Stage Modeling (`train_model.py`, lines 124–184)

- **Chronological 80/20 Split (`TEST_FRACTION = 0.2`):**
  - **Training:** `2023-01-01 04:00:00` to `2023-10-19 23:00:00` (`7,004` hours).
  - **Held-Out Test:** `2023-10-20 00:00:00` to `2023-12-31 22:00:00` (`1,751` hours).
  - Never shuffled randomly—preventing lookahead bias from adjacent hours.

#### Stage 1: K-Means Contextual Clustering (`lines 129–156`)
```python
    cluster_cats = ["weather_code", "season"]
    cluster_prep = ColumnTransformer(
        [
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cluster_cats),
        ],
        sparse_threshold=0.0,
    )
    train_ctx = cluster_prep.fit_transform(train_df[NUMERIC_FEATURES + cluster_cats])
    test_ctx = cluster_prep.transform(test_df[NUMERIC_FEATURES + cluster_cats])

    kmeans = KMeans(n_clusters=N_CLUSTERS, random_state=RANDOM_STATE, n_init=20)
    train_cids = kmeans.fit_predict(train_ctx)
    test_cids = kmeans.predict(test_ctx)
```
- **Zero Target Leakage:** `bike_demand` is excluded from clustering inputs; `StandardScaler` ensures large-range fields (`humidity` `0–100`) don't dominate cyclic `[-1, 1]` encodings; `fit_transform` runs only on training data.
- **Why Neutral Labels (`Contextual demand profile 1–4`)?**
  In the training partition, Profile 2 (`mean = 31.76`) and Profile 3 (`mean = 31.92`) have almost identical average demand (Cohen's effect size $d = 0.00449 < 0.2$), even though they capture distinct weather regimes (warm/humid late summer & autumn vs. cool/dry spring). Thus `train_model.py` assigns neutral ordered labels rather than misleading "Moderate vs. High" labels:

| Demand Profile | Training Hours | Mean Demand | Std / Characteristics |
|---|---|---|---|
| **Contextual demand profile 1** | 1,937 (27.7%) | **20.57** | Cold weather, winter/early spring, nighttime |
| **Contextual demand profile 2** | 2,094 (29.9%) | **31.76** | Warm, humid late-summer & autumn daytime |
| **Contextual demand profile 3** | 1,549 (22.1%) | **31.92** | Cool, dry spring daytime |
| **Contextual demand profile 4** | 1,424 (20.3%) | **52.80** | Mild, sunny commute peak windows |

#### Stage 2: `HistGradientBoostingRegressor` & Benchmark (`lines 158–183`)
```python
    model_cats = ["weather_code", "season", "demand_profile"]
    model_prep = ColumnTransformer(
        [
            ("num", "passthrough", NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), model_cats),
        ],
        sparse_threshold=0.0,
    )
    model = Pipeline([
        ("prep", model_prep),
        ("reg", HistGradientBoostingRegressor(
            learning_rate=0.06,
            max_iter=300,
            max_leaf_nodes=20,
            min_samples_leaf=25,
            l2_regularization=2.0,
            early_stopping=True,
            random_state=RANDOM_STATE,
        )),
    ])
    model.fit(train_df[NUMERIC_FEATURES + model_cats], train_df["bike_demand"])
```
- Tree splits (`x > threshold`) are scale-invariant, so numeric features use `'passthrough'`, while `demand_profile` from Stage 1 enters as a one-hot categorical feature.
- Regularization (`max_leaf_nodes=20`, `min_samples_leaf=25`, `l2_regularization=2.0`, `early_stopping=True`) prevents overfitting on `7,004` rows.
- **Verified Evaluation on Held-Out Test Set (`1,751` hours):**

| Model | MAE (trips/hr) | RMSE (trips/hr) | $R^2$ Score |
|---|---|---|---|
| **HistGradientBoosting + K-Means (ML)** | **7.225** | **11.166** | **0.818** |
| **Weekday-Hour Historical Baseline (`168` bins)** | 15.050 | 22.710 | 0.246 |
| **Improvement** | **-52.0% error** | **-50.8% error** | **+0.572 variance** |

### 5.5 Capacity Math, Station Allocation & `export_station_heatmap.py`

1. **Little's Law Fleet Concurrency:**
   Using training mean bicycle trip duration $\bar{d} = 14.6779\text{ minutes}$ ($\approx 14.68\text{ min}$) and `SAFETY_BUFFER = 1.2` (`+20%`):
   $$\text{Turnover Rate} = \frac{60}{14.68} \approx 4.087 \text{ trips/bike/hr}$$
   $$\text{Estimated Concurrent Bicycles} = \frac{\hat{Y} \times \bar{d}}{60}, \qquad \text{Recommended Capacity} = \text{Estimated Concurrent} \times 1.20$$
2. **Baseline Comparison Thresholds ($\pm 15\%$):**
   - $\ge +15\%$ vs. `(day_of_week, hour)` baseline $\implies$ `"Increase bicycle availability"`
   - $\le -15\%$ vs. baseline $\implies$ `"Reduce excess bicycle availability"`
   - Within $\pm 15\%$ $\implies$ `"Maintain current bicycle availability"`
3. **Station Allocation & `bergen_stations.json`:**
   - `train_model.py` (`lines 186–202`) records the top **8** stations for each `(dow, hour)` slot (`146` populated slots out of `168`; the remaining `22` overnight zero-trip slots fall back to `global_station_shares`).
   - `export_station_heatmap.py` (`lines 32–94`) applies the exact same 80% split (`230,989` training bike trips with valid coords) across all **122** Bergen stations (`minLat: 60.341031`..`maxLat: 60.423343`, `minLng: 5.278627`..`maxLng: 5.361202`, `center: [60.382187, 5.319914]`). Top station overall: **Møllendalsplass** (#220, `9,206` trips, `3.99%` global share).
   - `artifacts/bike_demand_model.pkl` bundles 25 runtime keys in `SDC-Simple` (or 34 keys in the copied v2 artifact) loaded once at startup.

### 5.6 Standalone Python Inference Example

You can also invoke `artifacts/bike_demand_model.pkl` directly from Python without FastAPI or MySQL:

```python
import math, joblib, pandas as pd

art = joblib.load("artifacts/bike_demand_model.pkl")
ts = pd.Timestamp("2023-05-15") + pd.Timedelta(hours=8)
dow, doy, month = int(ts.dayofweek), int(ts.dayofyear), int(ts.month)

row = {
    "temperature": 14.2, "max_temperature": 17.0, "min_temperature": 10.5,
    "wind_speed": 2.8, "precipitation": 0.0, "humidity": 68.0, "sunshine": 55.0,
    "hour_sin": math.sin(2 * math.pi * 8 / 24), "hour_cos": math.cos(2 * math.pi * 8 / 24),
    "dow_sin": math.sin(2 * math.pi * dow / 7), "dow_cos": math.cos(2 * math.pi * dow / 7),
    "month_sin": math.sin(2 * math.pi * (month - 1) / 12), "month_cos": math.cos(2 * math.pi * (month - 1) / 12),
    "day_of_year_sin": math.sin(2 * math.pi * (doy - 1) / 365.25), "day_of_year_cos": math.cos(2 * math.pi * (doy - 1) / 365.25),
    "is_holiday": 0, "is_weekend": int(dow >= 5), "weather_code": "3", "season": "1",
}
ctx_cols = art["cluster_numeric_features"] + art["cluster_categorical_features"]
cid = int(art["kmeans"].predict(art["cluster_preprocessor"].transform(pd.DataFrame([row])[ctx_cols]))[0])
row["demand_profile"] = art["cluster_label_map"][cid]

model_cols = art["model_numeric_features"] + art["model_categorical_features"]
trips = max(0.0, float(art["model"].predict(pd.DataFrame([row])[model_cols])[0]))
print(f"Predicted: {trips:.2f} trips/hr ({row['demand_profile']})")
```

---

## Part 6 — Python FastAPI ML Inference Service (`main.py`)

`main.py` (`284` lines) runs a stateless ML inference microservice with no database connection.

### 6.1 Startup Lifespan & Optional Service Token (`main.py`, lines 21–50)

```python
def load_model() -> None:
    """Load the trained scikit-learn bundle from disk if available."""
    global artifact
    artifact = joblib.load(ARTIFACT_PATH) if ARTIFACT_PATH.exists() else None


@asynccontextmanager
async def lifespan(_app: FastAPI):
    load_model()
    yield


def verify_service_token(
    x_ml_service_token: str | None = Header(default=None, alias="X-ML-Service-Token"),
) -> None:
    """Enforce X-ML-Service-Token when ML_SERVICE_TOKEN is set."""
    expected = os.environ.get("ML_SERVICE_TOKEN", "").strip()
    if not expected:
        return
    if not x_ml_service_token:
        raise HTTPException(status_code=401, detail="Missing service authentication token.")
    if not hmac.compare_digest(x_ml_service_token, expected):
        raise HTTPException(status_code=403, detail="Invalid service authentication token.")
```
- FastAPI's `lifespan` calls `load_model()` once on startup, keeping the `.pkl` bundle in memory so every prediction runs in milliseconds.
- `verify_service_token` uses constant-time `hmac.compare_digest` whenever `ML_SERVICE_TOKEN` is set (`401` missing, `403` invalid), while leaving local development frictionless when `ML_SERVICE_TOKEN` is empty.

### 6.2 Strict Pydantic Validation (`main.py`, lines 53–94)

```python
class PredictRequest(BaseModel):
    date: str
    hour: int = Field(..., ge=0, le=23)
    temperature: float
    max_temperature: float
    min_temperature: float
    wind_speed: float = Field(..., ge=0)
    precipitation: float = Field(..., ge=0)
    humidity: float = Field(..., ge=0, le=100)
    weather: int
    sunshine: float = Field(..., ge=0)
    season: int
    is_holiday: bool

    @field_validator("date")
    @classmethod
    def check_date(cls, value: str) -> str:
        datetime.strptime(value, "%Y-%m-%d")
        return value

    @field_validator("temperature", "max_temperature", "min_temperature",
                     "wind_speed", "precipitation", "humidity", "sunshine")
    @classmethod
    def check_finite(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("Numerical inputs must be finite")
        return value

    @model_validator(mode="after")
    def check_temperatures(self) -> "PredictRequest":
        if self.min_temperature > self.max_temperature:
            raise ValueError("min_temperature must not exceed max_temperature")
        if not (self.min_temperature <= self.temperature <= self.max_temperature):
            raise ValueError("temperature must lie between min_temperature and max_temperature")
        return self
```

### 6.3 Feature Construction, Warnings & Inference (`main.py`, lines 97–276)

1. **`build_features(req)` (`lines 97–125`):** Computes `day_of_week`, `is_weekend`, the 8 cyclic `sin`/`cos` values (`24`, `7`, `12`, `365.25`), and converts `weather` and `season` to strings.
2. **`check_warnings(ts, req, art)` (`lines 128–159`):**
   - If `req.date` exists in `holiday_lookup` and `req.is_holiday != bool(holiday_lookup[req.date])` $\rightarrow$ raises **`HTTPException(422)`**.
   - Outside `2023-01-01..2023-12-31` $\rightarrow$ appends dataset extrapolation warning; inside `2023-10-20..2023-12-31` $\rightarrow$ appends held-out evaluation period notice.
   - Unseen `weather` or `season` code $\rightarrow$ appends unseen category warning (handled safely by `OneHotEncoder(handle_unknown="ignore")`).
3. **`/predict` (`lines 181–276`):** Runs Stage 1 K-Means $\rightarrow$ Stage 2 `HistGradientBoostingRegressor` (clamped $\ge 0$, rounded to 2 decimals) $\rightarrow$ baseline `% diff` $\rightarrow$ Little's Law capacity $\rightarrow$ top-8 station shares, returning `prediction_record_id: None` (since MySQL persistence is handled by Express).

---

## Part 7 — Node.js / Express Backend Walkthrough (`server/`)

`SDC-Simple` places the entire Node.js backend into 5 crisp files (`974` physical lines total).

### 7.1 Express Entry Point (`server/server.js`, lines 1–103)

- Loads `.env` when `NODE_ENV !== 'test'`.
- `createApp()` configures `cors()`, `express.json({ limit: '100kb' })`, `/api` routes, JSON `404` handler for unknown `/api/*` paths, self-hosted Leaflet (`node_modules/leaflet/dist` $\rightarrow$ `/vendor/leaflet`), static files from `client/`, and HTML page routes (`/`, `/dashboard`, `/predict`, `/results`, `/history`, `/prediction-details`, `/predictions/:id`, `/admin/users`).
- Centralized Express error middleware (`lines 48–75`) converts `HttpError`, MySQL `ER_DUP_ENTRY` (`409`), and malformed JSON (`400`) into `{ success: false, error: { code, message, details? } }`.
- When executed directly (`require.main === module`), calls `initDB()`, listens on `HOST:PORT`, and handles `SIGINT`/`SIGTERM` by closing HTTP + MySQL cleanly.

### 7.2 Validation Helpers (`server/validate.js`, lines 1–221)

- **`HttpError` (`lines 5–12`):** Single error class storing `status`, `code`, `message`, and optional `details`.
- **`parseId(raw)` (`lines 14–24`):** Enforces `/^[1-9]\d{0,18}$/` (`400` on `0`, negatives, or strings like `abc`).
- **`isValidDate(str)` (`lines 26–31`):** Uses UTC calendar round-trip check (`new Date(Date.UTC(y, m - 1, d))`) to reject impossible dates like `2023-02-30`.
- **`validatePredictionBody(body)` (`lines 37–140`):** Validates all 12 ML fields, temperature bounds, paired `latitude`/`longitude` (`[-90, 90]`, `[-180, 180]`, rounded to 6 decimals), `title` ($\le 150$), `notes` ($\le 2000$), and optional `userId`. Returns separated `{ payload, coords, title, notes, userId }` so `payload` holds **only** the 12 ML keys.
- **`validatePatchBody(body)` (`lines 142–166`):** Rejects any key other than `title` or `notes` (`400`), protecting prediction immutability.
- **`validateUserCreate` / `validateUserUpdate` (`lines 168–209`):** Validates `name` (`2..100`), lowercased `email`, `ROLES` (`Admin`, `Operator`, `Rider`), and boolean `isActive`.

### 7.3 The Node-to-Python ML Bridge (`server/ml.js`, lines 1–94)

```javascript
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);

  let res;
  let data;
  try {
    try {
      res = await fetch(`${baseUrl}/predict`, {
        method: 'POST',
        headers,
        body: JSON.stringify(payload),
        signal: controller.signal
      });
    } catch (err) {
      if (controller.signal.aborted || err?.name === 'AbortError') {
        throw new HttpError(504, `ML service timed out after ${timeoutMs}ms`, 'ML_SERVICE_TIMEOUT');
      }
      throw new HttpError(503, 'ML prediction service is unavailable', 'ML_SERVICE_UNAVAILABLE');
    }

    try {
      data = await res.json();
    } catch (err) {
      if (controller.signal.aborted || err?.name === 'AbortError') {
        throw new HttpError(504, `ML service timed out after ${timeoutMs}ms`, 'ML_SERVICE_TIMEOUT');
      }
      if (res.status === 503) throw new HttpError(503, 'ML service unavailable', 'ML_SERVICE_UNAVAILABLE');
      throw new HttpError(502, 'ML service returned an invalid response', 'ML_INVALID_RESPONSE');
    }
  } finally {
    clearTimeout(timer);
  }
```
Notice how one `AbortController` covers **both** `fetch()` and `res.json()`, preventing stalled streams from hanging, while translating Python responses cleanly:
- Socket unreachable $\rightarrow$ `503 ML_SERVICE_UNAVAILABLE`
- Timeout $\rightarrow$ `504 ML_SERVICE_TIMEOUT`
- FastAPI `401`/`403` token mismatch $\rightarrow$ `502` (without leaking `ML_SERVICE_TOKEN`)
- FastAPI `400`/`422` (e.g., holiday mismatch) $\rightarrow$ `422 VALIDATION_ERROR`
- Missing keys (`prediction`, `baseline`, `capacity`, `station_allocation.top_stations`) $\rightarrow$ `502 ML_INVALID_RESPONSE`

### 7.4 REST Route Handlers (`server/routes.js`, lines 1–416)

1. **`wrap(fn)` & `escapeLike(str)` (`lines 21–22`):** `wrap` routes async exceptions to Express's error handler; `escapeLike` escapes `\`, `%`, and `_` so title/user searches like `(Peak)` or `100%` match literally.
2. **`serializePrediction(row)` (`lines 39–68`):** Reconstructs `{ id, userId, createdBy, input, response, title, notes, createdAt, updatedAt }` with `latitude`, `longitude`, and hardcoded `location_influences_model: false`.
3. **`POST /predictions` (`lines 152–196`):** Checks target active user (rejecting deactivated users with `400` and missing IDs with `404`, or defaulting to primary active Admin), calls `predictDemand(payload)` **before** writing to MySQL (failed ML calls leave zero partial rows), then inserts into `predictions`.
4. **`applyUserUpdate(id, updates)` (`lines 365–393`):** Enforces the **last active Administrator safety check**:
   ```javascript
   const losingAdmin =
     user.role === 'Admin' &&
     Boolean(user.is_active) &&
     ((updates.role !== undefined && updates.role !== 'Admin') || updates.isActive === false);

   if (losingAdmin) {
     const [{ cnt }] = await query("SELECT COUNT(*) AS cnt FROM users WHERE role = 'Admin' AND is_active = 1");
     if (Number(cnt) <= 1) {
       throw new HttpError(400, 'Cannot demote or deactivate the last active Administrator', 'BAD_REQUEST');
     }
   }
   ```

---

## Part 8 — Simplified MySQL Database & Auto-Bootstrap (`server/db.js`)

### 8.1 Simplified 2-Table Hybrid Schema (`server/db.js`, lines 54–85)

Rather than maintaining a 39-column `prediction_history` table plus a separate `prediction_station_allocations` child table and `schema_migrations` table, `SDC-Simple` keeps scalar filter/KPI columns alongside `JSON` columns (`input_json`, `response_json`):

```mermaid
erDiagram
    direction LR
    users ||--o{ predictions : "owns (ON DELETE RESTRICT)"
    users {
        BIGINT id PK
        VARCHAR name "max 100"
        VARCHAR email UK "unique"
        ENUM role "Admin | Operator | Rider"
        TINYINT is_active "1 or 0"
        DATETIME created_at
        DATETIME updated_at
    }
    predictions {
        BIGINT id PK
        BIGINT user_id FK
        VARCHAR title "max 150"
        TEXT notes
        DATE target_date
        TINYINT target_hour "0..23"
        DECIMAL latitude "nullable"
        DECIMAL longitude "nullable"
        DECIMAL predicted_trips
        VARCHAR demand_profile
        VARCHAR recommendation
        JSON input_json "12 ML inputs"
        JSON response_json "ML output + stations"
        DATETIME created_at
        DATETIME updated_at
    }
```

```sql
CREATE TABLE IF NOT EXISTS predictions (
  id BIGINT UNSIGNED NOT NULL AUTO_INCREMENT PRIMARY KEY,
  user_id BIGINT UNSIGNED NOT NULL,
  title VARCHAR(150) NOT NULL DEFAULT '',
  notes TEXT NOT NULL,
  target_date DATE NOT NULL,
  target_hour TINYINT UNSIGNED NOT NULL,
  latitude DECIMAL(9,6) NULL,
  longitude DECIMAL(9,6) NULL,
  predicted_trips DECIMAL(10,2) NOT NULL,
  demand_profile VARCHAR(64) NOT NULL,
  recommendation VARCHAR(80) NOT NULL,
  input_json JSON NOT NULL,
  response_json JSON NOT NULL,
  created_at DATETIME(3) NOT NULL DEFAULT CURRENT_TIMESTAMP(3),
  updated_at DATETIME(3) NOT NULL DEFAULT CURRENT_TIMESTAMP(3) ON UPDATE CURRENT_TIMESTAMP(3),
  CONSTRAINT fk_predictions_user FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE RESTRICT
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
```

### 8.2 Auto-Creation, Timezone Safety & Idempotent Seeding (`server/db.js`, lines 16–101)

1. **`initDB(dbNameOverride)`:** Connects to MySQL and executes ``CREATE DATABASE IF NOT EXISTS `smart_mobility_simple` CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci``.
2. **Pool Options (`lines 40–51`):** Passes `dateStrings: ['DATE']` (so `target_date` returns cleanly as `'2023-05-15'` without JS timezone shifts), `timezone: 'Z'`, and `allowPublicKeyRetrieval: true` for MySQL 8.x `caching_sha2_password` auth.
3. **`ON DELETE RESTRICT`:** Prevents deleting any user who owns prediction records; Admins soft-deactivate (`is_active = 0`) instead.
4. **Idempotent Seeding (`lines 91–101`):**
   ```javascript
   async function seedDefaultUsers() {
     const defaults = [
       ['System Administrator', 'admin@local.test', 'Admin', 1],
       ['Fleet Operator', 'operator@local.test', 'Operator', 1],
       ['City Rider', 'rider@local.test', 'Rider', 1]
     ];
     await pool.query(
       'INSERT IGNORE INTO users (name, email, role, is_active) VALUES ?',
       [defaults]
     );
   }
   ```
   Because `email` is `UNIQUE`, `INSERT IGNORE` adds missing defaults on first boot without overwriting edits or deactivations on subsequent restarts.

---

## Part 9 — Frontend UI & Leaflet HSL Heatmap (`client/`)

### 9.1 Shared Utilities & XSS Protection (`client/js/common.js`, lines 1–155)

Wrapped with a UMD export (`if (typeof module !== 'undefined' && module.exports)`) so `parseCoordinatePair` and `isWithinTrainedArea` run identically in browser pages and `node:test`:
- **XSS-Safe Template Rendering (`escapeHtml`, lines 9–16):**
  ```javascript
  function escapeHtml(val) {
    return String(val ?? '')
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#39;');
  }
  ```
  Every dynamic string (titles, notes, user names, emails, station names, error messages) is escaped before insertion via `innerHTML`.
- **`api(url, options)` (`lines 18–36`):** Centralizes `fetch()`, sets JSON headers, and rejects with an `Error` carrying `.status` and `.details`.
- **`parseCoordinatePair` & `isWithinTrainedArea` (`lines 100–134`):** Allows empty coordinates, rejects partial pairs, checks `[-90, 90]` / `[-180, 180]`, rounds to 6 decimals, and tests against `BERGEN_AREA` (`60.329031..60.435343`, `5.254627..5.385202`).

### 9.2 Simplified Leaflet HSL Heatmap (`client/js/map.js`, lines 1–143)

Instead of `SDC`'s 323-line custom `L.Layer` pixel shader (`Uint8ClampedArray` LUT + `getImageData`/`putImageData`), `map.js` renders the 122-station green-to-red heatmap with pure Leaflet vector circles:

```javascript
  function heatColor(intensity) {
    const hue = Math.round((1 - Math.min(1, Math.max(0, intensity))) * 125);
    return `hsl(${hue}, 82%, 46%)`;
  }
```
Inside `createHeatmapController()` (`lines 56–123`):
1. **Square-Root Normalization:** Computes `norm = (pt.share - minShare) / span`, then `intensity = Math.min(1, Math.max(0.1, Math.sqrt(Math.max(0, norm))))`. Taking `Math.sqrt` compresses downtown dominance so outer Bergen stations remain clearly visible in green/yellow.
2. **Layered Glow + Interactive Dot:** Draws a translucent outer halo (`L.circleMarker`, `radius: 16`, `stroke: false`, `fillOpacity: 0.24`) beneath an interactive white-bordered marker (`radius: 5`, `fillOpacity: 0.92`) with an `escapeHtml`-escaped tooltip showing expected trips/hr or historical departures.
3. **Viewport Locking (`createBergenMap`, lines 22–54):** Locks panning with `maxBounds`, `maxBoundsViscosity: 1.0`, `noWrap: true`, and `minZoom: 12` using self-hosted Leaflet (`/vendor/leaflet`).

### 9.3 Page-by-Page Behavior (`client/js/pages/*.js`)

| Page | Script (Lines) | Detailed Behavior |
|---|---|---|
| **Dashboard** (`/`, `/dashboard`) | `dashboard.js` (`106`) | Fetches `/api/health`, `/api/predictions/heatmap`, and `/api/predictions/dashboard-summary`. Renders MySQL/ML badges, 5 KPIs, Day-of-Week (`Overall` disables Hour; Mon–Sun enables Hour) + peak/lowest summary legend, and 5 recent predictions. |
| **Make Prediction** (`/predict`) | `predict.js` (`140`) | Uses `createBergenMap()` (no heatmap overlay so pin selection stays crisp). Map clicks update inputs & pin; manual coordinate edits pan if inside Bergen or clear the pin with a manual-coords notice if outside (e.g., Hyderabad `17.385, 78.4867`). Validates temps, submits `POST /api/predictions`, redirects to `/results?id=...`. |
| **Prediction Results** (`/results`) | `results.js` (`125`) | Reads `?id=`, renders advisory warnings, 4 KPI cards, recommendation badge, location transparency notice, proportional `.bar-fill` widths (`Math.min(100, share * 4)%`) across top-8 stations, and the **Bergen Forecast Heatmap** for that prediction's `(day_of_week, hour)` + user pin if in Bergen. |
| **History** (`/history`) | `history.js` (`114`) | Manages `currentPage` & `limit = 10` pagination, filters (`search`, `date`, `demandProfile`, `recommendation`), auto-corrects page overflow after deleting the last item on a page, and uses delegated click handling for `DELETE /api/predictions/:id`. |
| **Prediction Details** (`/prediction-details`, `/predictions/:id`) | `prediction-details.js` (`122`) | Extracts ID via `?id=` or `/predictions/:id` regex. Renders `<dl>` summary & input grids (`location_influences_model`), station table, `PATCH` form for `title`/`notes`, and `Delete Record` button redirecting to `/history`. |
| **Admin Users** (`/admin/users`) | `admin-users.js` (`195`) | Create user form (`Rider`/`Operator`/`Admin`, `Active`/`Deactivated`, passwordless), delegated inline `<select>` role switcher (reverts dropdown if backend returns `400` last-Admin error), inline edit drawer, activate/deactivate button, and `15`/page filterable table. |

---

## Part 10 — Testing, Security Tradeoffs & `SDC` vs. `SDC-Simple` Comparison

### 10.1 Structural Comparison & Production Tradeoffs

| Dimension | `SDC` (Original) | `SDC-Simple` (Rewritten) |
|---|---|---|
| **Backend (`server/`)** | 17 nested files across 8 directories (~2,500 lines) | **5 flat files** (`974` physical lines) |
| **Database Tables** | 3 tables (`39`-col `prediction_history`, `prediction_station_allocations`, `schema_migrations`) | **2 tables** (`users`, `predictions` with `JSON` + indexed filter columns) |
| **DB Initialization** | Separate `npm run migrate` & `npm run seed` | **Automatic** at startup via `initDB()` |
| **Python ML (`main.py`)** | `407` lines (multi-env fail-closed checks) | **`284` lines** (same pipeline & optional `ML_SERVICE_TOKEN`) |
| **Frontend JS (`client/js/`)** | 10 files (~1,470 lines) + 140-line RGBA pixel shader | **8 files (`1,210` lines)** + Leaflet `hsl()` circle markers |
| **Extras / Infra** | CI (`ci.yml`), `render*.yaml`, `kaggle_export/`, `scratch/` | Clean runnable app + `docs/PROJECT_STUDY_GUIDE.*` + tests |

> **Security Note Before Public Hosting:** `SDC-Simple` intentionally omits `helmet` CSP headers, `sameOrigin.js`, `ALLOW_UNAUTHENTICATED_ADMIN` boot guards, and strict `CORS_ORIGIN` checks for local simplicity. Before exposing `SDC-Simple` publicly, place it behind a VPN/authenticating reverse proxy, configure `ML_SERVICE_TOKEN` in `.env`, add `helmet`, and restrict `CORS_ORIGIN`.

### 10.2 Automated Test Suites & Local Commands

1. **Node.js Full-Stack Suite (`npm test` $\rightarrow$ `server/tests/app.test.js`, `256` lines):**
   - Spins up an ephemeral HTTP mock ML server (`127.0.0.1:0`) and an isolated temporary MySQL database (`smart_mobility_simple_test`, dropped cleanly in `after()`).
   - **5 passing tests:**
     1. All 8 HTML routes, self-hosted Leaflet/JS assets (`200`), and `/api/health`.
     2. Client coordinate helper (`parseCoordinatePair`, `isWithinTrainedArea`).
     3. Prediction creation forwarding strictly 12 ML fields, persisting coords/notes (`location_influences_model: false`), rejecting bad inputs (`400`), and mapping ML `422`/`503` failures cleanly.
     4. History filtering/search (`(Peak)`), `PATCH` immutability check (`400`), dashboard summary, 122-station heatmap, and `DELETE`.
     5. Admin user creation, `409` duplicate email rejection, deactivated user history retention & assignment block (`400`), and last-active-Admin protection (`400`).

2. **Python FastAPI ML Suite (`python -m pytest tests -v` $\rightarrow$ `tests/test_ml.py`, `63` lines):**
   - **3 passing tests** using FastAPI `TestClient` against the real `artifacts/bike_demand_model.pkl` verifying `/`, `/health`, `/predict`, holiday mismatch (`422`), temperature consistency (`422`), and optional `X-ML-Service-Token` (`401`/`403`/`200`).

3. **Running Locally:**
   ```powershell
   # 1. Install Node dependencies (one-time)
   npm install

   # 2. Run automated tests
   npm test
   python -m pytest tests -v

   # 3. Start the live app (two terminals)
   npm run ml      # Terminal 1: FastAPI on http://127.0.0.1:8000
   npm start       # Terminal 2: Express + UI on http://127.0.0.1:3000
   ```

---

## Part 11 — Deep Understanding Check (Concept & Code Mastery Q&A)

1. **How does `SDC-Simple` preserve 100% of `SDC`'s core functionality while shrinking the backend from 17 files to 5?**
   > By removing pass-through layers (`routes` $\rightarrow$ `controllers` $\rightarrow$ `services` $\rightarrow$ `models`), replacing 9 error subclasses with one `HttpError`, auto-creating tables and seeding defaults in `server/db.js` on boot, and storing nested ML inputs/outputs in MySQL `JSON` columns alongside indexed scalar columns.

2. **Why does `predictions` store scalar columns (`target_date`, `predicted_trips`, `demand_profile`, `recommendation`) in addition to `input_json` and `response_json`?**
   > Scalar SQL columns keep dashboard aggregates (`AVG`, `MAX`, `SUM`) and `/history` SQL `WHERE` filtering clean, fast, and readable without `JSON_EXTRACT()` expressions, while the `JSON` columns hold full nested details without needing 39 columns or a child station table.

3. **Why keep `ON DELETE RESTRICT` on `predictions.user_id`?**
   > So historical predictions can never be accidentally lost by deleting a user. Instead, Admins soft-deactivate accounts (`is_active = 0`), preserving audit history while blocking new prediction assignments (`400`).

4. **Why filter out `electric_scooter` rows (`198,809` trips) during training while keeping them for weather aggregation?**
   > Scooters and bicycles have different trip dynamics and fleet operations, so `bike_demand` counts only `classic_bike` + `electric_bike` (`269,052` trips). Using all `467,861` rows for hourly weather medians preserves valid sensor weather readings even during hours when zero bicycles departed.

5. **Why does `train_model.py` reindex onto `full_hours` and fill missing hours with `0`?**
   > Grouping only existing trips omits quiet overnight/winter hours (`1,882` out of `8,755` hours). Filling missing hours with `0` prevents survivorship bias and teaches the model when demand drops to zero.

6. **Why encode `hour`, `day_of_week`, `month`, and `day_of_year` as `(sin, cos)` pairs, and why split chronologically?**
   > Cyclic `(sin, cos)` pairs keep `23:00` right next to `00:00` (and Dec 31 next to Jan 1) for K-Means distance math. Chronological splitting (`Jan–Oct` train, `Oct–Dec` test) prevents adjacent-hour lookahead data leakage.

7. **Why does K-Means use `StandardScaler` while `HistGradientBoostingRegressor` uses `'passthrough'` for numeric features?**
   > K-Means computes Euclidean distances—without standardization, `humidity` (`0–100`) would overpower `hour_sin` (`-1..1`). Decision trees only threshold-split features (`x > threshold`), which is scale-invariant.

8. **Why are K-Means clusters named `"Contextual demand profile 1–4"` instead of `"Low/Moderate/High/Peak"`?**
   > Training Profiles 2 (`mean = 31.76`) and 3 (`mean = 31.92`) have almost identical mean demand (Cohen's $d = 0.00449 < 0.2$) despite representing opposite weather regimes (warm/humid autumn vs. cool/dry spring). Neutral contextual names avoid false ranking while letting the regressor predict exact demand.

9. **How does the system convert hourly trip predictions into bicycle fleet capacity?**
   > Using Little's Law: average bicycle trip duration is $14.68\text{ min}$ (turnover rate $60 / 14.68 \approx 4.087$ trips/bike/hr). Concurrent bikes $= \hat{Y} \times 14.68 / 60$, multiplied by `1.20` (`+20%` buffer) for `recommended_concurrent_capacity`. Deviation $\ge +15\%$ vs. weekday-hour baseline triggers `"Increase"`, $\le -15\%$ triggers `"Reduce"`.

10. **Does clicking a pin on `/predict` (or entering global coordinates) change the predicted trip count?**
    > **No.** `bike_demand_model.pkl` forecasts city-wide Bergen departures solely from the 12 weather and calendar fields. `validatePredictionBody()` isolates coordinates into `coords`, so `ml.predictDemand()` sends strictly 12 keys to FastAPI and persists `location_influences_model: false`.

11. **How does `client/js/map.js` draw the 122-station green-to-red heatmap without `SDC`'s 140-line Canvas pixel shader?**
    > It normalizes station shares with `Math.sqrt` compression (`[0, 1]`), maps intensity directly to CSS `hsl((1 - t) * 125, 82%, 46%)` (green $\rightarrow$ yellow $\rightarrow$ red), and draws a soft outer `L.circleMarker` halo (`radius: 16`, `fillOpacity: 0.24`) beneath an interactive station dot (`radius: 5`).

12. **How does `escapeHtml()` protect the simplified frontend templates from XSS?**
    > Every dynamic value (titles, notes, user names, emails, station names, error text) is passed through `escapeHtml()` (`&`, `<`, `>`, `"`, `'`) before interpolating into `innerHTML`.

13. **How does `server/ml.js` avoid orphan records if FastAPI stalls or rejects a request?**
    > `routes.js` awaits `ml.predictDemand(payload)` **before** executing `INSERT INTO predictions`. Inside `ml.js`, one shared `AbortController` guards both `fetch()` and `res.json()`, cleanly returning `504` on timeouts, `503` when unreachable, and `422` on holiday mismatches without touching MySQL.

14. **Why is Leaflet served from `/vendor/leaflet` instead of an external CDN?**
    > Self-hosting `node_modules/leaflet/dist` guarantees reliable local/offline loading without depending on external CDNs.

15. **What are the honest limitations of the system?**
    > (1) **Single-city 2023 scope** (trained on 2023 Bergen, Norway data—other cities require retraining, and non-2023 dates trigger extrapolation warnings); (2) **Top-down proportional station allocation** (uses historical empirical shares across 122 stations rather than station-level ML/GNN models); (3) **Scooters excluded** (`198,809` scooter trips filtered out); (4) **Static capacity math** (uses training mean duration + 20% buffer rather than live dock telemetry or GPS inventory); (5) **No built-in user login** (`SDC-Simple` opens directly into the Admin Workspace and omits `helmet`/`sameOrigin`/prod guards for local simplicity).

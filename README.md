# Disease Predictor - TAM Project Cycle - Proj 3

An AI-powered disease outbreak prediction system that fuses real-world health data, climate patterns, and search trends to predict **Dengue, Malaria, and Chikungunya** outbreak risk across Indian states. Select a region and time period, and the system outputs a forecasted risk level for the upcoming week (LOW / MEDIUM / HIGH) with confidence scores, visualized through an interactive dashboard and heatmap.

---

## 📋 Table of Contents

- [Features](#features)
- [Architecture](#architecture)
- [Data Sources](#data-sources)
- [Data Merging Approach](#data-merging-approach)
- [Model Details](#model-details)
- [Tech Stack](#tech-stack)
- [Getting Started](#getting-started)
- [API Reference](#api-reference)
- [Project Structure](#project-structure)
- [Other Modules](#other-modules)
- [Contributors](#contributors)

---

## ✨ Features

- **Multi-source ETL Pipeline** — Automatically fetches and fuses data from 3 real-world sources
- **Ensemble ML Model** — VotingClassifier combining Random Forest + XGBoost for risk prediction
- **Interactive Dashboard** — React-based UI with area charts, metric cards, and AI-generated insights
- **Outbreak Heatmap** — Leaflet-powered heatmap showing case intensity across Indian states
- **Regional Comparison** — Sortable table comparing outbreak severity across regions
- **CSV Export** — Download outbreak data for any region
- **JWT Authentication** — Secure login system protecting all prediction endpoints

---

## 🏗️ Architecture

```
┌──────────────────────────────────────────────────────────────────┐
│                      DATA PIPELINE (src/)                       │
│                                                                  │
│  Google Trends API ──┐                                          │
│  Open-Meteo API ─────┼──► pipeline.py ──► MongoDB               │
│  Zenodo EpiClim CSV ─┘    (ETL + Feature Engineering)           │
└──────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌──────────────────────────────────────────────────────────────────┐
│                    MODEL TRAINING (src/)                         │
│                                                                  │
│  MongoDB Data ──► train_model.py ──► best_model.pkl             │
│                   (RandomForest + XGBoost VotingClassifier)      │
└──────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌──────────────────────────────────────────────────────────────────┐
│                    FLASK API (backend/)                          │
│                                                                  │
│  /api/auth/login    ──► JWT Token Generation                    │
│  /api/predict       ──► ML Risk Prediction                      │
│  /api/historical    ──► Time-series Data                        │
│  /api/heatmap-data  ──► Geo-weighted Case Data                  │
│  /api/regional-summary ──► Aggregated State Comparison          │
│  /api/export        ──► CSV Download                            │
└──────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌──────────────────────────────────────────────────────────────────┐
│                  REACT DASHBOARD (frontend-dash/)               │
│                                                                  │
│  Login Gate → 3-Panel Layout:                                   │
│  [Threat Level + Regional Table] [Charts + Metrics] [AI Insights]│
│  + Leaflet Heatmap Modal                                        │
└──────────────────────────────────────────────────────────────────┘
```

---

## 📊 Data Sources

| Source | What It Provides | API/URL |
|--------|-----------------|---------|
| **Google Trends** (via pytrends) | Weekly search interest for disease symptoms per Indian state | `pytrends.request.TrendReq` |
| **Open-Meteo Archive** | Historical daily weather data (temperature, humidity, rainfall) aggregated to weekly | `https://archive-api.open-meteo.com/v1/archive` |
| **EpiClim Registry** (Zenodo) | Hospital-reported disease case counts by state, disease, and outbreak week | `https://zenodo.org/records/14580510/files/Final_data.csv` |

**Coverage:** Maharashtra, West Bengal, Tripura, Gujarat, Karnataka — Weekly data from 2016 to 2020.

---

## 🔄 Data Merging Approach

The ETL pipeline (`src/pipeline.py`) executes a 3-stage process:

### 1. Extract
- **Google Trends:** Fetches weekly search interest scores for "dengue symptoms", "malaria symptoms" and "chikungunya symptoms" per state with rate-limiting (15s delay between regions)
- **Weather:** Retrieves daily weather data and aggregates to weekly averages (temperature, humidity) and sums (rainfall)
- **Hospital Cases:** Downloads the EpiClim CSV and filters for Dengue, Malaria and Chikungunya cases in target states
- **Resilience:** every API call is retried with exponential backoff, and each fetched dataset is cached as a CSV checkpoint in `pipeline_checkpoints/` so a crashed run resumes without re-fetching. Run logs are written to `logs/`.

### 2. Transform
- All three datasets are standardized to a common schema: `[Year, Week_Num, Region, Disease_Name]`
- Hospital cases are aggregated by week, region and disease
- An **inner join** merges trends and weather on `[Year, Week_Num, Region]`, then cases on `[Year, Week_Num, Region, Disease_Name]`

### 3. Feature Engineering
After merging, the pipeline creates time-lag features:
| Feature | Description |
|---------|-------------|
| `Cases_Last_Week` | Reported cases from previous week (1-week lag) |
| `Rainfall_Lag_1` | Rainfall from previous week (mosquito breeding lag) |
| `Temp_Humidity_Index` | Temperature × Humidity interaction term |

Static per-state features (`Population_Density`, `Hospital_Beds_Per_1000`) from `backend/data/static_features.csv` are then joined on `Region`.

### Validation
Before anything is written, the dataset is checked for required columns, numeric types, sane `Year`/`Week_Num` ranges and a minimum row count. If validation fails, nothing is written to the database.

### 4. Load
The fused dataset is upserted into the MongoDB collection `fused_outbreak_data`, keyed on `Disease_Name`, `Region`, `Year` and `Week_Num`, so re-running the pipeline updates rows instead of duplicating them.

---

## 🧠 Model Details

| Property | Value |
|----------|-------|
| **Algorithm** | `VotingClassifier` (soft voting) |
| **Base Models** | `RandomForestClassifier` (200 trees, max_depth=10) + `XGBClassifier` |
| **Task** | 3-class classification, forecasting next week's risk level (t+1) |
| **Classes** | `0` = LOW risk (≤50 cases), `1` = MEDIUM (51–150), `2` = HIGH (>150) |
| **Features** | Temperature, Humidity, Search Trend Score, Rainfall, Cases Last Week, Rainfall Lag, Temp×Humidity Index, Population Density, Hospital Beds per 1000, one-hot Region and Disease |
| **Train/Test Split** | Time-based: years ≤ 2019 train, 2020 test (falls back to a random 80/20 split if either side is empty) |
| **Output** | Risk label + probability confidence score |

The model is serialized to `backend/models/best_model.pkl` using `joblib` and loaded once at Flask startup for low-latency inference.

---

## 🛠️ Tech Stack

| Layer | Technology |
|-------|-----------|
| **Data Pipeline** | Python 3.x, Pandas, pytrends, Requests |
| **ML Training** | Scikit-learn, XGBoost, Joblib |
| **Backend API** | Flask, Flask-CORS, PyJWT, Werkzeug Security |
| **Database & Cache** | MongoDB Atlas, Redis |
| **Frontend** | React 19, Vite 8, Recharts, Leaflet, Tailwind CSS v4 |
| **Deployment** | Docker, Docker-Compose, Gunicorn, Nginx |

---

## 🚀 Getting Started

### Prerequisites

- **Python 3.9+**
- **Node.js 18+** and npm
- **MongoDB** running locally on port 27017 (default)

### 1. Clone the Repository

```bash
git clone <repo-url>
cd DiseasePredictor
```

### 2. Docker Deployment (Recommended)
The entire system is containerized for production. You can launch the Frontend (Nginx), Backend (Gunicorn), and Cache (Redis) with a single command:

```bash
docker-compose up --build -d
```
The dashboard will be instantly available at `http://localhost`.

---

### 3. Manual Local Setup (Development)

```bash
# Create and activate a virtual environment
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate

# Install Python dependencies
pip install -r requirements.txt
```

### 3. Configure Environment Variables

```bash
# Copy the example env file
cp backend/.env.example backend/.env

# Edit backend/.env and set your values:
#   SECRET_KEY=<a-random-secret-string>
#   ADMIN_USERNAME=admin
#   ADMIN_PASSWORD=<your-chosen-password>
#   MONGO_URI=mongodb://localhost:27017/
```

### 4. Run the Data Pipeline

> **Note:** This step fetches real-time data from external APIs and may take 5–10 minutes due to rate limiting. The pipeline reads `MONGO_URI` from the shell environment (default `mongodb://localhost:27017/`), so export it first if you use a remote database.

```bash
# From the repository root
python src/pipeline.py
```

### 5. Train the ML Model

```bash
# From the repository root (the model is saved to backend/models/ relative to the current directory)
python src/train_model.py
```

You should see output like:
```
Forecasting Model Training Complete. Validation Accuracy (on future data): XX.XX%
Model and metadata saved successfully to backend/models/!
```

### 6. Start the Flask API Server

```bash
cd backend
python run.py
```

The API will be available at `http://localhost:5000`.

### 7. Start the React Frontend

```bash
# Open a new terminal
cd frontend-dash
npm install
npm run dev
```

The dashboard will open at `http://localhost:5173`.

### 8. Login and Use

1. Open `http://localhost:5173` in your browser
2. Login with the credentials you set in `.env`
3. Select a disease, a region (Maharashtra / West Bengal / Tripura / Gujarat / Karnataka) and a week
4. Click **"RUN ANALYSIS"** to see the AI prediction
5. Click **"Heatmap"** to view the geographic outbreak heatmap

---

## 📡 API Reference

All endpoints (except login and heatmap) require a JWT token in the `Authorization: Bearer <token>` header.

| Method | Endpoint | Auth | Description |
|--------|----------|------|-------------|
| `POST` | `/api/auth/login` | ❌ | Authenticate and receive JWT token |
| `POST` | `/api/predict` | ✅ | Get ML risk prediction for a region + week |
| `GET` | `/api/historical/<region>` | ✅ | Get time-series outbreak data for charts |
| `GET` | `/api/heatmap-data` | ❌ | Get geo-weighted case data for heatmap |
| `GET` | `/api/regional-summary` | ✅ | Get aggregated comparison across regions |
| `GET` | `/api/export/<region>` | ❌ | Download outbreak data as CSV |

### Example: Login
```bash
curl -X POST http://localhost:5000/api/auth/login \
  -H "Content-Type: application/json" \
  -d '{"username": "admin", "password": "your-password"}'
```

### Example: Predict
```bash
curl -X POST http://localhost:5000/api/predict \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer <your-token>" \
  -d '{"region": "Maharashtra", "week": 24, "disease": "Dengue"}'
```

---

## 📁 Project Structure

```
DiseasePredictor/
├── src/                        # Data pipeline & training scripts
│   ├── pipeline.py             # ETL: fetch, transform, validate, load data into MongoDB
│   ├── train_model.py          # Train VotingClassifier and save .pkl model
│   ├── db_config.py            # MongoDB connection configuration
│   ├── model_comparison_pipeline.py  # Experimental: extra features + comparison of 6 classifiers
│   ├── ensemble.py             # Experimental: voting/stacking ensemble demo
│   └── train_{rf,xgb,lr,svm}.py      # Model helpers used by ensemble.py
│
├── backend/                    # Flask API server
│   ├── run.py                  # Server entry point (port 5000)
│   ├── .env.example            # Environment variable template
│   ├── app/
│   │   ├── __init__.py         # Flask app factory with CORS & Blueprint registration
│   │   └── api/
│   │       ├── auth.py         # JWT login & token_required decorator
│   │       └── route.py        # All API endpoints (predict, historical, heatmap, export)
│   ├── models/
│   │   ├── best_model.pkl      # Trained ML model (generated by train_model.py)
│   │   └── model_metadata.json # Model name & accuracy metadata
│   ├── data/
│   │   ├── sample_fused_data.csv  # Sample of the fused training dataset
│   │   ├── static_features.csv    # Population density & hospital beds per state
│   │   └── outbreak_data.csv      # Toy dataset for the prototype API
│   ├── app.py                  # Early standalone prediction prototype (see Other Modules)
│   ├── training/train_model.py # Trains the prototype model on outbreak_data.csv
│   ├── heatmap_app.py          # Early standalone heatmap-data API (see Other Modules)
│   └── geocode.py              # Nominatim geocoding helper
│
├── frontend-dash/              # React dashboard (Vite)
│   ├── package.json
│   ├── vite.config.js
│   ├── index.html
│   └── src/
│       ├── App.jsx             # Main dashboard component
│       ├── App.css             # All styling
│       └── components/
│           └── Heatmap.jsx     # Leaflet heatmap component
│
├── frontend-dashboard/         # Earlier standalone dashboard UI (dummy data)
│
├── requirements.txt            # Python dependencies
├── Dockerfile.backend          # Gunicorn production container
├── Dockerfile.frontend         # Nginx production container
├── docker-compose.yml          # Microservices orchestrator
├── Dependencies.md             # Dependency reference document
└── .gitignore
```

---

## 🧩 Other Modules

The main application is `src/` + `backend/run.py` + `frontend-dash/`. The repository also keeps earlier and experimental work from team branches:

- **`frontend-dashboard/`**: an earlier React + Vite dashboard UI built on `frontend-dashboard/src/data/dummyData.js`, with a Leaflet heatmap that reads from `backend/heatmap_app.py`. Run it with `cd frontend-dashboard && npm install && npm run dev`.
- **`backend/heatmap_app.py`**: a small Flask app serving `/heatmap-data` for `frontend-dashboard/`, geocoding a few sample cities via OpenStreetMap Nominatim.
- **`backend/app.py` + `backend/training/train_model.py`**: an early prototype API with a `/predict` endpoint backed by a RandomForest trained on the toy `backend/data/outbreak_data.csv` (run the training script from inside `backend/training/`, and the app from inside `backend/`).
- **`src/model_comparison_pipeline.py`**: an experimental version of the pipeline (Dengue only; Maharashtra, Karnataka, Kerala) that adds extra features (2-week lag, 3-week moving averages, seasonality, monsoon flag), plots a correlation heatmap and compares Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, SVM, XGBoost and a voting ensemble. It needs `matplotlib` and `seaborn`, which are not in `requirements.txt`.
- **`src/ensemble.py`**: a voting/stacking ensemble experiment using the `train_*.py` helpers, demonstrated on scikit-learn's built-in breast cancer dataset.

---

## 👥 Contributors

This project is based on the original repository [rpraneet32-art/DiseasePredictor](https://github.com/rpraneet32-art/DiseasePredictor).

Contributors (from git history):

- Praneet Raj ([@rpraneet32-art](https://github.com/rpraneet32-art))
- Shaurya Singla ([@shauryasingla505](https://github.com/shauryasingla505))
- Ananya Srivastava ([@Ananya9606](https://github.com/Ananya9606))
- Gresy ([@Gresy-projects](https://github.com/Gresy-projects))
- Ishita Srivastava ([@ishita030106](https://github.com/ishita030106), [@ishita3s](https://github.com/ishita3s))
- Parth Garg ([@parth-garg01](https://github.com/parth-garg01))

---

## 📄 License

This project was built as part of the TAM Club project program.

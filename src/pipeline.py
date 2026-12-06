import os
import io
import time
import sys
import logging
from datetime import datetime
import numpy as np
import requests
import pandas as pd
from pytrends.request import TrendReq
from pymongo import UpdateOne
from db_config import get_database_client

# ─────────────────────────────────────────────
# LOGGING SETUP
# Writes to both console AND a persistent log file
# ─────────────────────────────────────────────
os.makedirs('logs', exist_ok=True)
log_filename = f"logs/pipeline_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(log_filename, encoding='utf-8'),  # saves to file, handles emojis
        logging.StreamHandler(sys.stdout)                     # prints to terminal
    ]
)
logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────
DISEASES = {
    'Dengue': 'dengue symptoms',
    'Malaria': 'malaria symptoms',
    'Chikungunya': 'chikungunya symptoms'
}

REGIONS_MAP = {
    'IN-MH': 'Maharashtra',
    'IN-WB': 'West Bengal',
    'IN-TR': 'Tripura',
    'IN-GJ': 'Gujarat',
    'IN-KA': 'Karnataka'
}

WEATHER_COORDS = {
    'Maharashtra': {'lat': 19.75, 'lon': 75.71},
    'West Bengal': {'lat': 22.98, 'lon': 87.85},
    'Tripura': {'lat': 23.94, 'lon': 91.98},
    'Gujarat': {'lat': 22.25, 'lon': 71.19},
    'Karnataka': {'lat': 12.97, 'lon': 77.59}
}

# ─────────────────────────────────────────────
# CHECKPOINT HELPERS
# Saves each fetch result as a CSV so if the
# pipeline crashes midway, it resumes from
# where it left off instead of re-fetching everything
# ─────────────────────────────────────────────
CHECKPOINT_DIR = "pipeline_checkpoints"
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

def save_checkpoint(df: pd.DataFrame, name: str):
    path = os.path.join(CHECKPOINT_DIR, f"{name}.csv")
    df.to_csv(path, index=False)
    logger.info(f"✅ Checkpoint saved: {path}")

def load_checkpoint(name: str) -> pd.DataFrame:
    path = os.path.join(CHECKPOINT_DIR, f"{name}.csv")
    if os.path.exists(path):
        logger.info(f"♻️  Resuming from checkpoint: {path}")
        return pd.read_csv(path)
    return pd.DataFrame()

def clear_checkpoints():
    """Call this after a fully successful pipeline run."""
    for f in os.listdir(CHECKPOINT_DIR):
        os.remove(os.path.join(CHECKPOINT_DIR, f))
    logger.info("🧹 Checkpoints cleared after successful run.")

# ─────────────────────────────────────────────
# RETRY HELPER
# Wraps any API call: retries up to max_retries
# times with exponential backoff before giving up
# ─────────────────────────────────────────────
def with_retry(func, *args, max_retries=3, base_delay=10, **kwargs):
    for attempt in range(1, max_retries + 1):
        try:
            return func(*args, **kwargs)
        except Exception as e:
            wait = base_delay * (2 ** (attempt - 1))  # e.g. 10s, 20s, 40s
            logger.warning(f"⚠️  Attempt {attempt}/{max_retries} failed: {e}")
            if attempt < max_retries:
                logger.info(f"⏳ Retrying in {wait}s...")
                time.sleep(wait)
            else:
                logger.error(f"❌ All {max_retries} attempts failed for {func.__name__}.")
                raise

# ─────────────────────────────────────────────
# DATA VALIDATION
# Checks the final merged dataset before it
# ever touches the database
# ─────────────────────────────────────────────
REQUIRED_COLUMNS = [
    'Year', 'Week_Num', 'Region', 'Disease_Name',
    'Search_Trend_Score',
    'Avg_Temperature_2m',
    'Avg_Relative_Humidity_2m',
    'Rainfall',
    'Cases_Last_Week',
    'Rainfall_Lag_1',
    'Temp_Humidity_Index',
    'Reported_Cases'
]

NUMERIC_COLUMNS = [
    'Search_Trend_Score', 'Avg_Temperature_2m', 'Avg_Relative_Humidity_2m',
    'Rainfall', 'Cases_Last_Week', 'Rainfall_Lag_1', 'Temp_Humidity_Index', 'Reported_Cases'
]

def validate_dataset(df: pd.DataFrame) -> bool:
    logger.info("🔍 Running data validation checks...")

    # Check 1: Not empty
    if df.empty:
        logger.error("Validation FAILED: Dataset is empty.")
        return False

    # Check 2: All required columns present
    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        logger.error(f"Validation FAILED: Missing columns: {missing_cols}")
        return False

    # Check 3: No fully null rows
    null_rows = df[REQUIRED_COLUMNS].isnull().all(axis=1).sum()
    if null_rows > 0:
        logger.warning(f"Validation WARNING: {null_rows} completely null rows found. Dropping them.")
        df.dropna(subset=REQUIRED_COLUMNS, how='all', inplace=True)

    # Check 4: Numeric columns are actually numeric
    for col in NUMERIC_COLUMNS:
        non_numeric = pd.to_numeric(df[col], errors='coerce').isna().sum()
        if non_numeric > 0:
            logger.warning(f"Validation WARNING: {non_numeric} non-numeric values in '{col}'. Coercing to 0.")
            df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)

    # Check 5: Year and Week_Num are in sane ranges
    invalid_years = df[(df['Year'] < 2000) | (df['Year'] > 2030)]
    if not invalid_years.empty:
        logger.warning(f"Validation WARNING: {len(invalid_years)} rows with suspicious Year values. Dropping.")
        df.drop(invalid_years.index, inplace=True)

    invalid_weeks = df[(df['Week_Num'] < 1) | (df['Week_Num'] > 53)]
    if not invalid_weeks.empty:
        logger.warning(f"Validation WARNING: {len(invalid_weeks)} rows with invalid Week_Num. Dropping.")
        df.drop(invalid_weeks.index, inplace=True)

    # Check 6: Minimum viable row count
    if len(df) < 10:
        logger.error(f"Validation FAILED: Only {len(df)} rows after cleaning. Too few to train on.")
        return False

    logger.info(f"✅ Validation passed. {len(df)} clean rows ready for DB load.")
    return True


# ─────────────────────────────────────────────
# EXTRACT FUNCTIONS (with retry + checkpointing)
# ─────────────────────────────────────────────

def _fetch_trends_for_state(pytrends, keywords, timeframe_window, geo_code):
    """Inner function isolated so the retry wrapper can target just this call."""
    pytrends.build_payload(keywords, cat=0, timeframe=timeframe_window, geo=geo_code)
    return pytrends.interest_over_time()


def fetch_historical_google_trends(disease_name, keyword, start_year, end_year):
    logger.info(f"🌐 [Extract] Google Trends API for {disease_name}...")

    checkpoint_name = f"trends_{disease_name.lower()}"
    cached = load_checkpoint(checkpoint_name)
    if not cached.empty:
        return cached

    pytrends = TrendReq(hl='en-US', tz=330, timeout=(10, 25))
    timeframe_window = f"{start_year}-01-01 {end_year}-12-31"
    all_combined_records = []

    for i, (geo_code, state_name) in enumerate(REGIONS_MAP.items()):
        logger.info(f"📍 Fetching {disease_name} trends for: {state_name} ({geo_code})")
        try:
            chunk_df = with_retry(
                _fetch_trends_for_state,
                pytrends, [keyword], timeframe_window, geo_code,
                max_retries=3, base_delay=15
            )
            if not chunk_df.empty:
                chunk_df = chunk_df.reset_index().rename(columns={'date': 'Date', keyword: 'Search_Trend_Score'})
                chunk_df['Year'] = chunk_df['Date'].dt.isocalendar().year.astype(int)
                chunk_df['Week_Num'] = chunk_df['Date'].dt.isocalendar().week.astype(int)
                chunk_df['Region'] = state_name
                chunk_df['Disease_Name'] = disease_name
                all_combined_records.append(chunk_df[['Year', 'Week_Num', 'Region', 'Disease_Name', 'Search_Trend_Score']])
                logger.info(f"   ✅ {state_name}: {len(chunk_df)} weeks fetched.")
            else:
                logger.warning(f"   ⚠️  {state_name}: Empty response from Trends API.")

            if i < len(REGIONS_MAP) - 1:
                time.sleep(15)  # avoid Google rate limits
        except Exception as e:
            logger.error(f"❌ Permanently skipping {state_name} after retries: {e}")
            continue

    if not all_combined_records:
        return pd.DataFrame()

    result = pd.concat(all_combined_records, ignore_index=True).drop_duplicates(
        subset=['Year', 'Week_Num', 'Region', 'Disease_Name']
    )
    save_checkpoint(result, checkpoint_name)
    return result


def fetch_multi_region_weather(start_year, end_year):
    logger.info("🌦️ [Extract] Contacting Open-Meteo Archive API endpoint...")

    cached = load_checkpoint("weather_weekly")
    if not cached.empty:
        return cached

    endpoint = "https://archive-api.open-meteo.com/v1/archive"
    all_weather_records = []

    for state_name, loc in WEATHER_COORDS.items():
        params = {
            "latitude": loc['lat'],
            "longitude": loc['lon'],
            "start_date": f"{start_year}-01-01",
            "end_date": f"{end_year}-12-31",
            "daily": ["temperature_2m_mean", "relative_humidity_2m_mean", "precipitation_sum"],
            "timezone": "Asia/Kolkata"
        }
        try:
            def _fetch():
                r = requests.get(endpoint, params=params, timeout=15)
                r.raise_for_status()
                return r.json()

            daily_data = with_retry(_fetch, max_retries=3, base_delay=5)["daily"]
            state_weather_df = pd.DataFrame({
                "Date": pd.to_datetime(daily_data["time"]),
                "Avg_Temperature_2m": daily_data["temperature_2m_mean"],
                "Avg_Relative_Humidity_2m": daily_data["relative_humidity_2m_mean"],
                "Rainfall": daily_data["precipitation_sum"]
            })
            state_weather_df['Year'] = state_weather_df['Date'].dt.isocalendar().year.astype(int)
            state_weather_df['Week_Num'] = state_weather_df['Date'].dt.isocalendar().week.astype(int)
            state_weather_df['Region'] = state_name
            weekly_grouped = state_weather_df.groupby(['Year', 'Week_Num', 'Region']).agg({
                'Avg_Temperature_2m': 'mean',
                'Avg_Relative_Humidity_2m': 'mean',
                'Rainfall': 'sum'
            }).reset_index()
            all_weather_records.append(weekly_grouped)
            logger.info(f"   ✅ {state_name}: {len(weekly_grouped)} weekly weather records fetched.")
            time.sleep(1)
        except Exception as e:
            logger.error(f"❌ Permanently skipping weather for {state_name} after retries: {e}")
            continue

    if not all_weather_records:
        return pd.DataFrame()

    result = pd.concat(all_weather_records, ignore_index=True)
    save_checkpoint(result, "weather_weekly")
    return result


def fetch_epiclim_hospital_records():
    logger.info("🏥 [Extract] Downloading global EpiClim open database registry...")

    cached = load_checkpoint("epiclim_raw")
    if not cached.empty:
        return cached

    zenodo_url = "https://zenodo.org/records/14580510/files/Final_data.csv?download=1"

    def _fetch():
        r = requests.get(zenodo_url, timeout=30)
        r.raise_for_status()
        return r.text

    try:
        result = pd.read_csv(io.StringIO(with_retry(_fetch, max_retries=3, base_delay=5)))
        logger.info(f"   ✅ EpiClim: {len(result)} raw records downloaded.")
        save_checkpoint(result, "epiclim_raw")
        return result
    except Exception as e:
        logger.error(f"❌ Failed to extract EpiClim registry baseline: {e}")
        return pd.DataFrame()


# ─────────────────────────────────────────────
# MAIN PIPELINE
# ─────────────────────────────────────────────

def run_etl_pipeline():
    logger.info("🚀 Starting Multi-Disease High-Volume ETL Pipeline...")
    pipeline_start = datetime.now()
    START_YEAR = 2016
    END_YEAR = 2020

    # 1. Fetch Weather
    weather_weekly = fetch_multi_region_weather(start_year=START_YEAR, end_year=END_YEAR)

    # 2. Fetch Hospital Records
    cases_raw = fetch_epiclim_hospital_records()
    if cases_raw.empty or weather_weekly.empty:
        logger.error("❌ Pipeline aborted: weather or hospital records source returned empty.")
        return

    cases_raw.rename(columns={'state_ut': 'Region', 'Disease': 'Disease_Name', 'Cases': 'Reported_Cases'}, inplace=True)
    cases_raw['Disease_Name'] = cases_raw['Disease_Name'].str.strip().str.title()
    cases_raw['Region'] = cases_raw['Region'].str.strip().str.title()
    # CRITICAL FIX: Convert strings with commas into strict integers
    cases_raw['Reported_Cases'] = pd.to_numeric(cases_raw['Reported_Cases'].astype(str).str.replace(',', ''), errors='coerce').fillna(0).astype(int)

    # 3. Process each disease
    all_fused_data = []

    for disease_name, keyword in DISEASES.items():
        logger.info(f"--- Processing {disease_name} ---")
        trends_weekly = fetch_historical_google_trends(disease_name, keyword, START_YEAR, END_YEAR)

        if trends_weekly.empty:
            logger.error(f"❌ Data extraction incomplete for {disease_name}. Skipping.")
            continue

        target_states = list(REGIONS_MAP.values())
        cases_filtered = cases_raw[
            (cases_raw['Disease_Name'] == disease_name) &
            (cases_raw['Region'].isin(target_states))
        ].copy()

        if cases_filtered.empty:
            logger.warning(f"⚠️  No {disease_name} records found for target states. Skipping.")
            continue

        cases_filtered['Week_Num'] = cases_filtered['week_of_outbreak'].str.extract(r'(\d+)').astype(float).fillna(1).astype(int)
        cases_filtered.rename(columns={'year': 'Year'}, inplace=True)
        cases_weekly = cases_filtered.groupby(['Year', 'Week_Num', 'Region', 'Disease_Name'])['Reported_Cases'].sum().reset_index()

        fused_features = pd.merge(trends_weekly, weather_weekly, on=['Year', 'Week_Num', 'Region'], how='inner')
        final_dataset = pd.merge(fused_features, cases_weekly, on=['Year', 'Week_Num', 'Region', 'Disease_Name'], how='inner')
        all_fused_data.append(final_dataset)

    if not all_fused_data:
        logger.error("❌ Pipeline aborted: Combined dataset matrix is empty.")
        return

    combined_disease_data = pd.concat(all_fused_data, ignore_index=True)
    combined_disease_data.sort_values(by=['Disease_Name', 'Region', 'Year', 'Week_Num'], inplace=True, ascending=True)

    logger.info("⚙️ Engineering Time-Lag Features...")
    # Last week's case count: captures outbreak momentum
    combined_disease_data['Cases_Last_Week'] = combined_disease_data.groupby(['Disease_Name', 'Region'])['Reported_Cases'].shift(1)
    # Last week's rainfall: mosquitoes breed after rain, not during
    combined_disease_data['Rainfall_Lag_1'] = combined_disease_data.groupby(['Disease_Name', 'Region'])['Rainfall'].shift(1)
    # Temperature x Humidity combined
    combined_disease_data['Temp_Humidity_Index'] = combined_disease_data['Avg_Temperature_2m'] * combined_disease_data['Avg_Relative_Humidity_2m']

    logger.info("📈 Merging Static Features (Population & Healthcare)...")
    static_features_path = os.path.join(os.path.dirname(__file__), '..', 'backend', 'data', 'static_features.csv')
    if os.path.exists(static_features_path):
        static_df = pd.read_csv(static_features_path)
        combined_disease_data = pd.merge(combined_disease_data, static_df, on='Region', how='left')
    else:
        logger.warning("⚠️ Warning: static_features.csv not found. Continuing without static features.")

    combined_disease_data.dropna(inplace=True)
    logger.info(f"📐 Merge result: {len(combined_disease_data)} rows across {combined_disease_data['Region'].nunique()} regions.")

    # 4. Validate before touching the database
    if not validate_dataset(combined_disease_data):
        logger.error("❌ Pipeline aborted: Data validation failed. Nothing written to DB.")
        return

    # 5. Load (idempotent upsert)
    logger.info("💾 Syncing data straight to training repository...")
    try:
        db = get_database_client()
        collection = db['fused_outbreak_data']

        payload = combined_disease_data.to_dict(orient='records')
        operations = []
        for record in payload:
            filter_query = {
                'Disease_Name': record['Disease_Name'],
                'Region': record['Region'],
                'Year': record['Year'],
                'Week_Num': record['Week_Num']
            }
            operations.append(UpdateOne(filter_query, {'$set': record}, upsert=True))

        if operations:
            result = collection.bulk_write(operations)
            duration = (datetime.now() - pipeline_start).seconds
            logger.info(f"🎉 Success! Database completely synchronized in {duration}s:")
            logger.info(f"   📊 [fused_outbreak_data] -> Inserted: {result.upserted_count}, Modified: {result.modified_count}")

        # Clear checkpoints only after confirmed success
        clear_checkpoints()

    except Exception as e:
        logger.error(f"❌ Database load failed: {e}")
        logger.info("💡 Checkpoints preserved: re-run pipeline to retry DB load without re-fetching.")


if __name__ == "__main__":
    run_etl_pipeline()

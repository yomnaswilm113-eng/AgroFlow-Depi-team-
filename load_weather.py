import pandas as pd
from sqlalchemy import create_engine, text
from dotenv import load_dotenv
import os

# 1. Load database settings
load_dotenv()

host = os.getenv("DB_HOST")
port = os.getenv("DB_PORT")
database = os.getenv("DB_NAME")
user = os.getenv("DB_USER")
password = os.getenv("DB_PASSWORD")

engine = create_engine(
    f"mysql+pymysql://{user}:{password}@{host}:{port}/{database}"
)

# 2. Read weather CSV
path = r"Smart_Irrigation_Preprocessing\data\processed\weather_soil_delta_multi_clean.csv"
df = pd.read_csv(path)

# 3. Rename columns to match MySQL
df = df.rename(columns={
    "time": "observed_at"
})

# 4. Convert date column
df["observed_at"] = pd.to_datetime(df["observed_at"])

# 5. Get location IDs from MySQL
with engine.connect() as connection:
    locations = pd.read_sql(
        text("SELECT location_id, location_name FROM locations"),
        connection
    )

# 6. Match each CSV location with its database ID
df = df.merge(
    locations,
    left_on="location",
    right_on="location_name",
    how="left"
)

# 7. Check location matching
if df["location_id"].isna().any():
    raise ValueError("Some locations were not found in MySQL!")

# 8. Add source and batch information
df["source_id"] = 12
df["batch_id"] = 8
df["source_row_number"] = range(1, len(df) + 1)

# 9. Select database columns
columns = [
    "source_id",
    "batch_id",
    "source_row_number",
    "location_id",
    "observed_at",
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "et0_fao_evapotranspiration",
    "shortwave_radiation",
    "wind_speed_10m",
    "soil_moisture_0_to_7cm",
    "soil_moisture_7_to_28cm",
    "soil_temperature_0_to_7cm",
    "soil_temperature_7_to_28cm"
]

df = df[columns]

# 10. Load data into MySQL
df.to_sql(
    name="weather_observations",
    con=engine,
    if_exists="append",
    index=False,
    chunksize=1000
)

# 11. Update batch status
with engine.begin() as connection:
    connection.execute(
        text("""
            UPDATE ingestion_batches
            SET status = 'completed',
                rows_read = :rows,
                rows_loaded = :rows,
                completed_at = NOW()
            WHERE batch_id = 8
        """),
        {"rows": len(df)}
    )

print("Weather data loaded successfully!")
print("Rows loaded:", len(df))
print("Locations:", df["location_id"].nunique())
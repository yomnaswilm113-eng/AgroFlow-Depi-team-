import os
import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine, text

# Load database settings
load_dotenv()

host = os.getenv("DB_HOST")
port = os.getenv("DB_PORT")
database = os.getenv("DB_NAME")
user = os.getenv("DB_USER")
password = os.getenv("DB_PASSWORD")

# Database connection
engine = create_engine(
    f"mysql+pymysql://{user}:{password}@{host}:{port}/{database}"
)

# Read CSV file
df = pd.read_csv(
    r"Smart_Irrigation_Preprocessing\data\processed\irrigation_labels_clean.csv"
)

# Rename columns to match MySQL
df = df.rename(columns={
    "timestamp": "recorded_at",
    "temperature_C": "temperature_c"
})

# Convert timestamp
df["recorded_at"] = pd.to_datetime(df["recorded_at"])

# Add tracking information
df["source_id"] = 1
df["batch_id"] = 4
df["source_row_number"] = range(1, len(df) + 1)
# Keep database column order
columns = [
    "source_id",
    "batch_id",
    "source_row_number",
    "recorded_at",
    "soil_resistance",
    "temperature_c",
    "humidity_pct",
    "rain_flag",
    "pump_actual",
    "pump_predicted",
    "predicted_confidence"
]

df = df[columns]

print("Rows ready to load:", len(df))

# Load data into MySQL
df.to_sql(
    name="irrigation_readings",
    con=engine,
    if_exists="append",
    index=False,
    chunksize=1000
)

# Update batch status
with engine.begin() as connection:
    connection.execute(
        text("""
            UPDATE ingestion_batches
            SET status = 'completed',
                rows_read = :rows,
                rows_loaded = :rows,
                completed_at = NOW()
            WHERE batch_id = 4
        """),
        {"rows": len(df)}
    )

print("Data loaded successfully!")
print("Total rows loaded:", len(df))
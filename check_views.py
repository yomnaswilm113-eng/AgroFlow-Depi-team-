from sqlalchemy import create_engine, text
from dotenv import load_dotenv
import os

load_dotenv()

engine = create_engine(
    f"mysql+pymysql://{os.getenv('DB_USER')}:"
    f"{os.getenv('DB_PASSWORD')}@"
    f"{os.getenv('DB_HOST')}:"
    f"{os.getenv('DB_PORT')}/"
    f"{os.getenv('DB_NAME')}"
)

with engine.connect() as connection:
    irrigation = connection.execute(
        text("SELECT COUNT(*) FROM daily_irrigation_summary")
    ).scalar()

    weather = connection.execute(
        text("SELECT COUNT(*) FROM daily_weather_summary")
    ).scalar()

print("Irrigation daily records:", irrigation)
print("Weather daily records:", weather)
print("Analytics connection successful!")
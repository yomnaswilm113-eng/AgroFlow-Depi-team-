"""Optional MySQL connectivity integration test; skipped in CSV-only setups."""
import os

import pytest
from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL

load_dotenv()


def test_mysql_connection_if_configured():
    required = ["DB_HOST", "DB_NAME", "DB_USER", "DB_PASSWORD"]
    missing = [key for key in required if not os.getenv(key)]
    if missing:
        pytest.skip("Optional MySQL test: missing " + ", ".join(missing))
    url = URL.create(
        "mysql+pymysql",
        username=os.getenv("DB_USER"),
        password=os.getenv("DB_PASSWORD"),
        host=os.getenv("DB_HOST"),
        port=int(os.getenv("DB_PORT", "3306")),
        database=os.getenv("DB_NAME"),
    )
    engine = create_engine(url, pool_pre_ping=True)
    try:
        with engine.connect() as connection:
            database_name = connection.execute(text("SELECT DATABASE()")).scalar_one()
            assert database_name == os.getenv("DB_NAME")
    finally:
        engine.dispose()

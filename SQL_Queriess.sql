-- AgroFlow Project
-- SQL Queries
-- Database: agroflow_db

USE agroflow_db;

-- Query 1: Display all data sources
SELECT *
FROM data_sources;


-- Query 2: Display all ingestion batches
SELECT *
FROM ingestion_batches;


-- Query 3: Display irrigation readings
SELECT *
FROM irrigation_readings
ORDER BY recorded_at DESC
LIMIT 100;


-- Query 4: Display weather observations
SELECT *
FROM weather_observations
ORDER BY observed_at DESC
LIMIT 100;


-- Query 5: Display data sources with ingestion batches
SELECT
    ds.source_name,
    ib.batch_id,
    ib.started_at,
    ib.completed_at,
    ib.status,
    ib.rows_read,
    ib.rows_loaded
FROM data_sources ds
INNER JOIN ingestion_batches ib
    ON ds.source_id = ib.source_id;


-- Query 6: Display weather data with location names
SELECT
    w.weather_id,
    l.location_name,
    w.observed_at,
    w.temperature_2m,
    w.relative_humidity_2m,
    w.precipitation,
    w.wind_speed_10m
FROM weather_observations w
LEFT JOIN locations l
    ON w.location_id = l.location_id;


-- Query 7: Calculate daily irrigation statistics
SELECT
    DATE(recorded_at) AS reading_date,
    COUNT(*) AS total_readings,
    ROUND(AVG(temperature_c), 2) AS avg_temperature,
    ROUND(AVG(humidity_pct), 2) AS avg_humidity,
    SUM(pump_actual = 1) AS pump_on_count
FROM irrigation_readings
GROUP BY DATE(recorded_at)
ORDER BY reading_date;


-- Query 8: Calculate average weather conditions
SELECT
    location_id,
    COUNT(*) AS total_observations,
    ROUND(AVG(temperature_2m), 2) AS avg_temperature,
    ROUND(AVG(relative_humidity_2m), 2) AS avg_humidity,
    ROUND(AVG(precipitation), 2) AS avg_precipitation
FROM weather_observations
GROUP BY location_id;



-- Query 9: Count records from each data source
SELECT
    ds.source_id,
    ds.source_name,
    ds.source_type,

    (SELECT COUNT(*)
     FROM irrigation_readings ir
     WHERE ir.source_id = ds.source_id
    ) AS irrigation_records,

    (SELECT COUNT(*)
     FROM weather_observations wo
     WHERE wo.source_id = ds.source_id
    ) AS weather_records

FROM data_sources ds;


-- Query 10: Display ingestion batch statistics
SELECT
    status,
    COUNT(*) AS total_batches,
    SUM(rows_read) AS total_rows_read,
    SUM(rows_loaded) AS total_rows_loaded
FROM ingestion_batches
GROUP BY status;

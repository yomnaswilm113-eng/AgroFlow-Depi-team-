-- ============================================================
-- AgroFlow Project - SQL Queries
-- Database: agroflow_db
-- DBMS: MySQL 8.0.16+
-- Based on the team's AgroFlow_MySQL_schema.sql
-- Run this file after creating the schema and loading data.
-- ============================================================

USE agroflow_db;

-- Q1. Display all registered data sources.
SELECT
    source_id,
    source_name,
    file_name,
    source_type,
    source_description,
    created_at
FROM data_sources
ORDER BY source_id;

-- Q2. Count sources by type (irrigation / weather).
SELECT
    source_type,
    COUNT(*) AS number_of_sources
FROM data_sources
GROUP BY source_type
ORDER BY source_type;

-- Q3. Display all locations and their coordinates.
SELECT
    location_id,
    location_name,
    latitude,
    longitude
FROM locations
ORDER BY location_name;

-- Q4. Show ingestion batches with their source names.
SELECT
    b.batch_id,
    s.source_name,
    s.source_type,
    b.started_at,
    b.completed_at,
    b.status,
    b.rows_read,
    b.rows_loaded,
    b.error_message
FROM ingestion_batches AS b
INNER JOIN data_sources AS s
    ON s.source_id = b.source_id
ORDER BY b.started_at DESC;

-- Q5. Count ingestion batches by status.
SELECT
    status,
    COUNT(*) AS batch_count
FROM ingestion_batches
GROUP BY status
ORDER BY status;

-- Q6. Calculate the loading success rate for each source.
-- A batch is considered completed when status = 'completed'.
SELECT
    s.source_id,
    s.source_name,
    COUNT(b.batch_id) AS total_batches,
    SUM(CASE WHEN b.status = 'completed' THEN 1 ELSE 0 END) AS completed_batches,
    ROUND(
        100.0 * SUM(CASE WHEN b.status = 'completed' THEN 1 ELSE 0 END)
        / NULLIF(COUNT(b.batch_id), 0),
        2
    ) AS completed_batch_percentage
FROM data_sources AS s
LEFT JOIN ingestion_batches AS b
    ON b.source_id = s.source_id
GROUP BY s.source_id, s.source_name
ORDER BY s.source_name;

-- Q7. Show irrigation readings with their source and ingestion batch.
SELECT
    ir.irrigation_id,
    ds.source_name,
    ir.batch_id,
    ir.source_row_number,
    ir.recorded_at,
    ir.soil_resistance,
    ir.temperature_c,
    ir.humidity_pct,
    ir.rain_flag,
    ir.pump_actual,
    ir.pump_predicted,
    ir.predicted_confidence
FROM irrigation_readings AS ir
INNER JOIN data_sources AS ds
    ON ds.source_id = ir.source_id
LEFT JOIN ingestion_batches AS b
    ON b.batch_id = ir.batch_id
ORDER BY ir.recorded_at DESC
LIMIT 100;

-- Q8. Show weather observations with their source and location.
SELECT
    w.weather_id,
    ds.source_name,
    l.location_name,
    w.observed_at,
    w.temperature_2m,
    w.relative_humidity_2m,
    w.precipitation,
    w.et0_fao_evapotranspiration,
    w.shortwave_radiation,
    w.wind_speed_10m,
    w.soil_moisture_0_to_7cm,
    w.soil_moisture_7_to_28cm
FROM weather_observations AS w
INNER JOIN data_sources AS ds
    ON ds.source_id = w.source_id
LEFT JOIN locations AS l
    ON l.location_id = w.location_id
ORDER BY w.observed_at DESC
LIMIT 100;

-- Q9. Calculate irrigation statistics.
SELECT
    COUNT(*) AS total_irrigation_readings,
    ROUND(AVG(soil_resistance), 3) AS average_soil_resistance,
    ROUND(AVG(temperature_c), 2) AS average_temperature_c,
    ROUND(AVG(humidity_pct), 2) AS average_humidity_pct,
    SUM(CASE WHEN rain_flag = 1 THEN 1 ELSE 0 END) AS readings_with_rain,
    SUM(CASE WHEN pump_actual = 1 THEN 1 ELSE 0 END) AS actual_pump_on_count,
    SUM(CASE WHEN pump_predicted = 1 THEN 1 ELSE 0 END) AS predicted_pump_on_count,
    ROUND(AVG(predicted_confidence), 4) AS average_prediction_confidence
FROM irrigation_readings;

-- Q10. Compare actual pump decisions with predicted decisions.
-- NULL values are excluded from the comparison.
SELECT
    COUNT(*) AS comparable_readings,
    SUM(CASE WHEN pump_actual = pump_predicted THEN 1 ELSE 0 END) AS correct_predictions,
    SUM(CASE WHEN pump_actual <> pump_predicted THEN 1 ELSE 0 END) AS incorrect_predictions,
    ROUND(
        100.0 * SUM(CASE WHEN pump_actual = pump_predicted THEN 1 ELSE 0 END)
        / NULLIF(COUNT(*), 0),
        2
    ) AS prediction_accuracy_percentage
FROM irrigation_readings
WHERE pump_actual IS NOT NULL
  AND pump_predicted IS NOT NULL;

-- Q11. Calculate weather statistics for each location.
SELECT
    l.location_id,
    l.location_name,
    COUNT(w.weather_id) AS observation_count,
    ROUND(AVG(w.temperature_2m), 2) AS average_temperature_c,
    ROUND(AVG(w.relative_humidity_2m), 2) AS average_relative_humidity_pct,
    ROUND(SUM(w.precipitation), 3) AS total_precipitation,
    ROUND(AVG(w.wind_speed_10m), 2) AS average_wind_speed
FROM locations AS l
LEFT JOIN weather_observations AS w
    ON w.location_id = l.location_id
GROUP BY l.location_id, l.location_name
ORDER BY l.location_name;

-- Q12. Find weather observations with high relative humidity (>= 80%).
SELECT
    weather_id,
    location_id,
    observed_at,
    relative_humidity_2m,
    temperature_2m,
    precipitation
FROM weather_observations
WHERE relative_humidity_2m >= 80
ORDER BY relative_humidity_2m DESC, observed_at DESC;

-- Q13. Find irrigation readings where the pump was actually ON,
-- but the model predicted it should be OFF.
SELECT
    irrigation_id,
    recorded_at,
    soil_resistance,
    temperature_c,
    humidity_pct,
    pump_actual,
    pump_predicted,
    predicted_confidence
FROM irrigation_readings
WHERE pump_actual = 1
  AND pump_predicted = 0
ORDER BY recorded_at DESC;

-- Q14. Daily weather summary.
SELECT
    DATE(observed_at) AS observation_date,
    COUNT(*) AS observations,
    ROUND(AVG(temperature_2m), 2) AS average_temperature,
    ROUND(AVG(relative_humidity_2m), 2) AS average_humidity,
    ROUND(SUM(precipitation), 3) AS total_precipitation
FROM weather_observations
GROUP BY DATE(observed_at)
ORDER BY observation_date;

-- Q15. Daily irrigation summary.
SELECT
    DATE(recorded_at) AS reading_date,
    COUNT(*) AS readings,
    ROUND(AVG(soil_resistance), 3) AS average_soil_resistance,
    ROUND(AVG(temperature_c), 2) AS average_temperature,
    ROUND(AVG(humidity_pct), 2) AS average_humidity,
    SUM(CASE WHEN pump_actual = 1 THEN 1 ELSE 0 END) AS actual_pump_on_count
FROM irrigation_readings
GROUP BY DATE(recorded_at)
ORDER BY reading_date;

-- Q16. Find completed batches where the number of loaded rows
-- is lower than the number of rows read.
SELECT
    batch_id,
    source_id,
    rows_read,
    rows_loaded,
    status
FROM ingestion_batches
WHERE status = 'completed'
  AND rows_loaded < rows_read
ORDER BY started_at DESC;

-- Q17. Count irrigation and weather records by source.
SELECT
    ds.source_id,
    ds.source_name,
    ds.source_type,
    COALESCE(ir.irrigation_count, 0) AS irrigation_records,
    COALESCE(w.weather_count, 0) AS weather_records
FROM data_sources AS ds
LEFT JOIN (
    SELECT source_id, COUNT(*) AS irrigation_count
    FROM irrigation_readings
    GROUP BY source_id
) AS ir
    ON ir.source_id = ds.source_id
LEFT JOIN (
    SELECT source_id, COUNT(*) AS weather_count
    FROM weather_observations
    GROUP BY source_id
) AS w
    ON w.source_id = ds.source_id
ORDER BY ds.source_name;

-- Q18. Show the number of weather observations per ingestion batch.
SELECT
    b.batch_id,
    ds.source_name,
    b.status,
    COUNT(w.weather_id) AS weather_rows_stored
FROM ingestion_batches AS b
INNER JOIN data_sources AS ds
    ON ds.source_id = b.source_id
LEFT JOIN weather_observations AS w
    ON w.batch_id = b.batch_id
GROUP BY b.batch_id, ds.source_name, b.status
ORDER BY b.batch_id;

-- Q19. Show irrigation records with missing optional measurements.
SELECT
    irrigation_id,
    recorded_at,
    CASE WHEN soil_resistance IS NULL THEN 'Missing' ELSE 'Present' END AS soil_resistance_status,
    CASE WHEN temperature_c IS NULL THEN 'Missing' ELSE 'Present' END AS temperature_status,
    CASE WHEN humidity_pct IS NULL THEN 'Missing' ELSE 'Present' END AS humidity_status,
    CASE WHEN predicted_confidence IS NULL THEN 'Missing' ELSE 'Present' END AS confidence_status
FROM irrigation_readings
WHERE soil_resistance IS NULL
   OR temperature_c IS NULL
   OR humidity_pct IS NULL
   OR predicted_confidence IS NULL
ORDER BY recorded_at DESC;

-- Q20. Show weather records with missing optional measurements.
SELECT
    weather_id,
    observed_at,
    location_id,
    CASE WHEN temperature_2m IS NULL THEN 'Missing' ELSE 'Present' END AS temperature_status,
    CASE WHEN relative_humidity_2m IS NULL THEN 'Missing' ELSE 'Present' END AS humidity_status,
    CASE WHEN precipitation IS NULL THEN 'Missing' ELSE 'Present' END AS precipitation_status,
    CASE WHEN soil_moisture_0_to_7cm IS NULL THEN 'Missing' ELSE 'Present' END AS topsoil_moisture_status
FROM weather_observations
WHERE temperature_2m IS NULL
   OR relative_humidity_2m IS NULL
   OR precipitation IS NULL
   OR soil_moisture_0_to_7cm IS NULL
ORDER BY observed_at DESC;

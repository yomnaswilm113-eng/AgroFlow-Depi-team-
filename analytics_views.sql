CREATE OR REPLACE VIEW daily_irrigation_summary AS
SELECT
    DATE(recorded_at) AS reading_date,
    COUNT(*) AS total_readings,
    ROUND(AVG(temperature_c), 2) AS avg_temperature,
    ROUND(AVG(humidity_pct), 2) AS avg_humidity,
    ROUND(AVG(soil_resistance), 2) AS avg_soil_resistance,
    SUM(pump_actual) AS pump_on_count,
    SUM(rain_flag) AS rainy_readings
FROM irrigation_readings
GROUP BY DATE(recorded_at);


CREATE OR REPLACE VIEW daily_weather_summary AS
SELECT
    w.location_id,
    l.location_name,
    DATE(w.observed_at) AS reading_date,
    COUNT(*) AS total_readings,
    ROUND(AVG(w.temperature_2m), 2) AS avg_temperature,
    ROUND(AVG(w.relative_humidity_2m), 2) AS avg_humidity,
    ROUND(SUM(w.precipitation), 2) AS total_precipitation,
    ROUND(SUM(w.et0_fao_evapotranspiration), 2) AS total_et0_mm,
    ROUND(AVG(w.wind_speed_10m), 2) AS avg_wind_speed,
    ROUND(AVG(w.soil_moisture_0_to_7cm), 4) AS avg_soil_moisture
FROM weather_observations w
JOIN locations l
    ON w.location_id = l.location_id
GROUP BY
    w.location_id,
    l.location_name,
    DATE(w.observed_at);

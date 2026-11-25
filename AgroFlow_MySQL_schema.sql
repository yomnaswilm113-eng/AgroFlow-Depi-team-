-- AgroFlow database schema for MySQL 8.0.16+
-- Timestamps are stored as recorded; source timezone is not documented.

CREATE DATABASE IF NOT EXISTS agroflow_db
  CHARACTER SET utf8mb4
  COLLATE utf8mb4_unicode_ci;
USE agroflow_db;

CREATE TABLE IF NOT EXISTS data_sources (
    source_id BIGINT NOT NULL AUTO_INCREMENT,
    source_name VARCHAR(150) NOT NULL,
    file_name VARCHAR(255) NOT NULL,
    source_description TEXT,
    source_type VARCHAR(30) NOT NULL,
    created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (source_id),
    UNIQUE KEY uq_data_sources_name (source_name),
    CONSTRAINT chk_data_sources_type CHECK (source_type IN ('irrigation', 'weather'))
) ENGINE=InnoDB;

CREATE TABLE IF NOT EXISTS locations (
    location_id BIGINT NOT NULL AUTO_INCREMENT,
    location_name VARCHAR(100) NOT NULL,
    latitude DECIMAL(9,6) NULL,
    longitude DECIMAL(9,6) NULL,
    PRIMARY KEY (location_id),
    UNIQUE KEY uq_locations_name (location_name),
    CONSTRAINT chk_latitude CHECK (latitude IS NULL OR latitude BETWEEN -90 AND 90),
    CONSTRAINT chk_longitude CHECK (longitude IS NULL OR longitude BETWEEN -180 AND 180)
) ENGINE=InnoDB;

CREATE TABLE IF NOT EXISTS ingestion_batches (
    batch_id BIGINT NOT NULL AUTO_INCREMENT,
    source_id BIGINT NOT NULL,
    started_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
    completed_at DATETIME NULL,
    status VARCHAR(20) NOT NULL DEFAULT 'started',
    rows_read INT NOT NULL DEFAULT 0,
    rows_loaded INT NOT NULL DEFAULT 0,
    error_message TEXT NULL,
    PRIMARY KEY (batch_id),
    KEY idx_batches_source_id (source_id),
    CONSTRAINT fk_batches_source FOREIGN KEY (source_id)
        REFERENCES data_sources(source_id),
    CONSTRAINT chk_batch_status CHECK (status IN ('started', 'completed', 'failed')),
    CONSTRAINT chk_batch_rows_read CHECK (rows_read >= 0),
    CONSTRAINT chk_batch_rows_loaded CHECK (rows_loaded >= 0),
    CONSTRAINT chk_batch_times CHECK (completed_at IS NULL OR completed_at >= started_at)
) ENGINE=InnoDB;

CREATE TABLE IF NOT EXISTS irrigation_readings (
    irrigation_id BIGINT NOT NULL AUTO_INCREMENT,
    source_id BIGINT NOT NULL,
    batch_id BIGINT NULL,
    source_row_number INT NULL,
    recorded_at DATETIME NOT NULL,
    soil_resistance DECIMAL(12,4) NULL,
    temperature_c DECIMAL(8,3) NULL,
    humidity_pct DECIMAL(6,3) NULL,
    rain_flag TINYINT NULL,
    pump_actual TINYINT NULL,
    pump_predicted TINYINT NULL,
    predicted_confidence DECIMAL(6,5) NULL,
    PRIMARY KEY (irrigation_id),
    UNIQUE KEY uq_irrigation_source_row (batch_id, source_row_number),
    KEY idx_irrigation_recorded_at (recorded_at),
    KEY idx_irrigation_source_id (source_id),
    CONSTRAINT fk_irrigation_source FOREIGN KEY (source_id)
        REFERENCES data_sources(source_id),
    CONSTRAINT fk_irrigation_batch FOREIGN KEY (batch_id)
        REFERENCES ingestion_batches(batch_id),
    CONSTRAINT chk_irrigation_humidity CHECK (humidity_pct IS NULL OR humidity_pct BETWEEN 0 AND 100),
    CONSTRAINT chk_irrigation_rain CHECK (rain_flag IS NULL OR rain_flag IN (0,1)),
    CONSTRAINT chk_pump_actual CHECK (pump_actual IS NULL OR pump_actual IN (0,1)),
    CONSTRAINT chk_pump_predicted CHECK (pump_predicted IS NULL OR pump_predicted IN (0,1)),
    CONSTRAINT chk_predicted_confidence CHECK (predicted_confidence IS NULL OR predicted_confidence BETWEEN 0 AND 1)
) ENGINE=InnoDB;

CREATE TABLE IF NOT EXISTS weather_observations (
    weather_id BIGINT NOT NULL AUTO_INCREMENT,
    source_id BIGINT NOT NULL,
    batch_id BIGINT NULL,
    source_row_number INT NULL,
    location_id BIGINT NULL,
    observed_at DATETIME NOT NULL,
    temperature_2m DECIMAL(8,3) NULL,
    relative_humidity_2m DECIMAL(6,3) NULL,
    precipitation DECIMAL(12,4) NULL,
    et0_fao_evapotranspiration DECIMAL(12,4) NULL,
    shortwave_radiation DECIMAL(12,4) NULL,
    wind_speed_10m DECIMAL(10,3) NULL,
    soil_moisture_0_to_7cm DECIMAL(8,5) NULL,
    soil_moisture_7_to_28cm DECIMAL(8,5) NULL,
    soil_temperature_0_to_7cm DECIMAL(8,3) NULL,
    soil_temperature_7_to_28cm DECIMAL(8,3) NULL,
    PRIMARY KEY (weather_id),
    UNIQUE KEY uq_weather_source_row (batch_id, source_row_number),
    KEY idx_weather_observed_at (observed_at),
    KEY idx_weather_location_time (location_id, observed_at),
    KEY idx_weather_source_id (source_id),
    CONSTRAINT fk_weather_source FOREIGN KEY (source_id)
        REFERENCES data_sources(source_id),
    CONSTRAINT fk_weather_batch FOREIGN KEY (batch_id)
        REFERENCES ingestion_batches(batch_id),
    CONSTRAINT fk_weather_location FOREIGN KEY (location_id)
        REFERENCES locations(location_id),
    CONSTRAINT chk_weather_humidity CHECK (relative_humidity_2m IS NULL OR relative_humidity_2m BETWEEN 0 AND 100)
) ENGINE=InnoDB;

-- Verify table creation:
SHOW TABLES;

-- ============================================================
-- AgroFlow Project - Database Testing & Integrity Checks
-- Database: agroflow_db
-- DBMS: MySQL 8.0.16+
-- Non-destructive checks: these statements read data/metadata only.
-- Run after creating the schema and loading data.
-- A result of 0 in an issue_count query means no issue was found.
-- ============================================================

USE agroflow_db;

-- TEST 1. Confirm that the five expected tables exist.
SELECT
    expected.table_name,
    CASE
        WHEN actual.table_name IS NULL THEN 'MISSING'
        ELSE 'EXISTS'
    END AS table_status
FROM (
    SELECT 'data_sources' AS table_name
    UNION ALL SELECT 'locations'
    UNION ALL SELECT 'ingestion_batches'
    UNION ALL SELECT 'irrigation_readings'
    UNION ALL SELECT 'weather_observations'
) AS expected
LEFT JOIN information_schema.tables AS actual
    ON actual.table_schema = DATABASE()
   AND actual.table_name = expected.table_name
ORDER BY expected.table_name;

-- TEST 2. Inspect declared primary-key and foreign-key constraints.
SELECT
    tc.table_name,
    tc.constraint_name,
    tc.constraint_type
FROM information_schema.table_constraints AS tc
WHERE tc.constraint_schema = DATABASE()
  AND tc.constraint_type IN ('PRIMARY KEY', 'FOREIGN KEY')
ORDER BY tc.table_name, tc.constraint_type, tc.constraint_name;

-- TEST 3. Inspect foreign-key mappings (child column -> parent column).
SELECT
    kcu.table_name AS child_table,
    kcu.column_name AS child_column,
    kcu.constraint_name,
    kcu.referenced_table_name AS parent_table,
    kcu.referenced_column_name AS parent_column
FROM information_schema.key_column_usage AS kcu
WHERE kcu.constraint_schema = DATABASE()
  AND kcu.referenced_table_name IS NOT NULL
ORDER BY kcu.table_name, kcu.constraint_name;

-- TEST 4. Check duplicate source names (expected issue_count = 0).
SELECT
    COUNT(*) AS duplicate_source_name_groups
FROM (
    SELECT source_name
    FROM data_sources
    GROUP BY source_name
    HAVING COUNT(*) > 1
) AS duplicates_found;

-- TEST 5. Check duplicate location names (expected issue_count = 0).
SELECT
    COUNT(*) AS duplicate_location_name_groups
FROM (
    SELECT location_name
    FROM locations
    GROUP BY location_name
    HAVING COUNT(*) > 1
) AS duplicates_found;

-- TEST 6. Check orphan ingestion batches (expected issue_count = 0).
SELECT COUNT(*) AS orphan_batches
FROM ingestion_batches AS b
LEFT JOIN data_sources AS s
    ON s.source_id = b.source_id
WHERE s.source_id IS NULL;

-- TEST 7. Check orphan irrigation source references (expected issue_count = 0).
SELECT COUNT(*) AS orphan_irrigation_sources
FROM irrigation_readings AS ir
LEFT JOIN data_sources AS s
    ON s.source_id = ir.source_id
WHERE s.source_id IS NULL;

-- TEST 8. Check orphan irrigation batch references (expected issue_count = 0).
-- NULL batch_id is allowed by the schema and is not an orphan.
SELECT COUNT(*) AS orphan_irrigation_batches
FROM irrigation_readings AS ir
LEFT JOIN ingestion_batches AS b
    ON b.batch_id = ir.batch_id
WHERE ir.batch_id IS NOT NULL
  AND b.batch_id IS NULL;

-- TEST 9. Check orphan weather source references (expected issue_count = 0).
SELECT COUNT(*) AS orphan_weather_sources
FROM weather_observations AS w
LEFT JOIN data_sources AS s
    ON s.source_id = w.source_id
WHERE s.source_id IS NULL;

-- TEST 10. Check orphan weather batch references (expected issue_count = 0).
SELECT COUNT(*) AS orphan_weather_batches
FROM weather_observations AS w
LEFT JOIN ingestion_batches AS b
    ON b.batch_id = w.batch_id
WHERE w.batch_id IS NOT NULL
  AND b.batch_id IS NULL;

-- TEST 11. Check orphan weather location references (expected issue_count = 0).
-- NULL location_id is allowed by the schema.
SELECT COUNT(*) AS orphan_weather_locations
FROM weather_observations AS w
LEFT JOIN locations AS l
    ON l.location_id = w.location_id
WHERE w.location_id IS NOT NULL
  AND l.location_id IS NULL;

-- TEST 12. Check invalid latitude values (expected issue_count = 0).
SELECT COUNT(*) AS invalid_latitudes
FROM locations
WHERE latitude IS NOT NULL
  AND (latitude < -90 OR latitude > 90);

-- TEST 13. Check invalid longitude values (expected issue_count = 0).
SELECT COUNT(*) AS invalid_longitudes
FROM locations
WHERE longitude IS NOT NULL
  AND (longitude < -180 OR longitude > 180);

-- TEST 14. Check invalid source types (expected issue_count = 0).
SELECT COUNT(*) AS invalid_source_types
FROM data_sources
WHERE source_type NOT IN ('irrigation', 'weather');

-- TEST 15. Check invalid ingestion statuses (expected issue_count = 0).
SELECT COUNT(*) AS invalid_batch_statuses
FROM ingestion_batches
WHERE status NOT IN ('started', 'completed', 'failed');

-- TEST 16. Check negative batch row counters (expected issue_count = 0).
SELECT COUNT(*) AS batches_with_negative_row_counts
FROM ingestion_batches
WHERE rows_read < 0 OR rows_loaded < 0;

-- TEST 17. Check batches where completed_at is earlier than started_at
-- (expected issue_count = 0).
SELECT COUNT(*) AS batches_with_invalid_times
FROM ingestion_batches
WHERE completed_at IS NOT NULL
  AND completed_at < started_at;

-- TEST 18. Check invalid irrigation humidity (expected issue_count = 0).
SELECT COUNT(*) AS invalid_irrigation_humidity
FROM irrigation_readings
WHERE humidity_pct IS NOT NULL
  AND (humidity_pct < 0 OR humidity_pct > 100);

-- TEST 19. Check invalid binary flags (expected issue_count = 0).
SELECT COUNT(*) AS invalid_irrigation_flags
FROM irrigation_readings
WHERE (rain_flag IS NOT NULL AND rain_flag NOT IN (0, 1))
   OR (pump_actual IS NOT NULL AND pump_actual NOT IN (0, 1))
   OR (pump_predicted IS NOT NULL AND pump_predicted NOT IN (0, 1));

-- TEST 20. Check invalid prediction confidence (expected issue_count = 0).
SELECT COUNT(*) AS invalid_prediction_confidence
FROM irrigation_readings
WHERE predicted_confidence IS NOT NULL
  AND (predicted_confidence < 0 OR predicted_confidence > 1);

-- TEST 21. Check invalid weather humidity (expected issue_count = 0).
SELECT COUNT(*) AS invalid_weather_humidity
FROM weather_observations
WHERE relative_humidity_2m IS NOT NULL
  AND (relative_humidity_2m < 0 OR relative_humidity_2m > 100);

-- TEST 22. Check that each irrigation reading references an irrigation source.
-- This is a cross-table business rule; the FK alone does not enforce source_type.
SELECT COUNT(*) AS irrigation_rows_with_wrong_source_type
FROM irrigation_readings AS ir
INNER JOIN data_sources AS s
    ON s.source_id = ir.source_id
WHERE s.source_type <> 'irrigation';

-- TEST 23. Check that each weather observation references a weather source.
SELECT COUNT(*) AS weather_rows_with_wrong_source_type
FROM weather_observations AS w
INNER JOIN data_sources AS s
    ON s.source_id = w.source_id
WHERE s.source_type <> 'weather';

-- TEST 24. Check that each ingestion batch has non-negative and sensible
-- loaded/read counts. This flags loaded > read as a potential issue.
SELECT COUNT(*) AS batches_where_loaded_exceeds_read
FROM ingestion_batches
WHERE rows_loaded > rows_read;

-- TEST 25. Check duplicate (batch_id, source_row_number) pairs.
-- The schema has a UNIQUE key for these columns. Note: MySQL UNIQUE indexes
-- allow multiple rows containing NULL in an indexed column.
SELECT COUNT(*) AS duplicate_irrigation_batch_row_groups
FROM (
    SELECT batch_id, source_row_number
    FROM irrigation_readings
    WHERE batch_id IS NOT NULL
      AND source_row_number IS NOT NULL
    GROUP BY batch_id, source_row_number
    HAVING COUNT(*) > 1
) AS duplicates_found;

SELECT COUNT(*) AS duplicate_weather_batch_row_groups
FROM (
    SELECT batch_id, source_row_number
    FROM weather_observations
    WHERE batch_id IS NOT NULL
      AND source_row_number IS NOT NULL
    GROUP BY batch_id, source_row_number
    HAVING COUNT(*) > 1
) AS duplicates_found;

-- TEST 26. Check negative source row numbers (expected issue_count = 0
-- if row numbering starts at 1).
SELECT COUNT(*) AS invalid_irrigation_source_row_numbers
FROM irrigation_readings
WHERE source_row_number IS NOT NULL
  AND source_row_number < 1;

SELECT COUNT(*) AS invalid_weather_source_row_numbers
FROM weather_observations
WHERE source_row_number IS NOT NULL
  AND source_row_number < 1;

-- TEST 27. Check whether all required source and timestamp fields are populated.
-- These columns are NOT NULL in the schema; the counts should be zero.
SELECT
    (SELECT COUNT(*) FROM data_sources
     WHERE source_name IS NULL OR file_name IS NULL OR source_type IS NULL)
        AS invalid_data_source_required_fields,
    (SELECT COUNT(*) FROM ingestion_batches
     WHERE source_id IS NULL OR started_at IS NULL OR status IS NULL)
        AS invalid_batch_required_fields,
    (SELECT COUNT(*) FROM irrigation_readings
     WHERE source_id IS NULL OR recorded_at IS NULL)
        AS invalid_irrigation_required_fields,
    (SELECT COUNT(*) FROM weather_observations
     WHERE source_id IS NULL OR observed_at IS NULL)
        AS invalid_weather_required_fields;

-- TEST 28. Summary counts for all five tables.
SELECT 'data_sources' AS table_name, COUNT(*) AS total_rows FROM data_sources
UNION ALL
SELECT 'locations', COUNT(*) FROM locations
UNION ALL
SELECT 'ingestion_batches', COUNT(*) FROM ingestion_batches
UNION ALL
SELECT 'irrigation_readings', COUNT(*) FROM irrigation_readings
UNION ALL
SELECT 'weather_observations', COUNT(*) FROM weather_observations;

-- TEST 29. Check whether any FK constraints are reported by MySQL as
-- not enforced (expected: no rows returned).
SELECT
    rc.constraint_name,
    rc.table_name,
    rc.referenced_table_name,
    rc.update_rule,
    rc.delete_rule
FROM information_schema.referential_constraints AS rc
WHERE rc.constraint_schema = DATABASE()
ORDER BY rc.table_name, rc.constraint_name;

-- TEST 30. Review the storage engine. InnoDB is expected for FK support.
SELECT
    table_name,
    engine
FROM information_schema.tables
WHERE table_schema = DATABASE()
  AND table_type = 'BASE TABLE'
ORDER BY table_name;

-- END OF TEST SCRIPT.
-- Important:
-- A query returning 0 issues means no matching problem was found in the
-- current data. It does not prove that every business rule is satisfied.
-- The CHECK constraints in the supplied schema require MySQL 8.0.16+.

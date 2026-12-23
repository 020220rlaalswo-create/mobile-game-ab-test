-- 01_clean.sql : raw -> analysis-ready users
-- raw_users / raw_sessions / raw_purchases are registered by src/02_analysis.py

-- 1) one row per user_id; prefer nonmissing country, then deterministic tie-breaks
CREATE OR REPLACE TABLE users_dedup AS
SELECT
    user_id,
    CAST(install_date AS DATE) AS install_date,
    variant,
    platform,
    channel,
    COALESCE(country, 'Unknown') AS country
FROM raw_users
QUALIFY ROW_NUMBER() OVER (
    PARTITION BY user_id
    ORDER BY
        CASE WHEN country IS NOT NULL THEN 0 ELSE 1 END,
        CAST(install_date AS DATE),
        variant,
        platform,
        channel,
        country
) = 1;

-- 2) bot-like accounts: average rounds per active day far above any human range
--    (threshold chosen after inspecting the distribution, see README "Data quality")
CREATE OR REPLACE TABLE bot_users AS
SELECT user_id
FROM raw_sessions
GROUP BY user_id
HAVING AVG(rounds) > 150;

CREATE OR REPLACE TABLE users_final AS
SELECT * FROM users_dedup
WHERE user_id NOT IN (SELECT user_id FROM bot_users);

-- 3) Sensitivity analysis: include all randomized users
-- Keep users_final unchanged for the existing filtered analysis.
CREATE OR REPLACE TABLE users_all AS
SELECT *
FROM users_dedup;


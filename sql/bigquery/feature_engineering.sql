-- BigQuery / DuckDB-Compatible Analytical Feature Engineering
-- Computes rolling KPI baselines, lag variables, EWMA-style decay averages, and robust MAD Z-scores.

WITH ordered AS (
    SELECT
        window_start_epoch,
        device_id,
        device_role,
        site_id,
        avg_latency_ms,
        avg_packet_loss_pct,
        sum_interface_errors,
        avg_cpu_pct,
        avg_utilization_pct,
        fault_flag,
        LAG(avg_latency_ms, 1) OVER (PARTITION BY device_id ORDER BY window_start_epoch) AS prev_latency_ms,
        LAG(avg_packet_loss_pct, 1) OVER (PARTITION BY device_id ORDER BY window_start_epoch) AS prev_packet_loss_pct,
        AVG(avg_latency_ms) OVER (
            PARTITION BY device_id ORDER BY window_start_epoch
            ROWS BETWEEN 12 PRECEDING AND 1 PRECEDING
        ) AS roll_12_latency_mean,
        STDDEV_POP(avg_latency_ms) OVER (
            PARTITION BY device_id ORDER BY window_start_epoch
            ROWS BETWEEN 12 PRECEDING AND 1 PRECEDING
        ) AS roll_12_latency_std,
        AVG(avg_packet_loss_pct) OVER (
            PARTITION BY device_id ORDER BY window_start_epoch
            ROWS BETWEEN 12 PRECEDING AND 1 PRECEDING
        ) AS roll_12_loss_mean,
        MEDIAN(avg_latency_ms) OVER (
            PARTITION BY device_id ORDER BY window_start_epoch
            ROWS BETWEEN 24 PRECEDING AND 1 PRECEDING
        ) AS roll_24_latency_median
    FROM telemetry_windowed
),
ewma_and_deviations AS (
    SELECT
        *,
        -- Causal weighted average over recent lags approximating EWMA baseline
        0.5 * avg_latency_ms
        + 0.3 * COALESCE(prev_latency_ms, avg_latency_ms)
        + 0.2 * COALESCE(roll_12_latency_mean, avg_latency_ms) AS ewma_latency_ms,
        ABS(avg_latency_ms - COALESCE(roll_24_latency_median, avg_latency_ms)) AS abs_dev_latency
    FROM ordered
),
mad_stats AS (
    SELECT
        *,
        MEDIAN(abs_dev_latency) OVER (
            PARTITION BY device_id ORDER BY window_start_epoch
            ROWS BETWEEN 24 PRECEDING AND 1 PRECEDING
        ) AS mad_latency
    FROM ewma_and_deviations
)
SELECT
    window_start_epoch,
    device_id,
    device_role,
    site_id,
    avg_latency_ms,
    avg_packet_loss_pct,
    sum_interface_errors,
    avg_cpu_pct,
    avg_utilization_pct,
    COALESCE(prev_latency_ms, avg_latency_ms) AS lag1_latency_ms,
    COALESCE(prev_packet_loss_pct, avg_packet_loss_pct) AS lag1_packet_loss_pct,
    COALESCE(roll_12_latency_mean, avg_latency_ms) AS roll_12_latency_mean,
    COALESCE(roll_12_loss_mean, avg_packet_loss_pct) AS roll_12_loss_mean,
    ewma_latency_ms,
    -- Robust modified Z-score: 0.6745 * (x - median) / MAD
    CASE
        WHEN COALESCE(mad_latency, 0.0) > 1e-4
        THEN 0.6745 * (avg_latency_ms - COALESCE(roll_24_latency_median, avg_latency_ms)) / mad_latency
        ELSE (avg_latency_ms - COALESCE(roll_12_latency_mean, avg_latency_ms)) / GREATEST(COALESCE(roll_12_latency_std, 1.0), 1.0)
    END AS robust_z_latency,
    fault_flag
FROM mad_stats
ORDER BY device_id, window_start_epoch;

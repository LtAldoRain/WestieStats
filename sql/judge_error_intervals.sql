-- Confidence intervals for judges' distances from the result, in BigQuery.
-- The same methods as judge_intervals.py (which the app uses), for running in the BigQuery console.
-- Distances are percents of the round, from the judge_marks_pct view; only placed entries count.
-- Swap judge_marks_pct for judge_marks to work in places/points.
--
-- 1. Per judge: t, cluster-robust t, order-statistic median, Wilks bound (approximations of the t and
--    binomial quantiles, checked against the exact ones), plus the descriptive stats.
-- 2. Per judge: a round-level Poisson bootstrap of the mean (Chamandy et al. 2012; Hanley & MacGibbon 2006):
--    each replicate gives every round a Poisson(1) weight instead of resampling, which needs no joins on
--    resampled rows and runs in one pass.

DECLARE scoring_type STRING DEFAULT 'RP';
DECLARE reps INT64 DEFAULT 1000;

CREATE TEMP TABLE marks AS
SELECT m.judge_id, m.full_code, m.distance
FROM `event-results-prod.wcs_results.judge_marks_pct` m
JOIN `event-results-prod.wcs_results.dancer_rp` d USING (full_code, entry_no)
WHERE m.scoring = scoring_type AND d.placement IS NOT NULL AND m.distance IS NOT NULL;

-- ------------------------------------------------------------------ 1. closed-form intervals
WITH z AS (   -- two-sided normal quantiles; one-sided ones for the Wilks bound
  SELECT level, z2, z1 FROM UNNEST([
    STRUCT(0.90 AS level, 1.6449 AS z2, 1.2816 AS z1),
    STRUCT(0.95, 1.9600, 1.6449),
    STRUCT(0.99, 2.5758, 2.3263)]) ),
per_round AS (
  SELECT judge_id, full_code, SUM(distance) AS total, COUNT(*) AS n FROM marks GROUP BY 1, 2 ),
per_judge AS (
  SELECT judge_id, COUNT(*) AS marks, AVG(distance) AS mean, STDDEV_SAMP(distance) AS sd,
         COUNTIF(distance = 0) / COUNT(*) AS exact,
         APPROX_QUANTILES(distance, 100) AS q,           -- q[OFFSET(50)] = median, q[OFFSET(90)] = P90
         ARRAY_AGG(distance ORDER BY distance) AS sorted  -- for order statistics
  FROM marks GROUP BY judge_id ),
robust AS (   -- cluster-robust standard error: each round's total residual from the judge's mean
  SELECT r.judge_id, COUNT(*) AS rounds,
         SQRT(COUNT(*) / (COUNT(*) - 1) * SUM(POW(r.total - j.mean * r.n, 2))) / SUM(r.n) AS se_cluster
  FROM per_round r JOIN per_judge j USING (judge_id) GROUP BY r.judge_id HAVING COUNT(*) > 1 ),
t AS (        -- two-sided t quantile on rounds - 1 df from the normal one (Cornish-Fisher, Abramowitz &
              -- Stegun 26.7.5): within 0.01 of the exact value from 5 rounds up, a little narrow below that
  SELECT rb.judge_id, z.level,
         z.z2 + (POW(z.z2, 3) + z.z2) / (4 * v) + (5 * POW(z.z2, 5) + 16 * POW(z.z2, 3) + 3 * z.z2) / (96 * v * v)
         + (3 * POW(z.z2, 7) + 19 * POW(z.z2, 5) + 17 * POW(z.z2, 3) - 15 * z.z2) / (384 * v * v * v) AS tq
  FROM robust rb CROSS JOIN z, UNNEST([rb.rounds - 1]) AS v )
SELECT jn.name AS judge, j.marks, rb.rounds, z.level,
       ROUND(j.mean, 2) AS mean, ROUND(j.q[OFFSET(50)], 2) AS median, ROUND(j.q[OFFSET(90)], 2) AS p90,
       ROUND(100 * j.exact, 1) AS pct_exact,
       -- t-interval (normal approximation: z instead of t, fine past ~30 marks). Baseline only.
       ROUND(j.mean - z.z2 * j.sd / SQRT(j.marks), 2) AS t_low,
       ROUND(j.mean + z.z2 * j.sd / SQRT(j.marks), 2) AS t_high,
       -- cluster-robust: rounds, not marks, are the independent units, with t on rounds - 1 df as in
       -- judge_intervals.py (BigQuery has no t quantile, so tq approximates it; see the t CTE)
       ROUND(j.mean - t.tq * rb.se_cluster, 2) AS cluster_low,
       ROUND(j.mean + t.tq * rb.se_cluster, 2) AS cluster_high,
       -- median from order statistics: ranks n/2 -/+ z*sqrt(n)/2 (normal approximation to Binomial(n, 0.5))
       j.sorted[SAFE_OFFSET(GREATEST(CAST(FLOOR(j.marks / 2 - z.z2 * SQRT(j.marks) / 2) AS INT64), 1) - 1)]
         AS median_low,
       j.sorted[SAFE_OFFSET(LEAST(CAST(CEIL(j.marks / 2 + z.z2 * SQRT(j.marks) / 2) AS INT64) + 1, j.marks) - 1)]
         AS median_high,
       -- Wilks: k-th smallest mark, k - 1 = the level quantile of Binomial(n, 0.9). Cornish-Fisher with the
       -- binomial's skew (0.1 - 0.9) / sd and a continuity correction: k - 1 = ceil(0.9n + sd*(z1 + (z1^2 - 1)
       -- * -0.8 / (6 sd)) - 0.5). Matches the exact rank for 98%+ of n from 29 to 3000; otherwise one rank
       -- higher (a slightly safer bound). NULL if k > n.
       j.sorted[SAFE_OFFSET(CAST(CEIL(j.marks * 0.9 + z.z1 * SQRT(j.marks * 0.09) - 0.8 * (z.z1 * z.z1 - 1) / 6
                                      - 0.5) AS INT64))] AS wilks_p90_upper
FROM per_judge j
JOIN robust rb USING (judge_id)
JOIN `event-results-prod.wcs_results.judges` jn USING (judge_id)
CROSS JOIN z
JOIN t USING (judge_id, level)
WHERE NOT STARTS_WITH(jn.name, 'JUDGE ')
ORDER BY judge, level;

-- ------------------------------------------------------------------ 2. Poisson bootstrap of each judge's mean
-- Poisson(1) weights by inverse CDF: P(0)=.3679, P(<=1)=.7358, P(<=2)=.9197, P(<=3)=.9810, P(<=4)=.9963,
-- P(<=5)=.9994, P(<=6)=.9999. One weight per replicate per round, shared by the judge's marks in it.
WITH per_round AS (
  SELECT judge_id, full_code, SUM(distance) AS total, COUNT(*) AS n FROM marks GROUP BY 1, 2 ),
draws AS (   -- RAND() in its own column, so every row (round x replicate) gets its own draw
  SELECT r.judge_id, rep, r.total, r.n, RAND() AS u
  FROM per_round r CROSS JOIN UNNEST(GENERATE_ARRAY(1, reps)) AS rep ),
weighted AS (
  SELECT judge_id, rep, total, n,
         CASE WHEN u < 0.3679 THEN 0 WHEN u < 0.7358 THEN 1 WHEN u < 0.9197 THEN 2 WHEN u < 0.9810 THEN 3
              WHEN u < 0.9963 THEN 4 WHEN u < 0.9994 THEN 5 WHEN u < 0.9999 THEN 6 ELSE 7 END AS w
  FROM draws ),
replicates AS (
  SELECT judge_id, rep, SAFE_DIVIDE(SUM(w * total), SUM(w * n)) AS mean
  FROM weighted GROUP BY judge_id, rep HAVING SUM(w * n) > 0 ),
boot AS (
  SELECT judge_id, APPROX_QUANTILES(mean, 1000) AS qs FROM replicates GROUP BY judge_id )
SELECT jn.name AS judge,
       ROUND(qs[OFFSET(50)], 2)  AS boot90_low, ROUND(qs[OFFSET(950)], 2) AS boot90_high,
       ROUND(qs[OFFSET(25)], 2)  AS boot95_low, ROUND(qs[OFFSET(975)], 2) AS boot95_high,
       ROUND(qs[OFFSET(5)], 2)   AS boot99_low, ROUND(qs[OFFSET(995)], 2) AS boot99_high
FROM boot JOIN `event-results-prod.wcs_results.judges` jn USING (judge_id)
WHERE NOT STARTS_WITH(jn.name, 'JUDGE ')
ORDER BY judge;

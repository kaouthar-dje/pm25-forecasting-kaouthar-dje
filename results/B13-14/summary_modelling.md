# prophet_pm25 (G13) - modelling summary

Run: 2026-12-24 22:16 | AMD64 Family 25 Model 68 Stepping 1, AuthenticAMD; 16 CPU | candidate regressors: 28, kept per fold: 5 | weekly seasonality: False

Regressors kept on the final fit: pm25_lag1;pm25_roll7_mean;NO2_lag1;NO2_lag2;pressure_mb_lag1

Number of regressors (section 3b): k=0 RMSE 6.875; k=5 RMSE 5.660; k=10 RMSE 5.668; k=20 RMSE 5.676; k=all RMSE 5.741
Selected config: changepoint_prior_scale=0.001; seasonality_prior_scale=0.01; seasonality_mode=multiplicative (search: random (budget >= grid size -> exhaustive), 40 configs, 905 s)
Robustness: rank 1: stable (max |dRMSE| = 0.6%); rank 2: stable (max |dRMSE| = 4.5%); rank 3: stable (max |dRMSE| = 4.6%)

## CV RMSE (mean ± std [95% bootstrap CI over 5 folds])
- prophet_pm25 / temporal: 7.11 ± 3.40 [5.34, 10.17] | MAE 4.02 | R² 0.170
- persistence_baseline / temporal: 7.36 ± 3.92 [5.36, 10.87] | MAE 3.58 | R² 0.141
- prophet_pm25 / spatial: 6.75 ± 1.77 [5.42, 8.12] | MAE 3.51 | R² 0.296
- persistence_baseline / spatial: 7.48 ± 2.18 [5.82, 9.14] | MAE 3.54 | R² 0.144
- prophet_pm25 / random_diagnostic: 6.87 ± 1.66 [5.77, 8.24] | MAE 3.49 | R² 0.266
- persistence_baseline / random_diagnostic: 7.59 ± 1.65 [6.36, 8.91] | MAE 3.54 | R² 0.066

Spatial CV without past PM2.5: RMSE 7.82
Test rows with yesterday's PM2.5 (3320 of 4798): Prophet RMSE 6.48, persistence 4.36

Optimism gaps: random - temporal = -0.24; random - spatial = 0.12 µg/m³
Training-size plateau: 0.25

## Final test (future period, refit on all development data)
- Prophet: RMSE 6.61 | MAE 4.83 | R² -0.328 | MAPE 90.2%
- Persistence: RMSE 4.88 | MAE 3.14 | R² 0.277
- Errors by PM2.5 level:
               n   bias   rmse
pm25_level                    
<10         3290   3.31   5.28
10-25       1427  -4.89   7.04
25-50         78 -21.04  21.98
>50            3 -56.76  57.13

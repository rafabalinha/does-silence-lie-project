# Single-feature vs all-features missingness

Percentage points. single_feature: rate = share of LIMIT_BAL; all_features: rate = share of all cells of the 22 predictors. Cells share references and one test set: counts are not independent confirmations.

## 1. Range of mean paired changes over the full grid

| contrast | metric | single_feature range | single_feature >0 | single_feature mean<SD | all_features range | all_features >0 | all_features mean<SD |
| --- | --- | --- | --- | --- | --- | --- | --- |
| vs_baseline | ba | -0.10 to +0.36 | 21/27 | 25/27 | -0.36 to +0.54 | 23/27 | 25/27 |
| vs_baseline | abs_eod | -0.19 to +0.69 | 19/27 | 27/27 | -0.18 to +0.78 | 22/27 | 27/27 |
| vs_baseline | abs_fprd | -0.28 to +0.32 | 9/27 | 26/27 | -0.33 to +0.28 | 8/27 | 27/27 |
| vs_baseline | eod | -0.85 to +0.79 | 17/27 | 27/27 | -0.95 to +1.26 | 17/27 | 27/27 |
| vs_baseline | fprd | -0.28 to +0.32 | 9/27 | 26/27 | -0.33 to +0.28 | 8/27 | 27/27 |
| vs_baseline | tpr_A | -0.37 to +0.78 | 14/27 | 27/27 | -1.12 to +1.18 | 20/27 | 25/27 |
| vs_baseline | tpr_B | -0.28 to +0.66 | 22/27 | 27/27 | -1.36 to +1.30 | 21/27 | 27/27 |
| vs_baseline | fpr_A | -0.11 to +0.10 | 15/27 | 27/27 | -0.48 to +0.26 | 11/27 | 22/27 |
| vs_baseline | fpr_B | -0.22 to +0.22 | 9/27 | 27/27 | -0.67 to +0.23 | 6/27 | 24/27 |
| vs_baseline | abs_spd | -0.26 to +0.33 | 13/27 | 27/27 | -0.31 to +0.22 | 13/27 | 27/27 |
| vs_baseline | eoddsd | -0.22 to +0.26 | 16/27 | 27/27 | -0.34 to +0.40 | 15/27 | 27/27 |
| vs_equal | ba | -0.20 to +0.25 | 10/18 | 17/18 | -0.05 to +0.85 | 17/18 | 15/18 |
| vs_equal | abs_eod | -0.52 to +0.35 | 12/18 | 18/18 | -0.68 to +0.58 | 9/18 | 18/18 |
| vs_equal | abs_fprd | -0.45 to +0.33 | 8/18 | 15/18 | -0.42 to +0.21 | 5/18 | 18/18 |
| vs_equal | eod | -0.65 to +0.78 | 11/18 | 18/18 | -0.26 to +1.47 | 16/18 | 16/18 |
| vs_equal | fprd | -0.45 to +0.33 | 8/18 | 15/18 | -0.42 to +0.21 | 5/18 | 18/18 |
| vs_equal | tpr_A | -0.52 to +0.48 | 8/18 | 18/18 | -0.28 to +1.90 | 17/18 | 13/18 |
| vs_equal | tpr_B | -0.59 to +0.87 | 12/18 | 18/18 | +0.10 to +2.33 | 18/18 | 15/18 |
| vs_equal | fpr_A | -0.09 to +0.19 | 9/18 | 18/18 | +0.17 to +0.74 | 18/18 | 11/18 |
| vs_equal | fpr_B | -0.26 to +0.27 | 6/18 | 17/18 | -0.01 to +0.84 | 17/18 | 17/18 |
| vs_equal | abs_spd | -0.36 to +0.23 | 10/18 | 16/18 | -0.13 to +0.34 | 11/18 | 18/18 |
| vs_equal | eoddsd | -0.35 to +0.39 | 9/18 | 16/18 | -0.47 to +0.30 | 6/18 | 18/18 |

## 2. Same, by representation: cells with positive mean (range)

| contrast | metric | design | 70/30 | 60/40 | 50/50 |
| --- | --- | --- | --- | --- | --- |
| vs_baseline | ba | single_feature | 9/9 (+0.09 to +0.36) | 8/9 (-0.10 to +0.16) | 4/9 (-0.10 to +0.09) |
| vs_baseline | ba | all_features | 7/9 (-0.09 to +0.54) | 8/9 (-0.36 to +0.49) | 8/9 (-0.04 to +0.45) |
| vs_baseline | abs_eod | single_feature | 7/9 (-0.19 to +0.69) | 8/9 (-0.12 to +0.48) | 4/9 (-0.17 to +0.26) |
| vs_baseline | abs_eod | all_features | 7/9 (-0.18 to +0.61) | 8/9 (-0.17 to +0.51) | 7/9 (-0.07 to +0.78) |
| vs_baseline | abs_fprd | single_feature | 3/9 (-0.21 to +0.12) | 0/9 (-0.28 to 0.00) | 6/9 (-0.14 to +0.32) |
| vs_baseline | abs_fprd | all_features | 1/9 (-0.28 to +0.05) | 0/9 (-0.33 to -0.11) | 7/9 (-0.14 to +0.28) |
| vs_baseline | eod | single_feature | 2/9 (-0.85 to +0.06) | 9/9 (+0.01 to +0.79) | 6/9 (-0.23 to +0.58) |
| vs_baseline | eod | all_features | 2/9 (-0.95 to +0.20) | 7/9 (-0.91 to +0.56) | 8/9 (-0.14 to +1.26) |
| vs_baseline | fprd | single_feature | 3/9 (-0.21 to +0.12) | 0/9 (-0.28 to 0.00) | 6/9 (-0.14 to +0.32) |
| vs_baseline | fprd | all_features | 1/9 (-0.28 to +0.05) | 0/9 (-0.33 to -0.11) | 7/9 (-0.14 to +0.28) |
| vs_baseline | tpr_A | single_feature | 9/9 (+0.31 to +0.78) | 3/9 (-0.37 to +0.23) | 2/9 (-0.36 to +0.09) |
| vs_baseline | tpr_A | all_features | 6/9 (-0.32 to +1.18) | 7/9 (-1.12 to +0.78) | 7/9 (-0.32 to +0.76) |
| vs_baseline | tpr_B | single_feature | 8/9 (-0.28 to +0.66) | 8/9 (-0.23 to +0.64) | 6/9 (-0.26 to +0.45) |
| vs_baseline | tpr_B | all_features | 6/9 (-1.08 to +1.11) | 7/9 (-1.36 to +1.08) | 8/9 (-0.31 to +1.30) |
| vs_baseline | fpr_A | single_feature | 6/9 (-0.08 to +0.07) | 5/9 (-0.07 to +0.06) | 4/9 (-0.11 to +0.10) |
| vs_baseline | fpr_A | all_features | 3/9 (-0.48 to +0.26) | 4/9 (-0.41 to +0.07) | 4/9 (-0.34 to +0.11) |
| vs_baseline | fpr_B | single_feature | 2/9 (-0.18 to +0.14) | 0/9 (-0.22 to -0.02) | 7/9 (-0.17 to +0.22) |
| vs_baseline | fpr_B | all_features | 2/9 (-0.67 to +0.17) | 0/9 (-0.65 to -0.03) | 4/9 (-0.07 to +0.23) |
| vs_baseline | abs_spd | single_feature | 2/9 (-0.26 to +0.05) | 5/9 (-0.07 to +0.13) | 6/9 (-0.03 to +0.33) |
| vs_baseline | abs_spd | all_features | 1/9 (-0.26 to 0.00) | 3/9 (-0.31 to +0.04) | 9/9 (+0.07 to +0.22) |
| vs_baseline | eoddsd | single_feature | 6/9 (-0.22 to +0.17) | 5/9 (-0.20 to +0.24) | 5/9 (-0.08 to +0.26) |
| vs_baseline | eoddsd | all_features | 3/9 (-0.23 to +0.26) | 3/9 (-0.34 to +0.09) | 9/9 (+0.07 to +0.40) |
| vs_equal | ba | single_feature | 2/6 (-0.20 to +0.15) | 3/6 (-0.10 to +0.25) | 5/6 (-0.02 to +0.07) |
| vs_equal | ba | all_features | 6/6 (+0.20 to +0.55) | 6/6 (+0.03 to +0.85) | 5/6 (-0.05 to +0.33) |
| vs_equal | abs_eod | single_feature | 3/6 (-0.29 to +0.35) | 3/6 (-0.52 to +0.18) | 6/6 (+0.02 to +0.34) |
| vs_equal | abs_eod | all_features | 2/6 (-0.68 to +0.58) | 2/6 (-0.47 to +0.21) | 5/6 (-0.30 to +0.33) |
| vs_equal | abs_fprd | single_feature | 6/6 (+0.07 to +0.33) | 0/6 (-0.27 to -0.02) | 2/6 (-0.45 to +0.04) |
| vs_equal | abs_fprd | all_features | 3/6 (-0.33 to +0.21) | 2/6 (-0.14 to +0.09) | 0/6 (-0.42 to -0.01) |
| vs_equal | eod | single_feature | 2/6 (-0.56 to +0.20) | 6/6 (+0.16 to +0.78) | 3/6 (-0.65 to +0.68) |
| vs_equal | eod | all_features | 5/6 (-0.17 to +0.98) | 6/6 (+0.30 to +1.47) | 5/6 (-0.26 to +1.26) |
| vs_equal | fprd | single_feature | 6/6 (+0.07 to +0.33) | 0/6 (-0.27 to -0.02) | 2/6 (-0.45 to +0.04) |
| vs_equal | fprd | all_features | 3/6 (-0.33 to +0.21) | 2/6 (-0.14 to +0.09) | 0/6 (-0.42 to -0.01) |
| vs_equal | tpr_A | single_feature | 3/6 (-0.20 to +0.48) | 2/6 (-0.52 to +0.45) | 3/6 (-0.33 to +0.33) |
| vs_equal | tpr_A | all_features | 6/6 (+0.61 to +1.50) | 5/6 (-0.28 to +1.90) | 6/6 (+0.04 to +0.80) |
| vs_equal | tpr_B | single_feature | 2/6 (-0.59 to +0.23) | 6/6 (+0.09 to +0.87) | 4/6 (-0.31 to +0.35) |
| vs_equal | tpr_B | all_features | 6/6 (+0.59 to +1.84) | 6/6 (+0.56 to +2.33) | 6/6 (+0.10 to +1.62) |
| vs_equal | fpr_A | single_feature | 2/6 (-0.06 to +0.07) | 5/6 (-0.04 to +0.13) | 2/6 (-0.09 to +0.19) |
| vs_equal | fpr_A | all_features | 6/6 (+0.25 to +0.74) | 6/6 (+0.26 to +0.43) | 6/6 (+0.17 to +0.42) |
| vs_equal | fpr_B | single_feature | 6/6 (+0.08 to +0.27) | 0/6 (-0.14 to -0.01) | 0/6 (-0.26 to -0.01) |
| vs_equal | fpr_B | all_features | 6/6 (+0.04 to +0.84) | 6/6 (+0.12 to +0.45) | 5/6 (-0.01 to +0.28) |
| vs_equal | abs_spd | single_feature | 4/6 (-0.04 to +0.23) | 3/6 (-0.07 to +0.12) | 3/6 (-0.36 to +0.11) |
| vs_equal | abs_spd | all_features | 5/6 (-0.02 to +0.24) | 5/6 (-0.04 to +0.34) | 1/6 (-0.13 to 0.00) |
| vs_equal | eoddsd | single_feature | 4/6 (-0.21 to +0.39) | 1/6 (-0.35 to +0.15) | 4/6 (-0.34 to +0.10) |
| vs_equal | eoddsd | all_features | 3/6 (-0.47 to +0.30) | 0/6 (-0.37 to -0.06) | 3/6 (-0.25 to +0.15) |

## 3. High minus Equal, rate 20%. Mean (sample SD) up/down[/zero]

| metric | design | 70/30 | 60/40 | 50/50 |
| --- | --- | --- | --- | --- |
| ba | single_feature | -0.11 (0.29) 5/5 | -0.03 (0.34) 7/3 | +0.06 (0.38) 5/5 |
| ba | all_features | +0.55 (0.32) 10/0 | +0.10 (0.57) 5/5 | +0.21 (0.63) 6/4 |
| abs_eod | single_feature | +0.27 (1.04) 8/2 | +0.06 (0.92) 6/4 | +0.30 (0.95) 6/4 |
| abs_eod | all_features | +0.18 (0.89) 6/4 | +0.21 (1.61) 7/3 | +0.03 (0.97) 5/5 |
| abs_fprd | single_feature | +0.07 (0.49) 6/4 | -0.02 (0.52) 6/4 | -0.17 (0.36) 2/8 |
| abs_fprd | all_features | +0.21 (0.48) 7/3 | +0.09 (0.57) 4/6 | -0.24 (0.40) 4/6 |
| eod | single_feature | -0.38 (1.46) 3/7 | +0.61 (1.82) 6/4 | +0.68 (1.35) 6/4 |
| eod | all_features | +0.12 (1.89) 6/4 | +0.34 (1.79) 7/3 | +0.25 (2.04) 7/3 |
| fprd | single_feature | +0.07 (0.49) 6/4 | -0.02 (0.52) 6/4 | -0.17 (0.36) 2/8 |
| fprd | all_features | +0.21 (0.48) 7/3 | +0.09 (0.57) 4/6 | -0.24 (0.40) 4/6 |
| tpr_A | single_feature | +0.01 (0.63) 6/4 | -0.32 (1.05) 3/6/1 | -0.33 (0.84) 4/6 |
| tpr_A | all_features | +1.50 (0.92) 9/1 | +0.46 (1.78) 6/4 | +0.52 (1.29) 7/3 |
| tpr_B | single_feature | -0.37 (1.19) 4/5/1 | +0.30 (1.19) 5/4/1 | +0.35 (1.20) 5/4/1 |
| tpr_B | all_features | +1.62 (1.53) 8/2 | +0.80 (1.93) 6/4 | +0.77 (2.24) 6/3/1 |
| fpr_A | single_feature | +0.05 (0.17) 6/3/1 | +0.01 (0.21) 5/5 | -0.09 (0.23) 2/6/2 |
| fpr_A | all_features | +0.37 (0.26) 10/0 | +0.37 (0.52) 8/2 | +0.30 (0.48) 8/2 |
| fpr_B | single_feature | +0.12 (0.43) 5/4/1 | -0.01 (0.48) 5/4/1 | -0.26 (0.42) 3/6/1 |
| fpr_B | all_features | +0.58 (0.67) 7/2/1 | +0.45 (0.86) 8/2 | +0.07 (0.46) 5/4/1 |
| abs_spd | single_feature | -0.04 (0.44) 4/6 | +0.12 (0.69) 5/5 | +0.03 (0.46) 4/6 |
| abs_spd | all_features | +0.23 (0.73) 6/4 | +0.15 (0.75) 5/5 | -0.11 (0.69) 5/5 |
| eoddsd | single_feature | +0.13 (0.80) 7/3 | -0.02 (0.53) 5/5 | +0.10 (0.65) 4/6 |
| eoddsd | all_features | +0.21 (0.41) 7/3 | -0.14 (0.93) 4/6 | -0.12 (0.55) 6/4 |

## 4. Seed pairs where a gap fell, by number of groups with a worse rate

| design | contrast | gap | n_pairs | n_fell | worse_0 | worse_1 | worse_2 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| single_feature | vs_baseline | abs_eod | 270 | 115 | 39 | 56 | 20 |
| single_feature | vs_baseline | abs_fprd | 270 | 129 | 59 | 54 | 16 |
| single_feature | vs_equal | abs_eod | 180 | 86 | 27 | 41 | 18 |
| single_feature | vs_equal | abs_fprd | 180 | 95 | 33 | 39 | 23 |
| all_features | vs_baseline | abs_eod | 270 | 113 | 43 | 35 | 35 |
| all_features | vs_baseline | abs_fprd | 270 | 152 | 84 | 45 | 23 |
| all_features | vs_equal | abs_eod | 180 | 91 | 52 | 29 | 10 |
| all_features | vs_equal | abs_fprd | 180 | 107 | 19 | 40 | 48 |

## 5. Seed pairs by joint movement of the two groups' rates

| design | contrast | rate | n_pairs | both_up | both_down | opposite | one_or_both_unchanged |
| --- | --- | --- | --- | --- | --- | --- | --- |
| single_feature | vs_baseline | tpr | 270 | 76 | 45 | 125 | 24 |
| single_feature | vs_baseline | fpr | 270 | 74 | 78 | 88 | 30 |
| single_feature | vs_equal | tpr | 180 | 42 | 39 | 75 | 24 |
| single_feature | vs_equal | fpr | 180 | 49 | 39 | 67 | 25 |
| all_features | vs_baseline | tpr | 270 | 106 | 74 | 72 | 18 |
| all_features | vs_baseline | fpr | 270 | 52 | 123 | 76 | 19 |
| all_features | vs_equal | tpr | 180 | 99 | 19 | 43 | 19 |
| all_features | vs_equal | fpr | 180 | 106 | 25 | 38 | 11 |

## 6. Direction of signed gaps, all models

| design | training | metric | n_models | n_positive | n_negative | min | max |
| --- | --- | --- | --- | --- | --- | --- | --- |
| single_feature | complete | eod | 30 | 17 | 13 | -2.53 | 1.84 |
| single_feature | complete | fprd | 30 | 30 | 0 | 1.02 | 2.48 |
| single_feature | complete | spd | 30 | 30 | 0 | 1.62 | 2.89 |
| single_feature | incomplete | eod | 270 | 145 | 125 | -2.96 | 3.40 |
| single_feature | incomplete | fprd | 270 | 270 | 0 | 0.71 | 2.90 |
| single_feature | incomplete | spd | 270 | 270 | 0 | 1.36 | 3.63 |
| all_features | complete | eod | 30 | 17 | 13 | -2.53 | 1.84 |
| all_features | complete | fprd | 30 | 30 | 0 | 1.02 | 2.48 |
| all_features | complete | spd | 30 | 30 | 0 | 1.62 | 2.89 |
| all_features | incomplete | eod | 270 | 135 | 135 | -3.49 | 3.36 |
| all_features | incomplete | fprd | 270 | 270 | 0 | 0.71 | 2.84 |
| all_features | incomplete | spd | 270 | 270 | 0 | 1.34 | 3.47 |

# Explanation evaluation (30 held-out test observations)

Model: XGBoost — all explanations are on the probability-of-default scale.

## Summary statistics

```
                         mean  median     std     min     max   n
lime_fidelity_r2       0.1725  0.1526  0.1343  0.0462  0.6414  30
lime_abs_gap           0.0550  0.0382  0.0516  0.0000  0.2533  30
shap_abs_error         0.0000  0.0000  0.0000  0.0000  0.0000  30
topk_agreement         0.6333  0.6667  0.2206  0.0000  1.0000  30
directional_agreement  0.9821  1.0000  0.0945  0.5000  1.0000  28
rank_spearman_abs      0.5102  0.5415  0.1743  0.0978  0.8142  30
```


Top-3 agreement distribution: 0/3: 2, 1/3: 2, 2/3: 23, 3/3: 3


## Representative cases

### case1_high_fidelity_strong_agreement
- test index 7664, true label 0, P(default)=0.041
- LIME R²=0.201, surrogate=0.078
- SHAP top-3: PAY_1|LIMIT_BAL|PAY_AMT2 | LIME top-3: PAY_1|LIMIT_BAL|PAY_AMT2 | agreement 1.00, directional 1.0
- investigation: {"p_default": 0.041077665984630585, "distance_to_threshold": 0.2489, "lime_surrogate_gap": 0.037329371453225235, "unusual_feature_values": ["PAY_AMT2=100,000 (outside train 1\u201399th pct)"], "correlated_groups_in_top3": ["PAY_", "PAY_AMT"]}

### case2_low_lime_fidelity
- test index 24681, true label 0, P(default)=0.288
- LIME R²=0.046, surrogate=0.157
- SHAP top-3: PAY_AMT3|PAY_AMT1|BILL_AMT1 | LIME top-3: PAY_AMT2|LIMIT_BAL|PAY_3 | agreement 0.00, directional nan
- investigation: {"p_default": 0.28762465715408325, "distance_to_threshold": 0.0024, "lime_surrogate_gap": 0.1310265682342184, "unusual_feature_values": [], "correlated_groups_in_top3": ["BILL_AMT", "PAY_", "PAY_AMT"]}

### case3_lime_shap_disagreement
- test index 23851, true label 0, P(default)=0.352
- LIME R²=0.082, surrogate=0.099
- SHAP top-3: BILL_AMT1|PAY_AMT1|PAY_AMT3 | LIME top-3: LIMIT_BAL|PAY_1|PAY_AMT2 | agreement 0.00, directional nan
- investigation: {"p_default": 0.3519963026046753, "distance_to_threshold": 0.062, "lime_surrogate_gap": 0.2532648434675704, "unusual_feature_values": [], "correlated_groups_in_top3": ["BILL_AMT", "PAY_", "PAY_AMT"]}

## Seed stability
```
 seed  fidelity_r2  surrogate_pred rank1     rank2    rank3    rank4     rank5  w_PAY_1  w_LIMIT_BAL  w_MARRIAGE  w_PAY_2  w_BILL_AMT4  w_PAY_AMT5  w_PAY_AMT4  w_SEX  w_PAY_AMT1
    0       0.1544          0.1850 PAY_1 LIMIT_BAL MARRIAGE    PAY_2 BILL_AMT4  -0.0867       0.0594     -0.0201  -0.0143      -0.0139         NaN         NaN    NaN         NaN
    1       0.1648          0.1820 PAY_1 LIMIT_BAL    PAY_2 PAY_AMT5  MARRIAGE  -0.0897       0.0686     -0.0164  -0.0214          NaN      0.0183         NaN    NaN         NaN
    2       0.1570          0.1938 PAY_1 LIMIT_BAL MARRIAGE    PAY_2  PAY_AMT5  -0.0922       0.0626     -0.0144  -0.0139          NaN      0.0120         NaN    NaN         NaN
    3       0.1613          0.1804 PAY_1 LIMIT_BAL    PAY_2 PAY_AMT4       SEX  -0.0944       0.0571         NaN  -0.0170          NaN         NaN      0.0151 0.0147         NaN
    4       0.1531          0.1950 PAY_1 LIMIT_BAL    PAY_2 PAY_AMT1  MARRIAGE  -0.0825       0.0601     -0.0152  -0.0190          NaN         NaN         NaN    NaN      0.0176
```

{
  "observation_test_index": 20336,
  "seeds": [
    0,
    1,
    2,
    3,
    4
  ],
  "mean_pairwise_jaccard_top3": 0.7,
  "mean_pairwise_jaccard_top5": 0.6047619047619048,
  "identical_top3_all_seeds": false,
  "top3_frequency_across_seeds": {
    "LIMIT_BAL": 5,
    "PAY_1": 5,
    "PAY_2": 3,
    "MARRIAGE": 2
  },
  "fidelity_mean": 0.1581278948597748,
  "fidelity_std": 0.0048545929563826,
  "weight_mean_std_top5": {
    "PAY_1": [
      -0.08910692822801282,
      0.004174631526579949
    ],
    "LIMIT_BAL": [
      0.06158239408344489,
      0.003936089274925474
    ],
    "PAY_2": [
      -0.01711193804594223,
      0.0028299105604429353
    ],
    "MARRIAGE": [
      -0.015534599112081934,
      0.0027567335001483337
    ],
    "PAY_AMT5": [
      0.011231435930816621,
      0.004158868397794128
    ]
  },
  "n_features_with_consistent_sign": 14
}
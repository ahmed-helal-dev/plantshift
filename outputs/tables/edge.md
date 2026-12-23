| model | size_mb | latency_mean_ms | latency_p95_ms | pv_val_macro_f1 | pv_val_ci95 | pd_test_macro_f1 | pd_test_ci95 |
|---|---|---|---|---|---|---|---|
| r50_strong_bg_s0 FP32 (ONNX Runtime) | 89.800 | 11.800 | 12.500 | 0.986 | [0.982, 0.991] | 0.313 | [0.295, 0.331] |
| r50_strong_bg_s0 INT8PC (ONNX Runtime) | 23.000 | 6.000 | 6.300 | 0.984 | [0.978, 0.988] | 0.307 | [0.289, 0.323] |

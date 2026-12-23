| model | size_mb | latency_mean_ms | latency_p95_ms | pv_val_macro_f1 | pv_val_ci95 | pd_test_macro_f1 | pd_test_ci95 |
|---|---|---|---|---|---|---|---|
| r50_strong_bg_s0 FP32 (ONNX Runtime) | 89.800 | 11.700 | 12.500 | 0.986 | [0.982, 0.991] | 0.313 | [0.295, 0.331] |
| r50_strong_bg_s0 INT8 (ONNX Runtime) | 22.600 | 5.900 | 6.300 | 0.955 | [0.947, 0.962] | 0.275 | [0.258, 0.292] |

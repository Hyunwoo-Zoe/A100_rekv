ReKV L40S token-length contention sweep

Purpose: measure response-phase overhead when an external LLaVA-OneVision ViT worker shares the same single L40S GPU as the ReKV response process after an 82-frame KV prefix is prepared.
Execution invariant: no layer sharding, tensor parallelism, or DDP is used; each run loads one full LLaVA-OneVision ReKV model instance on exactly one GPU UUID.
Fixed configuration: synthetic 82 frames at 10 FPS, encode chunk size 16, ViT batch size 16, retrieved ratio 0.25, retrieve size 21, n_local 4116, retrieve chunk size 1, sdpa attention, warmup 3, measured repeats 15, response warmup 3 x 1 token, exact generated-token validation, and main vision eviction before response.

Summary:
| token_length | condition | repeat_count | total_response_latency_mean_ms | total_response_latency_p99_ms | baseline_overhead_mean_percent | ttft_mean_ms | itl_p99_mean_ms | tpot_mean_ms | protocol_validation |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 16 | rekv_no_concurrent_vit | 15 | 606.05 | 671.73 | 0.00 | 143.62 | 61.27 | 30.83 | pass |
| 16 | gpu_vit_external_contention | 15 | 705.12 | 757.27 | 16.35 | 132.05 | 72.00 | 38.20 | pass |
| 16 | gpu_vit_external_mps | 15 | 735.00 | 1159.61 | 21.28 | 140.70 | 89.00 | 39.62 | pass |
| 16 | gpu_vit_external_mps_tuned | 15 | 710.29 | 837.03 | 17.20 | 133.97 | 69.05 | 38.42 | pass |
| 32 | rekv_no_concurrent_vit | 15 | 1037.29 | 1096.22 | 0.00 | 136.55 | 45.74 | 29.06 | pass |
| 32 | gpu_vit_external_contention | 15 | 1160.43 | 1196.23 | 11.87 | 121.45 | 70.18 | 33.52 | pass |
| 32 | gpu_vit_external_mps | 15 | 1161.83 | 1220.71 | 12.01 | 125.83 | 72.86 | 33.42 | pass |
| 32 | gpu_vit_external_mps_tuned | 15 | 1159.38 | 1212.06 | 11.77 | 126.19 | 72.47 | 33.33 | pass |
| 64 | rekv_no_concurrent_vit | 15 | 1976.13 | 2022.13 | 0.00 | 151.11 | 32.89 | 28.97 | pass |
| 64 | gpu_vit_external_contention | 15 | 2231.81 | 2285.87 | 12.94 | 131.30 | 68.12 | 33.34 | pass |
| 64 | gpu_vit_external_mps | 15 | 2226.29 | 2336.32 | 12.66 | 139.26 | 67.69 | 33.13 | pass |
| 64 | gpu_vit_external_mps_tuned | 15 | 2207.86 | 2254.36 | 11.73 | 126.41 | 68.06 | 33.04 | pass |
| 128 | rekv_no_concurrent_vit | 15 | 3847.62 | 3958.41 | 0.00 | 159.18 | 34.05 | 29.04 | pass |
| 128 | gpu_vit_external_contention | 15 | 4200.28 | 4350.50 | 9.17 | 141.57 | 68.41 | 31.96 | pass |
| 128 | gpu_vit_external_mps | 15 | 4191.00 | 4268.21 | 8.92 | 122.35 | 72.85 | 32.04 | pass |
| 128 | gpu_vit_external_mps_tuned | 15 | 4241.85 | 4446.70 | 10.25 | 136.82 | 77.88 | 32.32 | pass |

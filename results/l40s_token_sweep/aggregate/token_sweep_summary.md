# MPS percentage sweep tuned selection

Default MPS is the no-cap setting where `CUDA_MPS_ACTIVE_THREAD_PERCENTAGE` is unset.
Tuned MPS selects the lowest mean total response latency among candidates that passed protocol validation and ViT worker FPS validation.

| token | selected setting | selected mean ms | default no-cap mean ms | selected overhead % | FPS mean | candidates |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 16 | worker_active_thread_percentage=50 | 682.99 | 735.00 | 12.69 | 29.61 | 14 |
| 32 | worker_active_thread_percentage=30 | 1148.41 | 1161.83 | 10.71 | 27.77 | 14 |
| 64 | worker_active_thread_percentage=50 | 2181.97 | 2226.29 | 10.42 | 17.62 | 14 |
| 128 | worker_active_thread_percentage=5 | 4179.97 | 4191.00 | 8.64 | 14.02 | 14 |

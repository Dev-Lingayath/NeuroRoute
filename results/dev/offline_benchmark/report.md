# Offline benchmark

OFFLINE BENCHMARK - local components only. No language model ran, so nothing here measures answers.

Machine: Windows-10-10.0.26200-SP0, 16 logical CPUs, 16011 MB memory, CPU only.

## Measured: local latency (this computer)

| Step | n | median ms | p95 ms |
|---|---|---|---|
| route_and_compose | 750 | 2.76 | 7.13 |
| handbook_search_with_embedding | 200 | 11.6 | 16.64 |
| calculator_check | 200 | 0.01 | 0.01 |
| evidence_screen | 10 | 2552.11 | 2760.08 |

## Measured: loading and memory

- embedding_model_s: 14.63
- search_index_s: 1.61
- evidence_model_and_first_check_s: 4.66
- peak process memory at_start (MB): 102
- peak process memory after_embedding_model (MB): 574
- peak process memory at_end (MB): 1506

## Measured: routing agreement on tune labels

| Label | Keyword rules (default) | Classifier (opt-in) |
|---|---|---|
| reasoning | 123 of 135 | 131 of 135 |
| retrieval | 85 of 135 | 124 of 135 |

## Estimated: model calls for a first attempt

Retries are not included.

| Split | Pipeline | Calls |
|---|---|---|
| train (450) | this_router | large 164, small 286, verifier (large) 1 |
| train (450) | always_small | small 450 |
| train (450) | always_large | large 450 |
| train (450) | always_full | large 450, verifier (large) 450 |
| tune (150) | this_router | large 71, small 79, verifier (large) 18 |
| tune (150) | always_small | small 150 |
| tune (150) | always_large | large 150 |
| tune (150) | always_full | large 150, verifier (large) 150 |
| calib (150) | this_router | large 63, small 87, verifier (large) 19 |
| calib (150) | always_small | small 150 |
| calib (150) | always_large | large 150 |
| calib (150) | always_full | large 150, verifier (large) 150 |

## NOT MEASURED

- answer accuracy
- language model latency
- end-to-end latency
- tokens and shadow cost
- the provider bill
- escalation rescue rate
- calibration reliability
- verifier behaviour

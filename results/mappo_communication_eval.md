# Communication MAPPO evaluation

- Checkpoint: `checkpoints/mappo_communication/communication_update_0400.pt` (update 400)
- Model type: `communication_mappo`
- Environment: 15×15, four agents, 200-step horizon, reservation timeout 25.
- Observation: 60 local features; goal features disabled; shaping scale 0.1, gamma 0.99.
- Protocol: one broadcast symbol per sender, one-step delay; mailbox reset each episode.
- Seeds: 123, 124, 125, 126, 127; 50 episodes per seed and policy mode.
- Reported uncertainty: mean ± sample standard deviation over five per-seed aggregates.
- Episode returns include shaped rewards and are compared only against the matched shaped reference.

## Results by mode

### Deterministic

| Metric | Mean ± SD across seeds |
|---|---:|
| Episode return | 3.736 ± 0.531 |
| Mission completion (%) | 0.000 ± 0.000 |
| Standard deliveries / episode | 0.204 ± 0.059 |
| Heavy deliveries / episode | 0.032 ± 0.023 |
| Total deliveries / episode | 0.236 ± 0.075 |
| Blocked moves / episode | 271.668 ± 6.880 |
| Ineffective INTERACT / episode | 328.956 ± 15.443 |
| NOOP actions / episode | 0.996 ± 0.664 |
| Total unproductive agent steps / episode | 601.620 ± 16.678 |
| Episode length (steps) | 200.000 ± 0.000 |

Per-seed results:

| Seed | Completion % | Return | Std. deliveries | Heavy deliveries | Blocked | Ineffective interact | NOOP | Unproductive | Length |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 123 | 0.0 | 4.616 | 0.300 | 0.060 | 276.160 | 315.860 | 1.840 | 593.860 | 200.00 |
| 124 | 0.0 | 3.752 | 0.180 | 0.040 | 261.240 | 339.500 | 1.480 | 602.220 | 200.00 |
| 125 | 0.0 | 3.217 | 0.160 | 0.000 | 277.860 | 350.320 | 0.420 | 628.600 | 200.00 |
| 126 | 0.0 | 3.623 | 0.220 | 0.020 | 268.220 | 315.200 | 0.300 | 583.720 | 200.00 |
| 127 | 0.0 | 3.473 | 0.160 | 0.040 | 274.860 | 323.900 | 0.940 | 599.700 | 200.00 |

### Stochastic

| Metric | Mean ± SD across seeds |
|---|---:|
| Episode return | 10.316 ± 0.629 |
| Mission completion (%) | 0.000 ± 0.000 |
| Standard deliveries / episode | 0.260 ± 0.097 |
| Heavy deliveries / episode | 0.600 ± 0.024 |
| Total deliveries / episode | 0.860 ± 0.117 |
| Blocked moves / episode | 98.980 ± 3.470 |
| Ineffective INTERACT / episode | 191.396 ± 4.467 |
| NOOP actions / episode | 48.804 ± 1.312 |
| Total unproductive agent steps / episode | 339.180 ± 6.840 |
| Episode length (steps) | 200.000 ± 0.000 |

Per-seed results:

| Seed | Completion % | Return | Std. deliveries | Heavy deliveries | Blocked | Ineffective interact | NOOP | Unproductive | Length |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 123 | 0.0 | 10.426 | 0.300 | 0.600 | 100.260 | 193.320 | 49.120 | 342.700 | 200.00 |
| 124 | 0.0 | 10.713 | 0.320 | 0.620 | 103.480 | 196.840 | 48.480 | 348.800 | 200.00 |
| 125 | 0.0 | 10.464 | 0.240 | 0.620 | 96.980 | 187.220 | 47.140 | 331.340 | 200.00 |
| 126 | 0.0 | 9.221 | 0.100 | 0.560 | 99.840 | 186.340 | 48.520 | 334.700 | 200.00 |
| 127 | 0.0 | 10.754 | 0.340 | 0.600 | 94.340 | 193.260 | 50.760 | 338.360 | 200.00 |

## Communication diagnostics

Message IDs are treated as learned categorical tokens; no semantic meaning is assigned.

| Mode | Seed | Empirical message entropy (bits) | Distinct symbols used | Per-agent empirical entropy (bits) | Symbol frequencies (IDs 0–7) |
|---|---:|---:|---:|---|---|
| deterministic | 123 | 0.507 | 8 | A0: 0.273, A1: 0.492, A2: 0.097, A3: 0.108 | 0.000, 0.004, 0.006, 0.000, 0.011, 0.095, 0.882, 0.000 |
| deterministic | 124 | 0.428 | 8 | A0: 0.232, A1: 0.354, A2: 0.077, A3: 0.116 | 0.000, 0.003, 0.006, 0.000, 0.010, 0.080, 0.900, 0.000 |
| deterministic | 125 | 0.412 | 5 | A0: 0.300, A1: 0.263, A2: 0.068, A3: 0.083 | 0.000, 0.003, 0.005, 0.000, 0.027, 0.064, 0.900, 0.000 |
| deterministic | 126 | 0.381 | 6 | A0: 0.251, A1: 0.379, A2: 0.068, A3: 0.091 | 0.000, 0.003, 0.005, 0.000, 0.012, 0.066, 0.915, 0.000 |
| deterministic | 127 | 0.326 | 7 | A0: 0.200, A1: 0.336, A2: 0.064, A3: 0.073 | 0.000, 0.003, 0.004, 0.000, 0.003, 0.061, 0.929, 0.000 |
| stochastic | 123 | 2.327 | 8 | A0: 2.457, A1: 2.444, A2: 1.969, A3: 2.166 | 0.045, 0.084, 0.093, 0.047, 0.095, 0.094, 0.506, 0.036 |
| stochastic | 124 | 2.310 | 8 | A0: 2.443, A1: 2.398, A2: 1.948, A3: 2.163 | 0.042, 0.085, 0.094, 0.047, 0.093, 0.091, 0.511, 0.036 |
| stochastic | 125 | 2.355 | 8 | A0: 2.514, A1: 2.416, A2: 2.005, A3: 2.202 | 0.044, 0.085, 0.094, 0.047, 0.096, 0.096, 0.497, 0.042 |
| stochastic | 126 | 2.363 | 8 | A0: 2.455, A1: 2.485, A2: 2.010, A3: 2.223 | 0.046, 0.089, 0.094, 0.047, 0.095, 0.096, 0.493, 0.039 |
| stochastic | 127 | 2.354 | 8 | A0: 2.457, A1: 2.459, A2: 1.943, A3: 2.253 | 0.044, 0.088, 0.097, 0.049, 0.093, 0.095, 0.495, 0.039 |

### Per-agent symbol frequencies

| Mode | Seed | Agent | Symbol frequencies (IDs 0–7) |
|---|---:|---:|---|
| deterministic | 123 | 0 | 0.000, 0.007, 0.003, 0.000, 0.043, 0.083, 0.864, 0.000 |
| deterministic | 123 | 1 | 0.000, 0.002, 0.009, 0.000, 0.001, 0.293, 0.695, 0.000 |
| deterministic | 123 | 2 | 0.000, 0.001, 0.009, 0.000, 0.000, 0.004, 0.985, 0.000 |
| deterministic | 123 | 3 | 0.000, 0.007, 0.005, 0.000, 0.001, 0.001, 0.986, 0.000 |
| deterministic | 124 | 0 | 0.000, 0.005, 0.003, 0.000, 0.040, 0.066, 0.885, 0.000 |
| deterministic | 124 | 1 | 0.000, 0.002, 0.006, 0.000, 0.001, 0.246, 0.745, 0.000 |
| deterministic | 124 | 2 | 0.000, 0.001, 0.007, 0.000, 0.000, 0.001, 0.991, 0.000 |
| deterministic | 124 | 3 | 0.000, 0.004, 0.005, 0.000, 0.001, 0.008, 0.981, 0.000 |
| deterministic | 125 | 0 | 0.000, 0.006, 0.002, 0.000, 0.109, 0.088, 0.795, 0.000 |
| deterministic | 125 | 1 | 0.000, 0.001, 0.008, 0.000, 0.000, 0.167, 0.823, 0.000 |
| deterministic | 125 | 2 | 0.000, 0.001, 0.007, 0.000, 0.000, 0.000, 0.992, 0.000 |
| deterministic | 125 | 3 | 0.000, 0.004, 0.005, 0.000, 0.000, 0.001, 0.990, 0.000 |
| deterministic | 126 | 0 | 0.000, 0.005, 0.004, 0.000, 0.045, 0.034, 0.912, 0.000 |
| deterministic | 126 | 1 | 0.000, 0.002, 0.006, 0.000, 0.001, 0.227, 0.765, 0.000 |
| deterministic | 126 | 2 | 0.000, 0.001, 0.006, 0.000, 0.000, 0.001, 0.992, 0.000 |
| deterministic | 126 | 3 | 0.000, 0.004, 0.004, 0.000, 0.001, 0.001, 0.989, 0.000 |
| deterministic | 127 | 0 | 0.000, 0.004, 0.004, 0.000, 0.011, 0.038, 0.944, 0.000 |
| deterministic | 127 | 1 | 0.000, 0.003, 0.004, 0.000, 0.000, 0.204, 0.788, 0.000 |
| deterministic | 127 | 2 | 0.000, 0.002, 0.005, 0.000, 0.000, 0.000, 0.993, 0.000 |
| deterministic | 127 | 3 | 0.000, 0.004, 0.003, 0.000, 0.001, 0.000, 0.992, 0.000 |
| stochastic | 123 | 0 | 0.051, 0.118, 0.059, 0.058, 0.132, 0.112, 0.434, 0.036 |
| stochastic | 123 | 1 | 0.052, 0.067, 0.113, 0.043, 0.094, 0.147, 0.435, 0.048 |
| stochastic | 123 | 2 | 0.029, 0.054, 0.121, 0.038, 0.068, 0.063, 0.601, 0.026 |
| stochastic | 123 | 3 | 0.045, 0.098, 0.079, 0.049, 0.088, 0.054, 0.553, 0.034 |
| stochastic | 124 | 0 | 0.051, 0.118, 0.063, 0.056, 0.131, 0.113, 0.432, 0.036 |
| stochastic | 124 | 1 | 0.048, 0.067, 0.111, 0.044, 0.092, 0.141, 0.450, 0.047 |
| stochastic | 124 | 2 | 0.027, 0.056, 0.123, 0.039, 0.067, 0.059, 0.606, 0.024 |
| stochastic | 124 | 3 | 0.043, 0.101, 0.080, 0.050, 0.084, 0.052, 0.554, 0.037 |
| stochastic | 125 | 0 | 0.056, 0.118, 0.064, 0.056, 0.134, 0.136, 0.394, 0.042 |
| stochastic | 125 | 1 | 0.048, 0.074, 0.110, 0.042, 0.090, 0.126, 0.456, 0.055 |
| stochastic | 125 | 2 | 0.026, 0.055, 0.118, 0.038, 0.074, 0.067, 0.592, 0.030 |
| stochastic | 125 | 3 | 0.047, 0.092, 0.082, 0.053, 0.085, 0.057, 0.545, 0.039 |
| stochastic | 126 | 0 | 0.054, 0.125, 0.066, 0.054, 0.128, 0.111, 0.428, 0.035 |
| stochastic | 126 | 1 | 0.052, 0.071, 0.114, 0.045, 0.092, 0.152, 0.418, 0.056 |
| stochastic | 126 | 2 | 0.031, 0.056, 0.117, 0.042, 0.072, 0.060, 0.594, 0.028 |
| stochastic | 126 | 3 | 0.047, 0.103, 0.082, 0.049, 0.086, 0.062, 0.532, 0.039 |
| stochastic | 127 | 0 | 0.048, 0.122, 0.067, 0.056, 0.131, 0.113, 0.427, 0.037 |
| stochastic | 127 | 1 | 0.051, 0.067, 0.117, 0.045, 0.090, 0.151, 0.424, 0.054 |
| stochastic | 127 | 2 | 0.027, 0.058, 0.125, 0.038, 0.064, 0.058, 0.606, 0.025 |
| stochastic | 127 | 3 | 0.049, 0.106, 0.079, 0.058, 0.085, 0.059, 0.524, 0.039 |

## Comparison with no-communication reference

The no-communication update-400 checkpoint used the same five seeds and 50 episodes per seed. Reference mean ± SD across seeds:

| Metric | Deterministic reference | Stochastic reference |
|---|---:|---:|
| Episode return | 13.520 ± 0.734 | 17.031 ± 0.310 |
| Mission completion (%) | 0.000 ± 0.000 | 0.000 ± 0.000 |
| Standard deliveries / episode | 0.684 ± 0.050 | 0.880 ± 0.060 |
| Heavy deliveries / episode | 0.768 ± 0.054 | 0.988 ± 0.011 |
| Blocked moves / episode | 201.844 ± 13.874 | 92.764 ± 3.002 |
| Ineffective INTERACT / episode | 315.004 ± 4.741 | 146.528 ± 4.103 |
| NOOP actions / episode | 0.332 ± 0.455 | 40.856 ± 1.147 |
| Total unproductive agent steps / episode | 517.180 ± 11.603 | 280.148 ± 2.370 |
| Episode length (steps) | 200.000 ± 0.000 | 200.000 ± 0.000 |

The centralized heuristic's 250/250 success result is a separate feasibility reference with privileged global-state access; it is not an equivalent decentralized learned policy.

## Interpretation and limitations

This evaluation measures one trained seed over five environment seeds. It does not establish training-seed robustness. Deterministic and stochastic policies are separate execution modes; symbol-frequency distributions can differ substantially between them. Mission completion must be judged from the measured completion rates, not returns or message entropy alone.

The communication protocol supplies previous-step messages to decentralized actors. It does not provide direct access to other agents' private observations. The centralized Critic is used only during training.

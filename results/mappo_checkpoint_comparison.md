# MAPPO checkpoint comparison: beta 0.2 vs beta 0.4

## Protocol

- Both update-400 checkpoints use the same 7×7 local observation, role features, action masking, environment, and network dimensions.
- Evaluation seeds: 123, 124, 125, 126, 127.
- Episodes: 10 per seed, checkpoint, and policy mode (50 episodes per checkpoint and mode).
- Both deterministic and stochastic policies were evaluated.
- Reward shaping is set to zero during evaluation for both models, so episode return reflects the same original task reward. Shaping remains different in the training histories: beta 0.2 vs beta 0.4.
- Episode return is descriptive; deliveries, completion, and unproductive actions are the primary comparison metrics.

## Checkpoints

| Model | Checkpoint | Training beta | Actor/Critic LR |
|---|---|---:|---:|
| Baseline | `/home/federico/Documenti/ObsidianVault/MAGISTRALE/2^ANNO/1^SEMESTRE/DISTRIBUTED ARTIFICIAL INTELLIGENCE/warehouse-marl/checkpoints/mappo_current_coordinated_seed_42/mappo_update_0400.pt` | 0.2 | 0.0003 / 0.0003 |
| New | `/home/federico/Documenti/ObsidianVault/MAGISTRALE/2^ANNO/1^SEMESTRE/DISTRIBUTED ARTIFICIAL INTELLIGENCE/warehouse-marl/checkpoints/mappo_current_coordinated_scale_04_lr_0002_seed_42/mappo_update_0400.pt` | 0.4 | 0.0002 / 0.0002 |

## Results by mode

Values are mean ± standard deviation over all evaluated episodes.

| Model | Mode | Completion | Standard deliveries | Heavy deliveries | Total deliveries | Return | Blocked moves | Ineffective interact | Unproductive steps |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline_beta_0.2_lr_0.0003 | deterministic | 0.0% | 0.24 ± 0.43 | 0.06 ± 0.24 | 0.30 | -0.58 ± 3.29 | 69.8 | 118.4 | 940.8 |
| new_beta_0.4_lr_0.0002 | deterministic | 0.0% | 1.40 ± 0.49 | 0.88 ± 0.33 | 2.28 | 14.42 ± 4.13 | 22.4 | 72.2 | 358.6 |
| baseline_beta_0.2_lr_0.0003 | stochastic | 38.0% | 1.96 ± 0.20 | 1.26 ± 0.72 | 3.22 | 25.53 ± 11.93 | 13.2 | 62.4 | 331.9 |
| new_beta_0.4_lr_0.0002 | stochastic | 0.0% | 1.60 ± 0.49 | 0.90 ± 0.30 | 2.50 | 16.06 ± 4.08 | 18.3 | 13.3 | 269.7 |

## Per-seed completion and delivery means

| Model | Mode | Seed | Completion | Standard | Heavy | Total |
|---|---|---:|---:|---:|---:|---:|
| baseline_beta_0.2_lr_0.0003 | deterministic | 123 | 0.0% | 0.30 | 0.00 | 0.30 |
| baseline_beta_0.2_lr_0.0003 | deterministic | 124 | 0.0% | 0.20 | 0.10 | 0.30 |
| baseline_beta_0.2_lr_0.0003 | deterministic | 125 | 0.0% | 0.30 | 0.00 | 0.30 |
| baseline_beta_0.2_lr_0.0003 | deterministic | 126 | 0.0% | 0.00 | 0.20 | 0.20 |
| baseline_beta_0.2_lr_0.0003 | deterministic | 127 | 0.0% | 0.40 | 0.00 | 0.40 |
| new_beta_0.4_lr_0.0002 | deterministic | 123 | 0.0% | 1.30 | 0.90 | 2.20 |
| new_beta_0.4_lr_0.0002 | deterministic | 124 | 0.0% | 1.30 | 0.90 | 2.20 |
| new_beta_0.4_lr_0.0002 | deterministic | 125 | 0.0% | 1.10 | 0.80 | 1.90 |
| new_beta_0.4_lr_0.0002 | deterministic | 126 | 0.0% | 1.60 | 1.00 | 2.60 |
| new_beta_0.4_lr_0.0002 | deterministic | 127 | 0.0% | 1.70 | 0.80 | 2.50 |
| baseline_beta_0.2_lr_0.0003 | stochastic | 123 | 20.0% | 2.00 | 1.00 | 3.00 |
| baseline_beta_0.2_lr_0.0003 | stochastic | 124 | 50.0% | 2.00 | 1.40 | 3.40 |
| baseline_beta_0.2_lr_0.0003 | stochastic | 125 | 50.0% | 2.00 | 1.30 | 3.30 |
| baseline_beta_0.2_lr_0.0003 | stochastic | 126 | 30.0% | 1.80 | 1.30 | 3.10 |
| baseline_beta_0.2_lr_0.0003 | stochastic | 127 | 40.0% | 2.00 | 1.30 | 3.30 |
| new_beta_0.4_lr_0.0002 | stochastic | 123 | 0.0% | 1.50 | 0.90 | 2.40 |
| new_beta_0.4_lr_0.0002 | stochastic | 124 | 0.0% | 1.50 | 0.90 | 2.40 |
| new_beta_0.4_lr_0.0002 | stochastic | 125 | 0.0% | 1.50 | 0.80 | 2.30 |
| new_beta_0.4_lr_0.0002 | stochastic | 126 | 0.0% | 1.80 | 1.00 | 2.80 |
| new_beta_0.4_lr_0.0002 | stochastic | 127 | 0.0% | 1.70 | 0.90 | 2.60 |

## Reading the comparison

The new checkpoint changes both the shaping scale and both learning rates relative to the baseline. This comparison therefore measures the combined configuration change; it cannot isolate beta as the cause of any difference. To attribute an effect specifically to reward shaping, a follow-up run would need to keep learning rates fixed and change only beta.

A 50-episode screening is useful for deciding whether the new run shows a promising signal, but it is not strong evidence of reproducibility. Mission completion and delivery metrics should be considered together, and a close result should be followed by more episodes or independent training seeds before treating one model as better.

## Screening conclusion

The beta 0.4 / LR 0.0002 checkpoint has a clear deterministic improvement in partial deliveries and fewer unproductive steps than the beta 0.2 / LR 0.0003 checkpoint. In stochastic evaluation, however, the baseline completed 38% of episodes (19/50), while the new checkpoint completed 0/50 and averaged fewer deliveries (3.22 vs 2.50). If the decision criterion is reliable full-mission completion, this screening does not support replacing the baseline or claiming that the new configuration is better. Extending the new run to update 800 could be an exploratory continuation, but it should not be presented as a clean test of reward shaping: beta and both learning rates changed together.

Raw episode records: `/home/federico/Documenti/ObsidianVault/MAGISTRALE/2^ANNO/1^SEMESTRE/DISTRIBUTED ARTIFICIAL INTELLIGENCE/warehouse-marl/results/mappo_checkpoint_comparison.csv`.

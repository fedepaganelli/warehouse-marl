# MAPPO reward and PBRS specification

## Direct task reward

The environment assigns one shared team reward to every robot:

| Event | Reward |
| --- | ---: |
| Each environment step | −0.01 |
| Standard pickup | +1 |
| Cooperative heavy pickup | +2 |
| Standard delivery | +5 |
| Heavy delivery | +8 |
| All resources delivered | +10 once |

Reservation creation, supporter replacement, waiting, ineffective interaction, blocked movement and NOOP have no separate direct reward. They receive the per-step cost and the selected PBRS contribution.

## PBRS wrapper

For reward scale β and the MAPPO discount γ, the environment adds:

\[
F(s_t,s_{t+1})=\beta[\gamma\Phi(s_{t+1})-\Phi(s_t)],
\qquad r'_t=r_t+F(s_t,s_{t+1}).
\]

Training passes its MAPPO `gamma` to the environment as `progress_shaping_gamma`. New configuration files keep these values equal. The potential is computed from environment state; it is not appended to Actor observations.

## Potential modes

`current` preserves the previous global navigation potential: for each carrying robot it uses BFS distance to the station; for each other robot it uses the minimum distance to an available/reserved resource plus that resource's BFS distance to the station; it averages those distances and negates the result. This baseline does not distinguish heavy owner/supporter roles.

`task_aware` computes one bounded cost per resource, then defines:

\[
\Phi_{task}(s)=-\frac{1}{N}\sum_{r=1}^{N} C_r(s),
\]

where `N` is the fixed mission resource count. Each resource contributes once according to its current status:

- Standard, AVAILABLE: minimum over free robots of robot→resource plus resource→station BFS distances.
- Heavy, AVAILABLE: minimum over distinct free robot pairs of `max(owner-route, supporter-route-to-valid-adjacent-cell) + resource-to-station`.
- Heavy, RESERVED: use the actual owner and valid supporter. If the supporter is absent or invalid under the environment's current supporter-validity rule, estimate the replacement route using the closest free candidate to any valid adjacent cell.
- CARRIED: carrier→station BFS distance.
- DELIVERED: zero.

The free-agent set excludes carriers and agents currently engaged as owner or valid supporter in an active heavy reservation. It does not assign tasks. Available resources independently use their best current opportunity, so the potential remains an approximate state cost, not a centralized schedule. It can still produce overlapping opportunities; the first version deliberately has no matching or anti-redundancy term.

The distance table uses `grid_size * grid_size` (225 for this map) as its finite unreachable sentinel. A missing candidate pair, missing adjacent cell, inconsistent carrier, or unreachable route uses only this geometry-derived bound. This keeps the potential finite. The largest heavy route estimate is at most 450 before division by the fixed resource count.

## Finite-horizon semantics

The 200-step limit is the task's actual terminal horizon. Mission completion and the time limit both have terminal potential zero. The final transition uses that zero in PBRS. `WarehouseEnv` sets `terminated` for successful completion or reaching this intrinsic horizon; `truncated` remains false for normal Warehouse episodes. MAPPO uses zero value bootstrap at terminal transitions and stops GAE propagation at `done`. Evaluation reports separately whether an episode ended incomplete at the horizon, so timeout is never counted as mission completion.

`compute_gae()` retains an option to bootstrap external truncations in other contexts, but the Warehouse MAPPO path marks this horizon as terminal. The centralized global state already includes normalized elapsed time, and each local observation includes remaining time, so the Critic and Actor can represent the finite horizon without changing their architectures.

Historical checkpoints and reports remain unchanged. The old shaped runs used a nonzero post-timeout potential and bootstrapped at timeout; new runs with either potential mode use the finite-task terminal convention. They should not be compared as identical training protocols, especially by episode return. Exact resume from an old environment snapshot is rejected because that snapshot lacks the new horizon-semantics marker.

## Validation targets

Unit tests cover state/status costs, owner/supporter validity, missing candidates, replacement and timeout behavior, finite values, terminal potential, the PBRS telescoping identity, and terminal versus external-truncation GAE behavior. The full MAPPO training/evaluation scripts continue to use local Actor observations and the centralized Critic.

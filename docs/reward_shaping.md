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

Reservation creation, supporter replacement, waiting, ineffective interaction, blocked movement and NOOP have no separate direct reward. They receive the per-step cost and the PBRS contribution.

## Potential-based reward shaping

The project uses the `current` navigation potential exclusively. For reward scale β and the MAPPO discount γ, the environment adds:

\[
F(s_t,s_{t+1})=\beta[\gamma\Phi(s_{t+1})-\Phi(s_t)],
\qquad r'_t=r_t+F(s_t,s_{t+1}).
\]

Training passes its MAPPO `gamma` to the environment as `progress_shaping_gamma`. New configuration files keep these values equal. The potential is computed from environment state and is not appended to Actor observations.

For each carrier, the potential uses the BFS distance from its position to the delivery station. For each robot not carrying a resource, it uses the minimum, over available or reserved resources, of the distance to that resource plus the resource-to-station distance. It averages these remaining distances over the robots and negates the result. The potential does not distinguish heavy owner/supporter roles and does not assign tasks.

## Finite-horizon semantics

The 200-step limit is the task's actual terminal horizon. Mission completion and the time limit both have terminal potential zero. The final transition uses that zero in PBRS. `WarehouseEnv` sets `terminated` for successful completion or reaching this intrinsic horizon; `truncated` remains false for normal Warehouse episodes. MAPPO uses zero value bootstrap at terminal transitions and stops GAE propagation at `done`. Evaluation reports separately whether an episode ended incomplete at the horizon, so timeout is never counted as mission completion.

`compute_gae()` retains an option to bootstrap external truncations in other contexts, but the Warehouse MAPPO path marks this horizon as terminal. The centralized global state includes normalized elapsed time, and each local observation includes remaining time, so the Critic and Actor can represent the finite horizon without changing their architectures.

Historical checkpoints and reports remain unchanged. Models trained under older timeout semantics should not be compared as identical training protocols, especially by episode return. Exact resume from an old environment snapshot is rejected if it lacks the finite-task horizon marker.

## Validation targets

Unit tests cover movement toward resources and the station, zero terminal potential, the PBRS telescoping identity, and terminal versus external-truncation GAE behavior. The training and evaluation scripts use local Actor observations and the centralized Critic.

# Anxiety-Dependent Learning via Latent State Inference: Preliminary Models

Preliminary simulations and toy models for my master's thesis, *Computational Modeling of Anxiety-Dependent Reward Learning Across Volatile and Stochastic Environments via Latent State Inference* (Decision Lab, IIT Kanpur; supervisor: Dr. Arjun Ramakrishnan).

> **Status:** practice code. These notebooks build the pieces the thesis needs: a generative reinforcement learning (RL) agent, parameter recovery, and latent state inference with Hidden Markov Models (HMMs). The thesis models themselves (adapting the latent state inference model of Zika et al., 2023) are not in this repository.

## Question

Before building the full latent state model, I wanted to answer a simpler question. **Can the hidden block structure of a Go/NoGo task be recovered from an agent's behavior alone?** And how does Pavlovian bias shape what is recoverable?

In the task, the proportion of Pavlovian-congruent and Pavlovian-incongruent trials changes from block to block. If an observer (or a participant) can infer which block it is in, it could learn about each block separately instead of using a single running estimate. That distinction, between state-based and continuous learning, is the one the thesis tests in anxious and non-anxious participants.

## Contents

| Step | Notebook | What it does |
|---|---|---|
| 1 | `01_mle_fundamentals/1_maximum_likelihood_estimation_coin_toss.ipynb` | Expectation-Maximization on a two-coin mixture, written from scratch. Intuition for latent variable inference. |
| 2 | `02_simulation/2_gng-Simulating_Agent_&_Param-Recovery.ipynb` | Builds the task environment, simulates a Go/NoGo RL agent, and recovers its parameters by maximum likelihood. |
| 3 | `03_hmm_inference/3_HMM_Inferblock_Action-Outcome.ipynb` | Fits a 3-state categorical HMM to (choice, outcome) pairs to infer the hidden block. |
| 4 | `03_hmm_inference/4_HMM_Inferblock_Action-Outcome-Valence.ipynb` | Adds cue valence to the HMM observations, plus a sliding-window accuracy baseline. |
| 5 | `04_analysis/5_tracking_agent's_Qvals&SV.ipynb` | Replays the agent's trial-by-trial Q-values and stimulus values. |
| – | `exploratory/` | Multi-armed bandit practice (ε-greedy, UCB, gradient bandits) and HMM drafts. |
| – | `models/gng_m3.stan` | Reference Stan model (see Attribution below). It is not called by any notebook. |

## Task

An orthogonalized Go/NoGo task with four trial types:

| Trial type | Cue valence | Correct action | Pavlovian relation |
|---|---|---|---|
| Go-to-Win (GW) | +1 | Go | Congruent (PC) |
| NoGo-to-Avoid-Loss (NAL) | −1 | NoGo | Congruent (PC) |
| NoGo-to-Win (NW) | +1 | NoGo | Incongruent (PI) |
| Go-to-Avoid-Loss (GAL) | −1 | Go | Incongruent (PI) |

The blocks differ only in their proportion of congruent trials: medium conflict (MC) is 50% PC, high conflict (HC) is 30% PC, and low conflict (LC) is 70% PC. Trials are shuffled within each block. Feedback is currently **deterministic**: a correct response always gives +1 on win cues and 0 on loss cues.

## Model

The agent follows the RW + noise + Go bias + Pavlovian bias model (hBayesDM `gng_m3`; Guitart-Masip et al., 2012), with parameters ξ (noise), ε (learning rate), b (Go bias), π (Pavlovian bias), and ρ (reward sensitivity).

For cue *s* on trial *t*:

```
W_Go(s)   = Q_Go(s) + b + π · V(s)
W_NoGo(s) = Q_NoGo(s)
p(Go | s) = (1 − ξ) · σ(W_Go(s) − W_NoGo(s)) + ξ / 2
```

After the outcome *r*, the chosen action's value and the stimulus value are updated:

```
Q_a(s) ← Q_a(s) + ε · (ρ·r − Q_a(s))
V(s)   ← V(s)   + ε · (ρ·r − V(s))
```

Values persist across blocks and are never reset.

## Results so far

**Simulated behavior** (3 blocks × 1,000 trials; ξ = 0.10, ε = 0.15, b = 0.5, π = 1.2, ρ = 2.0). Accuracy is highest on GW (0.94), intermediate on GAL (0.83) and NAL (0.82), and near chance on NW (0.52). That is the expected signature of Go bias combined with Pavlovian bias.

**Parameter recovery** (one simulated agent, L-BFGS-B):

| | ξ | ε | b | π | ρ |
|---|---|---|---|---|---|
| True | 0.10 | 0.15 | 0.50 | 1.20 | 2.00 |
| Recovered | 0.07 | 0.11 | 0.52 | 1.14 | 1.99 |

**HMM block inference.** A 3-state HMM fit on (choice, outcome) separates the high-conflict block from the others almost perfectly. It does **not** separate medium from low conflict. Two of its states alternate with each other on nearly every trial, so they track trial-level variation rather than blocks. Adding cue valence to the observations did not produce a clean medium-conflict state either. A sliding-window comparison of PC and PI accuracy also failed to recover the blocks.

## Limitations and next steps

- Parameter recovery has been run for **one parameter set only**. A proper recovery study needs many sampled parameter sets, with recovered-vs-true correlations for each parameter.
- Feedback is deterministic. The standard task gives the correct outcome with 80% probability, which is still to be added.
- The HMM is a descriptive model of the agent's behavior, not a model of the agent's own inference. The thesis replaces it with a latent state inference learner (Zika et al., 2023) that infers states while it learns.
- The notebook outputs were generated on larger simulated datasets (`simulated_agent_5k.csv`, and a 20,000-trial set) that are not included here. Re-running them on the included data will give different numbers.
- The notebooks must be run in the folder that contains the CSV files. Some cells depend on variables defined later in the same notebook or in another notebook, so they will not run top to bottom yet.

## Data

`simulated data/raw/`:

| File | Contents |
|---|---|
| `blank_environment.csv` | 3,000-trial task sequence with no agent responses |
| `pure_task_environment.csv` | 300-trial task sequence with no agent responses |
| `simulated_agent_4000T.csv` | 3,000 simulated trials (despite the file name) |
| `simulated_agent_400T.csv` | 300 simulated trials (despite the file name) |

Columns: `Trial`, `Block`, `Conflict` (PC/PI), `Trial_Type` (GW/NAL/NW/GAL), `Cue_Valence`, `Optimal_Action`, `Agent_Choice`, `Agent_Reward`, `Correct`.

## Setup

Uses [uv](https://docs.astral.sh/uv/) with Python ≥ 3.11:

```bash
git clone https://github.com/Aswin-neuro/anxiety_dependent_learning_via_latent_state_inference.git
cd anxiety_dependent_learning_via_latent_state_inference
uv sync
uv run jupyter lab
```

Core dependencies: `numpy`, `pandas`, `scipy`, `hmmlearn`, `matplotlib`, `seaborn`.

## References

- Guitart-Masip, M., Huys, Q. J. M., Fuentemilla, L., Dayan, P., Duzel, E., & Dolan, R. J. (2012). Go and no-go learning in reward and punishment: Interactions between affect and effect. *NeuroImage, 62*(1), 154–166.
- Cavanagh, J. F., Eisenberg, I., Guitart-Masip, M., Huys, Q., & Frank, M. J. (2013). Frontal theta overrides Pavlovian learning biases. *Journal of Neuroscience, 33*(19), 8541–8548.
- Ahn, W.-Y., Haines, N., & Zhang, L. (2017). Revealing neurocomputational mechanisms of reinforcement learning and decision-making with the hBayesDM package. *Computational Psychiatry, 1*, 24–57.
- Zika, O., Wiech, K., Reinecke, A., Browning, M., & Schuck, N. W. (2023). Trait anxiety is associated with hidden state inference during aversive reversal learning. *Nature Communications, 14*. https://doi.org/10.1038/s41467-023-39825-3
- Rabiner, L. R. (1989). A tutorial on hidden Markov models and selected applications in speech recognition. *Proceedings of the IEEE, 77*(2), 257–286.

## Attribution

`models/gng_m3.stan` is copied unchanged from [hBayesDM](https://github.com/CCS-Lab/hBayesDM) (CCS Lab) and is licensed under GPL-3.0. Its internal "gng_m4" comment comes from the upstream file.

## Author

Aswin Pradeep, IISER Mohali · Decision Lab, IIT Kanpur

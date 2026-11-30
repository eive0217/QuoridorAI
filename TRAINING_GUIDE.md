# Phase 2 — Train the 84 → 64 → 64 → 57 network

Your 30 recorded human-vs-heuristic games are saved in `data/human_games.jsonl`.

## 1. Pull latest changes and install dependencies

```bash
python -m pip install -r requirements.txt
```

## 2. Check the network and data

```bash
python test_training_setup.py
```

The network has 84 input features, 64 + 64 hidden neurons, 57 canonical actions, and 13,305 trainable weights/biases.

## 3. Train on your gameplay (behavioral cloning)

```bash
python train_supervised.py
```

- Data split by **whole games**, by seeded shuffle: 24 training games and 6 validation games.
- All wins and losses are retained. Losses receive relative weight 0.3 in training; validation is unweighted.
- The target is the player's actual move, with illegal actions masked.
- Uses Adam and cross-entropy with early stopping on validation loss.
- The best policy weights are saved to `models/mini_quoridor.pth`.
- Validation accuracy measures action imitation, **not** winning ability.

## 4. Check gameplay strength

```bash
python evaluate.py --games 100 --opponent random
python evaluate.py --games 100 --opponent heuristic
```

Run `python main.py` and press **3** to play the trained neural AI.

## 5. Optional: further self-play reinforcement learning

Only after the supervised baseline is evaluated:

```bash
python train.py --init models/mini_quoridor.pth --episodes 3000
python evaluate.py --model models/mini_quoridor_rl.pth --games 100 --opponent heuristic
```

The self-play model is saved separately as `models/mini_quoridor_rl.pth` to preserve the supervised baseline. This is an experimental REINFORCE baseline, not guaranteed to become stronger.

## File roles

- `data_collection.py`: canonical 84-number input encoding, action reflection, human data recording.
- `neural_net.py`: neural network, action masking, network inference/checkpoint loading.
- `train_supervised.py`: human imitation training and validation.
- `train.py`: optional further REINFORCE self-play learning.
- `evaluate.py`: win/draw/loss statistics against standard bots.
- `main.py`: Pygame UI (press **3** for `models/mini_quoridor.pth`).

Note: Training runs on your own computer. Pushing source code to GitHub does **not** train or upload the resulting `.pth` model. The `models/*.pth` pattern is gitignored.

## Phase 3 — Improved REINFORCE experiment

The earlier 1,000-episode REINFORCE run reduced win rate against heuristic
from 50% to 38%. This version keeps the 84 → 64 → 64 → 57 network and changes
only the training/evaluation strategy.

Run:

```bash
python train.py --init models/mini_quoridor.pth --episodes 1000
```

- Relative route reward: reducing own shortest distance **and** increasing
  opponent's shortest distance are both useful, with clipping.
- Training opponents: self-play 40%, **frozen supervised model** 35%,
  heuristic 25%. The frozen model's weights do not change during training.
- Learning rate is 0.0001; optimizer is Adam.
- Evaluation every 200 episodes (20 games vs heuristic, alternating sides).
- The initial supervised model is also evaluated and copied to the best
  checkpoint. A new best is saved **only if the evaluation score improves**.
- `models/mini_quoridor_rl_best.pth` = best evaluated model.
- `models/mini_quoridor_rl_last.pth` = weights at last training episode.
- `models/mini_quoridor.pth` = original supervised model, unchanged.
- The old `mini_quoridor_rl.pth` from the previous experiment is untouched.

Compare with a larger evaluation (same opponent and seed):

```bash
python evaluate.py --model models/mini_quoridor.pth --games 100 --opponent heuristic
python evaluate.py --model models/mini_quoridor_rl_best.pth --games 100 --opponent heuristic
python evaluate.py --model models/mini_quoridor_rl_last.pth --games 100 --opponent heuristic
```

The evaluation now prints first/second player win rates and game progress.
A best checkpoint chosen from 20-game evaluations may not beat the supervised
baseline in 100-game tests, because evaluation is noisy; inspect full results.
This is an experimental baseline, not a guaranteed improvement. Training
runs locally after pulling these changes; the GitHub update does not execute it.

## Phase 4 — Reinforcement-learning-only continuation (current)

After the RL best checkpoint achieved 80% (seed 123, 100 games) and 73.5%
(seed 456, 200 games) vs heuristic, keep improving **that checkpoint**.
The earlier supervised weights are no longer used in normal game play or
as the default training starting point; they can be kept as an optional backup.

**Important:** Pull the updated code, and make sure the locally trained
`models/mini_quoridor_rl_best.pth` file is still present. Model weights are
not stored on GitHub.

```bash
python main.py
```

Press **3** for the best RL model.

To continue training from the existing RL model:

```bash
python train.py --episodes 1000
```

Defaults:
- Input: `models/mini_quoridor_rl_best.pth` (the best RL model already trained)
- Frozen opponent: an unchanging copy of **this same RL checkpoint**
- Output best: `models/mini_quoridor_rl_v2_best.pth`
- Output last: `models/mini_quoridor_rl_v2_last.pth`
- Existing `models/mini_quoridor_rl_best.pth` is **not overwritten**.
- Same network shape, relative shortest-path reward, opponent mixture, and
  periodic heuristic evaluation as Phase 3.
- This is a *new experiment*, not a guaranteed improvement.

Independent comparison:

```bash
python evaluate.py --model models/mini_quoridor_rl_best.pth --games 200 --opponent heuristic --seed 456
python evaluate.py --model models/mini_quoridor_rl_v2_best.pth --games 200 --opponent heuristic --seed 456
```

Check *first-player and second-player* results; the old best model won
47% as P0 and 100% as P1 on this seed. Only adopt v2 if its independent
evaluation is better, particularly on P0, without a material P1 regression.
If you adopt it, you can explicitly point `main.py` to the v2 checkpoint
or run a new training round using `--init models/mini_quoridor_rl_v2_best.pth`.

Historical Phase 2 and 3 instructions above are retained for reproducibility;
use this Phase 4 workflow for ongoing development.

## Phase 5 — Human side selection + hybrid opponent

Pull the latest code, then launch `python main.py`. The human can pick either side:

- **F**: human plays first (blue, bottom, P0). In hybrid mode the AI is
  second (red, top, P1) and uses the saved RL policy.
- **S**: human plays second (red, top, P1). In hybrid mode the AI plays
  first (blue, bottom, P0) and uses the deterministic-rule-style heuristic.
- **3**: choose hybrid AI (requires local
  `models/mini_quoridor_rl_best.pth`); **1**: random; **2**: heuristic.
- **R**: reset the game with the same selected AI and side.
- **M**: move/wall toggle; **H/V**: wall orientation, or use on-screen buttons.

The board is not rotated. Blue P0 always starts on bottom and moves up;
red P1 starts on top and moves down. The labels YOU/AI track selected side.
Switching sides or AI modes resets the current match. The old human-play
data logger is enabled only for human P0 vs heuristic, respecting the
original 30-game dataset cap.

This hybrid switch changes *which algorithm chooses AI actions*, not how
the RL model is trained. When the human is first, RL controls the AI;
when the human is second, heuristic controls the AI.

## Phase 6 — Explicit own-route and opponent-route rewards

`train.py` now assigns independently configurable rewards for:
- `own_gain = distance_before_me - distance_after_me` (positive if my route gets shorter)
- `foe_delay = distance_after_opponent - distance_before_opponent` (positive if their route gets longer)

The default per-action shaping is `0.04 * clip(own_gain, -3, 3) + 0.04 * clip(foe_delay, -3, 3) - 0.002`.
The win bonus remains +1; losing players receive -1 on their final recorded action.
These use BFS shortest route lengths respecting walls, not straight-line distances.
No change to the 84→64→64→57 policy network or saved checkpoint format.

After Git Pull, continue from your preferred existing RL checkpoint (here the
original `mini_quoridor_rl_best.pth`) into **new V3 files**:

```bash
python train.py --init models/mini_quoridor_rl_best.pth --episodes 1000 --own-weight 0.04 --opponent-weight 0.04
python evaluate.py --model models/mini_quoridor_rl_v3_best.pth --games 200 --opponent heuristic --seed 456
```

Outputs are `models/mini_quoridor_rl_v3_best.pth` and
`models/mini_quoridor_rl_v3_last.pth`. The input model stays untouched.
For a stronger emphasis on blocking, try an **independent** experiment with
`--opponent-weight 0.06` and distinct `--best` / `--last` output paths.
A higher reward does not guarantee a stronger policy; use held-out
evaluations and human games. `main.py` still loads
`models/mini_quoridor_rl_best.pth` unless explicitly changed.

## Phase 7 — Distance-aware decisions at play time

Added `lookahead.py`. When Hybrid AI plays as P1 in `main.py`
(it is the **second** player, so press **F** to be the human P0), it now:
1. Enumerates all **legal** moves and walls.
2. Applies each move on a copy of the board.
3. Calculates own and opponent shortest-path changes with BFS, respecting walls.
4. Scores own progress and opponent obstruction, slightly penalizing walls spent
   and using the trained RL policy only as a small tie breaker.
5. For the four most promising candidates, evaluates **all immediate legal
   opponent replies** and selects the safest resulting position.

This is inference-time planning; it does **not** retrain or overwrite the RL
weights and can take noticeably longer per turn than plain model inference.
The first-player Hybrid AI remains heuristic, as previously requested.

After pulling the code, check the planner on both player sides:

```bash
python test_lookahead.py
```

Compare neural-only decisions vs neural+lookahead on the SAME model:

```bash
python evaluate.py --model models/mini_quoridor_rl_v3_last.pth --games 50 --opponent heuristic --seed 456
python evaluate.py --model models/mini_quoridor_rl_v3_last.pth --games 50 --opponent heuristic --seed 456 --planner
```

`--planner` is optional and off by default, so historical evaluations are
comparable. Planners may help with the route objective but cannot guarantee
a higher win rate; shortest-route calculations ignore pawn occupation when
evaluating distances (the game move generator still enforces pawn moves).

## Final UI controls (updated)

The Pygame application now launches **Hybrid AI automatically**; the old
Random / Heuristic / Hybrid mode switching keys (1/2/3) have been removed.

- Press **1** to play first (human blue P0, AI red P1 using RL + lookahead).
- Press **2** to play second (human red P1, AI blue P0 using heuristic).
- Press **R** to restart with the same side.
- Press **M** to enter Move mode; **H** to place horizontal walls;
  **V** to place vertical walls.
- The three clickable bottom buttons display
  **Move - M**, **Wall H - H**, and **Wall V - V**.
- Text is rasterized at 2x font size then smoothly downscaled to the
  original UI dimensions; quality depends on platform display scaling.
- The RL checkpoint used in the current game is
  `models/mini_quoridor_rl_v3_last.pth`; keep this file in the local
  `models` folder, because checkpoints are not committed to GitHub.

Earlier key descriptions above are historical, not current.

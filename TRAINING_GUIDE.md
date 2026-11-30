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

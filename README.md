# Chain Reaction AI Bot

An AI bot for the Chain Reaction (Critical Mass) board game featuring a highly optimized alpha-beta search engine.

## Features

### Production Bot (`critical_mass_bot.py`)
A production-ready heuristic bot with 10+ major optimizations:

- **Alpha-Beta Negamax** with fail-soft implementation
- **Transposition Table** (500K entries) with Zobrist hashing
- **Iterative Deepening** with phase-dependent depth (12/14/18)
- **Quiescence Search** (6-ply capture search)
- **Killer & History Heuristics** for move ordering
- **Win-in-2 Detector** for forced wins
- **Performance Optimizations**:
  - Bytearray seen sets (~3× faster)
  - Incremental cell counters
  - Static futility pruning
  - Late Move Reduction (LMR)
  - Aspiration windows
  - Opening book (16 moves)
  - Dominance bonus + isolation penalty

## Quick Start

```python
from critical_mass_bot import get_move

# state: 12x8 grid of (player_id or None, orb_count)
state = [[(None, 0) for _ in range(8)] for _ in range(12)]
move = get_move(state, player_id=0)  # Returns (row, col)
```

## Board Rules
- 12×8 grid (96 cells)
- Each cell's critical mass = number of neighbors (2-4)
- Players take turns placing atoms
- Cell explodes when reaching critical mass
- Win by eliminating opponent's cells

## Project Structure

```
├── critical_mass_bot.py           # Production heuristic bot (1064 lines)
├── chain-reaction-rl-pipeline/    # WIP: RL training pipeline
│   └── README.md                  # RL pipeline details
├── chain-reaction-rl/             # WIP: RL components
│   ├── bot.py                     # Game engine
│   ├── nn.py                      # Neural network
│   ├── self_play.py               # MCTS self-play
│   ├── train.py                   # Training loop
│   └── chain_reaction_train.ipynb # Kaggle notebook
└── LICENSE                        # MIT License
```

## Evaluation Features
- Phase-weighted coefficients (early/mid/late game)
- Cell/orb counts, position values
- Critical atoms (at/near capacity)
- Chain potential, vulnerability, isolation
- Dominance bonus (late-game snowball)

## RL Pipeline (Work in Progress)

The `chain-reaction-rl-pipeline/` folder contains a reinforcement learning pipeline:
- **ChainReactionNet**: ResNet-style architecture with SE blocks
- **MCTS Self-Play**: GPU-accelerated batch MCTS
- **Kaggle Notebook**: Ready-to-run training on GPU

See `chain-reaction-rl-pipeline/README.md` for details.

## Features

- Alpha-Beta Negamax Search
- Transposition Tables (Zobrist Hashing)
- Iterative Deepening
- Quiescence Search
- Reinforcement Learning Pipeline
- Monte Carlo Tree Search (MCTS)
- Neural Network Training

---

## AI Architecture

Critical-Mass uses a hybrid AI architecture:

1. Classical Game AI
   - Alpha-Beta Pruning
   - Negamax Search
   - Move Ordering

2. Reinforcement Learning
   - Self-play training
   - Neural network evaluation
   - Policy optimization

3. Performance Optimizations
   - Transposition Tables
   - Zobrist Hashing
   - Iterative Deepening
---

## Future Improvements

- Parallel Search
- GPU Training
- Opening Book
- Improved Heuristics

## License
MIT License - See LICENSE file

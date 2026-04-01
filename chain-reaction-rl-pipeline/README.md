# Chain Reaction AI Bot

An AI bot for the Chain Reaction (Critical Mass) board game featuring a highly optimized alpha-beta search engine and an RL training pipeline.

## Features

### Heuristic Bot (`critical_mass_bot.py`)
- **Alpha-Beta Negamax** with fail-soft implementation
- **Transposition Table** (500K entries) with Zobrist hashing
- **Iterative Deepening** with phase-dependent depth (12/14/18)
- **Quiescence Search** (6-ply capture search)
- **Killer & History Heuristics** for move ordering
- **Win-in-2 Detector** for forced wins
- **10+ Performance Optimizations** including bytearray seen sets, incremental counters, static futility pruning, LMR, aspiration windows

### RL Pipeline (`chain-reaction-rl/`)
- **ChainReactionNet**: ResNet-style architecture with SE blocks
- **MCTS Self-Play**: GPU-accelerated batch MCTS
- **Kaggle Notebook**: Ready-to-run training on GPU

## Quick Start

```python
from critical_mass_bot import get_move

# state: 12x8 grid of (player_id or None, orb_count)
state = [[(None, 0) for _ in range(8)] for _ in range(12)]
move = get_move(state, player_id=0)  # Returns (row, col)
```

## Board
- 12×8 grid (96 cells)
- Each cell's critical mass = number of neighbors (2-4)
- Players take turns placing atoms
- Cell explodes when reaching critical mass
- Win by eliminating opponent

## Files

| File | Description |
|------|-------------|
| `critical_mass_bot.py` | Production-ready heuristic bot |
| `chain-reaction-rl/bot.py` | Game engine |
| `chain-reaction-rl/nn.py` | Neural network |
| `chain-reaction-rl/self_play.py` | MCTS self-play |
| `chain-reaction-rl/train.py` | Training loop |
| `chain-reaction-rl/chain_reaction_train.ipynb` | Kaggle notebook |

## Evaluation Features
- Phase-weighted coefficients (early/mid/late game)
- Cell/orb counts, position values
- Critical atoms (at/near capacity)
- Chain potential, vulnerability, isolation
- Dominance bonus (late-game snowball)

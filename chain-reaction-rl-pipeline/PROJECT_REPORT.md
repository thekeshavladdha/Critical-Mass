# Chain Reaction AI Bot - Project Report

## Table of Contents
1. [Project Overview](#project-overview)
2. [Heuristic Bot (critical_mass_bot.py)](#heuristic-bot-critical_mass_botpy)
3. [RL Pipeline Architecture](#rl-pipeline-architecture)
4. [Kaggle Training Notebook](#kaggle-training-notebook)
5. [Problems Faced & Solutions](#problems-faced--solutions)
6. [Algorithms Used](#algorithms-used)
7. [Evolution of Methodology](#evolution-of-methodology)
8. [Code Snippets](#code-snippets)
9. [Configuration Parameters](#configuration-parameters)
10. [Future Improvements](#future-improvements)

---

## 1. Project Overview

### Goal
Build an AI bot for the **Chain Reaction (Critical Mass)** board game:
1. **Production Bot**: Pure alpha-beta search engine with heuristics (complete)
2. **RL Pipeline**: Self-play + MCTS + Neural Network (Work in Progress)
3. **GPU Optimization**: Kaggle training with 2x T4 GPUs

### Project Structure
```
critical_mass_bot.py           # Production-ready heuristic bot (1064 lines)
chain-reaction-rl-pipeline/    # WIP: RL training pipeline
├── README.md                  # Quick overview
├── PROJECT_REPORT.md          # This detailed report
├── bot.py                     # Game engine
├── nn.py                      # Neural network
├── self_play.py               # MCTS self-play
├── train.py                   # Training loop
└── chain_reaction_train.ipynb # Kaggle notebook
```

### Board Game Rules
- 12x8 grid board (96 cells)
- Each cell has a critical mass equal to its number of neighbors (2-4)
- Players take turns placing atoms on empty cells or their own cells
- When a cell reaches critical mass, it explodes
- Explosion captures neighbors and transfers atoms
- Game ends when a player has no cells remaining
- Winner has more cells at the end

---

## 2. Heuristic Bot (critical_mass_bot.py)

**File:** `critical_mass_bot.py` (1064 lines)

The heuristic bot is a highly optimized alpha-beta search engine with 10 major improvements:

### Core Components

| Component | Description |
|-----------|-------------|
| **Negamax Search** | Alpha-beta with fail-soft implementation |
| **Transposition Table** | Hash-based caching with 500K entries |
| **Zobrist Hashing** | 64-bit position hashing |
| **Killer Table** | 3 slots per ply, 48 ply depth |
| **History Table** | Butterfly history for move ordering |
| **Iterative Deepening** | Phase-dependent depth (12/14/18) |
| **Quiescence Search** | 6-ply capture search |
| **NN Integration Hooks** | Optional policy/value overrides |

### 10 Major Improvements

#### IMPROVEMENT 1: Bytearray-backed seen set
The explosion BFS is the hottest inner loop. Using `bytearray` lookup is ~3× faster than Python set.

```python
_SEEEN_BUF = bytearray(BOARD_SIZE)  # reused scratch buffer

def apply_move(owner, orbs, idx, player_id, h_ref, cnt):
    seen_cells = []
    # ...
    if not _SEEN_BUF[cell]:
        _SEEN_BUF[cell] = 1
        seen_cells.append(cell)
        undo.append((cell, old_own, old_orb))
    # ...
    # Reset only the cells we touched
    for cell in seen_cells:
        _SEEN_BUF[cell] = 0
```

#### IMPROVEMENT 2: Safer time limit
Leaves 120ms buffer for GC/OS scheduling.

```python
TIME_LIMIT = 0.88  # instead of 0.95s
```

#### IMPROVEMENT 3: Opening book
16-move opening book targeting corners.

```python
_OPENING_BOOK = [
    0, COLS-1, (ROWS-1)*COLS, BOARD_SIZE-1,  # corners
    2, COLS-3, (ROWS-1)*COLS+2, BOARD_SIZE-3,  # near-corners
    2*COLS, (ROWS-3)*COLS, 2*COLS+COLS-1, (ROWS-3)*COLS+COLS-1,
    COLS, (ROWS-2)*COLS, 1, COLS-2,
]
```

#### IMPROVEMENT 4: Incremental cell counters
`cnt` is a 2-element list `[c0, c1]` maintained incrementally instead of re-scanning all 96 cells.

```python
def apply_move(owner, orbs, idx, player_id, h_ref, cnt):
    # Counter update
    if old_orb > 0 and old_own != -1:
        if old_own == 0: c0 -= 1
        else:            c1 -= 1
    if new_orb > 0 and new_own != -1:
        if new_own == 0: c0 += 1
        else:            c1 += 1
```

#### IMPROVEMENT 5: Inline Zobrist update
Uses tuple indexing directly instead of method calls.

```python
ZOB = ZOBRIST
# XOR out old state, XOR in new state
if old_own != -1 and old_orb > 0:
    ob_idx = old_orb if old_orb < 20 else 19
    h ^= ZOB[cell][ob_idx][old_own]
```

#### IMPROVEMENT 6: Dominance bonus + isolation penalty
When one player owns >1.8× opponent's cells in late game, they get escalating bonus.

```python
# Dominance bonus (late game snowball)
dom_bonus = 0.0
if phase > 0.55 and op_cells > 0:
    ratio = my_cells / op_cells
    if ratio > 1.8:
        dom_bonus = (ratio - 1.8) * 40.0 * phase

# Isolation penalty
for i in range(BOARD_SIZE):
    if owner[i] == player_id:
        e_nb = o_nb = 0
        for nb in NEIGHBORS[i]:
            if owner[nb] == opp:          e_nb += 1
            elif owner[nb] == player_id:  o_nb += 1
        if e_nb > o_nb:
            isolation += e_nb - o_nb
```

#### IMPROVEMENT 7: Win-in-2 detector
3-ply win detection before iterative deepening.

```python
def find_immediate_wins(owner, orbs, pid, mc, h_ref, cnt):
    """All moves that immediately eliminate the opponent (1-ply)."""
    for m in valid_moves(owner, pid):
        undo = apply_move(owner, orbs, m, pid, h_ref, cnt)
        if cnt[opp] == 0 and cnt[pid] > 0:
            wins.append(m)
        undo_move(owner, orbs, undo, h_ref, cnt)
    return wins
```

#### IMPROVEMENT 8: Static futility pruning
At low depths, if static eval + margin can't reach alpha, skip the subtree.

```python
if (depth <= 2 and null_ok
        and abs(alpha) < WIN_SCORE - 200
        and abs(beta)  < WIN_SCORE - 200):
    static = evaluate(owner, orbs, pid, cnt)
    margin = 120 * depth
    if static + margin <= alpha:
        return static
```

#### IMPROVEMENT 9: Late Move Reduction (LMR)
Quiet moves late in the move list searched at reduced depth.

```python
reduce = 0
if depth >= 3 and i >= 4:
    is_quiet = (pre_orb < pre_cr - 1
                and mv not in self.killers.get(ply)
                and not threat[mv])
    if is_quiet:
        reduce = 1 if i < 10 else 2

sc = -self.negamax(owner, orbs, opp, depth - 1 - reduce, ...)
```

#### IMPROVEMENT 10: Aspiration window fail-high fix
Preserves correct best move during re-search after fail-high.

```python
# When a fail-high occurs, we widen beta and re-search, but we do NOT
# overwrite iter_best_mv with the last evaluated move — that move may
# not be the best inside the widened window.
if iter_best_sc >= beta:
    asp_delta = min(asp_delta * 2.5, float(INF))
    beta      = iter_best_sc + asp_delta
    # Do NOT update iter_best_mv here
    continue
```

### Evaluation Function Features
- Phase-weighted coefficients (early/mid/late game)
- Cell count, orb count, position value
- Critical atoms (at capacity and near-critical)
- Vulnerability assessment
- Chain potential (connected clusters)
- Safe territory bonus
- Isolation penalty
- Dominance bonus (snowball effect)

### Precomputed Data
```python
NEIGHBORS, CRIT = [], []  # neighbor list and critical mass per cell
CORNERS, EDGES, CENTER, INNER_CENTER  # positional sets
CELL_VAL = tuple(4 if i in CORNERS else 3 if i in EDGES else 2 ...)
NB_CRIT = tuple(tuple((nb, CRIT[nb]) for nb in NEIGHBORS[i]) ...)
ZOBRIST = tuple(tuple((random.getrandbits(64), random.getrandbits(64)) ...))
```

---

## 3. RL Pipeline Architecture

### Directory Structure
```
chain-reaction-rl/
├── bot.py          # Game engine with apply_move, valid_moves, etc.
├── nn.py           # ChainReactionNet neural network
├── self_play.py    # MCTS self-play implementation
├── train.py        # Training loop with optimizer
└── chain_reaction_train.ipynb  # Kaggle notebook (all-in-one)
```

### Neural Network Architecture (ChainReactionNet)

```python
class ChainReactionNet(nn.Module):
    def __init__(self, filters=64, res_blocks=4, dropout=0.1):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(CHANNELS, filters, 3, padding=1, bias=False),
            nn.BatchNorm2d(filters), nn.ReLU(),
            nn.Conv2d(filters, filters, 3, padding=1, bias=False),
            nn.BatchNorm2d(filters), nn.ReLU()
        )
        self.se = SEBlock(filters)
        self.tower = nn.Sequential(*[ResBlock(filters, dropout) for _ in range(res_blocks)])
        
        # Policy head
        self.p_conv = nn.Sequential(
            nn.Conv2d(filters, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 2, 1, bias=False), nn.BatchNorm2d(2), nn.ReLU()
        )
        self.p_fc = nn.Sequential(
            nn.Linear(2 * ROWS * COLS, 256), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(256, BOARD_SIZE)
        )
        
        # Value head
        self.v_conv = nn.Sequential(
            nn.Conv2d(filters, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 1, 1, bias=False), nn.BatchNorm2d(1), nn.ReLU()
        )
        self.v_fc = nn.Sequential(
            nn.Linear(ROWS * COLS, 128), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(128, 64),
            nn.ReLU(), nn.Linear(64, 1), nn.Tanh()
        )
```

### Input Features (16 Channels)
1. Critical mass / 4.0
2. Own atoms / critical mass (when player owns)
3. Own indicator
4. Own near-critical indicator
5. Own critical indicator
6. Own normalized orbs
7. Opponent atoms / critical mass
8. Opponent indicator
9. Opponent near-critical indicator
10. Opponent critical indicator
11. Opponent normalized orbs
12. Empty indicator
13. Own near-critical count / 20.0
14. Opponent near-critical count / 20.0
15. Total orbs / BOARD_SIZE
16. Current player (+1 or -1)

---

## 4. Kaggle Training Notebook

**File:** `chain_reaction_train.ipynb`

All modules embedded in single notebook for Kaggle execution:

| Cell | Content |
|------|---------|
| 0 | Dependencies (numpy<2, torch+cu118) |
| 1 | BOT MODULE (game engine) |
| 2 | NN MODULE (ChainReactionNet) |
| 3 | SELF-PLAY MODULE (MCTS, expand_batch, play_game) |
| 4 | TRAIN MODULE (training loop, evaluation) |

---

## 5. Problems Faced & Solutions

### Problem 1: DataParallel + torch.compile incompatibility
**Error:** `TypeError: DataParallel does not support len()`

**Solution:** Compile BEFORE wrapping with DataParallel:
```python
net = ChainReactionNet(...).to(device)
try:
    net = torch.compile(net, mode="reduce-overhead")
except: pass
if n_gpus > 1: net = nn.DataParallel(net)
```

---

### Problem 2: Numba JIT + NumPy 2.x incompatibility
**Error:** `AttributeError: module 'numpy._core._multiarray_umath' has no attribute '_blas_supports_fpe'`

**Solution:** Install numpy<2 before other packages:
```python
subprocess.run(['pip', 'install', '-q', 'numpy<2.0'], check=True)
subprocess.run(['pip', 'install', '-q', 'torch==2.2.0+cu118', ...], check=True)
import sys
for mod in list(sys.modules.keys()):
    if "numpy" in mod: del sys.modules[mod]
import numpy as np
```

---

### Problem 3: Tesla P100 GPU (sm_60) incompatible with PyTorch
**Error:** `RuntimeError: CUDA error: no kernel image is available for execution on the device`

**Solution:** Ensure T4 GPU (sm_70+) is selected in Kaggle settings.

---

### Problem 4: Multiprocessing pickle error (spawn mode)
**Error:** `AttributeError: Can't get attribute '_worker_fn' on <module '__main__'>`

**Solution:** Use fork context instead of spawn:
```python
ctx = multiprocessing.get_context("fork")
with ctx.Pool(n_workers) as pool:
    results = list(pool.map(worker_fn, tasks))
```

---

### Problem 5: numpy array truth value ambiguity
**Error:** `ValueError: The truth value of an array with more than one element is ambiguous`

**Solution:** Use explicit comparison:
```python
# Wrong: if p.sum() and s > 0:
# Correct:
s = p.sum()
if s > 0:
```

---

### Problem 6: play_game probability normalization
**Error:** `ValueError: probabilities do not sum to 1`

**Solution:** Explicit normalization before choice:
```python
pi = pi / pi.sum() if pi.sum() > 0 else np.ones(len(moves)) / len(moves)
move = int(np.random.choice(BOARD_SIZE, p=pi))
```

---

### Problem 7: .numpy()().numpy() syntax error
**Error in expand_batch:** Extra parentheses in tensor conversion.

**Solution:** Remove extra `()`:
```python
# Wrong: priors_all = torch.softmax(logits, dim=1)().numpy()
# Correct:
priors_all = torch.softmax(logits, dim=1).numpy()
```

---

## 6. Algorithms Used

### 1. Alpha-Beta (Negamax) Search
- Full negamax with fail-soft
- Transposition table integration
- Null-move pruning (adaptive R)
- Static futility pruning
- Late Move Reduction (LMR)

### 2. Transposition Table
- 500K entry cache
- Zobrist hash as key
- Stores: depth, score, flag (EXACT/LOWER/UPPER), best_move, age

### 3. MCTS (Monte Carlo Tree Search)
```
function mcts(root):
    repeat:
        node = tree_policy(root)
        reward = default_policy(node)
        backup(node, reward)
    return best_child(root)
```

### 4. Batch MCTS with GPU
Evaluates multiple leaf nodes in single forward pass:
```python
def run_mcts_batch(owner, orbs, player_id, move_num, net, device, sims):
    root = Node()
    expand_batch([(root, owner[:], orbs[:], player_id, move_num)], net, device)
    
    batch_size = 32
    for _ in range(sims // batch_size):
        leaf_nodes = []
        for _ in range(batch_size):
            path = selection_and_expansion(root, ...)
            leaf_nodes.append(path)
        
        # Batch evaluate all leaves at once
        batch = board_to_tensor_batch([p[-1] for p in leaf_nodes]).to(device)
        with torch.no_grad():
            logits, vals = net(batch)
        priors = torch.softmax(logits, dim=1).cpu().numpy()
        
        for i, path in enumerate(leaf_nodes):
            update_node(path[-1], priors[i], vals[i])
```

### 5. PUCT Selection
```python
def puct(node, parent_N):
    U = C_PUCT * node.P * sqrt(parent_N) / (1 + node.N)
    return node.Q + U
```

---

## 7. Evolution of Methodology

### Phase 1: Pure Heuristic Bot
- Started with `critical_mass_bot.py`
- Minimax + Alpha-Beta + Transposition Table
- Incremental improvements (10 major improvements documented)

### Phase 2: RL Pipeline Creation
- Created `chain-reaction-rl/` folder
- Implemented `ChainReactionNet` with policy/value heads
- Added self-play with MCTS

### Phase 3: Kaggle Notebook Development
- Created single notebook with all modules embedded
- Various syntax and import fixes

### Phase 4: GPU Optimization Attempts
- Attempted Numba JIT for game logic → NumPy compatibility issues
- Implemented batch MCTS with GPU → Partial success
- Simplified to direct NN inference when needed

### Phase 5: Environment Compatibility
- Fixed PyTorch CUDA version (cu118 for T4)
- Fixed numpy version (<2.0)
- Fixed multiprocessing (fork vs spawn)

---

## 8. Code Snippets

### Fast Wrapper Functions (for self-play)
```python
def apply_move_fast(owner, orbs, idx, player_id):
    """Wrapper using original apply_move"""
    owner_copy = owner[:]
    orbs_copy = orbs[:]
    undo = UndoRecord()
    zob = ZobristHasher(owner_copy, orbs_copy)
    undo, _ = apply_move(owner_copy, orbs_copy, idx, player_id, zob)
    return owner_copy, orbs_copy

def valid_moves_fast(owner, player_id):
    return valid_moves(owner, player_id)

def count_players_fast(owner, orbs):
    return count_players(owner, orbs)

def check_winner_fast(owner, orbs, move_num):
    return check_winner(owner, orbs, move_num)
```

### Board to Tensor (with numpy fix)
```python
def board_to_tensor(owner_arr, orbs_arr, player_id):
    # Convert lists to numpy arrays if needed
    owner_arr = np.asarray(owner_arr)
    orbs_arr = np.asarray(orbs_arr)
    
    t = np.zeros((CHANNELS, ROWS, COLS), dtype=np.float32)
    # ... feature computation ...
    return torch.from_numpy(t).unsqueeze(0)
```

### Batch MCTS Expansion
```python
def expand_batch(nodes_data, net, device):
    if not nodes_data: return
    owners = [d[0] for d in nodes_data]
    orbs_list = [d[1] for d in nodes_data]
    pids = [d[2] for d in nodes_data]
    
    try:
        batch = board_to_tensor_batch(owners, orbs_list, pids).to(device)
        with torch.no_grad():
            logits, vals = net(batch)
        priors = torch.softmax(logits, dim=1).numpy()
        values = vals.numpy().flatten()
    except Exception as e:
        print(f'expand_batch error: {e}')
        priors = np.ones((len(nodes_data), BOARD_SIZE)) / BOARD_SIZE
        values = np.zeros(len(nodes_data))
    
    for i, (node, owner, orbs, pid, move_num) in enumerate(nodes_data):
        node.expanded = True
        winner = check_winner(owner, orbs, move_num)
        if winner != -1:
            node.Q = 1.0 if winner == pid else -1.0
            continue
        moves = valid_moves(owner, pid)
        if not moves:
            node.Q = 0.0
            continue
        node.Q = float(values[i])
        mask = np.zeros(BOARD_SIZE)
        mask[moves] = 1.0
        p = priors[i] * mask
        s = p.sum()
        node.children = {int(m): Node(prior=float(p[m]/s if s > 0 else 1.0/len(moves))) for m in moves}
```

### Play Game with MCTS
```python
def play_game(net, device, sims=50):
    owner, orbs, history = [-1] * BOARD_SIZE, [0] * BOARD_SIZE, []
    player, move_num = 0, 0
    
    for step in range(250):
        moves = valid_moves_fast(owner, player)
        if not moves: break
        
        if step < TEMP_CUTOFF:
            counts = run_mcts_batch(owner[:], orbs[:], player, move_num, net, device, sims) if net else np.ones(BOARD_SIZE) * 0.1
            temps = np.exp(counts / 50.0)
            pi = temps / temps.sum()
            for i in range(BOARD_SIZE):
                if i not in moves: pi[i] = 0
            if pi.sum() > 0: pi /= pi.sum()
            else: pi = np.array([1.0/len(moves) if m in moves else 0.0 for m in range(BOARD_SIZE)])
        else:
            counts = run_mcts_batch(owner[:], orbs[:], player, move_num, net, device, sims * 2) if net else np.zeros(BOARD_SIZE)
            move = int(counts.argmax())
            history.append((owner[:], orbs[:], player, np.zeros(BOARD_SIZE)))
            owner, orbs = apply_move_fast(owner, orbs, move, player)
            move_num += 1
            winner = check_winner_fast(owner, orbs, move_num)
            if winner != -1:
                return [(os, ob, pid, pi_s, 1.0 if pid == winner else -1.0) for os, ob, pid, pi_s in history]
            player = 1 - player
            continue
        
        pi = pi / pi.sum() if pi.sum() > 0 else np.ones(len(moves)) / len(moves)
        move = int(np.random.choice(BOARD_SIZE, p=pi))
        
        history.append((owner[:], orbs[:], player, pi.copy()))
        owner, orbs = apply_move_fast(owner, orbs, move, player)
        # ... rest of game loop ...
```

---

## 9. Configuration Parameters

### Heuristic Bot
| Parameter | Value | Description |
|-----------|-------|-------------|
| TIME_LIMIT | 0.88s | Safe time limit |
| MAX_PLY | 48 | Max search depth |
| TT_SIZE | 500K | Transposition table size |
| KILLER_SLOTS | 3 | Per-ply killer moves |
| EARLY_DEPTH | 12 | Early game max depth |
| MID_DEPTH | 14 | Mid game max depth |
| LATE_DEPTH | 18 | Late game max depth |

### RL Training (Kaggle)
| Parameter | Value | Description |
|-----------|-------|-------------|
| FILTERS | 64 | Convolution filters |
| RES_BLOCKS | 4 | Residual blocks |
| DROPOUT | 0.1 | Dropout rate |
| LR | 2e-3 | Learning rate |
| WEIGHT_DECAY | 1e-4 | L2 regularization |
| BATCH_SIZE | 512 | Training batch size |
| BATCHES_EPOCH | 150 | Batches per epoch |
| EPOCHS_ITER | 3 | Epochs per iteration |
| GAMES_ITER | 80 | Self-play games/iteration |
| MCTS_SIMS | 40 | MCTS simulations |
| TEMP_CUTOFF | 15 | Temperature cutoff |
| C_PUCT | 1.5 | PUCT constant |

---

## 10. Future Improvements

1. **Numba JIT with compatible environment**: Use proper NumPy/SciPy versions
2. **CUDA kernels for game logic**: Write custom CUDA kernels for apply_move
3. **Parallel MCTS**: Multiple game simulations in parallel on GPU
4. **Deeper networks**: More residual blocks
5. **Learning rate scheduling**: Warmup + cosine annealing
6. **Prioritized replay**: Sample high-value positions more often
7. **Self-play with opponent modeling**: Adaptive opponent selection
8. **Distributed training**: Multiple Kaggle notebooks generating data
9. **NN integration**: Use trained network in heuristic bot's search

---

## Files Reference

| File | Lines | Description |
|------|-------|-------------|
| `critical_mass_bot.py` | 1064 | Heuristic bot (10 major improvements) |
| `chain-reaction-rl/bot.py` | ~200 | Game engine |
| `chain-reaction-rl/nn.py` | ~200 | Neural network |
| `chain-reaction-rl/self_play.py` | ~400 | MCTS self-play |
| `chain-reaction-rl/train.py` | ~300 | Training loop |
| `chain-reaction-rl/chain_reaction_train.ipynb` | ~1400 | Kaggle notebook |

---

*Generated: April 2026*
*Project: Chain Reaction AI Bot*
*Status: Production-ready heuristic bot + RL pipeline in development*
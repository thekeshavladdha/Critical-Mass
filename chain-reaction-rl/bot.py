from collections import deque
import time
import random
import math

_nn_policy_fn = None
_nn_value_fn = None
USE_NN = False

ROWS, COLS = 12, 8
BOARD_SIZE = 96

NEIGHBORS, CRIT = [], []
for r in range(ROWS):
    for c in range(COLS):
        idx = r * COLS + c
        nbs = []
        if r > 0: nbs.append((r-1)*COLS + c)
        if r < ROWS-1: nbs.append((r+1)*COLS + c)
        if c > 0: nbs.append(r*COLS + c-1)
        if c < COLS-1: nbs.append(r*COLS + c+1)
        NEIGHBORS.append(tuple(nbs))
        CRIT.append(len(nbs))
NEIGHBORS, CRIT = tuple(NEIGHBORS), tuple(CRIT)

CORNERS = {0, COLS-1, (ROWS-1)*COLS, BOARD_SIZE-1}
EDGES = {i for i in range(BOARD_SIZE) if (i//COLS==0 or i//COLS==ROWS-1 or i%COLS==0 or i%COLS==COLS-1) and i not in CORNERS}
CENTER = {i for i in range(BOARD_SIZE) if 3<=(i//COLS)<=4 and 2<=(i%COLS)<=5}
INNER_CENTER = {i for i in range(BOARD_SIZE) if 4<=(i//COLS)<=5 and 3<=(i%COLS)<=4}

random.seed(42)
ZOBRIST = [[[random.getrandbits(64) for _ in range(2)] for _ in range(20)] for _ in range(BOARD_SIZE)]

TIME_LIMIT = 0.95
INF = float('inf')

TIME_CONTROL = {
    'early': {'depth': 12, 'time_pct': 0.15},
    'mid': {'depth': 14, 'time_pct': 0.35},
    'late': {'depth': 16, 'time_pct': 0.50}
}

class ZobristHasher:
    __slots__ = ['hash_value']
    
    def __init__(self, owner, orbs, counts=None):
        self.hash_value = 0
        if counts is not None:
            p0, p1 = counts
            for i in range(BOARD_SIZE):
                if owner[i] != -1:
                    ob = min(orbs[i], 19)
                    self.hash_value ^= ZOBRIST[i][ob][owner[i]]
        else:
            for i in range(BOARD_SIZE):
                if owner[i] != -1:
                    ob = min(orbs[i], 19)
                    self.hash_value ^= ZOBRIST[i][ob][owner[i]]
    
    def update_cell(self, idx, owner_old, orbs_old, owner_new, orbs_new):
        orbs_old = min(int(orbs_old), 19)
        orbs_new = min(int(orbs_new), 19)
        if owner_old != -1: self.hash_value ^= ZOBRIST[idx][orbs_old][owner_old]
        if owner_new != -1: self.hash_value ^= ZOBRIST[idx][orbs_new][owner_new]
    
    def get_hash(self): return self.hash_value

class UndoRecord:
    __slots__ = ['changes']
    
    def __init__(self):
        self.changes = []
    
    def record(self, idx, owner_old, orbs_old):
        for i, (existing_idx, _, _) in enumerate(self.changes):
            if existing_idx == idx:
                self.changes[i] = (idx, owner_old, orbs_old)
                return
        self.changes.append((idx, owner_old, orbs_old))
    
    def undo(self, owner, orbs):
        for idx, ow, ob in reversed(self.changes):
            owner[idx] = ow
            orbs[idx] = ob

def idx_to_rc(idx): return idx // COLS, idx % COLS
def rc_to_idx(r, c): return r * COLS + c

def parse_state(state, player_id):
    owner = [-1] * BOARD_SIZE
    orbs = [0] * BOARD_SIZE
    for r in range(ROWS):
        for c in range(COLS):
            oid, cnt = state[r][c]
            idx = rc_to_idx(r, c)
            owner[idx] = -1 if oid is None else int(oid)
            orbs[idx] = int(cnt)
    return owner, orbs

def apply_move(owner, orbs, idx, player_id, zobrist):
    undo = UndoRecord()
    saved_hash = zobrist.hash_value
    
    old_owner, old_orbs = owner[idx], orbs[idx]
    owner[idx] = player_id
    orbs[idx] += 1
    undo.record(idx, old_owner, old_orbs)
    zobrist.update_cell(idx, old_owner, old_orbs, player_id, min(orbs[idx], 19))
    
    queue = deque([idx])
    visited = {idx}
    
    while queue:
        cell = queue.popleft()
        if orbs[cell] < CRIT[cell]:
            continue
        
        old_orbs_cell = orbs[cell]
        old_owner_cell = owner[cell]
        orbs[cell] -= CRIT[cell]
        
        if old_orbs_cell > 0 and orbs[cell] == 0:
            new_owner_cell = -1
        else:
            new_owner_cell = old_owner_cell
        
        if new_owner_cell != old_owner_cell:
            undo.record(cell, old_owner_cell, old_orbs_cell)
            zobrist.update_cell(cell, old_owner_cell, old_orbs_cell, new_owner_cell, min(orbs[cell], 19))
            owner[cell] = new_owner_cell
        
        for nb in NEIGHBORS[cell]:
            if nb in visited:
                continue
            
            old_owner_nb = owner[nb]
            old_orbs_nb = orbs[nb]
            owner[nb] = player_id
            orbs[nb] += 1
            
            undo.record(nb, old_owner_nb, old_orbs_nb)
            zobrist.update_cell(nb, old_owner_nb, old_orbs_nb, player_id, min(orbs[nb], 19))
            
            visited.add(nb)
            
            if orbs[nb] >= CRIT[nb]:
                queue.append(nb)
    
    return undo, saved_hash

def valid_moves(owner, player_id):
    return [i for i in range(BOARD_SIZE) if owner[i] in (-1, player_id)]

def count_players(owner, orbs):
    c0 = c1 = 0
    for i in range(BOARD_SIZE):
        if owner[i] == 0 and orbs[i] > 0:
            c0 += 1
        elif owner[i] == 1 and orbs[i] > 0:
            c1 += 1
    return c0, c1

def check_winner_from_counts(c0, c1, move_number):
    if move_number < 2:
        return -1
    if c0 == 0 and c1 > 0:
        return 1
    if c1 == 0 and c0 > 0:
        return 0
    return -1

def check_winner(owner, orbs, move_number):
    c0, c1 = count_players(owner, orbs)
    return check_winner_from_counts(c0, c1, move_number)

def get_game_phase(owner, orbs):
    total_orbs = sum(orbs)
    if total_orbs < 15:
        return 'early'
    elif total_orbs < 50:
        return 'mid'
    return 'late'

def calc_explosion_gain(owner, orbs, idx, player_id):
    if orbs[idx] >= CRIT[idx]:
        return 0
    gain = 0
    queue = deque([idx])
    visited = {idx}
    captured = set()
    while queue:
        cell = queue.popleft()
        if owner[cell] != player_id and owner[cell] != -1:
            captured.add(cell)
            gain += orbs[cell] * 2
        for nb in NEIGHBORS[cell]:
            if nb not in visited:
                visited.add(nb)
                if orbs[nb] + 1 >= CRIT[nb]:
                    queue.append(nb)
    return gain + len(captured) * 5

def get_forced_wins_fast(owner, orbs, player_id, zobrist, counts):
    forced_wins = []
    opp = 1 - player_id
    c0_before, c1_before = counts
    opp_had_cells = (c0_before > 0 if opp == 0 else c1_before > 0)
    
    for move in valid_moves(owner, player_id):
        undo, saved_hash = apply_move(owner, orbs, move, player_id, zobrist)
        c0, c1 = count_players(owner, orbs)
        if player_id == 0 and opp_had_cells and c1 == 0 and c0 > 0:
            forced_wins.append(move)
        if player_id == 1 and opp_had_cells and c0 == 0 and c1 > 0:
            forced_wins.append(move)
        undo.undo(owner, orbs)
        zobrist.hash_value = saved_hash
    return forced_wins

def calc_chain_potential(owner, orbs, player_id):
    visited = set()
    total = 0
    for i in range(BOARD_SIZE):
        if owner[i] == player_id and orbs[i] >= CRIT[i] - 1 and i not in visited:
            chain = []
            stack = [i]
            while stack:
                curr = stack.pop()
                if curr in visited:
                    continue
                visited.add(curr)
                if owner[curr] == player_id and orbs[curr] >= CRIT[curr] - 1:
                    chain.append(curr)
                    for nb in NEIGHBORS[curr]:
                        if nb not in visited:
                            stack.append(nb)
            if len(chain) > 1:
                total += 2 * len(chain)
    return total

def calc_vulnerability(owner, orbs, player_id):
    opp = 1 - player_id
    total = 0
    for i in range(BOARD_SIZE):
        if owner[i] == player_id:
            for nb in NEIGHBORS[i]:
                if owner[nb] == opp and orbs[nb] >= CRIT[nb] - 1:
                    total += 5 - CRIT[i]
                    break
    return total

def calc_center_control(owner, orbs, player_id):
    return sum(1 for i in CENTER if owner[i] == player_id)

def calc_inner_center_control(owner, orbs, player_id):
    return sum(1 for i in INNER_CENTER if owner[i] == player_id)

def calc_mobility(owner, player_id):
    return sum(1 for i in range(BOARD_SIZE) if owner[i] in (-1, player_id))

def calc_stability(owner, orbs, player_id):
    stable = 0
    opp = 1 - player_id
    for i in range(BOARD_SIZE):
        if owner[i] == player_id:
            is_stable = True
            for nb in NEIGHBORS[i]:
                if owner[nb] != player_id and orbs[nb] >= CRIT[nb] - 1:
                    is_stable = False
                    break
            if is_stable:
                stable += 3 if i in CORNERS else (2 if i in EDGES else 1)
    return stable

def check_near_win_loss(owner, orbs, player_id, zobrist, counts):
    total_orbs = sum(orbs)
    if total_orbs < 6:
        return 0
    opp = 1 - player_id
    c0_before, c1_before = counts
    player_had_cells = (c0_before > 0 if player_id == 0 else c1_before > 0)
    opp_had_cells = (c0_before > 0 if opp == 0 else c1_before > 0)
    
    for idx in valid_moves(owner, player_id):
        undo, saved_hash = apply_move(owner, orbs, idx, player_id, zobrist)
        c0, c1 = count_players(owner, orbs)
        if player_id == 0 and opp_had_cells and c1 == 0 and c0 > 0:
            undo.undo(owner, orbs)
            zobrist.hash_value = saved_hash
            return 10000
        if player_id == 1 and opp_had_cells and c0 == 0 and c1 > 0:
            undo.undo(owner, orbs)
            zobrist.hash_value = saved_hash
            return 10000
        undo.undo(owner, orbs)
        zobrist.hash_value = saved_hash
    
    for idx in valid_moves(owner, opp):
        undo, saved_hash = apply_move(owner, orbs, idx, opp, zobrist)
        c0, c1 = count_players(owner, orbs)
        if opp == 0 and player_had_cells and c1 == 0 and c0 > 0:
            undo.undo(owner, orbs)
            zobrist.hash_value = saved_hash
            return -10000
        if opp == 1 and player_had_cells and c0 == 0 and c1 > 0:
            undo.undo(owner, orbs)
            zobrist.hash_value = saved_hash
            return -10000
        undo.undo(owner, orbs)
        zobrist.hash_value = saved_hash
    return 0

def evaluate(owner, orbs, player_id, zobrist=None, counts=None):
    if counts is None:
        counts = count_players(owner, orbs)
    
    if zobrist is not None:
        win_loss = check_near_win_loss(owner, orbs, player_id, zobrist, counts)
        if win_loss != 0:
            return float(win_loss)
    
    opp = 1 - player_id
    my_cells = opp_cells = my_orbs = opp_orbs = 0
    my_corners = opp_corners = my_near_crit = opp_near_crit = 0
    my_edges = opp_edges = center_score = inner_center_score = safe_territory = total_orbs = 0
    
    for i in range(BOARD_SIZE):
        ob = orbs[i]
        own = owner[i]
        total_orbs += ob
        
        if own == player_id:
            if ob > 0:
                my_cells += 1
                my_orbs += ob
            
            vulnerable = False
            for nb in NEIGHBORS[i]:
                if owner[nb] == opp and orbs[nb] >= CRIT[nb] - 1:
                    vulnerable = True
                    break
            if not vulnerable:
                safe_territory += 5 if i in CORNERS else (3 if i in EDGES else 1)
            
            if ob >= CRIT[i] - 1:
                my_near_crit += 1
            
            if i in CORNERS:
                my_corners += 1
            elif i in EDGES:
                my_edges += 1
            elif i in CENTER:
                center_score += 1
            elif i in INNER_CENTER:
                inner_center_score += 1
        
        elif own == opp:
            if ob > 0:
                opp_cells += 1
                opp_orbs += ob
            if ob >= CRIT[i] - 1:
                opp_near_crit += 1
            if i in CORNERS:
                opp_corners += 1
            elif i in EDGES:
                opp_edges += 1
    
    my_stability = calc_stability(owner, orbs, player_id)
    opp_stability = calc_stability(owner, orbs, opp)
    
    phase = max(0, min(1, (total_orbs - 10) / 50))
    w_cell = 25 + phase * 15
    w_orb = 3 - phase * 1.5
    w_corner = 40 - phase * 25
    w_near_crit_own = 10 + phase * 20
    w_near_crit_opp = -40 - phase * 35
    w_edge = 15 - phase * 10
    
    score = 0
    score += (my_cells - opp_cells) * w_cell + (my_orbs - opp_orbs) * w_orb
    score += (my_corners - opp_corners) * w_corner + (my_edges - opp_edges) * w_edge
    score += (my_near_crit - opp_near_crit) * w_near_crit_own + opp_near_crit * w_near_crit_opp
    if total_orbs > 60:
        score += (my_cells - opp_cells) * 15
    score += calc_chain_potential(owner, orbs, player_id) + calc_vulnerability(owner, orbs, player_id)
    score += center_score * 4 + inner_center_score * 6 + calc_mobility(owner, player_id) * 0.5 + safe_territory
    score += (my_stability - opp_stability) * 3
    
    return float(score)

def quick_eval(owner, orbs, player_id):
    c0, c1 = count_players(owner, orbs)
    opp = 1 - player_id
    my_cells = c0 if player_id == 0 else c1
    opp_cells = c1 if player_id == 0 else c0
    
    my_orbs = sum(orbs[i] for i in range(BOARD_SIZE) if owner[i] == player_id)
    opp_orbs = sum(orbs[i] for i in range(BOARD_SIZE) if owner[i] == opp)
    
    return (my_cells - opp_cells) * 50 + (my_orbs - opp_orbs)

def can_explode(orbs, idx):
    return orbs[idx] >= CRIT[idx]

def has_quiet_moves(owner, orbs, player_id):
    for i in range(BOARD_SIZE):
        if owner[i] in (-1, player_id):
            if orbs[i] < CRIT[i] - 1:
                return True
    return False

class HistoryHeuristic:
    __slots__ = ['history', 'age']
    
    def __init__(self):
        self.history = [[0] * BOARD_SIZE for _ in range(BOARD_SIZE)]
        self.age = 0
    
    def update(self, move, prev_move, depth):
        if move is not None and prev_move is not None:
            self.history[prev_move][move] += depth * depth
    
    def get_score(self, prev_move, move):
        return 0 if prev_move is None else self.history[prev_move][move]
    
    def age_table(self):
        self.age += 1
        if self.age % 50 == 0:
            for i in range(BOARD_SIZE):
                for j in range(BOARD_SIZE):
                    self.history[i][j] = max(0, self.history[i][j] - 1)

class KillerHeuristic:
    __slots__ = ['killers', 'age']
    
    def __init__(self, max_depth=25):
        self.killers = [[None, None] for _ in range(max_depth)]
        self.age = 0
    
    def update(self, depth, move):
        if depth < len(self.killers):
            if move != self.killers[depth][0]:
                self.killers[depth][1] = self.killers[depth][0]
                self.killers[depth][0] = move
    
    def get_killers(self, depth):
        return [k for k in self.killers[depth] if k is not None] if depth < len(self.killers) else []

def ordered_moves(owner, orbs, player_id, depth, killer_heuristic, history_heuristic, prev_move, use_nn=False):
    moves = valid_moves(owner, player_id)
    if not moves:
        return moves
    
    killer_moves = killer_heuristic.get_killers(depth)
    nn_priors = None
    
    if use_nn and USE_NN and _nn_policy_fn is not None:
        try:
            nn_priors = _nn_policy_fn(owner, orbs, player_id)
        except:
            pass
    
    def score_move(idx):
        s = 0
        if nn_priors is not None:
            s += float(nn_priors[idx]) * 5000
        else:
            if owner[idx] == player_id:
                s += 15
            expl_gain = calc_explosion_gain(owner, orbs, idx, player_id)
            s += expl_gain * 2
            if orbs[idx] >= CRIT[idx] - 1:
                s += 500
            if idx in CORNERS:
                s += 100
            elif idx in EDGES:
                s += 20
            elif idx in CENTER:
                s += 30
            for nb in NEIGHBORS[idx]:
                if owner[nb] == 1 - player_id and orbs[nb] >= CRIT[nb] - 1:
                    s += 50
                if owner[nb] == 1 - player_id and orbs[nb] >= CRIT[nb]:
                    s += 80
        if idx in killer_moves:
            s += 1000
        s += history_heuristic.get_score(prev_move, idx)
        return s
    
    moves.sort(key=score_move, reverse=True)
    return moves

class TranspositionTable:
    __slots__ = ['table', 'max_size', 'age', 'hits', 'misses']
    
    def __init__(self, max_size=300000):
        self.table = {}
        self.max_size = max_size
        self.age = 0
        self.hits = 0
        self.misses = 0
    
    def get(self, hash_val, depth, alpha, beta):
        if hash_val not in self.table:
            self.misses += 1
            return None
        
        self.hits += 1
        d, flag, score, best_move, entry_age = self.table[hash_val]
        
        if d >= depth:
            if flag == "EXACT":
                return score
            if flag == "LOWER" and score >= beta:
                return score
            if flag == "UPPER" and score <= alpha:
                return score
        return None
    
    def put(self, hash_val, depth, score, flag, best_move):
        if len(self.table) >= self.max_size:
            self.table = {k: v for k, v in self.table.items() if v[4] > self.age - 2}
        
        existing = self.table.get(hash_val)
        if existing is not None:
            existing_depth = existing[0]
            if existing_depth > depth and self.age - existing[4] < 1:
                return
        
        self.table[hash_val] = (depth, flag, score, best_move, self.age)
    
    def age_table(self):
        self.age += 1

class SearchEngine:
    __slots__ = ['tt', 'killer', 'history', 'start_time', 'nodes', 'quiesce_nodes', 
                 'last_score', 'prev_score', 'prev_alpha', 'prev_beta', 'best_move',
                 'pv', 'null_move_pruning', 'futility_pruning']
    
    def __init__(self):
        self.tt = TranspositionTable()
        self.killer = KillerHeuristic()
        self.history = HistoryHeuristic()
        self.start_time = None
        self.nodes = 0
        self.quiesce_nodes = 0
        self.last_score = 0
        self.prev_score = 0
        self.prev_alpha = -INF
        self.prev_beta = INF
        self.best_move = None
        self.pv = []
        self.null_move_pruning = True
        self.futility_pruning = True
    
    def timed_out(self):
        if self.start_time is None:
            return False
        return time.perf_counter() - self.start_time > TIME_LIMIT
    
    def get_time_allocation(self, phase):
        return TIME_CONTROL.get(phase, TIME_CONTROL['mid'])
    
    def null_move_search(self, owner, orbs, player_id, depth, beta, zobrist):
        owner_copy = owner[:]
        orbs_copy = orbs[:]
        zob_copy = ZobristHasher(owner_copy, orbs_copy)
        
        null_score = -self.dfs_deep(owner_copy, orbs_copy, 1 - player_id, depth - 1 - 2, -beta + 1, -beta + 1, zob_copy, None, False)
        return null_score
    
    def futility_prune(self, parent_score, depth, is_null_move=False):
        if not self.futility_pruning:
            return False
        margin = 150 if is_null_move else 100
        return parent_score - depth * margin > -INF + 1000
    
    def quiescence(self, owner, orbs, player_id, alpha, beta, zobrist, counts):
        self.quiesce_nodes += 1
        
        stand_pat = quick_eval(owner, orbs, player_id)
        
        if stand_pat >= beta:
            return beta
        if alpha < stand_pat:
            alpha = stand_pat
        
        moves = ordered_moves(owner, orbs, player_id, 0, self.killer, self.history, None)
        
        quiet_moves = [m for m in moves if orbs[m] >= CRIT[m] - 1]
        
        if not quiet_moves:
            return stand_pat
        
        for move in quiet_moves[:8]:
            if self.timed_out():
                break
            
            undo, saved_hash = apply_move(owner, orbs, move, player_id, zobrist)
            new_counts = count_players(owner, orbs)
            score = -self.quiescence(owner, orbs, 1 - player_id, -beta, -alpha, zobrist, new_counts)
            undo.undo(owner, orbs)
            zobrist.hash_value = saved_hash
            
            if score >= beta:
                return beta
            if score > alpha:
                alpha = score
        
        return alpha
    
    def dfs_deep(self, owner, orbs, player_id, depth, alpha, beta, zobrist, prev_move, do_null_move=True):
        self.nodes += 1
        
        if self.timed_out():
            return 0
        
        if depth == 0:
            counts = count_players(owner, orbs)
            return self.quiescence(owner, orbs, player_id, alpha, beta, zobrist, counts)
        
        hash_val = zobrist.get_hash()
        tt_result = self.tt.get(hash_val, depth, alpha, beta)
        if tt_result is not None:
            return tt_result
        
        counts = count_players(owner, orbs)
        winner = check_winner_from_counts(counts[0], counts[1], 2)
        if winner != -1:
            return INF if winner == player_id else -INF
        
        moves = ordered_moves(owner, orbs, player_id, depth, self.killer, self.history, prev_move)
        if not moves:
            return quick_eval(owner, orbs, player_id)
        
        if do_null_move and self.null_move_pruning and depth >= 2 and not has_quiet_moves(owner, orbs, player_id):
            null_score = self.null_move_search(owner, orbs, player_id, depth, beta, zobrist)
            if null_score >= beta:
                return null_score
        
        best_score = -INF
        best_move_local = None
        original_alpha = alpha
        
        for move in moves:
            owner_copy = owner[:]
            orbs_copy = orbs[:]
            zobrist_copy = ZobristHasher(owner_copy, orbs_copy)
            undo, _ = apply_move(owner_copy, orbs_copy, move, player_id, zobrist_copy)
            
            score = -self.dfs_deep(owner_copy, orbs_copy, 1 - player_id, depth - 1, -beta, -alpha, zobrist_copy, move)
            
            undo.undo(owner_copy, orbs_copy)
            
            if score > best_score:
                best_score = best_move_local = score
                alpha = max(alpha, score)
                if alpha >= beta:
                    self.killer.update(depth, move)
                    self.history.update(move, prev_move, depth)
                    break
        
        if not self.timed_out():
            flag = "UPPER" if best_score <= original_alpha else ("LOWER" if best_score >= beta else "EXACT")
            self.tt.put(hash_val, depth, best_score, flag, best_move_local)
        
        return best_score
    
    def iterative_deepening(self, owner, orbs, player_id):
        self.start_time = time.perf_counter()
        self.nodes = 0
        self.quiesce_nodes = 0
        self.tt.age_table()
        
        phase = get_game_phase(owner, orbs)
        time_alloc = self.get_time_allocation(phase)
        max_depth = time_alloc['depth']
        
        best_move = None
        self.last_score = 0
        
        zobrist = ZobristHasher(owner, orbs)
        counts = count_players(owner, orbs)
        
        forced_wins = get_forced_wins_fast(owner, orbs, player_id, zobrist, counts)
        if forced_wins:
            return forced_wins[0], 0
        
        for depth in range(1, max_depth + 1):
            if self.timed_out():
                break
            
            window = 20 + depth * 5
            if depth > 1 and abs(self.last_score) < INF - 100:
                diff = abs(self.last_score - self.prev_score)
                if diff < 5:
                    window = max(10, window // 2)
                elif self.last_score >= self.prev_beta:
                    window = window * 2
                elif self.last_score <= self.prev_alpha:
                    window = max(10, window // 2)
            
            alpha = self.last_score - window
            beta = self.last_score + window
            
            if alpha < -INF + 100:
                alpha = -INF
            if beta > INF - 100:
                beta = INF
            
            best_score = -INF
            new_best_move = None
            
            moves = ordered_moves(owner, orbs, player_id, depth, self.killer, self.history, None)
            
            if depth > 1 and best_move:
                moves_sorted = [best_move] + [m for m in moves if m != best_move]
            else:
                moves_sorted = moves
            
            for move in moves_sorted:
                if self.timed_out():
                    break
                
                undo, saved_hash = apply_move(owner, orbs, move, player_id, zobrist)
                
                score = -self.dfs_deep(owner, orbs, 1 - player_id, depth - 1, alpha, beta, zobrist, move)
                
                undo.undo(owner, orbs)
                zobrist.hash_value = saved_hash
                
                if score > best_score:
                    best_score = new_best_move = score
                    self.last_score = score
                
                if score <= alpha:
                    self.prev_alpha = alpha
                    self.prev_score = score
                elif score >= beta:
                    self.prev_beta = beta
                    self.prev_score = score
                else:
                    self.prev_score = score
                
                if abs(best_score) >= INF - 100:
                    break
            
            if new_best_move is not None:
                best_move = new_best_move
            
            if best_move is None and moves:
                best_move = moves[0]
            
            if abs(best_score) >= INF - 100:
                break
        
        return best_move, self.last_score

def greedy_move(owner, orbs, player_id):
    moves = valid_moves(owner, player_id)
    if not moves:
        return None
    if len(moves) == 1:
        return moves[0]
    
    c0, c1 = count_players(owner, orbs)
    opp = 1 - player_id
    
    if c0 == 0 and c1 == 0:
        return 0
    if c0 == 0 or c1 == 0:
        return next((idx for idx in moves if idx in CORNERS), moves[0])
    
    best_idx = moves[0]
    best_score = -1e9
    
    for idx in moves:
        score = 0
        if idx in CORNERS:
            score += 100
        elif idx in EDGES:
            score += 40
        if owner[idx] == player_id:
            score += 30
        
        expl_gain = calc_explosion_gain(owner, orbs, idx, player_id)
        score += expl_gain * 3
        
        if orbs[idx] >= CRIT[idx] - 1:
            score += 70
        
        for nb in NEIGHBORS[idx]:
            if owner[nb] == opp:
                score += 50 if orbs[nb] >= CRIT[nb] - 1 else 0
                score += 80 if orbs[nb] >= CRIT[nb] else 0
        
        if score > best_score:
            best_score, best_idx = score, idx
    
    return best_idx

_engine = SearchEngine()

def get_move(state, player_id):
    global _engine
    owner, orbs = parse_state(state, player_id)
    moves = valid_moves(owner, player_id)
    if len(moves) == 0:
        return (0, 0)
    if len(moves) == 1:
        return idx_to_rc(moves[0])
    
    c0, c1 = count_players(owner, orbs)
    if c0 == 0 and c1 == 0:
        return (0, 0)
    
    fallback = greedy_move(owner, orbs, player_id)
    _engine.start_time = time.perf_counter()
    best_move, score = _engine.iterative_deepening(owner, orbs, player_id)
    
    if best_move is None:
        best_move = fallback if not _engine.timed_out() else fallback
    
    return idx_to_rc(best_move)

def set_nn_functions(policy_fn, value_fn):
    global _nn_policy_fn, _nn_value_fn, USE_NN
    _nn_policy_fn = policy_fn
    _nn_value_fn = value_fn
    USE_NN = policy_fn is not None and value_fn is not None

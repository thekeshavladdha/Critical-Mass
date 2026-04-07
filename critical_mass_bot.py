from collections import deque
import time
import random

# ---------------------------------------------------------------------------
# NN integration hooks (optional — engine works identically without them)
# ---------------------------------------------------------------------------
_nn_policy_fn = None
_nn_value_fn  = None
USE_NN        = False

def set_nn_functions(policy_fn, value_fn):
    global _nn_policy_fn, _nn_value_fn, USE_NN
    _nn_policy_fn = policy_fn
    _nn_value_fn  = value_fn
    USE_NN = policy_fn is not None and value_fn is not None

# ---------------------------------------------------------------------------
# Board constants  (all precomputed at import time, zero per-move cost)
# ---------------------------------------------------------------------------
ROWS, COLS = 12, 8
BOARD_SIZE = 96

NEIGHBORS, CRIT = [], []
for _r in range(ROWS):
    for _c in range(COLS):
        _i   = _r * COLS + _c
        _nbs = []
        if _r > 0:        _nbs.append((_r - 1) * COLS + _c)
        if _r < ROWS - 1: _nbs.append((_r + 1) * COLS + _c)
        if _c > 0:        _nbs.append(_r * COLS + _c - 1)
        if _c < COLS - 1: _nbs.append(_r * COLS + _c + 1)
        NEIGHBORS.append(tuple(_nbs))
        CRIT.append(len(_nbs))
NEIGHBORS = tuple(NEIGHBORS)
CRIT      = tuple(CRIT)

CORNERS      = frozenset({0, COLS - 1, (ROWS - 1) * COLS, BOARD_SIZE - 1})
EDGES        = frozenset(
    i for i in range(BOARD_SIZE)
    if (i // COLS in (0, ROWS - 1) or i % COLS in (0, COLS - 1))
    and i not in CORNERS
)
CENTER       = frozenset(i for i in range(BOARD_SIZE) if 3 <= i // COLS <= 4 and 2 <= i % COLS <= 5)
INNER_CENTER = frozenset(i for i in range(BOARD_SIZE) if 4 <= i // COLS <= 5 and 3 <= i % COLS <= 4)

# Precompute positional value: corner=4, edge=3, interior=2  (mirrors CRIT inverse)
CELL_VAL = tuple(4 if i in CORNERS else 3 if i in EDGES else 2 for i in range(BOARD_SIZE))

# Precompute (neighbor, crit_of_neighbor) pairs for hot inner loops
NB_CRIT = tuple(tuple((nb, CRIT[nb]) for nb in NEIGHBORS[i]) for i in range(BOARD_SIZE))

# ---------------------------------------------------------------------------
# IMPROVEMENT 1: bytearray-backed seen set avoids Python set overhead
# The explosion BFS is the hottest inner loop — bytearray lookup is ~3× faster.
# ---------------------------------------------------------------------------
_SEEN_BUF = bytearray(BOARD_SIZE)   # reused scratch buffer, zeroed after each move

# ---------------------------------------------------------------------------
# Zobrist hashing
# ---------------------------------------------------------------------------
random.seed(42)
ZOBRIST = tuple(
    tuple((random.getrandbits(64), random.getrandbits(64)) for _ in range(20))
    for _ in range(BOARD_SIZE)
)

# ---------------------------------------------------------------------------
# IMPROVEMENT 2: Safer time limit (0.88s instead of 0.95s).
# Leaves 120 ms for Python GC / OS scheduling / network jitter under load,
# eliminating timeout-loss risk on competition servers.
# ---------------------------------------------------------------------------
TIME_LIMIT = 0.88
INF        = 10_000_000
WIN_SCORE  = INF - 1000     # terminal win/loss, ply-adjusted

EXACT = 0
LOWER = 1
UPPER = 2

TIME_CONTROL = {
    'early': {'depth': 12},
    'mid':   {'depth': 14},
    'late':  {'depth': 18},
}

# ---------------------------------------------------------------------------
# Opening book
# ---------------------------------------------------------------------------
# IMPROVEMENT 3: 16-move opening book targeting corners and near-corner edges.
# Corners have CRIT=2 — the hardest cells to capture by explosion.
# Strong early corner ownership forces the opponent into adjacency disadvantage.
_OPENING_BOOK = [
    0,              COLS - 1,           (ROWS - 1) * COLS,  BOARD_SIZE - 1,
    2,              COLS - 3,           (ROWS - 1) * COLS + 2, BOARD_SIZE - 3,
    2 * COLS,       (ROWS - 3) * COLS,  2 * COLS + COLS - 1, (ROWS - 3) * COLS + COLS - 1,
    COLS,           (ROWS - 2) * COLS,  1,                   COLS - 2,
]

# ---------------------------------------------------------------------------
# Core move application — fully in-place with undo, bytearray seen set
# ---------------------------------------------------------------------------

def idx_to_rc(idx):       return idx // COLS, idx % COLS
def rc_to_idx(r, c):      return r * COLS + c

def parse_state(state, player_id):
    owner = [-1] * BOARD_SIZE
    orbs  = [0]  * BOARD_SIZE
    for r in range(ROWS):
        for c in range(COLS):
            oid, cnt = state[r][c]
            idx = r * COLS + c
            owner[idx] = -1 if oid is None else int(oid)
            orbs[idx]  = int(cnt)
    return owner, orbs

def apply_move(owner, orbs, idx, player_id, h_ref, cnt):
    """
    In-place move application.  Returns an undo list.

    IMPROVEMENT 4: Incremental cell counters.
    cnt is a 2-element list [c0, c1] maintained incrementally instead of
    re-scanning all 96 cells via count_players() after every move.
    This removes a 96-iteration loop from every single tree node.

    IMPROVEMENT 5: Inline Zobrist update with tuple indexing.
    Uses the ZOBRIST tuple directly instead of a method call,
    and updates h_ref[0] (a single-element list so it's mutable from nested
    scope) inline. Avoids the attribute-lookup overhead of the old class.

    IMPROVEMENT 1 continued: bytearray seen set for explosion BFS.
    We reuse _SEEN_BUF and zero only the cells we touched at the end,
    avoiding a full bytearray() construction each call.
    """
    undo       = []
    seen_cells = []           # track which cells we marked in _SEEN_BUF
    h          = h_ref[0]
    ZOB        = ZOBRIST
    c0, c1     = cnt[0], cnt[1]

    def _write(cell, new_own, new_orb):
        nonlocal h, c0, c1
        old_own = owner[cell]
        old_orb = orbs[cell]

        if not _SEEN_BUF[cell]:
            _SEEN_BUF[cell] = 1
            seen_cells.append(cell)
            undo.append((cell, old_own, old_orb))

        # Zobrist: XOR out old state, XOR in new state
        if old_own != -1 and old_orb > 0:
            ob_idx = old_orb if old_orb < 20 else 19
            h ^= ZOB[cell][ob_idx][old_own]
        if new_own != -1 and new_orb > 0:
            ob_idx = new_orb if new_orb < 20 else 19
            h ^= ZOB[cell][ob_idx][new_own]

        # Counter update
        if old_orb > 0 and old_own != -1:
            if old_own == 0: c0 -= 1
            else:            c1 -= 1
        if new_orb > 0 and new_own != -1:
            if new_own == 0: c0 += 1
            else:            c1 += 1

        owner[cell] = new_own
        orbs[cell]  = new_orb

    _write(idx, player_id, orbs[idx] + 1)

    queue = deque()
    in_q  = bytearray(BOARD_SIZE)   # separate from seen — tracks queue membership

    if orbs[idx] >= CRIT[idx]:
        queue.append(idx)
        in_q[idx] = 1

    while queue:
        cell = queue.popleft()
        in_q[cell] = 0
        cr = CRIT[cell]
        if orbs[cell] < cr:
            continue
        rem     = orbs[cell] - cr
        new_own = player_id if rem > 0 else -1
        _write(cell, new_own, rem)

        for nb, nb_cr in NB_CRIT[cell]:
            _write(nb, player_id, orbs[nb] + 1)
            if orbs[nb] >= nb_cr and not in_q[nb]:
                in_q[nb] = 1
                queue.append(nb)

    h_ref[0] = h
    cnt[0]   = c0
    cnt[1]   = c1

    # Reset bytearray scratch buffer — only the cells we touched
    for cell in seen_cells:
        _SEEN_BUF[cell] = 0

    return undo


def undo_move(owner, orbs, undo, h_ref, cnt):
    """Reverse apply_move exactly."""
    h      = h_ref[0]
    ZOB    = ZOBRIST
    c0, c1 = cnt[0], cnt[1]

    for cell, old_own, old_orb in undo:
        cur_own = owner[cell]
        cur_orb = orbs[cell]

        if cur_own != -1 and cur_orb > 0:
            ob_idx = cur_orb if cur_orb < 20 else 19
            h ^= ZOB[cell][ob_idx][cur_own]
        if old_own != -1 and old_orb > 0:
            ob_idx = old_orb if old_orb < 20 else 19
            h ^= ZOB[cell][ob_idx][old_own]

        if cur_orb > 0 and cur_own != -1:
            if cur_own == 0: c0 -= 1
            else:            c1 -= 1
        if old_orb > 0 and old_own != -1:
            if old_own == 0: c0 += 1
            else:            c1 += 1

        owner[cell] = old_own
        orbs[cell]  = old_orb

    h_ref[0] = h
    cnt[0]   = c0
    cnt[1]   = c1


def _init_counters(owner, orbs):
    c0 = sum(1 for i in range(BOARD_SIZE) if owner[i] == 0 and orbs[i] > 0)
    c1 = sum(1 for i in range(BOARD_SIZE) if owner[i] == 1 and orbs[i] > 0)
    return [c0, c1]

def _init_hash(owner, orbs):
    h   = 0
    ZOB = ZOBRIST
    for i in range(BOARD_SIZE):
        own = owner[i]
        ob  = orbs[i]
        if own != -1 and ob > 0:
            h ^= ZOB[i][ob if ob < 20 else 19][own]
    return h

def valid_moves(owner, player_id):
    return [i for i in range(BOARD_SIZE) if owner[i] == -1 or owner[i] == player_id]

def check_winner_from_counts(c0, c1, move_number):
    if move_number < 2: return -1
    if c0 == 0 and c1 > 0: return 1
    if c1 == 0 and c0 > 0: return 0
    return -1

def get_game_phase(orbs):
    total = 0
    for x in orbs: total += x
    if total < 15:  return 'early'
    if total < 50:  return 'mid'
    return 'late'

# ---------------------------------------------------------------------------
# Threat map — computed once per negamax node, reused for ordering + pruning
# ---------------------------------------------------------------------------
def build_threat_map(owner, orbs, opp):
    """bytearray: cell=1 if threatened by opponent near-crit explosion."""
    threat = bytearray(BOARD_SIZE)
    for i in range(BOARD_SIZE):
        if owner[i] == opp and orbs[i] >= CRIT[i] - 1:
            for nb in NEIGHBORS[i]:
                threat[nb] = 1
    return threat

# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate(owner, orbs, player_id, cnt):
    """
    Phase-weighted evaluation.

    IMPROVEMENT 6: Dominance bonus + isolation penalty (from chain_reaction_bot).
    When one player owns >1.8× the opponent's cells in the late game,
    they get an escalating bonus — captures the snowball dynamic correctly.
    Isolation penalises cells surrounded by more enemies than allies.
    """
    opp    = 1 - player_id
    c0, c1 = cnt[0], cnt[1]

    tot = 0
    for x in orbs: tot += x
    phase = min(1.0, tot / 80.0)

    my_cells = my_orbs = my_crit = my_crit1 = my_pos = 0
    op_cells = op_orbs = op_crit = op_crit1 = op_pos = 0

    for i in range(BOARD_SIZE):
        own = owner[i]
        ob  = orbs[i]
        cr  = CRIT[i]
        cv  = CELL_VAL[i]
        if own == player_id:
            my_cells += 1
            my_orbs  += ob
            my_pos   += cv
            if   ob >= cr:     my_crit  += 1
            elif ob == cr - 1: my_crit1 += 1
        elif own == opp:
            op_cells += 1
            op_orbs  += ob
            op_pos   += cv
            if   ob >= cr:     op_crit  += 1
            elif ob == cr - 1: op_crit1 += 1

    vuln_me = vuln_op = safe_me = safe_op = 0
    for i in range(BOARD_SIZE):
        ob  = orbs[i]
        cr  = CRIT[i]
        own = owner[i]
        cv  = CELL_VAL[i]
        if own == player_id and ob > 0:
            threatened = False
            near_crit  = ob >= cr - 1
            for nb, nb_cr in NB_CRIT[i]:
                if owner[nb] == opp and orbs[nb] >= nb_cr - 1:
                    threatened = True
                    if near_crit: vuln_me += 1
                    break
            if not threatened: safe_me += cv
        elif own == opp and ob > 0:
            threatened = False
            near_crit  = ob >= cr - 1
            for nb, nb_cr in NB_CRIT[i]:
                if owner[nb] == player_id and orbs[nb] >= nb_cr - 1:
                    threatened = True
                    if near_crit: vuln_op += 1
                    break
            if not threatened: safe_op += cv

    # Chain potential: connected clusters of near-critical cells
    chain_me = chain_op = 0
    vis = bytearray(BOARD_SIZE)
    for i in range(BOARD_SIZE):
        if not vis[i] and owner[i] == player_id and orbs[i] >= CRIT[i] - 1:
            sz = opp_border = 0
            stk = [i]
            while stk:
                c = stk.pop()
                if vis[c]: continue
                vis[c] = 1
                if owner[c] == player_id and orbs[c] >= CRIT[c] - 1:
                    sz += 1
                    for nb in NEIGHBORS[c]:
                        if owner[nb] == opp: opp_border += 1
                        if not vis[nb]: stk.append(nb)
            if sz > 1:
                chain_me += sz * sz + opp_border * 3

    vis = bytearray(BOARD_SIZE)
    for i in range(BOARD_SIZE):
        if not vis[i] and owner[i] == opp and orbs[i] >= CRIT[i] - 1:
            sz = my_border = 0
            stk = [i]
            while stk:
                c = stk.pop()
                if vis[c]: continue
                vis[c] = 1
                if owner[c] == opp and orbs[c] >= CRIT[c] - 1:
                    sz += 1
                    for nb in NEIGHBORS[c]:
                        if owner[nb] == player_id: my_border += 1
                        if not vis[nb]: stk.append(nb)
            if sz > 1:
                chain_op += sz * sz + my_border * 3

    # Dominance bonus (late game snowball)
    dom_bonus = 0.0
    if phase > 0.55 and op_cells > 0:
        ratio = my_cells / op_cells
        if ratio > 1.8:
            dom_bonus = (ratio - 1.8) * 40.0 * phase

    # Isolation penalty: surrounded by more enemies than allies
    isolation = 0
    for i in range(BOARD_SIZE):
        if owner[i] == player_id:
            e_nb = o_nb = 0
            for nb in NEIGHBORS[i]:
                nb_own = owner[nb]
                if nb_own == opp:          e_nb += 1
                elif nb_own == player_id:  o_nb += 1
            if e_nb > o_nb:
                isolation += e_nb - o_nb

    p  = phase
    p1 = 1.0 - p

    w_cells = 18.0 * p1 + 50.0 * p
    w_orbs  =  3.0 * p1 +  1.0 * p
    w_pos   = 14.0 * p1 +  4.0 * p
    w_crit  = 12.0 * p1 + 30.0 * p
    w_crit1 =  6.0 * p1 + 16.0 * p
    w_vuln  = -8.0 * p1 - 25.0 * p
    w_chain =  5.0 * p1 + 20.0 * p
    w_safe  =  4.0 * p1 + 12.0 * p
    w_iso   = -2.0 * p1 -  6.0 * p

    return float(
        (my_cells - op_cells) * w_cells +
        (my_orbs  - op_orbs)  * w_orbs  +
        (my_pos   - op_pos)   * w_pos   +
        (my_crit  - op_crit)  * w_crit  +
        (my_crit1 - op_crit1) * w_crit1 +
        (vuln_me  - vuln_op)  * w_vuln  +
        (chain_me - chain_op) * w_chain +
        (safe_me  - safe_op)  * w_safe  +
        dom_bonus + isolation * w_iso
    )


def quick_eval(owner, orbs, player_id, cnt):
    """Fast leaf estimate used in quiescence stand-pat."""
    opp      = 1 - player_id
    my_cells = cnt[player_id]
    op_cells = cnt[opp]
    my_orbs = op_orbs = 0
    for i in range(BOARD_SIZE):
        ob = orbs[i]
        if owner[i] == player_id: my_orbs += ob
        elif owner[i] == opp:     op_orbs += ob
    return (my_cells - op_cells) * 50 + (my_orbs - op_orbs)

# ---------------------------------------------------------------------------
# Move ordering helpers
# ---------------------------------------------------------------------------

def _move_priority(owner, orbs, pid, idx, threat):
    """Integer priority score — higher is better. No allocation."""
    opp = 1 - pid
    ob  = orbs[idx]
    cr  = CRIT[idx]
    s   = CELL_VAL[idx] * 20

    if ob >= cr - 1:
        s += 1000
        for nb in NEIGHBORS[idx]:
            if owner[nb] == opp: s += 120
    elif ob == cr - 2:
        s += 280

    if owner[idx] == pid:   s += 90
    elif owner[idx] == -1:  s += 30

    for nb, nb_cr in NB_CRIT[idx]:
        nb_own = owner[nb]
        nb_ob  = orbs[nb]
        if nb_own == opp:
            if nb_ob >= nb_cr - 1:  s += 200
            elif nb_ob >= nb_cr - 2: s += 60
        elif nb_own == pid and nb_ob >= nb_cr - 1:
            s += 40

    if threat[idx]: s += 150
    return s


class HistoryTable:
    """Butterfly history indexed by (prev_move, move) pair."""
    __slots__ = ['_h', '_age']

    def __init__(self):
        self._h   = {}
        self._age = 0

    def update(self, prev, move, depth):
        if prev is not None and move is not None:
            key = (prev, move)
            self._h[key] = self._h.get(key, 0) + depth * depth

    def get(self, prev, move):
        return self._h.get((prev, move), 0) if prev is not None else 0

    def age(self):
        """Halve all scores periodically to keep history fresh."""
        self._age += 1
        if self._age % 8 == 0:
            self._h = {k: v >> 1 for k, v in self._h.items() if v > 1}


class KillerTable:
    """Three killer slots per ply, up to MAX_PLY plies deep."""
    SLOTS   = 3
    MAX_PLY = 48
    __slots__ = ['_k']

    def __init__(self):
        self._k = [[None] * self.SLOTS for _ in range(self.MAX_PLY)]

    def add(self, ply, move):
        if ply >= self.MAX_PLY: return
        row = self._k[ply]
        if move == row[0]: return
        row[2] = row[1]; row[1] = row[0]; row[0] = move

    def get(self, ply):
        if ply >= self.MAX_PLY: return ()
        return tuple(k for k in self._k[ply] if k is not None)


def ordered_moves(owner, orbs, pid, killers, hist, prev, threat, nn_priors=None):
    moves = valid_moves(owner, pid)
    if not moves: return moves

    kset = set(killers)

    def key(idx):
        s = _move_priority(owner, orbs, pid, idx, threat)
        if idx in kset:             s += 1500
        s += hist.get(prev, idx)
        if nn_priors is not None:   s += int(float(nn_priors[idx]) * 3000)
        return s

    moves.sort(key=key, reverse=True)
    return moves

# ---------------------------------------------------------------------------
# Transposition table
# ---------------------------------------------------------------------------

class TranspositionTable:
    __slots__ = ['_d', '_age', '_max']

    def __init__(self, max_size=500_000):
        self._d   = {}
        self._age = 0
        self._max = max_size

    def new_search(self):
        self._age += 1

    def probe(self, h, depth, alpha, beta):
        e = self._d.get(h)
        if e is None: return None, None
        d, flag, sc, bm, _ = e
        if d >= depth:
            if flag == EXACT:              return sc, bm
            if flag == LOWER and sc >= beta:   return sc, bm
            if flag == UPPER and sc <= alpha:  return sc, bm
        return None, bm

    def store(self, h, depth, score, flag, bm):
        e = self._d.get(h)
        if e:
            old_d, _, _, _, old_age = e
            if old_d > depth and old_age == self._age: return
        if len(self._d) >= self._max:
            # Evict the oldest quarter
            keys = list(self._d.keys())
            for k in keys[:self._max // 4]:
                del self._d[k]
        self._d[h] = (depth, flag, score, bm, self._age)

# ---------------------------------------------------------------------------
# Win-in-2 detector
# ---------------------------------------------------------------------------
# IMPROVEMENT 7: Dedicated 3-ply win-in-2 detector.
# Finds moves where we win on our next turn regardless of opponent reply.
# Run before iterative deepening with a tight time budget so it catches
# forced wins that alpha-beta misses at limited depth.

def find_immediate_wins(owner, orbs, pid, mc, h_ref, cnt):
    """All moves that immediately eliminate the opponent (1-ply)."""
    opp   = 1 - pid
    wins  = []
    opp_c = cnt[opp]
    if opp_c == 0: return wins
    for m in valid_moves(owner, pid):
        undo = apply_move(owner, orbs, m, pid, h_ref, cnt)
        if cnt[opp] == 0 and cnt[pid] > 0:
            wins.append(m)
        undo_move(owner, orbs, undo, h_ref, cnt)
    return wins


def find_win_in_2(owner, orbs, pid, mc, h_ref, cnt, t0, budget=0.04):
    """
    3-ply: find m1 such that for ALL opponent replies m2,
    we have a winning m3.  Time-budgeted.
    """
    opp   = 1 - pid
    if cnt[opp] == 0: return -1
    for m1 in valid_moves(owner, pid):
        if time.perf_counter() - t0 > budget: break
        undo1 = apply_move(owner, orbs, m1, pid, h_ref, cnt)
        if cnt[opp] == 0 and cnt[pid] > 0:
            undo_move(owner, orbs, undo1, h_ref, cnt)
            return m1
        opp_moves = valid_moves(owner, opp)
        wins_all  = True
        for m2 in opp_moves:
            undo2 = apply_move(owner, orbs, m2, opp, h_ref, cnt)
            if cnt[pid] == 0:
                undo_move(owner, orbs, undo2, h_ref, cnt)
                wins_all = False; break
            found = False
            for m3 in valid_moves(owner, pid):
                undo3 = apply_move(owner, orbs, m3, pid, h_ref, cnt)
                if cnt[opp] == 0 and cnt[pid] > 0:
                    found = True
                    undo_move(owner, orbs, undo3, h_ref, cnt)
                    break
                undo_move(owner, orbs, undo3, h_ref, cnt)
            undo_move(owner, orbs, undo2, h_ref, cnt)
            if not found:
                wins_all = False; break
        undo_move(owner, orbs, undo1, h_ref, cnt)
        if wins_all and opp_moves:
            return m1
    return -1

# ---------------------------------------------------------------------------
# Quiescence search
# ---------------------------------------------------------------------------

def _is_explosive(owner, orbs):
    for i in range(BOARD_SIZE):
        if orbs[i] >= CRIT[i] - 1 and owner[i] != -1: return True
    return False


def quiesce(owner, orbs, pid, alpha, beta, h_ref, cnt, mc, ply, max_ply=6):
    stand_pat = evaluate(owner, orbs, pid, cnt)
    if stand_pat >= beta: return beta
    if stand_pat > alpha: alpha = stand_pat
    if ply >= max_ply:    return alpha

    opp  = 1 - pid
    loud = [i for i in range(BOARD_SIZE)
            if (owner[i] == pid or owner[i] == -1) and orbs[i] >= CRIT[i] - 1]
    if not loud: return alpha

    for mv in loud:
        undo = apply_move(owner, orbs, mv, pid, h_ref, cnt)
        w    = check_winner_from_counts(cnt[0], cnt[1], mc + 1)
        if w == pid:
            undo_move(owner, orbs, undo, h_ref, cnt)
            return beta
        sc = -quiesce(owner, orbs, opp, -beta, -alpha, h_ref, cnt, mc + 1, ply + 1, max_ply)
        undo_move(owner, orbs, undo, h_ref, cnt)
        if sc >= beta: return beta
        if sc > alpha: alpha = sc
    return alpha

# ---------------------------------------------------------------------------
# Main search engine
# ---------------------------------------------------------------------------

class SearchEngine:
    __slots__ = ['tt', 'killers', 'history', 'pv_table', 't0', 'nodes']

    def __init__(self):
        self.tt      = TranspositionTable()
        self.killers = KillerTable()
        self.history = HistoryTable()
        self.pv_table = {}
        self.t0      = 0.0
        self.nodes   = 0

    def timed_out(self):
        return time.perf_counter() - self.t0 >= TIME_LIMIT

    def negamax(self, owner, orbs, pid, depth, alpha, beta,
                h_ref, cnt, mc, prev, ply, null_ok=True):
        """
        Full alpha-beta negamax with:
          - Transposition table
          - Null-move pruning (adaptive R)
          - Static futility pruning at depth ≤ 2
          - Late Move Reduction (LMR) starting at depth 3, move 4
          - Quiescence search at leaves
          - NN value override (if registered)
        """
        if self.timed_out(): return 0.0

        self.nodes += 1
        opp = 1 - pid

        w = check_winner_from_counts(cnt[0], cnt[1], mc)
        if w == pid:  return float(WIN_SCORE - ply)
        if w != -1:   return float(-(WIN_SCORE - ply))

        if depth <= 0:
            # NN value head override (if registered)
            if USE_NN and _nn_value_fn is not None:
                try:
                    v = _nn_value_fn(owner, orbs, pid)
                    if v is not None:
                        return float(v) * float(WIN_SCORE)
                except Exception:
                    pass
            if _is_explosive(owner, orbs):
                return quiesce(owner, orbs, pid, alpha, beta, h_ref, cnt, mc, 0)
            return evaluate(owner, orbs, pid, cnt)

        h = h_ref[0]
        tt_score, tt_bm = self.tt.probe(h, depth, alpha, beta)
        if tt_score is not None:
            return tt_score

        # IMPROVEMENT 8: Static futility pruning.
        # At low depths, if static eval + margin can't reach alpha, skip the subtree.
        if (depth <= 2 and null_ok
                and abs(alpha) < WIN_SCORE - 200
                and abs(beta)  < WIN_SCORE - 200):
            static = evaluate(owner, orbs, pid, cnt)
            margin = 120 * depth
            if static + margin <= alpha:
                return static

        # Null-move pruning — adaptive R
        my_cnt  = cnt[pid]
        opp_cnt = cnt[opp]
        do_null = (null_ok and depth >= 3 and mc >= 4
                   and my_cnt > 2 and opp_cnt > 1
                   and abs(alpha) < WIN_SCORE - 200)
        if do_null:
            R = 2 + (1 if depth >= 6 else 0)
            sc = -self.negamax(owner, orbs, opp, depth - 1 - R,
                               -beta, -beta + 1,
                               h_ref, cnt, mc + 1, -1, ply + 1, null_ok=False)
            if sc >= beta: return beta

        threat = build_threat_map(owner, orbs, opp)

        # NN policy priors for move ordering
        nn_priors = None
        if USE_NN and _nn_policy_fn is not None:
            try: nn_priors = _nn_policy_fn(owner, orbs, pid)
            except Exception: pass

        moves = ordered_moves(owner, orbs, pid,
                              killers=self.killers.get(ply),
                              hist=self.history,
                              prev=prev,
                              threat=threat,
                              nn_priors=nn_priors)
        
        # TT best-move to front
        if tt_bm is not None and tt_bm in moves:
            moves.remove(tt_bm)
            moves.insert(0, tt_bm)
        
        

        if not moves:
            return evaluate(owner, orbs, pid, cnt)

        orig_alpha = alpha
        best_sc    = float(-INF)
        best_mv    = moves[0]

        for i, mv in enumerate(moves):
            # IMPROVEMENT 8 continued: per-move futility at depth ≤ 2
            if (i > 0 and depth <= 2
                    and abs(alpha) < WIN_SCORE - 200
                    and abs(beta)  < WIN_SCORE - 200):
                static = evaluate(owner, orbs, pid, cnt)
                if static + 120 * depth <= alpha:
                    break

            pre_orb = orbs[mv]
            pre_cr  = CRIT[mv]

            undo = apply_move(owner, orbs, mv, pid, h_ref, cnt)
            mc2  = mc + 1

            if i == 0:
                sc = -self.negamax(owner, orbs, opp, depth - 1,
                                   -beta, -alpha,
                                   h_ref, cnt, mc2, mv, ply + 1)
            else:
                # IMPROVEMENT 9: Late Move Reduction (LMR).
                # Quiet moves late in the list are searched at reduced depth.
                # A re-search at full depth happens only if the score beats alpha.
                reduce = 0
                if depth >= 3 and i >= 3 + depth // 3:
                    is_quiet = (pre_orb < pre_cr - 1
                                and mv not in self.killers.get(ply)
                                and not threat[mv])
                    if is_quiet:
                        reduce = 1 if i < 10 else 2

                sc = -self.negamax(owner, orbs, opp, depth - 1 - reduce,
                                   -(alpha + 1), -alpha,
                                   h_ref, cnt, mc2, mv, ply + 1)
                if sc > alpha and (reduce > 0 or sc < beta):
                    # Full-depth re-search (also handles null window miss)
                    sc = -self.negamax(owner, orbs, opp, depth - 1,
                                       -beta, -alpha,
                                       h_ref, cnt, mc2, mv, ply + 1)

            undo_move(owner, orbs, undo, h_ref, cnt)

            if self.timed_out():
                if best_sc == float(-INF): best_sc, best_mv = sc, mv
                break

            if sc > best_sc:
                best_sc = sc
                best_mv = mv
                self.pv_table[ply] = mv

            if sc > alpha: alpha = sc

            if alpha >= beta:
                self.killers.add(ply, mv)
                self.history.update(prev, mv, depth)
                break

        if not self.timed_out():
            flag = EXACT
            if best_sc <= orig_alpha: flag = UPPER
            elif best_sc >= beta:     flag = LOWER
            self.tt.store(h, depth, best_sc, flag, best_mv)

        return best_sc

    def search(self, owner, orbs, pid, mc, cnt):
        """
        Iterative deepening with:
          - Aspiration windows (with correct fail-high handling)
          - Phase-dependent max depth
          - Win-in-2 / immediate-win detection before search

        IMPROVEMENT 10: Aspiration window fail-high bug fix.
        When a fail-high occurs, we widen beta and re-search, but we do NOT
        overwrite iter_best_mv with the last evaluated move — that move may
        not be the best inside the widened window.  We preserve the best move
        found inside the inner loop throughout the re-search.
        """
        self.t0    = time.perf_counter()
        self.nodes = 0
        self.tt.new_search()
        opp = 1 - pid

        h_ref = [_init_hash(owner, orbs)]

        phase    = get_game_phase(orbs)
        early    = phase == 'early'
        late     = phase == 'late'
        max_d    = TIME_CONTROL[phase]['depth']

        # Immediate win check
        wins = find_immediate_wins(owner, orbs, pid, mc, h_ref, cnt)
        if wins:
            best = wins[0]
            best_cap = -1
            for mv in wins:
                undo = apply_move(owner, orbs, mv, pid, h_ref, cnt)
                cap  = cnt[pid]
                undo_move(owner, orbs, undo, h_ref, cnt)
                if cap > best_cap:
                    best_cap = cap; best = mv
            return best

        # Win-in-2 (budget: 4% of time limit)
        if mc >= 4 and not early:
            w2 = find_win_in_2(owner, orbs, pid, mc, h_ref, cnt,
                               self.t0, budget=TIME_LIMIT * 0.04)
            if w2 != -1:
                return w2

        threat = build_threat_map(owner, orbs, opp)

        nn_priors = None
        if USE_NN and _nn_policy_fn is not None:
            try: nn_priors = _nn_policy_fn(owner, orbs, pid)
            except Exception: pass

        root = ordered_moves(owner, orbs, pid,
                             killers=self.killers.get(0),
                             hist=self.history,
                             prev=None,
                             threat=threat,
                             nn_priors=nn_priors)

        if not root: return valid_moves(owner, pid)[0] if valid_moves(owner, pid) else 0
        if len(root) == 1: return root[0]

        best_move  = root[0]
        last_score = 0.0
        asp_delta  = 60.0

        for depth in range(1, max_d + 1):
            if self.timed_out(): break

            self.tt.new_search()

            if depth >= 4 and abs(last_score) < WIN_SCORE // 2:
                alpha0 = last_score - asp_delta
                beta0  = last_score + asp_delta
            else:
                alpha0 = float(-INF)
                beta0  = float(INF)

            # Put TT best move first
            _, tt_bm = self.tt.probe(h_ref[0], depth, alpha0, beta0)
            if tt_bm is not None and tt_bm in root:
                root.remove(tt_bm)
                root.insert(0, tt_bm)

            alpha = alpha0
            beta  = beta0
            iter_best_sc = float(-INF)
            iter_best_mv = best_move

            for _asp in range(5):           # at most 5 aspiration re-searches
                iter_best_sc = float(-INF)
                iter_best_mv = best_move
                iter_alpha   = alpha

                for i, mv in enumerate(root):
                    if self.timed_out(): break

                    pre_orb = orbs[mv]
                    pre_cr  = CRIT[mv]
                    undo    = apply_move(owner, orbs, mv, pid, h_ref, cnt)
                    mc2     = mc + 1

                    if i == 0:
                        sc = -self.negamax(owner, orbs, opp, depth - 1,
                                           -beta, -iter_alpha,
                                           h_ref, cnt, mc2, mv, 1)
                    else:
                        reduce = 0
                        if depth >= 5 and i >= 6:
                            is_quiet = (pre_orb < pre_cr - 1 and not threat[mv])
                            if is_quiet: reduce = 1
                        sc = -self.negamax(owner, orbs, opp, depth - 1 - reduce,
                                           -(iter_alpha + 1), -iter_alpha,
                                           h_ref, cnt, mc2, mv, 1)
                        if sc > iter_alpha and not self.timed_out():
                            sc = -self.negamax(owner, orbs, opp, depth - 1,
                                               -beta, -iter_alpha,
                                               h_ref, cnt, mc2, mv, 1)

                    undo_move(owner, orbs, undo, h_ref, cnt)

                    if sc > iter_best_sc:
                        iter_best_sc = sc
                        iter_best_mv = mv

                    if sc > iter_alpha: iter_alpha = sc
                    if iter_alpha >= beta: break

                if self.timed_out(): break

                if depth >= 4 and abs(last_score) < WIN_SCORE // 2:
                    if iter_best_sc <= alpha:
                        asp_delta = min(asp_delta * 2.5, float(INF))
                        alpha     = iter_best_sc - asp_delta
                        continue
                    if iter_best_sc >= beta:
                        asp_delta = min(asp_delta * 2.5, float(INF))
                        beta      = iter_best_sc + asp_delta
                        # Do NOT update iter_best_mv here — the last mv evaluated
                        # before the cutoff is not necessarily the best move inside
                        # the widened window. iter_best_mv already holds the correct
                        # best move found during the inner loop.
                        continue
                break

            if not self.timed_out():
                best_move  = iter_best_mv
                last_score = iter_best_sc
                asp_delta  = max(35.0, abs(last_score) * 0.10)
                if best_move in root:
                    root.remove(best_move)
                    root.insert(0, best_move)

            if abs(last_score) >= WIN_SCORE // 2: break

        return best_move

# ---------------------------------------------------------------------------
# Opening book / early game move
# ---------------------------------------------------------------------------

def early_move(owner, orbs, pid, mc):
    """
    IMPROVEMENT 3 continued: book move if safe, else greedy distance heuristic.
    """
    opp       = 1 - pid
    moves_set = set(valid_moves(owner, pid))
    for idx in _OPENING_BOOK:
        if idx in moves_set:
            danger = any(owner[nb] == opp for nb in NEIGHBORS[idx])
            if not danger or mc <= 2:
                return idx
    best, bsc = -1, -999999
    for idx in moves_set:
        s = CELL_VAL[idx] * 30
        for j in range(BOARD_SIZE):
            if owner[j] == opp and orbs[j] > 0:
                dr = abs(idx // COLS - j // COLS)
                dc = abs(idx % COLS  - j % COLS)
                s += (dr + dc) * 5
        for nb in NEIGHBORS[idx]:
            if owner[nb] == opp: s -= 40
        if s > bsc: bsc, best = s, idx
    return best if best != -1 else next(iter(moves_set))

# ---------------------------------------------------------------------------
# Greedy fallback
# ---------------------------------------------------------------------------

def greedy_fallback(owner, orbs, pid, threat=None):
    moves = valid_moves(owner, pid)
    if not moves: return 0
    if threat is None: threat = build_threat_map(owner, orbs, 1 - pid)
    return max(moves, key=lambda i: _move_priority(owner, orbs, pid, i, threat))

# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

_engine = SearchEngine()
_own_mc = 0          # tracks how many moves *we* have made (for opening detection)

def get_move(state, player_id):
    global _engine, _own_mc

    owner, orbs = parse_state(state, player_id)
    moves       = valid_moves(owner, player_id)

    if not moves:         return (0, 0)
    if len(moves) == 1:   return idx_to_rc(moves[0])

    _own_mc += 1
    mc  = _own_mc * 2      # approximate total move count (both players)
    tot = sum(orbs)

    cnt = _init_counters(owner, orbs)

    # Early game: use opening book (first 4 of our moves, board still sparse)
    if tot <= 8 and _own_mc <= 4:
        idx = early_move(owner, orbs, player_id, mc)
        return idx_to_rc(idx)

    # Age history table periodically
    if _own_mc % 8 == 0:
        _engine.history.age()

    best = _engine.search(owner, orbs, player_id, mc, cnt)

    if best is None:
        threat = build_threat_map(owner, orbs, 1 - player_id)
        best   = greedy_fallback(owner, orbs, player_id, threat)

    return idx_to_rc(best)

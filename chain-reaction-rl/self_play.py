import math, os, pickle, random, time
import numpy as np
import torch
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
import multiprocessing as mp

from bot import (
    apply_move, valid_moves, check_winner, BOARD_SIZE, ZobristHasher,
    calc_explosion_gain, calc_opponent_explosion_risk, count_players
)

BUFFER_PATH = os.environ.get("BUFFER_PATH", "/kaggle/working/buffer.pkl")
BUFFER_MAX = 500_000
C_PUCT = 1.5
TEMP_CUTOFF = 15
DIRICHLET_A = 0.25
EPSILON = 0.25
MIN_VISITS = 3

class Node:
    __slots__ = ["N", "W", "Q", "P", "children", "expanded", "move", "prev_owner", "prev_orbs"]
    
    def __init__(self, prior=0.0, move=None):
        self.N = 0
        self.W = 0.0
        self.Q = 0.0
        self.P = prior
        self.children = None
        self.expanded = False
        self.move = move
        self.prev_owner = None
        self.prev_orbs = None

def _expand(node, owner, orbs, player_id, move_num, net, device, use_torch=True):
    node.expanded = True
    
    winner = check_winner(owner, orbs, move_num)
    if winner != -1:
        node.Q = 1.0 if winner == player_id else -1.0
        return float(node.Q)
    
    moves = valid_moves(owner, player_id)
    if not moves:
        node.Q = 0.0
        return 0.0
    
    if use_torch and net is not None:
        try:
            from nn import board_to_tensor
            t = board_to_tensor(owner, orbs, player_id).to(device)
            with torch.no_grad():
                logits, val = net(t)
            priors = torch.softmax(logits[0], dim=0).cpu().numpy()
            value = float(val[0, 0])
        except:
            priors = np.ones(BOARD_SIZE, dtype=np.float32) / BOARD_SIZE
            value = 0.0
    else:
        priors = np.ones(BOARD_SIZE, dtype=np.float32) / BOARD_SIZE
        value = 0.0
    
    mask = np.zeros(BOARD_SIZE, dtype=np.float32)
    mask[moves] = 1.0
    priors = priors * mask
    s = priors.sum()
    if s > 0:
        priors = priors / s
    else:
        priors = mask / mask.sum()
    
    node.children = {}
    for m in moves:
        child = Node(prior=float(priors[m]), move=m)
        child.prev_owner = owner[m]
        child.prev_orbs = orbs[m]
        node.children[m] = child
    
    node.Q = value
    return value

def _select(node):
    if node.children is None:
        return None
    
    sqrt_N = math.sqrt(node.N + 1)
    best_u, best_m = -1e9, None
    
    for m, child in node.children.items():
        u = child.Q + C_PUCT * child.P * sqrt_N / (1 + child.N)
        if u > best_u:
            best_u, best_m = u, m
    
    return best_m

def _simulate(node, owner, orbs, player_id, move_num, net, device, depth=0, max_depth=30):
    if not node.expanded:
        v = _expand(node, owner, orbs, player_id, move_num, net, device)
        node.N += 1
        node.W += v
        node.Q = node.W / node.N
        return v
    
    if node.children is None or not node.children:
        node.N += 1
        return node.Q
    
    if depth >= max_depth:
        node.N += 1
        return node.Q
    
    m = _select(node)
    if m is None:
        node.N += 1
        return node.Q
    
    child = node.children[m]
    
    saved_owner = owner[m]
    saved_orbs = orbs[m]
    zob = ZobristHasher(owner, orbs)
    undo, saved_hash = apply_move(owner, orbs, m, player_id, zob)
    
    v = -_simulate(child, owner, orbs, 1 - player_id, move_num + 1, net, device, depth + 1, max_depth)
    
    undo.undo(owner, orbs)
    zob.hash_value = saved_hash
    
    node.N += 1
    node.W += v
    node.Q = node.W / node.N
    
    return v

def run_mcts(owner, orbs, player_id, move_num, net, device, sims, verbose=False):
    root = Node()
    _expand(root, owner[:], orbs[:], player_id, move_num, net, device)
    
    if root.children and len(root.children) > 1:
        moves = list(root.children.keys())
        noise = np.random.dirichlet([DIRICHLET_A] * len(moves))
        for i, m in enumerate(moves):
            root.children[m].P = (1 - EPSILON) * root.children[m].P + EPSILON * noise[i]
    
    for _ in range(sims):
        _simulate(root, owner[:], orbs[:], player_id, move_num, net, device)
    
    counts = np.zeros(BOARD_SIZE, dtype=np.float32)
    for m, child in (root.children or {}).items():
        counts[m] = child.N
    
    return counts

def late_game_mcts(owner, orbs, player_id, move_num, net, device, sims=200):
    total_orbs = sum(orbs)
    if total_orbs < 40:
        return run_mcts(owner, orbs, player_id, move_num, net, device, sims)
    
    extended_sims = sims + int((total_orbs - 40) * 3)
    return run_mcts(owner, orbs, player_id, move_num, net, device, extended_sims)

def fast_simulation(owner, orbs, player_id, move_num, net, device, sims=30):
    return run_mcts(owner, orbs, player_id, move_num, net, device, sims)

def play_game(net, device, sims=100, use_torch=True, temperature='softmax'):
    owner, orbs, history = [-1] * BOARD_SIZE, [0] * BOARD_SIZE, []
    player, move_num = 0, 0
    
    for step in range(250):
        moves = valid_moves(owner, player)
        if not moves:
            break
        
        if step < TEMP_CUTOFF:
            if use_torch and net is not None:
                counts = run_mcts(owner, orbs, player, move_num, net, device, sims)
            else:
                counts = np.zeros(BOARD_SIZE, dtype=np.float32)
                for m in moves:
                    counts[m] = 1.0 + random.random() * 0.1
            
            if temperature == 'softmax':
                temps = np.exp(counts / 50.0)
                pi = temps / temps.sum()
            elif temperature == 'boltzmann':
                temps = np.exp(counts / 100.0)
                pi = temps / temps.sum()
            else:
                pi = counts / (counts.sum() + 1e-8)
            
            pi_legal = pi.copy()
            invalid = [i for i in range(BOARD_SIZE) if i not in moves]
            pi_legal[invalid] = 0.0
            s = pi_legal.sum()
            if s > 0:
                pi_legal /= s
            else:
                pi_legal = np.zeros(BOARD_SIZE)
                pi_legal[moves] = 1.0 / len(moves)
            
            move = int(np.random.choice(BOARD_SIZE, p=pi_legal))
        else:
            if use_torch and net is not None:
                counts = run_mcts(owner, orbs, player, move_num, net, device, sims * 2)
            else:
                counts = np.zeros(BOARD_SIZE, dtype=np.float32)
                for m in moves:
                    counts[m] = 1.0
            move = int(counts.argmax())
        
        history.append((owner[:], orbs[:], player, pi_legal.copy()))
        
        zob = ZobristHasher(owner, orbs)
        apply_move(owner, orbs, move, player, zob)
        move_num += 1
        
        winner = check_winner(owner, orbs, move_num)
        if winner != -1:
            result = 1.0 if winner == player else -1.0
            return [(os, ob, pid, pi_s, result if pid == winner else -result) 
                    for os, ob, pid, pi_s in history]
        
        player = 1 - player
    
    c0, c1 = count_players(owner, orbs)
    if c0 > c1:
        winner = 0
    elif c1 > c0:
        winner = 1
    else:
        winner = -1
    
    return [(os, ob, pid, pi_s, (1.0 if pid == winner else -1.0) if winner != -1 else 0.0) 
            for os, ob, pid, pi_s in history]

def _play_game_worker(args):
    net_state, sims, temperature, worker_id = args
    random.seed(42 + worker_id)
    np.random.seed(42 + worker_id)
    
    device = torch.device('cpu')
    net = None
    
    if net_state is not None:
        from nn import ChainReactionNet
        net = ChainReactionNet(filters=64, res_blocks=4)
        net.load_state_dict(net_state)
        net.to(device)
        net.eval()
    
    result = play_game(net, device, sims=sims, use_torch=net is not None, temperature=temperature)
    return result

def generate_games_serial(net, device, n_games, sims=100, verbose=True):
    net.eval()
    new_samples = []
    
    for i in range(n_games):
        game = play_game(net, device, sims=sims)
        new_samples.extend(game)
        
        if verbose and (i + 1) % 50 == 0:
            print(f"  [{i+1}/{n_games}] {len(new_samples)} positions")
    
    return new_samples

def generate_games_parallel(net, device, n_games, sims=100, n_workers=4, verbose=True):
    net.eval()
    
    net_state = None
    if net is not None:
        net_state = {k: v.cpu() for k, v in net.state_dict().items()}
    
    new_samples = []
    games_per_worker = n_games // n_workers
    remaining = n_games % n_workers
    
    tasks = []
    for w in range(n_workers):
        count = games_per_worker + (1 if w < remaining else 0)
        tasks.append((net_state, sims, 'softmax', w))
    
    with ThreadPoolExecutor(max_workers=n_workers) as executor:
        futures = [executor.submit(_play_game_worker, task) for task in tasks]
        
        completed = 0
        for future in as_completed(futures):
            try:
                game_result = future.result()
                new_samples.extend(game_result)
                completed += 1
                if verbose and completed % 2 == 0:
                    print(f"  [{completed}/{n_workers}] workers done, {len(new_samples)} positions")
            except Exception as e:
                print(f"Worker error: {e}")
    
    return new_samples

def generate_games(net, device, n_games, sims=100, n_workers=4, use_parallel=True, verbose=True):
    if use_parallel and n_workers > 1:
        samples = generate_games_parallel(net, device, n_games, sims, n_workers, verbose)
    else:
        samples = generate_games_serial(net, device, n_games, sims, verbose)
    
    existing = []
    if os.path.exists(BUFFER_PATH):
        try:
            existing = pickle.load(open(BUFFER_PATH, "rb"))
        except:
            pass
    
    combined = (existing + samples)[-BUFFER_MAX:]
    
    try:
        pickle.dump(combined, open(BUFFER_PATH, "wb"))
    except:
        pass
    
    if verbose:
        print(f"  Buffer: {len(combined)} positions total")
    
    return len(combined)

def generate_games_simple_heuristic(n_games, verbose=True):
    from bot import greedy_move, apply_move, valid_moves, check_winner, count_players
    
    random.seed(12345)
    new_samples = []
    
    for g in range(n_games):
        owner, orbs, history = [-1] * BOARD_SIZE, [0] * BOARD_SIZE, []
        player, move_num = 0, 0
        
        for step in range(250):
            moves = valid_moves(owner, player)
            if not moves:
                break
            
            move = greedy_move(owner, orbs, player)
            if move is None:
                move = moves[0]
            
            pi = np.zeros(BOARD_SIZE, dtype=np.float32)
            if move is not None:
                pi[move] = 1.0
            
            history.append((owner[:], orbs[:], player, pi.copy()))
            
            zob = ZobristHasher(owner, orbs)
            apply_move(owner, orbs, move, player, zob)
            move_num += 1
            
            winner = check_winner(owner, orbs, move_num)
            if winner != -1:
                result = 1.0 if winner == player else -1.0
                new_samples.extend([(os, ob, pid, pi_s, result if pid == winner else -result) 
                                   for os, ob, pid, pi_s in history])
                break
            
            player = 1 - player
        else:
            c0, c1 = count_players(owner, orbs)
            winner = 0 if c0 > c1 else (1 if c1 > c0 else -1)
            new_samples.extend([(os, ob, pid, pi_s, (1.0 if pid == winner else -1.0) if winner != -1 else 0.0) 
                               for os, ob, pid, pi_s in history])
        
        if verbose and (g + 1) % 100 == 0:
            print(f"  [{g+1}/{n_games}] {len(new_samples)} positions")
    
    existing = []
    if os.path.exists(BUFFER_PATH):
        try:
            existing = pickle.load(open(BUFFER_PATH, "rb"))
        except:
            pass
    
    combined = (existing + new_samples)[-BUFFER_MAX:]
    
    try:
        pickle.dump(combined, open(BUFFER_PATH, "wb"))
    except:
        pass
    
    if verbose:
        print(f"  Buffer: {len(combined)} positions total")
    
    return len(combined)

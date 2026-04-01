import os, pickle, random, time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

from nn import ChainReactionNet, LightNet, board_to_tensor, board_to_tensor_batch, BOARD_SIZE, ROWS, COLS, model_summary
from self_play import generate_games, generate_games_simple_heuristic

WORK_DIR = os.environ.get("WORK_DIR", "/kaggle/working")
BUFFER_PATH = os.path.join(WORK_DIR, "buffer.pkl")
CKPT_PATH = os.path.join(WORK_DIR, "checkpoint.pth")
EXPORT_PATH = os.path.join(WORK_DIR, "chain_reaction.pt")
BEST_MODEL_PATH = os.path.join(WORK_DIR, "best_model.pth")

FILTERS = 128
RES_BLOCKS = 10
DROPOUT = 0.15

LR = 1e-3
WEIGHT_DECAY = 1e-4
BATCH_SIZE = 512
BATCHES_EPOCH = 400

EPOCHS_ITER = 6
GAMES_ITER = 300
MCTS_SIMS = 120
N_WORKERS = 4

EVAL_GAMES = 50
WIN_THRESHOLD = 0.52

BOOTSTRAP_GAMES = 500
BOOTSTRAP_SIMS = 20

class PositionDataset(Dataset):
    def __init__(self, samples):
        self.samples = samples
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        owner, orbs, pid, pi, z = self.samples[idx]
        state = board_to_tensor(owner, orbs, pid)
        return state, torch.tensor(pi, dtype=torch.float32), torch.tensor(z, dtype=torch.float32)

def save_ckpt(net, opt, sched, it, best_wr):
    raw = net.module if isinstance(net, nn.DataParallel) else net
    torch.save({
        "it": it,
        "best_wr": best_wr,
        "model": raw.state_dict(),
        "opt": opt.state_dict(),
        "sched": sched.state_dict() if sched else None
    }, CKPT_PATH)

def load_ckpt(net, opt, sched):
    if not os.path.exists(CKPT_PATH):
        return 0, 0.0
    
    raw = net.module if isinstance(net, nn.DataParallel) else net
    ckpt = torch.load(CKPT_PATH, map_location="cpu")
    raw.load_state_dict(ckpt["model"])
    if opt is not None and "opt" in ckpt and ckpt["opt"] is not None:
        opt.load_state_dict(ckpt["opt"])
    if sched is not None and "sched" in ckpt and ckpt["sched"] is not None:
        sched.load_state_dict(ckpt["sched"])
    return ckpt.get("it", 0), ckpt.get("best_wr", 0.0)

def export_model(net):
    raw = net.module if isinstance(net, nn.DataParallel) else net
    dev = next(raw.parameters()).device
    raw.eval().cpu()
    try:
        torch.jit.script(raw).save(EXPORT_PATH)
    except:
        torch.save(raw.state_dict(), EXPORT_PATH.replace('.pt', '_state.pt'))
    raw.to(dev)

def sample_batch(samples, device):
    if len(samples) == 0:
        return None, None, None
    
    batch = random.sample(samples, min(BATCH_SIZE, len(samples)))
    
    states = torch.cat([board_to_tensor(own, orb, pid) for own, orb, pid, pi, z in batch]).to(device)
    pis = torch.stack([torch.tensor(pi, dtype=torch.float32) for own, orb, pid, pi, z in batch]).to(device)
    zs = torch.tensor([z for own, orb, pid, pi, z in batch], dtype=torch.float32).unsqueeze(1).to(device)
    
    return states, pis, zs

def train_epoch(net, opt, samples, device, scheduler=None):
    net.train()
    total_loss = 0.0
    total_policy_loss = 0.0
    total_value_loss = 0.0
    
    for _ in range(BATCHES_EPOCH):
        s, p_t, z_t = sample_batch(samples, device)
        if s is None:
            continue
        
        opt.zero_grad()
        
        p_logits, v = net(s)
        
        policy_loss = -(p_t * torch.log_softmax(p_logits, 1)).sum(1).mean()
        value_loss = nn.functional.mse_loss(v, z_t)
        
        loss = policy_loss + 0.5 * value_loss
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        
        if scheduler is not None:
            scheduler.step()
        
        total_loss += loss.item()
        total_policy_loss += policy_loss.item()
        total_value_loss += value_loss.item()
    
    n = BATCHES_EPOCH
    return total_loss / n, total_policy_loss / n, total_value_loss / n

def set_nn_functions(net, device):
    import bot
    
    def policy_fn(owner, orbs, player_id):
        t = board_to_tensor(owner, orbs, player_id).to(device)
        with torch.no_grad():
            logits, _ = net(t)
        priors = torch.softmax(logits[0], dim=0).cpu().numpy()
        moves = bot.valid_moves(owner, player_id)
        mask = np.zeros(BOARD_SIZE, dtype=np.float32)
        mask[moves] = 1.0
        priors = priors * mask
        s = priors.sum()
        return priors / s if s > 0 else None
    
    def value_fn(owner, orbs, player_id):
        t = board_to_tensor(owner, orbs, player_id).to(device)
        with torch.no_grad():
            _, val = net(t)
        return float(val[0, 0])
    
    bot.set_nn_functions(policy_fn, value_fn)

def eval_vs_ab(net, device, n_games=EVAL_GAMES, use_nn_moves=True):
    import bot
    from bot import apply_move, valid_moves, check_winner, ZobristHasher, count_players
    
    raw = net.module if isinstance(net, nn.DataParallel) else net
    raw.eval()
    
    def nn_policy(owner, orbs, player_id):
        if not use_nn_moves:
            return None
        t = board_to_tensor(owner, orbs, player_id).to(device)
        with torch.no_grad():
            logits, _ = net(t)
        priors = torch.softmax(logits[0], dim=0).cpu().numpy()
        moves = valid_moves(owner, player_id)
        mask = np.zeros(BOARD_SIZE, dtype=np.float32)
        mask[moves] = 1.0
        priors = priors * mask
        s = priors.sum()
        return priors / s if s > 0 else None
    
    wins = 0
    nn_side_wins = {0: 0, 1: 0}
    
    for g in range(n_games):
        nn_side = g % 2
        owner, orbs = [-1] * BOARD_SIZE, [0] * BOARD_SIZE
        player, move_num = 0, 0
        
        if use_nn_moves:
            set_nn_functions(raw, device)
        
        for step in range(250):
            moves = valid_moves(owner, player)
            if not moves:
                break
            
            if player == nn_side and use_nn_moves:
                pr = nn_policy(owner, orbs, player)
                move = int(pr.argmax()) if pr is not None else random.choice(moves)
            else:
                bot.USE_NN = False
                state = [[(None if owner[r*COLS+c] == -1 else owner[r*COLS+c], orbs[r*COLS+c]) 
                         for c in range(COLS)] for r in range(ROWS)]
                rc = bot.get_move(state, player)
                move = rc[0] * COLS + rc[1]
            
            zob = ZobristHasher(owner, orbs)
            apply_move(owner, orbs, move, player, zob)
            move_num += 1
            
            w = check_winner(owner, orbs, move_num)
            if w != -1:
                if w == nn_side:
                    wins += 1
                    nn_side_wins[nn_side] += 1
                break
            
            player = 1 - player
    
    bot.USE_NN = False
    
    return wins / n_games

def bootstrap_with_heuristic(n_games=BOOTSTRAP_GAMES, verbose=True):
    print(f"Bootstrapping with heuristic games ({n_games} games)...")
    generate_games_simple_heuristic(n_games, verbose=verbose)
    print("Bootstrap complete!")

def train(total_iterations=30):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    
    print("Device: {} | GPUs: {}".format(device, n_gpus))
    print(f"Config: {FILTERS} filters, {RES_BLOCKS} res blocks, {DROPOUT} dropout")
    
    net = ChainReactionNet(FILTERS, RES_BLOCKS, DROPOUT).to(device)
    if n_gpus > 1:
        net = nn.DataParallel(net)
    
    print(f"Model parameters: {sum(p.numel() for p in net.parameters()):,}")
    
    opt = optim.AdamW(net.parameters(), lr=LR, weight_decay=WEIGHT_DECAY, amsgrad=True)
    
    total_steps = total_iterations * EPOCHS_ITER * BATCHES_EPOCH
    scheduler = optim.lr_scheduler.OneCycleLR(
        opt, max_lr=LR, total_steps=total_steps, 
        pct_start=0.1, anneal_strategy='cos'
    )
    
    start_it, best_wr = load_ckpt(net, opt, scheduler)
    
    if not os.path.exists(BUFFER_PATH) or os.path.getsize(BUFFER_PATH) < 1000:
        bootstrap_with_heuristic(BOOTSTRAP_GAMES)
    
    for it in range(start_it, total_iterations):
        t0 = time.time()
        print(f"\n{'='*56}")
        print(f"Iteration {it+1}/{total_iterations}")
        print(f"{'='*56}")
        
        raw = net.module if isinstance(net, nn.DataParallel) else net
        raw.eval()
        
        print("1. Self-play (MCTS)...")
        t1 = time.time()
        generate_games(raw, device, GAMES_ITER, sims=MCTS_SIMS, n_workers=N_WORKERS, use_parallel=True)
        print(f"   Self-play time: {(time.time()-t1)/60:.1f} min")
        
        samples = []
        if os.path.exists(BUFFER_PATH):
            try:
                samples = pickle.load(open(BUFFER_PATH, "rb"))
            except:
                pass
        
        print(f"2. Training on {len(samples)} positions...")
        
        for ep in range(EPOCHS_ITER):
            loss, pol_loss, val_loss = train_epoch(net, opt, samples, device, scheduler)
            current_lr = opt.param_groups[0]['lr']
            print(f"   Epoch {ep+1}/{EPOCHS_ITER} | Loss: {loss:.4f} (P: {pol_loss:.4f}, V: {val_loss:.4f}) | LR: {current_lr:.6f}")
        
        print("3. Evaluating vs alpha-beta...")
        t2 = time.time()
        wr = eval_vs_ab(net, device, n_games=EVAL_GAMES)
        print(f"   Win rate: {wr:.2%} (need >{WIN_THRESHOLD:.2%}) | Eval time: {(time.time()-t2)/60:.1f} min")
        
        is_best = wr >= WIN_THRESHOLD or it == 0
        if is_best:
            best_wr = max(best_wr, wr)
            raw2 = net.module if isinstance(net, nn.DataParallel) else net
            torch.save(raw2.state_dict(), BEST_MODEL_PATH)
            export_model(net)
            print(f"   Saved best model (WR: {best_wr:.2%})")
        
        save_ckpt(net, opt, scheduler, it + 1, best_wr)
        
        total_time = (time.time() - t0) / 60
        print(f"   Total time: {total_time:.1f} min | Best WR: {best_wr:.2%}")
    
    print(f"\n{'='*56}")
    print(f"Training complete!")
    print(f"Best WR: {best_wr:.2%}")
    print(f"Model: {EXPORT_PATH}")
    print(f"{'='*56}")

def quick_train(n_iterations=3):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    print(f"Quick training on {device}")
    
    net = ChainReactionNet(filters=64, res_blocks=4, dropout=0.1).to(device)
    opt = optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
    
    if not os.path.exists(BUFFER_PATH) or os.path.getsize(BUFFER_PATH) < 1000:
        print("Running bootstrap...")
        generate_games_simple_heuristic(200)
    
    samples = []
    if os.path.exists(BUFFER_PATH):
        samples = pickle.load(open(BUFFER_PATH, "rb"))
    
    print(f"Training on {len(samples)} samples for {n_iterations} iterations...")
    
    for it in range(n_iterations):
        loss, _, _ = train_epoch(net, opt, samples, device)
        print(f"Iter {it+1}: loss={loss:.4f}")
    
    torch.save(net.state_dict(), EXPORT_PATH)
    print(f"Saved to {EXPORT_PATH}")

if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == 'quick':
        quick_train()
    else:
        train()

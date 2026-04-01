import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

ROWS, COLS, BOARD_SIZE = 12, 8, 96
CHANNELS = 16

_CRIT = tuple(sum([r>0, r<ROWS-1, c>0, c<COLS-1]) for r in range(ROWS) for c in range(COLS))

class ResBlock(nn.Module):
    def __init__(self, f, dropout=0.1):
        super().__init__()
        self.conv1 = nn.Conv2d(f, f, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(f)
        self.conv2 = nn.Conv2d(f, f, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(f)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
    
    def forward(self, x):
        residual = x
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.dropout(x)
        x = self.bn2(self.conv2(x))
        return F.relu(x + residual)

class SEBlock(nn.Module):
    def __init__(self, channels, reduction=8):
        super().__init__()
        self.fc1 = nn.Linear(channels, channels // reduction)
        self.fc2 = nn.Linear(channels // reduction, channels)
    
    def forward(self, x):
        b, c, h, w = x.size()
        y = x.view(b, c, -1).mean(dim=2)
        y = F.relu(self.fc1(y))
        y = torch.sigmoid(self.fc2(y))
        y = y.view(b, c, 1, 1)
        return x * y

class ChainReactionNet(nn.Module):
    def __init__(self, filters=128, res_blocks=10, dropout=0.15):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(CHANNELS, filters, 3, padding=1, bias=False),
            nn.BatchNorm2d(filters),
            nn.ReLU(),
            nn.Conv2d(filters, filters, 3, padding=1, bias=False),
            nn.BatchNorm2d(filters),
            nn.ReLU()
        )
        
        self.se = SEBlock(filters)
        
        self.tower = nn.Sequential(
            *[ResBlock(filters, dropout) for _ in range(res_blocks)]
        )
        
        self.p_conv = nn.Sequential(
            nn.Conv2d(filters, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 2, 1, bias=False),
            nn.BatchNorm2d(2),
            nn.ReLU()
        )
        self.p_fc = nn.Sequential(
            nn.Linear(2 * ROWS * COLS, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, BOARD_SIZE)
        )
        
        self.v_conv = nn.Sequential(
            nn.Conv2d(filters, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 1, 1, bias=False),
            nn.BatchNorm2d(1),
            nn.ReLU()
        )
        self.v_fc = nn.Sequential(
            nn.Linear(ROWS * COLS, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Tanh()
        )
        
        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        x = self.stem(x)
        x = self.se(x)
        x = self.tower(x)
        
        p = self.p_conv(x).flatten(1)
        policy = self.p_fc(p)
        
        v = self.v_conv(x).flatten(1)
        value = self.v_fc(v)
        
        return policy, value

class LightNet(nn.Module):
    def __init__(self, filters=64, res_blocks=4):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(CHANNELS, filters, 3, padding=1, bias=False),
            nn.BatchNorm2d(filters),
            nn.ReLU()
        )
        self.tower = nn.Sequential(*[ResBlock(filters, 0.05) for _ in range(res_blocks)])
        
        self.p_conv = nn.Conv2d(filters, 2, 1)
        self.p_fc = nn.Linear(2 * ROWS * COLS, BOARD_SIZE)
        
        self.v_conv = nn.Conv2d(filters, 1, 1)
        self.v_fc = nn.Sequential(nn.Linear(ROWS * COLS, 32), nn.ReLU(), nn.Linear(32, 1), nn.Tanh())
    
    def forward(self, x):
        x = self.tower(self.stem(x))
        return self.p_fc(self.p_conv(x).flatten(1)), self.v_fc(self.v_conv(x).flatten(1))

def board_to_tensor(owner, orbs, player_id):
    t = np.zeros((CHANNELS, ROWS, COLS), dtype=np.float32)
    total, opp = 0, 1 - player_id
    
    for i in range(BOARD_SIZE):
        r, c = i // COLS, i % COLS
        ob, ow = orbs[i], owner[i]
        cr = _CRIT[i]
        total += ob
        
        t[0, r, c] = cr / 4.0
        
        if ow == player_id:
            t[1, r, c] = ob / cr
            t[2, r, c] = 1.0
            if ob >= cr - 1:
                t[3, r, c] = 1.0
            if ob >= cr:
                t[4, r, c] = 1.0
            t[5, r, c] = min(ob, 10) / 10.0
        
        elif ow == opp:
            t[6, r, c] = ob / cr
            t[7, r, c] = 1.0
            if ob >= cr - 1:
                t[8, r, c] = 1.0
            if ob >= cr:
                t[9, r, c] = 1.0
            t[10, r, c] = min(ob, 10) / 10.0
        
        else:
            t[11, r, c] = 1.0
    
    my_near_crit = sum(1 for i in range(BOARD_SIZE) if owner[i] == player_id and orbs[i] >= _CRIT[i] - 1)
    opp_near_crit = sum(1 for i in range(BOARD_SIZE) if owner[i] == opp and orbs[i] >= _CRIT[i] - 1)
    t[12, :, :] = my_near_crit / 20.0
    t[13, :, :] = opp_near_crit / 20.0
    
    t[14, :, :] = total / BOARD_SIZE
    
    t[15, :, :] = 1.0 if player_id == 0 else -1.0
    
    return torch.from_numpy(t).unsqueeze(0)

def board_to_tensor_batch(samples):
    return torch.cat([board_to_tensor(s[0], s[1], s[2]) for s in samples])

def get_model_size(model):
    return sum(p.numel() for p in model.parameters())

def model_summary(model):
    total = get_model_size(model)
    print(f"Total parameters: {total:,}")
    print(f"Model size: {total * 4 / 1024 / 1024:.2f} MB (FP32)")

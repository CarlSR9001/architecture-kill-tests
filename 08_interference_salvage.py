"""
INTERFERENCE — salvage attempt.

Kill test result: +1.5% over matched real ensemble, but tied with a plain MLP
on FashionMNIST. The architectural claim ("phase preserves structure real
averaging cannot") only has meat on tasks where real ensembles genuinely
outperform a matched-param MLP.

Salvage plan: try several task regimes to find one where real ensemble >
plain MLP at matched params. If any such regime exists, test whether
interference wins there. If none does, the architecture has no niche.

Task sweep:
  T1. FashionMNIST, tiny-path regime (path_hid=4)      — diversity matters more
  T2. FashionMNIST + 20% label noise                     — ensembles help under noise
  T3. CIFAR-10 mini (train on first 5k, test on 1k)     — small-data regime
  T4. Multi-label FashionMNIST (3 binary attributes)    — correlated multi-output
  T5. XOR-parity task: 8 binary features, label = XOR   — requires routing

For each: train Interference, RealEnsemble, PlainMLP at matched params.
Report the triple.
"""
import time
import torch, torch.nn as nn, torch.nn.functional as F
import torchvision as tv, torchvision.transforms as T
import numpy as np

torch.manual_seed(0); np.random.seed(0)
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ROOT = r"C:\novelty\data"

NC = 10

def make_trunk(out_f=64):
    return nn.Sequential(
        nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(4),
        nn.Flatten(),
        nn.Linear(32*4*4, out_f),
    )

class Interference(nn.Module):
    def __init__(self, trunk, n_paths, path_hid, nc=NC):
        super().__init__()
        self.trunk = trunk
        self.paths = nn.ModuleList([
            nn.Sequential(nn.Linear(trunk_out, path_hid), nn.Tanh(),
                          nn.Linear(path_hid, 2*nc))
            for _ in range(n_paths)])
        self.phase = nn.Parameter(torch.linspace(0, np.pi, n_paths).unsqueeze(1).repeat(1, nc))
        self.nc = nc
    def forward(self, x):
        z = self.trunk(x)
        re = torch.zeros(z.size(0), self.nc, device=z.device)
        im = torch.zeros(z.size(0), self.nc, device=z.device)
        for i, p in enumerate(self.paths):
            out = p(z)
            sr, si = out[:, :self.nc], out[:, self.nc:]
            c, s = torch.cos(self.phase[i]), torch.sin(self.phase[i])
            re = re + sr*c - si*s
            im = im + sr*s + si*c
        return torch.sqrt(re**2 + im**2 + 1e-8)

class RealEnsemble(nn.Module):
    def __init__(self, trunk, n_paths, path_hid, nc=NC):
        super().__init__()
        self.trunk = trunk
        self.paths = nn.ModuleList([
            nn.Sequential(nn.Linear(trunk_out, path_hid), nn.Tanh(),
                          nn.Linear(path_hid, 2*nc))
            for _ in range(n_paths)])
        self.nc = nc
    def forward(self, x):
        z = self.trunk(x)
        outs = []
        for p in self.paths:
            out = p(z)                          # [B, 2*nc]
            out = out.view(out.size(0), self.nc, 2).mean(-1)
            outs.append(out)
        return torch.stack(outs).mean(0)

class PlainMLP(nn.Module):
    def __init__(self, trunk, hid, nc=NC):
        super().__init__()
        self.trunk = trunk
        self.head = nn.Sequential(nn.Linear(trunk_out, hid), nn.Tanh(), nn.Linear(hid, nc))
    def forward(self, x): return self.head(self.trunk(x))

def n_params(m): return sum(p.numel() for p in m.parameters())

def train_eval(model, tr_l, te_l, epochs=6, lr=1e-3, multi_label=False):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(epochs):
        model.train()
        for x,y in tr_l:
            x,y = x.to(DEV), y.to(DEV)
            logits = model(x)
            if multi_label:
                loss = F.binary_cross_entropy_with_logits(logits, y.float())
            else:
                loss = F.cross_entropy(logits, y)
            opt.zero_grad(); loss.backward(); opt.step()
    model.eval()
    tot = 0; cor = 0
    with torch.no_grad():
        for x,y in te_l:
            x,y = x.to(DEV), y.to(DEV)
            logits = model(x)
            if multi_label:
                pred = (torch.sigmoid(logits) > 0.5).float()
                cor += (pred == y.float()).all(dim=1).sum().item()
            else:
                cor += (logits.argmax(1)==y).sum().item()
            tot += y.size(0)
    return cor/tot

# Match param count by adjusting hid in PlainMLP to equal interference params
def run_task(name, tr_l, te_l, n_paths=4, path_hid=16, multi_label=False, nc=NC, seeds=3):
    print(f"\n=== TASK: {name} ===")
    int_accs, re_accs, mlp_accs = [], [], []
    for s in range(seeds):
        torch.manual_seed(s*31 + 7); np.random.seed(s*31 + 7)
        interf = Interference(make_trunk(64), n_paths, path_hid, nc).to(DEV)
        real   = RealEnsemble (make_trunk(64), n_paths, path_hid, nc).to(DEV)
        # match MLP params to interference
        target = n_params(interf) - n_params(make_trunk(64))
        # plain MLP head: 64*h + h + h*nc + nc = h*(65+nc) + nc; solve for h ≈ (target - nc) / (65 + nc)
        h_mlp = max(4, (target - nc) // (65 + nc))
        mlp    = PlainMLP(make_trunk(64), h_mlp, nc).to(DEV)
        if s == 0:
            print(f"  params: interf={n_params(interf)}, real={n_params(real)}, mlp={n_params(mlp)}")
        ia = train_eval(interf, tr_l, te_l, epochs=6, multi_label=multi_label)
        ra = train_eval(real,   tr_l, te_l, epochs=6, multi_label=multi_label)
        ma = train_eval(mlp,    tr_l, te_l, epochs=6, multi_label=multi_label)
        print(f"  seed {s}: interf={ia:.3f}  real_ens={ra:.3f}  plain_mlp={ma:.3f}")
        int_accs.append(ia); re_accs.append(ra); mlp_accs.append(ma)
    ir = np.mean(int_accs); rr = np.mean(re_accs); mr = np.mean(mlp_accs)
    print(f"  mean:   interf={ir:.3f}±{np.std(int_accs):.3f}  real={rr:.3f}±{np.std(re_accs):.3f}  mlp={mr:.3f}±{np.std(mlp_accs):.3f}")
    return ir, rr, mr

trunk_out = 64

# ---- load datasets once ----
tfm = T.Compose([T.ToTensor(), T.Normalize((0.5,),(0.5,))])
fm_tr = tv.datasets.FashionMNIST(ROOT, train=True,  download=True, transform=tfm)
fm_te = tv.datasets.FashionMNIST(ROOT, train=False, download=True, transform=tfm)
fm_trl = torch.utils.data.DataLoader(fm_tr, batch_size=256, shuffle=True,  num_workers=0)
fm_tel = torch.utils.data.DataLoader(fm_te, batch_size=512, shuffle=False, num_workers=0)

# T1: tiny-path regime
t1 = run_task("T1 FashionMNIST tiny path_hid=4", fm_trl, fm_tel, n_paths=4, path_hid=4)

# T2: noisy labels
import copy
noisy_targets = torch.tensor(fm_tr.targets)
noise_mask = torch.rand(len(noisy_targets)) < 0.2
noisy_targets[noise_mask] = torch.randint(0, 10, (noise_mask.sum(),))
class NoisyFMN(torch.utils.data.Dataset):
    def __init__(self, base, t): self.b = base; self.t = t
    def __len__(self): return len(self.b)
    def __getitem__(self, i): x,_ = self.b[i]; return x, self.t[i].item()
nfm = NoisyFMN(fm_tr, noisy_targets)
noisy_trl = torch.utils.data.DataLoader(nfm, batch_size=256, shuffle=True, num_workers=0)
t2 = run_task("T2 FashionMNIST 20% label noise", noisy_trl, fm_tel, n_paths=4, path_hid=16)

# T3: small-data regime (first 2000 training samples)
from torch.utils.data import Subset
small_trl = torch.utils.data.DataLoader(Subset(fm_tr, range(2000)),
                                         batch_size=128, shuffle=True, num_workers=0)
t3 = run_task("T3 FashionMNIST small-data (N=2000)", small_trl, fm_tel,
              n_paths=4, path_hid=16, seeds=3)

# T4: multi-label (3 correlated binary attributes)
def multi_attr(y):
    # 0: is_upper (tshirt,pullover,coat,shirt = 0,2,4,6)  -- map to top/bottom
    # 1: is_footwear (sandal,sneaker,ankle_boot = 5,7,9)
    # 2: is_accessory (bag = 8)
    upper = y in (0,2,3,4,6)         # tops
    foot  = y in (5,7,9)
    other = y in (1,8)               # trouser, bag
    return torch.tensor([upper, foot, other], dtype=torch.float32)
class MultiAttrFMN(torch.utils.data.Dataset):
    def __init__(self, base): self.b = base
    def __len__(self): return len(self.b)
    def __getitem__(self, i):
        x, y = self.b[i]; return x, multi_attr(y)
mafm_tr = MultiAttrFMN(fm_tr); mafm_te = MultiAttrFMN(fm_te)
ma_trl = torch.utils.data.DataLoader(mafm_tr, batch_size=256, shuffle=True, num_workers=0)
ma_tel = torch.utils.data.DataLoader(mafm_te, batch_size=512, num_workers=0)
t4 = run_task("T4 FashionMNIST multi-label (3 attrs)", ma_trl, ma_tel,
              n_paths=4, path_hid=16, multi_label=True, nc=3)

# T5: XOR parity (8 bits -> 256 classes? or single bit parity?)
# Simpler: 8-bit vector input, label = XOR of all bits
class XORData(torch.utils.data.Dataset):
    def __init__(self, n): self.x = (torch.rand(n, 8) > 0.5).float(); self.y = self.x.sum(1).long() % 2
    def __len__(self): return len(self.x)
    def __getitem__(self, i): return self.x[i].view(1,1,8)*2 - 1, self.y[i]  # pretend 1x1x8 "image"
# For XOR task we need a different trunk. Override globally.
class TrunkXOR(nn.Module):
    def __init__(self, out_f=64):
        super().__init__()
        self.net = nn.Sequential(nn.Flatten(), nn.Linear(8, 32), nn.ReLU(), nn.Linear(32, out_f))
    def forward(self, x): return self.net(x)
# temporarily swap make_trunk
_orig_trunk = make_trunk
def xor_trunk(out_f=64): return TrunkXOR(out_f)
make_trunk = xor_trunk
xor_tr = XORData(4000); xor_te = XORData(1000)
xor_trl = torch.utils.data.DataLoader(xor_tr, batch_size=256, shuffle=True)
xor_tel = torch.utils.data.DataLoader(xor_te, batch_size=512)
t5 = run_task("T5 8-bit parity XOR", xor_trl, xor_tel, n_paths=4, path_hid=16, nc=2, seeds=3)
make_trunk = _orig_trunk

# ---- summary ----
print("\n" + "="*60)
print("SALVAGE SUMMARY")
print("="*60)
tasks = [("T1 tiny-path", t1), ("T2 label-noise", t2), ("T3 small-data", t3),
         ("T4 multi-label", t4), ("T5 XOR-parity", t5)]
print(f"{'task':<20s}  {'interf':>8s}  {'real_ens':>10s}  {'plain_mlp':>10s}  {'ens>mlp?':>10s}  {'int_wins_ens?':>14s}")
for name,(i,r,m) in tasks:
    flag1 = "YES" if r > m + 0.005 else "no "
    flag2 = "YES" if i > r + 0.005 else "no "
    print(f"{name:<20s}  {i:>8.3f}  {r:>10.3f}  {m:>10.3f}  {flag1:>10s}  {flag2:>14s}")

print("\n=== VERDICT ===")
rescued = False
for name,(i,r,m) in tasks:
    if r > m + 0.005 and i >= r - 0.005:
        print(f"  >> SALVAGED: on {name}, real ensemble > plain MLP ({r:.3f} > {m:.3f}) AND interference ties/beats real ({i:.3f} vs {r:.3f}).")
        rescued = True
if not rescued:
    any_ens_beats_mlp = any(r > m + 0.005 for _,(_,r,m) in tasks)
    if not any_ens_beats_mlp:
        print("  XX STILL KILLED: no task found where real ensemble > plain MLP. Interference has no niche.")
    else:
        print("  XX STILL KILLED: some tasks reward ensembles, but interference does not win on any of them.")

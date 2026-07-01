"""
INTERFERENCE — kill test at real scale.

Claim: multiple parallel paths each producing (real, imag) outputs combined
via phase-offset complex addition encode structure that a real-valued
ensemble cannot, by preserving agreement/disagreement in phase relations.

Kill test: a matched-parameter real ensemble with 2× output dims per path
(to match the real+imag capacity) should fail to match interference on any
task where phase relations carry information.

Setup: FashionMNIST with a small shared CNN front-end and parallel heads.
Then a harder variant: FashionMNIST corrupted with structured label noise
to create overlap between easy classes.

Compare, at matched parameter count:
  1. Interference — N paths × (real,imag) outputs, learned per-path phase
  2. Real ensemble — N paths × (2 outputs per class) averaged
  3. Plain MLP classifier   (ceiling/fair baseline)
"""
import time
import torch, torch.nn as nn, torch.nn.functional as F
import torchvision as tv, torchvision.transforms as T
import numpy as np

torch.manual_seed(0); np.random.seed(0)
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ROOT = r"C:\novelty\data"

tfm = T.Compose([T.ToTensor(), T.Normalize((0.5,),(0.5,))])
tr = tv.datasets.FashionMNIST(ROOT, train=True,  download=True, transform=tfm)
te = tv.datasets.FashionMNIST(ROOT, train=False, download=True, transform=tfm)
tr_l = torch.utils.data.DataLoader(tr, batch_size=256, shuffle=True,  num_workers=0)
te_l = torch.utils.data.DataLoader(te, batch_size=512, shuffle=False, num_workers=0)

NC = 10

def make_trunk(out_f=64):
    return nn.Sequential(
        nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(4),
        nn.Flatten(),
        nn.Linear(32*4*4, out_f),
    )

class Interference(nn.Module):
    def __init__(self, n_paths=4, trunk_dim=64, path_hid=16):
        super().__init__()
        self.trunk = make_trunk(trunk_dim)
        self.paths = nn.ModuleList([
            nn.Sequential(nn.Linear(trunk_dim, path_hid), nn.Tanh(),
                          nn.Linear(path_hid, 2*NC))
            for _ in range(n_paths)])
        self.phase = nn.Parameter(torch.linspace(0, np.pi, n_paths).unsqueeze(1).repeat(1, NC))
    def forward(self, x):
        z = self.trunk(x)
        tr_re = torch.zeros(z.size(0), NC, device=z.device)
        tr_im = torch.zeros(z.size(0), NC, device=z.device)
        for i, p in enumerate(self.paths):
            out = p(z)
            sr, si = out[:, :NC], out[:, NC:]
            c, s = torch.cos(self.phase[i]), torch.sin(self.phase[i])
            tr_re = tr_re + sr*c - si*s
            tr_im = tr_im + sr*s + si*c
        return torch.sqrt(tr_re**2 + tr_im**2 + 1e-8)

class RealEnsemble(nn.Module):
    """Matched capacity: each path outputs 2*NC then averages pairs down to NC."""
    def __init__(self, n_paths=4, trunk_dim=64, path_hid=16):
        super().__init__()
        self.trunk = make_trunk(trunk_dim)
        self.paths = nn.ModuleList([
            nn.Sequential(nn.Linear(trunk_dim, path_hid), nn.Tanh(),
                          nn.Linear(path_hid, 2*NC))   # same output width as interference
            for _ in range(n_paths)])
    def forward(self, x):
        z = self.trunk(x)
        outs = []
        for p in self.paths:
            out = p(z)                         # [B, 2*NC]
            out = out.view(out.size(0), NC, 2).mean(-1)  # average the 2 extra dims
            outs.append(out)
        return torch.stack(outs, 0).mean(0)    # average across paths

class SharedMLP(nn.Module):
    """Plain baseline with matched params."""
    def __init__(self, trunk_dim=64, hid=64):
        super().__init__()
        self.trunk = make_trunk(trunk_dim)
        self.head = nn.Sequential(nn.Linear(trunk_dim, hid), nn.Tanh(), nn.Linear(hid, NC))
    def forward(self, x): return self.head(self.trunk(x))

def n_params(m): return sum(p.numel() for p in m.parameters())

def train(model, epochs=6, lr=1e-3):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        for x,y in tr_l:
            x,y = x.to(DEV), y.to(DEV)
            logits = model(x)
            loss = F.cross_entropy(logits, y)
            opt.zero_grad(); loss.backward(); opt.step()
    return time.time()-t0

def evaluate(model):
    model.eval()
    tot = cor = 0
    with torch.no_grad():
        for x,y in te_l:
            x,y = x.to(DEV), y.to(DEV)
            cor += (model(x).argmax(1)==y).sum().item()
            tot += y.size(0)
    return cor/tot

# multiple seeds for reliability
results = {"interference": [], "real_ens": [], "mlp": []}
for seed in range(3):
    torch.manual_seed(seed*17+1); np.random.seed(seed*17+1)
    print(f"\n--- seed {seed} ---")
    interf = Interference(n_paths=4, trunk_dim=64, path_hid=16).to(DEV)
    real   = RealEnsemble (n_paths=4, trunk_dim=64, path_hid=16).to(DEV)
    mlp    = SharedMLP(trunk_dim=64, hid=64).to(DEV)
    print(f"  params: interf={n_params(interf)}, real={n_params(real)}, mlp={n_params(mlp)}")
    for name, m in [("interference", interf), ("real_ens", real), ("mlp", mlp)]:
        dt = train(m, epochs=6)
        a = evaluate(m)
        print(f"  {name:14s} acc={a:.3f}  [{dt:.1f}s]")
        results[name].append(a)

print("\n=== Summary across seeds ===")
for k, vs in results.items():
    print(f"  {k:14s} {np.mean(vs):.3f} ± {np.std(vs):.3f}")

int_mean = np.mean(results["interference"])
real_mean = np.mean(results["real_ens"])
delta = int_mean - real_mean
print(f"\n=== VERDICT ===")
print(f"  Interference - Real Ensemble: {delta:+.3f}")
if delta > 0.005:
    print("  >> SURVIVES: phase-based composition beats matched real ensemble.")
elif delta > -0.005:
    print("  ~  TIED: phase gives no measurable advantage at matched capacity. Inconclusive / park.")
else:
    print("  XX KILLED: real ensemble matches or beats interference at matched capacity.")

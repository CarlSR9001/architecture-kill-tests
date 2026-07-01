"""
METABOLIC — salvage attempt.

Original kill test: fixed K per sample matches static-prune+retrain.
Hypothesis from RESULTS.md: the original claim was 'different inputs
pick different neurons.' The salvage claim is subtler: 'different inputs
need different AMOUNTS of compute.' A per-sample learned K predictor +
mean-K penalty should let easy samples use fewer neurons and hard samples
use more, beating a fixed-K baseline at matched *average* K.

Setup: FashionMNIST, 256-wide gated FC layer. Three models:

  1. Fixed K static prune+retrain (strong baseline from kill test)
  2. Adaptive sigmoid-gate with L1 sparsity penalty
  3. Adaptive sigmoid-gate + explicit per-sample K predictor

We vary the sparsity strength / mean-K target and measure the
accuracy-vs-average-K Pareto curve. The question: does adaptive sparsity
hit a better Pareto frontier than fixed pruning at the same average K?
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

HIDDEN = 256

# --- shared trunk ---
class Trunk(nn.Module):
    def __init__(self):
        super().__init__()
        self.c = nn.Sequential(
            nn.Conv2d(1,32,3,padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32,64,3,padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten())
        self.out = 64*7*7
    def forward(self, x): return self.c(x)

# --- 1. Fixed K static prune+retrain (re-run from kill test as ground-truth baseline) ---
class FullNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.trunk = Trunk()
        self.fc1 = nn.Linear(self.trunk.out, HIDDEN)
        self.fc2 = nn.Linear(HIDDEN, 10)
    def forward(self, x):
        h = F.relu(self.fc1(self.trunk(x)))
        return self.fc2(h)

class PrunedNet(nn.Module):
    def __init__(self, keep_mask):
        super().__init__()
        self.trunk = Trunk()
        self.fc1 = nn.Linear(self.trunk.out, HIDDEN)
        self.fc2 = nn.Linear(HIDDEN, 10)
        self.register_buffer("mask", keep_mask.float())
    def forward(self, x):
        h = F.relu(self.fc1(self.trunk(x))) * self.mask
        return self.fc2(h)

def train(model, epochs=6, lr=1e-3):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(epochs):
        model.train()
        for x,y in tr_l:
            x,y = x.to(DEV), y.to(DEV)
            logits = model(x)
            loss = F.cross_entropy(logits, y)
            opt.zero_grad(); loss.backward(); opt.step()
    return model

def evaluate(model, return_active_count=False):
    model.eval()
    tot = cor = 0
    act = 0.0
    with torch.no_grad():
        for x,y in te_l:
            x,y = x.to(DEV), y.to(DEV)
            if return_active_count and hasattr(model, "last_active"):
                _ = model(x)
                act += model.last_active.sum().item()
            logits = model(x)
            cor += (logits.argmax(1)==y).sum().item(); tot += y.size(0)
    a = cor/tot
    return (a, act/tot) if return_active_count else a

print("=" * 60)
print("STATIC BASELINE CURVE (prune + retrain at multiple K)")
print("=" * 60)

full = FullNet().to(DEV)
train(full, epochs=6)
full_acc = evaluate(full)
print(f"Full reference: {full_acc:.3f}")

static_curve = []   # list of (avg_K, acc)
for K in [8, 16, 32, 48, 64, 96, 128]:
    norms = (full.fc1.weight.data ** 2).sum(1)
    keep = torch.zeros(HIDDEN, device=DEV)
    keep[norms.topk(K).indices] = 1.0
    pn = PrunedNet(keep).to(DEV)
    pn.load_state_dict({**full.state_dict(), "mask": keep}, strict=False)
    pn.fc1.weight.data *= keep.unsqueeze(1)
    pn.fc1.bias.data   *= keep
    # retrain with mask enforced
    opt = torch.optim.Adam(pn.parameters(), lr=5e-4)
    for ep in range(3):
        pn.train()
        for x,y in tr_l:
            x,y = x.to(DEV), y.to(DEV)
            logits = pn(x)
            loss = F.cross_entropy(logits, y)
            opt.zero_grad(); loss.backward(); opt.step()
            pn.fc1.weight.data *= keep.unsqueeze(1)
            pn.fc1.bias.data   *= keep
    a = evaluate(pn)
    static_curve.append((K, a))
    print(f"  static K={K:3d}: acc={a:.3f}")

# --- 2. Adaptive sigmoid gate with L1 penalty ---
print("\n" + "=" * 60)
print("ADAPTIVE SIGMOID-GATE with sparsity penalty")
print("=" * 60)

class AdaptiveGate(nn.Module):
    """Per-sample sigmoid gate driven by a tiny gating head. L1 penalty = sparsity."""
    def __init__(self, trunk, hidden=HIDDEN):
        super().__init__()
        self.trunk = trunk
        self.fc1 = nn.Linear(trunk.out, hidden)
        self.gate = nn.Linear(trunk.out, hidden)
        self.fc2 = nn.Linear(hidden, 10)
        self.last_active = None
    def forward(self, x):
        z = self.trunk(x)
        h = F.relu(self.fc1(z))
        g = torch.sigmoid(self.gate(z) - 1.0)  # bias toward off
        # hard gate at inference for counting
        if self.training:
            gh = g
        else:
            gh = (g > 0.5).float()
        h = h * gh
        self.last_active = (gh > 0.5).float().sum(1)  # per-sample active count
        return self.fc2(h)

adaptive_curve = []
for lam in [0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03]:
    torch.manual_seed(42 + int(lam*100000))
    m = AdaptiveGate(Trunk()).to(DEV)
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    for ep in range(6):
        m.train()
        for x,y in tr_l:
            x,y = x.to(DEV), y.to(DEV)
            logits = m(x)
            # compute sparsity on training pass: fetch gate directly
            z = m.trunk(x)
            g = torch.sigmoid(m.gate(z) - 1.0)
            sparsity = g.mean()  # average gate value per sample per neuron
            loss = F.cross_entropy(logits, y) + lam * sparsity * HIDDEN
            opt.zero_grad(); loss.backward(); opt.step()
    a, avg_k = evaluate(m, return_active_count=True)
    adaptive_curve.append((avg_k, a, lam))
    print(f"  lam={lam:.4f}  avg_K={avg_k:.1f}  acc={a:.3f}")

# --- 3. Adaptive with learned per-sample K via top-K ---
print("\n" + "=" * 60)
print("ADAPTIVE per-sample K via learned K predictor + top-K")
print("=" * 60)

class AdaptiveTopK(nn.Module):
    def __init__(self, trunk):
        super().__init__()
        self.trunk = trunk
        self.fc1 = nn.Linear(trunk.out, HIDDEN)
        self.K_pred = nn.Sequential(nn.Linear(trunk.out, 32), nn.ReLU(), nn.Linear(32, 1))
        self.prio = nn.Parameter(torch.randn(HIDDEN)*0.1)
        self.fc2 = nn.Linear(HIDDEN, 10)
        self.last_active = None
    def forward(self, x):
        z = self.trunk(x)
        h = F.relu(self.fc1(z))
        # predicted K in [1, HIDDEN]
        k_soft = torch.sigmoid(self.K_pred(z))  # [B,1] in (0,1)
        k_scalar = (k_soft.squeeze(-1) * (HIDDEN - 1) + 1).round().long()
        # hard per-sample top-K (can't vectorize cleanly across varying K; approximate with common K for a batch = max)
        eff = h * torch.sigmoid(self.prio)
        # sort once
        vals, idx = eff.sort(dim=1, descending=True)
        # each sample keeps its top k_scalar[i]
        ranks = torch.arange(HIDDEN, device=DEV).unsqueeze(0).expand(h.size(0), HIDDEN)
        keep_mask_sorted = (ranks < k_scalar.unsqueeze(1)).float()  # [B, HIDDEN]
        mask = torch.zeros_like(h).scatter_(1, idx, keep_mask_sorted)
        if self.training:
            # STE through a soft version
            h = h * (mask - eff.detach() + eff)
        else:
            h = h * mask
        self.last_active = k_scalar.float()
        return self.fc2(h)

adaptive_topk_curve = []
for target_k, lam in [(128, 0.0), (64, 0.001), (32, 0.003), (16, 0.01), (8, 0.03)]:
    torch.manual_seed(17 + target_k)
    m = AdaptiveTopK(Trunk()).to(DEV)
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    for ep in range(6):
        m.train()
        for x,y in tr_l:
            x,y = x.to(DEV), y.to(DEV)
            logits = m(x)
            # mean-K penalty — encourage avg K near target
            # Get K prediction from the gate
            z = m.trunk(x)
            k_soft = torch.sigmoid(m.K_pred(z))
            mean_k = k_soft.mean() * HIDDEN
            reg = lam * (mean_k - target_k).clamp(min=0.0)  # penalty only if exceeding
            reg += lam * 0.5 * mean_k / HIDDEN              # always encourage smaller
            loss = F.cross_entropy(logits, y) + reg
            opt.zero_grad(); loss.backward(); opt.step()
    a, avg_k = evaluate(m, return_active_count=True)
    adaptive_topk_curve.append((avg_k, a, target_k))
    print(f"  target_k={target_k:3d}  avg_K={avg_k:.1f}  acc={a:.3f}")

# ---- Pareto curve ----
print("\n" + "=" * 60)
print("PARETO: accuracy vs average active neurons")
print("=" * 60)
print(f"{'method':<22s}  {'avg_K':>8s}  {'acc':>7s}")
for K, a in static_curve:
    print(f"{'static-prune+RT':<22s}  {K:>8.1f}  {a:>7.3f}")
for K, a, lam in adaptive_curve:
    print(f"{'adaptive-sigmoid':<22s}  {K:>8.1f}  {a:>7.3f}  (lam={lam})")
for K, a, tk in adaptive_topk_curve:
    print(f"{'adaptive-topK':<22s}  {K:>8.1f}  {a:>7.3f}  (target={tk})")

# verdict: at matched avg K, is any adaptive method clearly above the static curve?
import bisect
static_sorted = sorted(static_curve)
def static_at(k):
    # linear interp
    xs = [p[0] for p in static_sorted]; ys = [p[1] for p in static_sorted]
    if k <= xs[0]: return ys[0]
    if k >= xs[-1]: return ys[-1]
    i = bisect.bisect_right(xs, k) - 1
    t = (k - xs[i]) / (xs[i+1] - xs[i])
    return ys[i] + t * (ys[i+1] - ys[i])

print("\n=== VERDICT ===")
all_adaptive = [(k,a,"sig") for k,a,_ in adaptive_curve] + [(k,a,"topK") for k,a,_ in adaptive_topk_curve]
wins = 0; total = 0
for k, a, kind in all_adaptive:
    s = static_at(k)
    delta = a - s
    tag = "WIN " if delta > 0.005 else "tie " if delta > -0.005 else "loss"
    total += 1
    if delta > 0.005: wins += 1
    print(f"  adaptive({kind})  avg_K={k:.1f}  adaptive_acc={a:.3f}  static_at_K={s:.3f}  delta={delta:+.3f} [{tag}]")
print(f"\n  adaptive wins over static at matched K: {wins}/{total}")
if wins >= total * 0.5:
    print("  >> SALVAGED: adaptive per-sample budget beats static pruning at matched average K.")
elif wins >= 1:
    print("  ~  PARTIAL: adaptive wins at some K but not consistently.")
else:
    print("  XX STILL KILLED: static pruning dominates across the Pareto frontier.")

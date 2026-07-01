"""
METABOLIC — kill test at real scale.

Claim: a hard top-K input-adaptive gate beats static global top-K pruning
at the same K budget, because *different inputs use different neurons*.

Setup: FashionMNIST, small convnet with a fat FC layer (256 hidden).
Compare, at three budget levels K ∈ {16, 32, 64}:

  A. Full (K=256)                                  — ceiling
  B. Metabolic(K)  — hard top-K per sample, STE     — the candidate
  C. Static-prune(K) — train full, then keep K by row-L2, zero others
  D. Static-prune(K) + retrain                       — strongest baseline
  E. Random-prune(K) — lower bound

Secondary: measure *input-adaptive recruitment* — does Metabolic actually
use different subsets of neurons for different inputs? If the same K
neurons are used for everything then it's just pruning with extra steps.
"""
import time, math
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

HIDDEN = 256  # width of the gated layer

class MetabolicLayer(nn.Module):
    """Hard top-K per sample with STE. K=None means full."""
    def __init__(self, in_f, out_f, k=None):
        super().__init__()
        self.fc = nn.Linear(in_f, out_f)
        self.prio = nn.Parameter(torch.randn(out_f)*0.1)
        self.k = k if k is not None else out_f
        self.last_mask = None
    def forward(self, x):
        h = F.relu(self.fc(x))
        if self.k >= h.size(1):
            self.last_mask = None
            return h
        eff = h * torch.sigmoid(self.prio)  # [B, out_f]
        _, idx = eff.topk(self.k, dim=1)
        hard = torch.zeros_like(h).scatter_(1, idx, 1.0)
        if self.training:
            # STE: forward uses hard, backward flows through eff as a soft gate.
            out = h * (hard - eff.detach() + eff)
        else:
            out = h * hard
        self.last_mask = hard.detach()
        return out

class Net(nn.Module):
    def __init__(self, k=None):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1,32,3,padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32,64,3,padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten())
        self.gated = MetabolicLayer(64*7*7, HIDDEN, k)
        self.out = nn.Linear(HIDDEN, 10)
    def forward(self, x):
        return self.out(self.gated(self.conv(x)))

def train(model, epochs=6, lr=1e-3, desc=""):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        tot = cor = 0
        for x,y in tr_l:
            x,y = x.to(DEV), y.to(DEV)
            logits = model(x)
            loss = F.cross_entropy(logits, y)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += y.size(0); cor += (logits.argmax(1)==y).sum().item()
    return evaluate(model), time.time()-t0

def evaluate(model):
    model.eval()
    tot = cor = 0
    with torch.no_grad():
        for x,y in te_l:
            x,y = x.to(DEV), y.to(DEV)
            cor += (model(x).argmax(1)==y).sum().item()
            tot += y.size(0)
    return cor/tot

def row_l2_indices(layer, k):
    """Return indices of k output neurons with largest row-L2 of fc weight."""
    w = layer.fc.weight.data  # [out_f, in_f]
    norms = (w*w).sum(1)
    return norms.topk(k).indices

# --- (A) Train the full model (ceiling) and a fresh metabolic(K) for each K ---
print("\n=== Metabolic vs Static Pruning on FashionMNIST ===")
print("Training full (K=256) reference model...")
full = Net(k=None).to(DEV)
full_acc, dt = train(full, epochs=6)
print(f"  Full  acc: {full_acc:.3f}  [{dt:.1f}s]")

table = []
for K in [16, 32, 64]:
    print(f"\n--- budget K={K} ---")
    torch.manual_seed(K)

    # (B) Metabolic trained from scratch at this K
    met = Net(k=K).to(DEV)
    met_acc, dt = train(met, epochs=6)
    print(f"  Metabolic(K={K})      acc: {met_acc:.3f}  [{dt:.1f}s]")

    # (C) Static-prune at this K (no retrain)
    st = Net(k=None).to(DEV)
    st.load_state_dict(full.state_dict())
    keep = row_l2_indices(st.gated, K)
    mask = torch.zeros(HIDDEN, device=DEV); mask[keep]=1.0
    st.gated.fc.weight.data *= mask.unsqueeze(1)
    st.gated.fc.bias.data   *= mask
    # also zero the output-layer cols that feed from pruned neurons is not needed —
    # they just receive zero input. leave them.
    st_acc = evaluate(st)
    print(f"  Static-prune(K={K})   acc: {st_acc:.3f}")

    # (D) Static-prune + retrain (stronger baseline)
    st2 = Net(k=None).to(DEV)
    st2.load_state_dict(full.state_dict())
    keep2 = row_l2_indices(st2.gated, K)
    mask2 = torch.zeros(HIDDEN, device=DEV); mask2[keep2]=1.0
    st2.gated.fc.weight.data *= mask2.unsqueeze(1)
    st2.gated.fc.bias.data   *= mask2
    # retrain with mask frozen: easiest way = register a forward hook that zeros
    def hook(module, inp, out, m=mask2):
        return out * m
    h_handle = st2.gated.fc.register_forward_hook(hook)
    st2_acc, dt = train(st2, epochs=3, lr=5e-4)
    h_handle.remove()
    # reapply mask on weights for correctness
    st2.gated.fc.weight.data *= mask2.unsqueeze(1)
    st2.gated.fc.bias.data   *= mask2
    # re-add hook for eval
    h_handle = st2.gated.fc.register_forward_hook(hook)
    st2_acc = evaluate(st2)
    h_handle.remove()
    print(f"  Static+retrain(K={K})  acc: {st2_acc:.3f}")

    # (E) Random pruning at this K
    rp = Net(k=None).to(DEV)
    rp.load_state_dict(full.state_dict())
    perm = torch.randperm(HIDDEN, device=DEV)
    keep3 = perm[:K]
    mask3 = torch.zeros(HIDDEN, device=DEV); mask3[keep3]=1.0
    rp.gated.fc.weight.data *= mask3.unsqueeze(1)
    rp.gated.fc.bias.data   *= mask3
    rp_acc = evaluate(rp)
    print(f"  Random-prune(K={K})   acc: {rp_acc:.3f}")

    table.append((K, full_acc, met_acc, st_acc, st2_acc, rp_acc))

    # --- input-adaptive recruitment check ---
    # For the trained metabolic model, look at which neurons fire for which inputs.
    met.eval()
    with torch.no_grad():
        x, _ = next(iter(te_l))
        x = x.to(DEV)
        _ = met(x)
        m = met.gated.last_mask  # [B, HIDDEN]
        if m is not None:
            per_neuron_rate = m.mean(0)  # how often each neuron fires across the batch
            n_active = (per_neuron_rate > 0).sum().item()
            n_always = (per_neuron_rate > 0.99).sum().item()
            n_sometimes = ((per_neuron_rate > 0.01) & (per_neuron_rate < 0.99)).sum().item()
            # pairwise mask overlap for 500 random pairs
            import random
            B = m.size(0)
            overlaps = []
            for _ in range(500):
                i,j = random.sample(range(B), 2)
                inter = (m[i] * m[j]).sum().item()
                overlaps.append(inter / K)
            print(f"  Metabolic recruitment: active={n_active}/{HIDDEN}, always-on={n_always}, sometimes={n_sometimes}, mean pairwise overlap={np.mean(overlaps):.3f}")

# --- summary ---
print("\n=== SUMMARY ===")
print(f"  Full model (K={HIDDEN}): {full_acc:.3f}")
print(f"{'K':>4}  {'Metabolic':>10}  {'StaticL2':>10}  {'Static+RT':>10}  {'Random':>10}")
for K, _, m, s, sr, r in table:
    print(f"{K:>4}  {m:>10.3f}  {s:>10.3f}  {sr:>10.3f}  {r:>10.3f}")

# verdict: metabolic must beat the BEST static competitor (static+retrain) at matched K
print("\n=== VERDICT ===")
wins = 0; total = 0
for K, _, m, s, sr, r in table:
    best_static = max(s, sr)
    delta = m - best_static
    total += 1
    if delta > 0.005: wins += 1
    print(f"  K={K}: metabolic - best_static = {delta:+.3f}")
if wins == total:
    print("  >> SURVIVES: input-adaptive gate beats static pruning at every K.")
elif wins >= 1:
    print("  ~  PARTIAL: beats static pruning at some K, ties at others.")
else:
    print("  XX KILLED: static pruning matches or beats metabolic at every K. The adaptive gate is not doing work.")

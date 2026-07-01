"""
SYMBIONT — kill test at real scale.

Claim: two 'organism' networks trained on different lossy projections of the
input develop INDEPENDENTLY DEGRADED but COMPLEMENTARY representations, such
that the combined model outperforms any single model while each organism alone
is WORSE than a net trained directly on the same projection.

Kill test: if a single network with the concatenated projections as input
matches or beats the symbiont, then 'mutualism' is just information fusion.

Setup: FashionMNIST. Each image is split into top half (14x28) and bottom
half (14x28). Neither half alone is sufficient (FashionMNIST items often
have diagnostic features in both halves).

Models:
  1. Symbiont         — org_A(top), org_B(bot) → decoder(concat)
  2. Symbiont A-only  — org_A + decoder with org_B output zeroed
  3. Symbiont B-only  — symmetric
  4. Single-concat    — one net on concat(top, bot)               [KILL TEST]
  5. Solo-A           — one net only on top half
  6. Solo-B           — one net only on bot half

Metrics:
  - Final accuracy of 1, 4
  - Symbiont A/B degradation (should drop hard if mutualism is real)
  - Mutualism M = 1 - max(sym_A, sym_B) / sym_combined
  - Compare sym_A vs solo_A — if sym_A < solo_A then the organism is *worse*
    than a net trained on the same info, i.e. structurally degraded.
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

def split(x):
    """Split [B,1,28,28] into top [B,1,14,28] and bottom [B,1,14,28]."""
    return x[:, :, :14, :], x[:, :, 14:, :]

# Each encoder is a small CNN that produces a latent vector.
def make_encoder(feat=32):
    return nn.Sequential(
        nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(2),
        nn.Flatten(),
        nn.Linear(32*2*2, feat),
    )

FEAT = 32
LAT  = 16  # organism output dim

class Symbiont(nn.Module):
    def __init__(self, feat=FEAT, lat=LAT):
        super().__init__()
        self.org_a = nn.Sequential(make_encoder(feat), nn.ReLU(), nn.Linear(feat, lat))
        self.org_b = nn.Sequential(make_encoder(feat), nn.ReLU(), nn.Linear(feat, lat))
        self.dec   = nn.Sequential(nn.Linear(2*lat, 32), nn.ReLU(), nn.Linear(32, 10))
    def forward(self, x, mode="combined"):
        top, bot = split(x)
        za = self.org_a(top)
        zb = self.org_b(bot)
        if mode == "combined":
            return self.dec(torch.cat([za, zb], 1))
        if mode == "a_only":
            return self.dec(torch.cat([za, torch.zeros_like(zb)], 1))
        if mode == "b_only":
            return self.dec(torch.cat([torch.zeros_like(za), zb], 1))

class SingleConcat(nn.Module):
    """Kill-test baseline: one net that sees both halves."""
    def __init__(self, feat=FEAT):
        super().__init__()
        # process the full image — has both halves, ~same compute as symbiont
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(2),
            nn.Flatten(),
            nn.Linear(32*2*2, 32), nn.ReLU(), nn.Linear(32, 10),
        )
    def forward(self, x): return self.net(x)

class SoloHalf(nn.Module):
    """Train on just one half."""
    def __init__(self, half="top"):
        super().__init__()
        self.half = half
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(2),
            nn.Flatten(),
            nn.Linear(32*2*2, 32), nn.ReLU(), nn.Linear(32, 10),
        )
    def forward(self, x):
        top, bot = split(x)
        return self.net(top if self.half == "top" else bot)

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
    return time.time()-t0

def evaluate(model, mode=None):
    model.eval()
    tot = cor = 0
    with torch.no_grad():
        for x,y in te_l:
            x,y = x.to(DEV), y.to(DEV)
            logits = model(x) if mode is None else model(x, mode)
            cor += (logits.argmax(1)==y).sum().item()
            tot += y.size(0)
    return cor/tot

def n_params(m): return sum(p.numel() for p in m.parameters())

# --- train all models ---
print("Training Symbiont...")
sym = Symbiont().to(DEV); dt = train(sym, epochs=8); print(f"  done in {dt:.1f}s  [{n_params(sym)} params]")

print("Training Single-concat (kill-test baseline)...")
sc  = SingleConcat().to(DEV); dt = train(sc, epochs=8); print(f"  done in {dt:.1f}s  [{n_params(sc)} params]")

print("Training Solo-Top...")
sa  = SoloHalf("top").to(DEV); dt = train(sa, epochs=8); print(f"  done in {dt:.1f}s  [{n_params(sa)} params]")

print("Training Solo-Bot...")
sb  = SoloHalf("bot").to(DEV); dt = train(sb, epochs=8); print(f"  done in {dt:.1f}s  [{n_params(sb)} params]")

# --- evaluate ---
sym_combined = evaluate(sym, "combined")
sym_a_only   = evaluate(sym, "a_only")
sym_b_only   = evaluate(sym, "b_only")
sc_acc       = evaluate(sc)
sa_acc       = evaluate(sa)
sb_acc       = evaluate(sb)

print("\n=== Results ===")
print(f"  Symbiont combined   : {sym_combined:.3f}")
print(f"  Symbiont A-only     : {sym_a_only:.3f}")
print(f"  Symbiont B-only     : {sym_b_only:.3f}")
print(f"  Single-concat (kill): {sc_acc:.3f}")
print(f"  Solo-Top            : {sa_acc:.3f}")
print(f"  Solo-Bot            : {sb_acc:.3f}")

M = 1.0 - max(sym_a_only, sym_b_only) / (sym_combined + 1e-9)
print(f"\n  Mutualism M = 1 - max(A,B)/combined = {M:.3f}  (higher = stronger mutualism)")
print(f"  Sym A-only vs Solo-Top: {sym_a_only:.3f} vs {sa_acc:.3f}  (lower = organism is degraded)")
print(f"  Sym B-only vs Solo-Bot: {sym_b_only:.3f} vs {sb_acc:.3f}")

# degradation under Gaussian noise to one latent
print("\n=== Degradation under latent-noise corruption of one organism ===")
sym.eval()
noise_levels = [0.0, 0.5, 1.0, 2.0, 4.0]
def degrade(which):
    accs = []
    with torch.no_grad():
        for nl in noise_levels:
            tot = cor = 0
            for x,y in te_l:
                x,y = x.to(DEV), y.to(DEV)
                top, bot = split(x)
                za = sym.org_a(top)
                zb = sym.org_b(bot)
                if which == "a": za = za + torch.randn_like(za) * nl
                else:            zb = zb + torch.randn_like(zb) * nl
                logits = sym.dec(torch.cat([za, zb], 1))
                cor += (logits.argmax(1)==y).sum().item(); tot += y.size(0)
            accs.append(cor/tot)
    return accs
da = degrade("a"); db = degrade("b")
print(f"  noise levels       : {noise_levels}")
print(f"  corrupt A trajectory: {[round(a,3) for a in da]}")
print(f"  corrupt B trajectory: {[round(a,3) for a in db]}")

# verdict
print("\n=== VERDICT ===")
print(f"  Symbiont: {sym_combined:.3f} | Single-concat: {sc_acc:.3f} | Delta: {sym_combined - sc_acc:+.3f}")
if sym_combined > sc_acc + 0.01:
    print("  >> SURVIVES (on accuracy): symbiont beats single-concat.")
elif sc_acc > sym_combined + 0.01:
    print("  XX KILLED: single-concat beats symbiont — no architectural benefit.")
else:
    print("  ~  TIED on accuracy — symbiont is not providing a capability advantage.")

mutual_ok = (sym_a_only < sa_acc - 0.01) and (sym_b_only < sb_acc - 0.01)
if mutual_ok:
    print("  >> MUTUALISM is genuinely present: each organism underperforms a matched solo net on the same projection.")
else:
    print("  XX MUTUALISM not demonstrated: symbiont organisms are individually as good as solo nets — just info fusion.")

"""
NEGATIVE SPACE — salvage attempt.

Hypothesis from RESULTS.md: NegSpace failed because in 128-D feature space
RBF widths had to grow to cover the data, which killed locality and thus
the 'field decays away from data' property. Two fixes:

  1. L2-normalize features so they live on the unit sphere (bounded volume).
  2. Constrain RBF widths to << median pairwise distance on the sphere,
     forcing locality by construction.
  3. Use cosine-distance RBFs: k(x, c) = exp(alpha * (x·c - 1)).
  4. Train jointly with the backbone so features are pushed to cluster near
     centers rather than spread out.

If *any* of these variants beats feature-KDE/Mahalanobis on AUROC, then
NegSpace has a rescue. If none does, the architecture is dead.

Comparisons, all on frozen unit-normalized features unless labeled 'E2E':
  A. Linear head + feature-KDE                (baseline)
  B. Linear head + Mahalanobis                 (baseline)
  C. NegSpace-RBF (narrow fixed width)         (salvage 1)
  D. NegSpace-RBF (narrow learnable width, capped) (salvage 2)
  E. NegSpace-Cosine (angular distance)         (salvage 3)
  F. NegSpace-Cosine E2E (joint backbone)       (salvage 4)
"""
import math, time, os
import torch, torch.nn as nn, torch.nn.functional as F
import torchvision as tv, torchvision.transforms as T
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import KernelDensity
import numpy as np

torch.manual_seed(0); np.random.seed(0)
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ROOT = r"C:\novelty\data"

tfm = T.Compose([T.ToTensor(), T.Normalize((0.5,),(0.5,))])
fm_tr = tv.datasets.FashionMNIST(ROOT, train=True,  download=True, transform=tfm)
fm_te = tv.datasets.FashionMNIST(ROOT, train=False, download=True, transform=tfm)
mn_te = tv.datasets.MNIST       (ROOT, train=False, download=True, transform=tfm)
tr_l = torch.utils.data.DataLoader(fm_tr, batch_size=256, shuffle=True,  num_workers=0)
id_l = torch.utils.data.DataLoader(fm_te, batch_size=512, num_workers=0)
oo_l = torch.utils.data.DataLoader(mn_te, batch_size=512, num_workers=0)

FEAT = 128

class Backbone(nn.Module):
    def __init__(self, feat=FEAT, l2norm=True):
        super().__init__()
        self.c = nn.Sequential(
            nn.Conv2d(1,32,3,padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32,64,3,padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64,128,3,padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(128, feat))
        self.l2norm = l2norm
    def forward(self, x):
        z = self.c(x)
        if self.l2norm:
            z = F.normalize(z, dim=1)
        return z

class LinearHead(nn.Module):
    def __init__(self, feat=FEAT):
        super().__init__(); self.fc = nn.Linear(feat, 10)
    def forward(self, z): return self.fc(z)

bb = Backbone(l2norm=True).to(DEV)
lin = LinearHead().to(DEV)
opt = torch.optim.Adam(list(bb.parameters())+list(lin.parameters()), lr=1e-3)
print("Training unit-normalized backbone + linear head...")
for ep in range(10):
    bb.train(); lin.train()
    tot = cor = 0
    for x,y in tr_l:
        x,y = x.to(DEV), y.to(DEV)
        logits = lin(bb(x))
        loss = F.cross_entropy(logits*5.0, y)  # scale logits because cosine features are small
        opt.zero_grad(); loss.backward(); opt.step()
        tot += y.size(0); cor += (logits.argmax(1)==y).sum().item()
    print(f"  ep {ep+1}: train acc {cor/tot:.3f}")

def feats_labels(loader):
    bb.eval()
    Zs, Ys = [], []
    with torch.no_grad():
        for x,y in loader:
            Zs.append(bb(x.to(DEV)).cpu()); Ys.append(y)
    return torch.cat(Zs), torch.cat(Ys)

print("Extracting features...")
Z_tr, Y_tr = feats_labels(torch.utils.data.DataLoader(fm_tr, batch_size=512, num_workers=0))
Z_id, Y_id = feats_labels(id_l)
Z_oo, _    = feats_labels(oo_l)

with torch.no_grad():
    lin.eval()
    id_acc = (lin(Z_id.to(DEV)).argmax(1).cpu() == Y_id).float().mean().item()
print(f"Linear head acc on FMNIST (unit features): {id_acc:.3f}")

# subsample for evaluation
N = 5000
Z_id_e, Y_id_e = Z_id[:N], Y_id[:N]
Z_oo_e = Z_oo[:N]

def auroc(id_s, oo_s):
    y = np.concatenate([np.zeros(len(id_s)), np.ones(len(oo_s))])
    s = np.concatenate([id_s, oo_s])
    return roc_auc_score(y, s)

results = {}

# A. feature-KDE on unit-normalized features
idx = torch.randperm(Z_tr.size(0))[:10000]
kde = KernelDensity(kernel="gaussian", bandwidth=0.1)  # narrow for unit sphere
kde.fit(Z_tr[idx].numpy())
lp_id = kde.score_samples(Z_id_e.numpy())
lp_oo = kde.score_samples(Z_oo_e.numpy())
results["A. feature-KDE (unit)"] = auroc(-lp_id, -lp_oo)

# B. Mahalanobis (per-class means on unit sphere)
Zc, Yc = Z_tr.numpy(), Y_tr.numpy()
means = np.stack([Zc[Yc==c].mean(0) for c in range(10)])
centered = np.concatenate([Zc[Yc==c] - means[c] for c in range(10)], 0)
cov = np.cov(centered.T) + 1e-3*np.eye(FEAT)
inv = np.linalg.inv(cov)
def maha(z):
    d = z[:,None,:] - means[None,:,:]
    m = np.einsum("bcf,fg,bcg->bc", d, inv, d)
    return m.min(1)
m_id = maha(Z_id_e.numpy()); m_oo = maha(Z_oo_e.numpy())
results["B. Mahalanobis (unit)"] = auroc(m_id, m_oo)

# Median pairwise distance on unit sphere
def median_dist(Z, n=1500):
    i = torch.randperm(Z.size(0))[:n]; S = Z[i]
    d = torch.cdist(S, S)
    return d[d>0].median().item()
med = median_dist(Z_tr)
print(f"Median pairwise distance on unit sphere: {med:.3f}")

# ----- NegSpace variants -----
class NegRBFNarrow(nn.Module):
    """Narrow FIXED width, centers init from training data."""
    def __init__(self, feat, init_centers, width):
        super().__init__()
        self.c = nn.Parameter(init_centers.clone())
        self.w = nn.Parameter(torch.randn_like(self.c[...,0])*0.1)
        self.width = width
    def field(self, z):
        d2 = ((z.unsqueeze(1).unsqueeze(1) - self.c.unsqueeze(0))**2).sum(-1)
        rbf = torch.exp(-d2 / (2*self.width**2))
        return (rbf * self.w.unsqueeze(0)).sum(-1)
    def forward(self, z): return -self.field(z)
    def ood(self, z):
        return -self.field(z).abs().max(1).values

class NegRBFCapped(nn.Module):
    """Learnable widths but capped to [width_min, width_max]."""
    def __init__(self, feat, init_centers, w_min=0.03, w_max=0.15):
        super().__init__()
        self.c = nn.Parameter(init_centers.clone())
        self.logw = nn.Parameter(torch.zeros_like(init_centers[...,0]))
        self.w_cls = nn.Parameter(torch.randn_like(init_centers[...,0])*0.1)
        self.w_min, self.w_max = w_min, w_max
    def _width(self):
        return self.w_min + (self.w_max - self.w_min) * torch.sigmoid(self.logw)
    def field(self, z):
        d2 = ((z.unsqueeze(1).unsqueeze(1) - self.c.unsqueeze(0))**2).sum(-1)
        w = self._width().unsqueeze(0)
        rbf = torch.exp(-d2 / (2*w*w + 1e-8))
        return (rbf * self.w_cls.unsqueeze(0)).sum(-1)
    def forward(self, z): return -self.field(z)
    def ood(self, z):
        return -self.field(z).abs().max(1).values

class NegCosine(nn.Module):
    """Angular RBF: k(x,c) = exp(alpha * (x·c - 1))."""
    def __init__(self, feat, init_centers, alpha=20.0):
        super().__init__()
        self.c = nn.Parameter(F.normalize(init_centers, dim=-1).clone())
        self.log_alpha = nn.Parameter(torch.tensor(math.log(alpha)))
        self.w = nn.Parameter(torch.randn_like(init_centers[...,0])*0.1)
    def field(self, z):
        c = F.normalize(self.c, dim=-1)
        sim = torch.einsum("bf,ckf->bck", z, c)  # cosine since both unit norm
        k = torch.exp(self.log_alpha.exp() * (sim - 1.0))
        return (k * self.w.unsqueeze(0)).sum(-1)
    def forward(self, z): return -self.field(z)
    def ood(self, z):
        return -self.field(z).abs().max(1).values

def init_centers_per_class(n_centers=16):
    C = torch.zeros(10, n_centers, FEAT)
    for c in range(10):
        pool = Z_tr[Y_tr==c]
        idx = torch.randperm(pool.size(0))[:n_centers]
        C[c] = pool[idx]
    return C

def train_head(head, epochs=25, lr=5e-3, name="", scale=5.0):
    opt = torch.optim.Adam(head.parameters(), lr=lr)
    ds = torch.utils.data.TensorDataset(Z_tr, Y_tr)
    ld = torch.utils.data.DataLoader(ds, batch_size=512, shuffle=True)
    for ep in range(epochs):
        head.train()
        tot = cor = 0
        for z, y in ld:
            z, y = z.to(DEV), y.to(DEV)
            logits = head(z) * scale
            loss = F.cross_entropy(logits, y)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += y.size(0); cor += (logits.argmax(1)==y).sum().item()
        if ep in (0, epochs-1):
            print(f"    {name} ep {ep+1}/{epochs}: train {cor/tot:.3f}")
    head.eval()
    with torch.no_grad():
        acc = (head(Z_id_e.to(DEV)).argmax(1).cpu() == Y_id_e).float().mean().item()
    print(f"  {name} test acc: {acc:.3f}")
    return head, acc

init = init_centers_per_class(16)

# C. Narrow fixed width at 0.1*median
w_narrow = 0.1 * med
print(f"\nTraining NegSpace-RBF narrow fixed width = {w_narrow:.3f}")
rbf_n, rbf_n_acc = train_head(NegRBFNarrow(FEAT, init, w_narrow).to(DEV),
                              epochs=25, name="RBF-narrow")
with torch.no_grad():
    s_id = rbf_n.ood(Z_id_e.to(DEV)).cpu().numpy()
    s_oo = rbf_n.ood(Z_oo_e.to(DEV)).cpu().numpy()
results[f"C. RBF narrow (w={w_narrow:.2f}) acc={rbf_n_acc:.3f}"] = auroc(s_id, s_oo)

# D. Capped learnable widths in [0.03, 0.15]
print("Training NegSpace-RBF capped widths")
rbf_c, rbf_c_acc = train_head(NegRBFCapped(FEAT, init, w_min=0.03, w_max=0.15).to(DEV),
                              epochs=25, name="RBF-capped")
with torch.no_grad():
    s_id = rbf_c.ood(Z_id_e.to(DEV)).cpu().numpy()
    s_oo = rbf_c.ood(Z_oo_e.to(DEV)).cpu().numpy()
results[f"D. RBF capped [.03,.15] acc={rbf_c_acc:.3f}"] = auroc(s_id, s_oo)

# E. Cosine RBF (angular)
print("Training NegSpace-Cosine")
cos, cos_acc = train_head(NegCosine(FEAT, init, alpha=20.0).to(DEV),
                          epochs=25, name="Cosine")
with torch.no_grad():
    s_id = cos.ood(Z_id_e.to(DEV)).cpu().numpy()
    s_oo = cos.ood(Z_oo_e.to(DEV)).cpu().numpy()
results[f"E. Cosine RBF acc={cos_acc:.3f}"] = auroc(s_id, s_oo)

# F. Cosine RBF end-to-end (joint training with backbone)
print("\nTraining Cosine NegSpace end-to-end with a fresh backbone...")
class E2ECos(nn.Module):
    def __init__(self):
        super().__init__()
        self.bb = Backbone(l2norm=True)
        # init centers from a small forward pass
        init_dummy = torch.randn(10, 16, FEAT) * 0.1
        self.head = NegCosine(FEAT, init_dummy, alpha=20.0)
    def forward(self, x):
        return self.head(self.bb(x)) * 5.0
    def ood(self, x):
        return self.head.ood(self.bb(x))

e2e = E2ECos().to(DEV)
# warm-start centers from a forward pass
with torch.no_grad():
    xs, ys = [], []
    for x,y in tr_l:
        xs.append(x); ys.append(y)
        if len(xs)*256 >= 5000: break
    x0 = torch.cat(xs).to(DEV); y0 = torch.cat(ys).to(DEV)
    z0 = e2e.bb(x0)
    centers = torch.zeros(10, 16, FEAT, device=DEV)
    for c in range(10):
        pool = z0[y0==c]
        idx = torch.randperm(pool.size(0))[:16]
        centers[c] = pool[idx]
    e2e.head.c.data.copy_(centers)

opt = torch.optim.Adam(e2e.parameters(), lr=1e-3)
for ep in range(10):
    e2e.train()
    tot = cor = 0
    for x,y in tr_l:
        x,y = x.to(DEV), y.to(DEV)
        logits = e2e(x)
        loss = F.cross_entropy(logits, y)
        opt.zero_grad(); loss.backward(); opt.step()
        tot += y.size(0); cor += (logits.argmax(1)==y).sum().item()
    print(f"  e2e ep {ep+1}: train {cor/tot:.3f}")

e2e.eval()
id_scores, oo_scores = [], []
tot = cor = 0
with torch.no_grad():
    for x,y in id_l:
        x,y = x.to(DEV), y.to(DEV)
        logits = e2e(x)
        id_scores.append(e2e.ood(x).cpu().numpy())
        cor += (logits.argmax(1)==y).sum().item(); tot += y.size(0)
    for x,_ in oo_l:
        oo_scores.append(e2e.ood(x.to(DEV)).cpu().numpy())
e2e_acc = cor/tot
s_id = np.concatenate(id_scores)[:N]
s_oo = np.concatenate(oo_scores)[:N]
results[f"F. Cosine E2E acc={e2e_acc:.3f}"] = auroc(s_id, s_oo)

print("\n================ OOD AUROC (FMNIST vs MNIST) ================")
for k,v in results.items():
    print(f"  {k:48s} {v:.3f}")

baseline_best = max(results["A. feature-KDE (unit)"], results["B. Mahalanobis (unit)"])
neg_best = max(v for k,v in results.items() if not k.startswith(("A.","B.")))
neg_key = max((k for k in results if not k.startswith(("A.","B."))), key=lambda k: results[k])

print(f"\nBest NegSpace variant: {neg_key}  AUROC={neg_best:.3f}")
print(f"Best baseline:          AUROC={baseline_best:.3f}")
print(f"Delta: {neg_best - baseline_best:+.3f}")
if neg_best > baseline_best + 0.02:
    print("  >> SALVAGED: narrow-width / cosine NegSpace beats KDE/Mahalanobis on unit sphere.")
elif neg_best > baseline_best - 0.02:
    print("  ~  TIED: equivalent to feature-space density. Not a novel contribution.")
else:
    print("  XX STILL KILLED: feature-space density baselines are strictly better.")

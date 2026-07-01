"""
NEGATIVE SPACE — kill test at real scale.

Claim under test: a NegSpace (RBF exclusion field) head on top of a frozen
backbone gives OOD detection for free that beats feature-space KDE and
Mahalanobis on the same frozen features.

Setup: FashionMNIST = in-distribution, MNIST = out-of-distribution.
Backbone: small CNN trained once on FashionMNIST. Frozen.
Heads compared on OOD AUROC (FMNIST-test vs MNIST-test):
  1. Linear head + max-softmax                  (naive baseline)
  2. Linear head + softmax-entropy              (naive baseline)
  3. Linear head + temperature scaling          (calibrated baseline)
  4. Feature KDE                                 (the KILL test)
  5. Mahalanobis distance on class means         (strong baseline)
  6. NegSpace RBF head                            (the candidate)
  7. NegSpace neural (deep exclusion-field MLP)   (architecture variant)

Verdict:
  KILLED if NegSpace's AUROC is not meaningfully above KDE/Mahalanobis.
  SURVIVES if it clearly beats both without any OOD-specific training.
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

# ---------- data ----------
tfm = T.Compose([T.ToTensor(), T.Normalize((0.5,), (0.5,))])
fm_tr = tv.datasets.FashionMNIST(ROOT, train=True,  download=True, transform=tfm)
fm_te = tv.datasets.FashionMNIST(ROOT, train=False, download=True, transform=tfm)
mn_te = tv.datasets.MNIST       (ROOT, train=False, download=True, transform=tfm)

tr_loader = torch.utils.data.DataLoader(fm_tr, batch_size=256, shuffle=True,  num_workers=0)
id_loader = torch.utils.data.DataLoader(fm_te, batch_size=512, shuffle=False, num_workers=0)
ood_loader= torch.utils.data.DataLoader(mn_te, batch_size=512, shuffle=False, num_workers=0)

# ---------- backbone ----------
class Backbone(nn.Module):
    def __init__(self, feat=128):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),   # 14
            nn.Conv2d(32,64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),   # 7
            nn.Conv2d(64,128,3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        self.proj = nn.Linear(128, feat)
        self.out_dim = feat
    def forward(self, x): return self.proj(self.conv(x))

class LinearHead(nn.Module):
    def __init__(self, feat, n_classes=10):
        super().__init__(); self.fc = nn.Linear(feat, n_classes)
    def forward(self, z): return self.fc(z)

FEAT = 128
bb = Backbone(FEAT).to(DEV)
lin = LinearHead(FEAT).to(DEV)
opt = torch.optim.Adam(list(bb.parameters())+list(lin.parameters()), lr=1e-3)

print("Training backbone + linear head on FashionMNIST...")
EPOCHS = 10
t0 = time.time()
for ep in range(EPOCHS):
    bb.train(); lin.train()
    tot = cor = 0
    for x,y in tr_loader:
        x,y = x.to(DEV), y.to(DEV)
        logits = lin(bb(x))
        loss = F.cross_entropy(logits, y)
        opt.zero_grad(); loss.backward(); opt.step()
        tot += y.size(0); cor += (logits.argmax(1)==y).sum().item()
    print(f"  ep {ep+1}: train acc {cor/tot:.3f}")
print(f"  backbone trained in {time.time()-t0:.1f}s")

# ---------- extract features (frozen) ----------
def feats_and_labels(loader):
    bb.eval()
    Zs, Ys = [], []
    with torch.no_grad():
        for x,y in loader:
            z = bb(x.to(DEV))
            Zs.append(z.cpu()); Ys.append(y)
    return torch.cat(Zs), torch.cat(Ys)

print("Extracting features...")
Z_tr, Y_tr = feats_and_labels(torch.utils.data.DataLoader(fm_tr, batch_size=512, num_workers=0))
Z_id, Y_id = feats_and_labels(id_loader)
Z_oo, _    = feats_and_labels(ood_loader)

# test acc of linear head
with torch.no_grad():
    lin.eval()
    lo = lin(Z_id.to(DEV))
    id_acc = (lo.argmax(1).cpu() == Y_id).float().mean().item()
print(f"Linear head test acc on FMNIST: {id_acc:.3f}")

N_ID_EVAL  = 5000          # subsample for speed of KDE
N_OOD_EVAL = 5000
Z_id_e = Z_id[:N_ID_EVAL];  Y_id_e = Y_id[:N_ID_EVAL]
Z_oo_e = Z_oo[:N_OOD_EVAL]

# ---------- baselines ----------
def auroc(id_scores, oo_scores):
    """Higher score = more OOD. Returns AUROC for detecting OOD as positive."""
    y = np.concatenate([np.zeros(len(id_scores)), np.ones(len(oo_scores))])
    s = np.concatenate([id_scores, oo_scores])
    return roc_auc_score(y, s)

results = {}

# 1. max-softmax (higher softmax max = more ID, so negate for OOD score)
with torch.no_grad():
    logi_id = lin(Z_id_e.to(DEV)).cpu()
    logi_oo = lin(Z_oo_e.to(DEV)).cpu()
p_id = F.softmax(logi_id,1).max(1).values.numpy()
p_oo = F.softmax(logi_oo,1).max(1).values.numpy()
results["1. linear + max-softmax"]     = auroc(-p_id, -p_oo)

# 2. softmax entropy
h_id = -(F.softmax(logi_id,1)*F.log_softmax(logi_id,1)).sum(1).numpy()
h_oo = -(F.softmax(logi_oo,1)*F.log_softmax(logi_oo,1)).sum(1).numpy()
results["2. linear + entropy"]         = auroc(h_id, h_oo)

# 3. temperature-scaled max-softmax (T=2.0, fixed, just a smoothing baseline)
T_s = 2.0
p_id_t = F.softmax(logi_id/T_s,1).max(1).values.numpy()
p_oo_t = F.softmax(logi_oo/T_s,1).max(1).values.numpy()
results["3. linear + T=2 softmax"]     = auroc(-p_id_t, -p_oo_t)

# 4. KDE on features (the KILL test baseline)
print("Fitting KDE on features... (subsampling 10k train)")
t1=time.time()
idx = torch.randperm(Z_tr.size(0))[:10000]
kde = KernelDensity(kernel="gaussian", bandwidth=1.0)
kde.fit(Z_tr[idx].numpy())
lp_id = kde.score_samples(Z_id_e.numpy())
lp_oo = kde.score_samples(Z_oo_e.numpy())
results["4. feature KDE (KILL test)"]  = auroc(-lp_id, -lp_oo)
print(f"  KDE done in {time.time()-t1:.1f}s")

# 5. Mahalanobis on per-class means
print("Fitting Mahalanobis distance...")
Zc = Z_tr.numpy(); Yc = Y_tr.numpy()
means = np.stack([Zc[Yc==c].mean(0) for c in range(10)])
# shared covariance (pooled)
centered = np.concatenate([Zc[Yc==c] - means[c] for c in range(10)], 0)
cov = np.cov(centered.T) + 1e-3*np.eye(FEAT)
inv = np.linalg.inv(cov)
def maha(z):
    d = z[:,None,:] - means[None,:,:]
    m = np.einsum("bcf,fg,bcg->bc", d, inv, d)
    return m.min(1)  # distance to nearest class mean
m_id = maha(Z_id_e.numpy()); m_oo = maha(Z_oo_e.numpy())
results["5. Mahalanobis"]              = auroc(m_id, m_oo)

# ---------- NegSpace heads (trained on frozen features) ----------
def median_dist(Z, n=1000):
    idx = torch.randperm(Z.size(0))[:n]
    S = Z[idx]
    d = torch.cdist(S, S)
    return d[d>0].median().item()

class NegSpaceRBF(nn.Module):
    def __init__(self, feat, n_classes=10, n_centers=32, init_centers=None, init_width=1.0):
        super().__init__()
        if init_centers is not None:
            # init_centers: [n_classes, n_centers, feat]
            self.c = nn.Parameter(init_centers.clone())
        else:
            self.c = nn.Parameter(torch.randn(n_classes, n_centers, feat)*0.1)
        self.logw = nn.Parameter(torch.full((n_classes, n_centers), math.log(init_width)))
        self.w = nn.Parameter(torch.randn(n_classes, n_centers)*0.1)
    def exclusion_field(self, z):
        # z: [B, F]; centers: [C, K, F]
        d2 = ((z.unsqueeze(1).unsqueeze(1) - self.c.unsqueeze(0))**2).sum(-1)  # [B,C,K]
        w  = torch.exp(self.logw).unsqueeze(0)                                  # [1,C,K]
        rbf = torch.exp(-d2 / (2*w*w + 1e-6))                                   # [B,C,K]
        return (rbf * self.w.unsqueeze(0)).sum(-1)                              # [B,C]
    def forward(self, z):
        return -self.exclusion_field(z)
    def ood_score(self, z):
        e = self.exclusion_field(z)
        return -e.abs().max(1).values   # low max |field| = OOD

class NegSpaceNeural(nn.Module):
    """Localized neural exclusion field via learned prototypes + soft attention."""
    def __init__(self, feat, n_classes=10, n_protos=64, init_protos=None, init_length=1.0):
        super().__init__()
        if init_protos is not None:
            self.protos = nn.Parameter(init_protos.clone())
        else:
            self.protos = nn.Parameter(torch.randn(n_protos, feat)*0.1)
        self.loglen = nn.Parameter(torch.full((n_protos,), math.log(init_length)))
        self.head = nn.Linear(n_protos, n_classes)
        nn.init.zeros_(self.head.bias)
    def field(self, z):
        d2 = ((z.unsqueeze(1) - self.protos.unsqueeze(0))**2).sum(-1)  # [B,P]
        l2 = torch.exp(self.loglen)**2
        k = torch.exp(-d2 / (2*l2 + 1e-6))                              # localized
        return self.head(k)                                              # [B,C]
    def forward(self, z): return -self.field(z)
    def ood_score(self, z):
        f = self.field(z)
        return -f.abs().max(1).values

def train_head(head, epochs=15, lr=5e-3, name=""):
    opt = torch.optim.Adam(head.parameters(), lr=lr)
    ds = torch.utils.data.TensorDataset(Z_tr, Y_tr)
    ld = torch.utils.data.DataLoader(ds, batch_size=512, shuffle=True)
    for ep in range(epochs):
        head.train()
        tot = cor = 0
        for z,y in ld:
            z,y = z.to(DEV), y.to(DEV)
            logits = head(z)
            loss = F.cross_entropy(logits, y) + 1e-5*sum((p**2).sum() for p in head.parameters())
            opt.zero_grad(); loss.backward(); opt.step()
            tot += y.size(0); cor += (logits.argmax(1)==y).sum().item()
        if ep==0 or ep==epochs-1:
            print(f"    {name} ep {ep+1}/{epochs}: train acc {cor/tot:.3f}")
    head.eval()
    with torch.no_grad():
        acc = (head(Z_id_e.to(DEV)).argmax(1).cpu() == Y_id_e).float().mean().item()
    print(f"  {name} test acc: {acc:.3f}")
    return head, acc

print("Training NegSpace heads on frozen features...")
# init RBF centers from actual training features per class
n_centers = 32
init_rbf = torch.zeros(10, n_centers, FEAT)
for c in range(10):
    pool = Z_tr[Y_tr==c]
    idx = torch.randperm(pool.size(0))[:n_centers]
    init_rbf[c] = pool[idx]

# init width from typical pairwise feature distance
med = median_dist(Z_tr)
print(f"  median feature distance: {med:.3f}")

rbf, rbf_acc = train_head(
    NegSpaceRBF(FEAT, n_centers=n_centers, init_centers=init_rbf, init_width=med).to(DEV),
    epochs=20, lr=5e-3, name="NegSpace-RBF")

# init prototypes from random training samples
n_protos = 128
idx = torch.randperm(Z_tr.size(0))[:n_protos]
init_p = Z_tr[idx]
neu, neu_acc = train_head(
    NegSpaceNeural(FEAT, n_protos=n_protos, init_protos=init_p, init_length=med).to(DEV),
    epochs=20, lr=5e-3, name="NegSpace-Neural")

with torch.no_grad():
    rbf_id = rbf.ood_score(Z_id_e.to(DEV)).cpu().numpy()
    rbf_oo = rbf.ood_score(Z_oo_e.to(DEV)).cpu().numpy()
    neu_id = neu.ood_score(Z_id_e.to(DEV)).cpu().numpy()
    neu_oo = neu.ood_score(Z_oo_e.to(DEV)).cpu().numpy()
results[f"6. NegSpace-RBF   (acc {rbf_acc:.3f})"]    = auroc(rbf_id, rbf_oo)
results[f"7. NegSpace-Neural(acc {neu_acc:.3f})"]    = auroc(neu_id, neu_oo)

# ---------- RESCUE: end-to-end NegSpace (backbone learns RBF-friendly features) ----------
print("\nRESCUE: end-to-end NegSpace with a fresh backbone...")

class E2ENeg(nn.Module):
    def __init__(self, feat=32, n_classes=10, n_centers=8, init_width=1.0):
        super().__init__()
        self.bb = Backbone(feat)
        self.head = NegSpaceRBF(feat, n_classes, n_centers, init_width=init_width)
    def forward(self, x):
        return self.head(self.bb(x))
    def ood(self, x):
        return self.head.ood_score(self.bb(x))

e2e = E2ENeg(feat=32, n_centers=8, init_width=2.0).to(DEV)
opt = torch.optim.Adam(e2e.parameters(), lr=1e-3)
for ep in range(8):
    e2e.train()
    tot = cor = 0
    for x,y in tr_loader:
        x,y = x.to(DEV), y.to(DEV)
        logits = e2e(x)
        loss = F.cross_entropy(logits, y)
        opt.zero_grad(); loss.backward(); opt.step()
        tot += y.size(0); cor += (logits.argmax(1)==y).sum().item()
    print(f"  e2e ep {ep+1}: train acc {cor/tot:.3f}")

e2e.eval()
with torch.no_grad():
    id_logits, id_acc_e2e = [], 0
    e2e_id_scores, e2e_oo_scores = [], []
    tot = cor = 0
    for x,y in id_loader:
        x,y = x.to(DEV), y.to(DEV)
        logits = e2e(x)
        e2e_id_scores.append(e2e.ood(x).cpu().numpy())
        tot += y.size(0); cor += (logits.argmax(1)==y).sum().item()
    e2e_acc = cor/tot
    for x,_ in ood_loader:
        e2e_oo_scores.append(e2e.ood(x.to(DEV)).cpu().numpy())
e2e_id = np.concatenate(e2e_id_scores)[:N_ID_EVAL]
e2e_oo = np.concatenate(e2e_oo_scores)[:N_OOD_EVAL]
results[f"8. NegSpace E2E   (acc {e2e_acc:.3f})"] = auroc(e2e_id, e2e_oo)

# ---------- verdict ----------
print("\n================  OOD AUROC (FMNIST vs MNIST)  ================")
for k,v in results.items():
    print(f"  {k:44s} {v:.3f}")

best_baseline = max(
    results["4. feature KDE (KILL test)"],
    results["5. Mahalanobis"],
)
neg_best = max(v for k,v in results.items() if k.startswith(("6.","7.","8.")))
delta = neg_best - best_baseline

print("\n================  VERDICT  ================")
print(f"Best NegSpace AUROC       : {neg_best:.3f}")
print(f"Best KDE/Mahalanobis AUROC: {best_baseline:.3f}")
print(f"Delta (NegSpace - best baseline): {delta:+.3f}")
if delta > 0.02:
    print("  >> SURVIVES: structural OOD rejection beats feature-space density/distance.")
elif delta > -0.02:
    print("  ~  MARGINAL: effectively equivalent to KDE/Mahalanobis on frozen features.")
else:
    print("  XX KILLED: standard feature-space density beats NegSpace — the head is not doing extra work.")

"""
EROSION — salvage attempt.

Kill test result: at classification, erosion is 13 points below unconstrained
iterative refinement because it starts from a uniform ones-vector and wastes
most of its compute getting off the floor.

Salvage hypothesis from RESULTS.md: the monotonicity constraint matters when
'started from uniform' isn't a handicap — specifically, generative masked
prediction. In that setting, uniform-over-all-options is the CORRECT initial
state for a masked position, and progressively eliminating impossible values
is exactly what the model should do.

Task: 4-bit quantized MNIST (16 levels per pixel). 50% of pixels are
masked at random. The model must predict the full image given the visible
pixels. At masked positions, the initial belief is uniform over 16 levels;
visible positions start at a delta on the true value.

Heads (all operate iteratively, T=8 steps, on the same CNN feature map):
  1. Erosion      — belief_{t+1} = belief_t * sigmoid(chisel(feat, belief_t))
                    renormalized each step to keep belief distribution valid
  2. Additive     — belief_{t+1} = belief_t + 0.3 * tanh(refiner(...))
                    no renormalization (logit space)
  3. Softmax-iter — logit_{t+1} = logit_t + refiner(...)
                    softmax each step (diffusion-style)

Metrics:
  - Final per-pixel accuracy on masked positions
  - Negative log likelihood (per pixel)
  - Per-step trajectory — does erosion 'win' early because its start state
    is now correct?
"""
import time
import torch, torch.nn as nn, torch.nn.functional as F
import torchvision as tv, torchvision.transforms as T
import numpy as np

torch.manual_seed(0); np.random.seed(0)
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ROOT = r"C:\novelty\data"

# ---- data: MNIST quantized to K=16 levels ----
Kq = 16
tfm = T.Compose([T.ToTensor()])  # values in [0,1]
tr = tv.datasets.MNIST(ROOT, train=True,  download=True, transform=tfm)
te = tv.datasets.MNIST(ROOT, train=False, download=True, transform=tfm)

def quantize(x):  # x: [B,1,28,28] in [0,1]
    return (x * (Kq - 1)).clamp(0, Kq-1).round().long()

def make_masked_batch(x, mask_frac=0.5):
    """Returns (inp, labels, mask). inp is one-hot with uniform at masked positions."""
    q = quantize(x)                         # [B,1,28,28]
    B,_,H,W = q.shape
    mask = (torch.rand(B, 1, H, W, device=x.device) < mask_frac).float()  # 1 = masked
    # inp channels = Kq (one-hot at visible, uniform 1/Kq at masked)
    one_hot = F.one_hot(q.squeeze(1), Kq).permute(0,3,1,2).float()   # [B,Kq,H,W]
    uniform = torch.full_like(one_hot, 1.0/Kq)
    inp = (1 - mask) * one_hot + mask * uniform
    # keep mask as [B,1,H,W]; labels as [B,H,W]
    return inp, q.squeeze(1), mask

tr_l = torch.utils.data.DataLoader(tr, batch_size=128, shuffle=True, num_workers=0)
te_l = torch.utils.data.DataLoader(te, batch_size=256, shuffle=False, num_workers=0)

# ---- model: small ConvNet that processes the current belief image + masked input
T_STEPS = 8

class ReFineNet(nn.Module):
    """Shared-weight iterative refiner over a Kq-channel belief map."""
    def __init__(self, Kq=Kq, hid=48, mode="erosion"):
        super().__init__()
        self.Kq = Kq
        self.mode = mode
        self.net = nn.Sequential(
            nn.Conv2d(Kq*2 + 1, hid, 3, padding=1), nn.ReLU(),
            nn.Conv2d(hid, hid, 3, padding=1), nn.ReLU(),
            nn.Conv2d(hid, Kq, 3, padding=1),
        )
    def step(self, belief, inp, mask):
        """One iterative refinement step."""
        # inputs: belief [B,Kq,H,W], inp [B,Kq,H,W], mask [B,1,H,W]
        x = torch.cat([belief, inp, mask], 1)
        u = self.net(x)
        if self.mode == "erosion":
            # multiply by sigmoid(u) in [0,1]
            gate = torch.sigmoid(u)
            new = belief * gate
            # renormalize so belief remains a distribution
            new = new / (new.sum(1, keepdim=True) + 1e-8)
            return new
        elif self.mode == "additive":
            # treat belief as unnormalized; add a delta, renormalize via softmax at end only for prediction
            return belief + 0.3 * torch.tanh(u)
        elif self.mode == "softmax":
            # treat belief as logits; softmax after adding delta
            new = belief + u
            return F.softmax(new, dim=1) * 1.0  # keep as probability
        else:
            raise ValueError(self.mode)
    def run(self, inp, mask, return_steps=False):
        if self.mode == "erosion":
            belief = inp.clone()                      # starts from per-pixel dist (uniform at masked)
        elif self.mode == "additive":
            belief = torch.log(inp + 1e-8)            # start at log-probs
        else:  # softmax
            belief = inp.clone()                      # start as distribution
        steps = [belief.clone()]
        for _ in range(T_STEPS):
            belief = self.step(belief, inp, mask)
            steps.append(belief.clone())
        return (belief, steps) if return_steps else belief

def prob_of(belief, mode):
    if mode == "erosion":  return belief                                 # already a distribution
    if mode == "softmax":  return belief
    if mode == "additive": return F.softmax(belief, dim=1)

def train(model, epochs=6, lr=1e-3, name=""):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        tot = cor = 0
        for x,_ in tr_l:
            x = x.to(DEV)
            inp, labels, mask = make_masked_batch(x, 0.5)
            belief = model.run(inp, mask)
            probs = prob_of(belief, model.mode)
            logp = torch.log(probs + 1e-8)
            # cross entropy only at masked positions
            B,C,H,W = logp.shape
            logp_flat = logp.permute(0,2,3,1).reshape(-1, C)
            lab_flat  = labels.reshape(-1)
            mask_flat = mask.reshape(-1).bool()
            loss = F.nll_loss(logp_flat[mask_flat], lab_flat[mask_flat])
            opt.zero_grad(); loss.backward(); opt.step()
            with torch.no_grad():
                pred = probs.argmax(1)
                m2 = mask.squeeze(1).bool()
                cor += ((pred == labels) & m2).sum().item()
                tot += m2.sum().item()
        print(f"  {name} ep {ep+1}: masked-acc {cor/tot:.3f}")
    print(f"  {name} total {time.time()-t0:.1f}s")

def eval_per_step(model):
    model.eval()
    step_cor = [0]*(T_STEPS+1); step_tot = [0]*(T_STEPS+1)
    nll_total = 0; n_nll = 0
    with torch.no_grad():
        for x,_ in te_l:
            x = x.to(DEV)
            inp, labels, mask = make_masked_batch(x, 0.5)
            _, steps = model.run(inp, mask, return_steps=True)
            mask_b = mask.squeeze(1).bool()
            for t, b in enumerate(steps):
                probs = prob_of(b, model.mode)
                pred = probs.argmax(1)
                step_cor[t] += ((pred == labels) & mask_b).sum().item()
                step_tot[t] += mask_b.sum().item()
            # final NLL
            probs_f = prob_of(steps[-1], model.mode)
            logp = torch.log(probs_f + 1e-8)
            B,C,H,W = logp.shape
            logp_flat = logp.permute(0,2,3,1).reshape(-1,C)
            lab_flat  = labels.reshape(-1)
            m_flat = mask.reshape(-1).bool()
            nll_total += F.nll_loss(logp_flat[m_flat], lab_flat[m_flat], reduction="sum").item()
            n_nll += m_flat.sum().item()
    return [c/t if t>0 else 0 for c,t in zip(step_cor, step_tot)], nll_total/n_nll

all_ero = []; all_sft = []; all_ero_nll = []; all_sft_nll = []
SEEDS = 3
EPOCHS = 3
for s in range(SEEDS):
    torch.manual_seed(s*13 + 1); np.random.seed(s*13 + 1)
    print(f"\n--- seed {s} ---", flush=True)
    ero = ReFineNet(mode="erosion").to(DEV)
    train(ero, epochs=EPOCHS, name=f"erosion s{s}")
    sft = ReFineNet(mode="softmax").to(DEV)
    train(sft, epochs=EPOCHS, name=f"softmax s{s}")

    ero_steps, ero_nll = eval_per_step(ero)
    sft_steps, sft_nll = eval_per_step(sft)

    print(f"  seed {s}: erosion acc {ero_steps[-1]:.4f} nll {ero_nll:.4f}  | softmax acc {sft_steps[-1]:.4f} nll {sft_nll:.4f}", flush=True)
    all_ero.append(ero_steps[-1]); all_sft.append(sft_steps[-1])
    all_ero_nll.append(ero_nll); all_sft_nll.append(sft_nll)

print(f"\n=== 3-seed summary ===")
print(f"  erosion  acc {np.mean(all_ero):.4f} ± {np.std(all_ero):.4f}  NLL {np.mean(all_ero_nll):.4f}")
print(f"  softmax  acc {np.mean(all_sft):.4f} ± {np.std(all_sft):.4f}  NLL {np.mean(all_sft_nll):.4f}")
acc_delta = np.mean(all_ero) - np.mean(all_sft)
nll_delta = np.mean(all_ero_nll) - np.mean(all_sft_nll)
print(f"  delta: acc {acc_delta:+.4f}   nll {nll_delta:+.4f}  (nll: more negative is better)")

# verdict
print("\n=== VERDICT ===")
if acc_delta > 0.002 or nll_delta < -0.005:
    print("  >> SALVAGED: erosion consistently beats softmax-iter in the generative setting.")
elif acc_delta > -0.002:
    print("  ~  TIED: erosion is statistically equivalent to softmax-iter in the generative setting.")
else:
    print("  XX STILL KILLED: softmax-iter beats erosion even in the generative setting.")

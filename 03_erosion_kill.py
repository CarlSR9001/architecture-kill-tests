"""
EROSION — kill test at real scale.

Claim: strictly-subtractive (multiplicative [0,1] masks on a ones-init belief)
iterative refinement gives monotonic intermediate classifiers, enabling
early-exit inference. The kill-test question: does an unconstrained additive
iterative head achieve the same accuracy *and* match the early-exit profile?

Setup: small CNN on FashionMNIST, three iterative heads with identical width
and compute, all operating on the same frozen feature vector:

  1. Erosion   — belief_{t+1} = belief_t * sigmoid(chisel_t(feat, belief_t))
  2. Additive  — belief_{t+1} = belief_t + alpha * tanh(ref_t(feat, belief_t))
  3. Softmax-iter — logit_{t+1} = logit_t + head_t(feat, softmax(logit_t))
                     then normalize via softmax (standard diffusion-style refiner)

We compare, over T=8 steps:
  - Final accuracy
  - Per-step accuracy trajectory (monotonic?)
  - Per-sample belief-max trajectory (entropy monotonic?)
  - Early-exit quality at a fixed confidence threshold: fraction of samples
    exited by each step × average steps × final accuracy.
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

NC = 10     # classes
T_STEPS = 8 # iterative depth
FEAT = 128
HID  = 64

# ---------- shared backbone ----------
class Backbone(nn.Module):
    def __init__(self, feat=FEAT):
        super().__init__()
        self.c = nn.Sequential(
            nn.Conv2d(1,32,3,padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32,64,3,padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d(4), nn.Flatten(),
            nn.Linear(64*4*4, feat),
        )
    def forward(self, x): return self.c(x)

# ---------- heads ----------
class ErosionHead(nn.Module):
    def __init__(self, feat=FEAT, T_=T_STEPS, hid=HID):
        super().__init__()
        self.chisels = nn.ModuleList([
            nn.Sequential(nn.Linear(feat+NC, hid), nn.ReLU(), nn.Linear(hid, NC))
            for _ in range(T_)])
    def run(self, z, return_steps=False):
        belief = torch.ones(z.size(0), NC, device=z.device)
        steps = [belief.clone()]
        for c in self.chisels:
            mask = torch.sigmoid(c(torch.cat([z, belief], 1)))
            belief = belief * mask
            steps.append(belief.clone())
        return (belief, steps) if return_steps else belief
    def forward(self, z): return self.run(z)

class AdditiveHead(nn.Module):
    def __init__(self, feat=FEAT, T_=T_STEPS, hid=HID, alpha=0.3):
        super().__init__()
        self.refs = nn.ModuleList([
            nn.Sequential(nn.Linear(feat+NC, hid), nn.ReLU(), nn.Linear(hid, NC))
            for _ in range(T_)])
        self.alpha = alpha
    def run(self, z, return_steps=False):
        belief = torch.zeros(z.size(0), NC, device=z.device)
        steps = [belief.clone()]
        for r in self.refs:
            belief = belief + self.alpha * torch.tanh(r(torch.cat([z, belief], 1)))
            steps.append(belief.clone())
        return (belief, steps) if return_steps else belief
    def forward(self, z): return self.run(z)

class SoftmaxIterHead(nn.Module):
    """Diffusion-style refiner: accumulate logits, softmax at every step."""
    def __init__(self, feat=FEAT, T_=T_STEPS, hid=HID):
        super().__init__()
        self.refs = nn.ModuleList([
            nn.Sequential(nn.Linear(feat+NC, hid), nn.ReLU(), nn.Linear(hid, NC))
            for _ in range(T_)])
    def run(self, z, return_steps=False):
        logit = torch.zeros(z.size(0), NC, device=z.device)
        prob  = F.softmax(logit, 1)
        steps = [prob.clone()]
        for r in self.refs:
            logit = logit + r(torch.cat([z, prob], 1))
            prob  = F.softmax(logit, 1)
            steps.append(prob.clone())
        return (logit, steps) if return_steps else logit
    def forward(self, z): return self.run(z)

# ---------- joint training: backbone + head ----------
def train_bb_head(HeadCls, name, epochs=6):
    bb = Backbone().to(DEV)
    head = HeadCls().to(DEV)
    opt = torch.optim.Adam(list(bb.parameters())+list(head.parameters()), lr=1e-3)
    for ep in range(epochs):
        bb.train(); head.train()
        tot = cor = 0
        for x,y in tr_l:
            x,y = x.to(DEV), y.to(DEV)
            z = bb(x)
            out = head(z)                      # logits for softmax-iter, belief for others
            loss = F.cross_entropy(out, y)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += y.size(0); cor += (out.argmax(1)==y).sum().item()
        print(f"  {name} ep {ep+1}: train acc {cor/tot:.3f}")
    return bb, head

print("Training Erosion head...")
bb_e, ero = train_bb_head(ErosionHead, "erosion")
print("Training Additive head...")
bb_a, add = train_bb_head(AdditiveHead, "additive")
print("Training Softmax-iter head...")
bb_s, sft = train_bb_head(SoftmaxIterHead, "softmaxit")

# ---------- evaluation ----------
def per_step_accs(bb, head):
    bb.eval(); head.eval()
    acc_per_step = [0]*(T_STEPS+1)
    tot = 0
    max_beliefs = []  # for monotonicity check
    all_steps = []
    with torch.no_grad():
        for x,y in te_l:
            x,y = x.to(DEV), y.to(DEV)
            z = bb(x)
            _, steps = head.run(z, return_steps=True)
            for t, s in enumerate(steps):
                acc_per_step[t] += (s.argmax(1)==y).sum().item()
            tot += y.size(0)
            # belief-max trajectory: use last batch only (memory)
            if len(max_beliefs) < 512:
                stack = torch.stack(steps, 0)  # [T+1, B, C]
                mx = stack.max(-1).values  # [T+1, B]
                max_beliefs.append(mx.cpu())
    return [c/tot for c in acc_per_step], torch.cat(max_beliefs, 1).numpy()

print("\n=== per-step accuracy on test set ===")
ero_accs, ero_mx = per_step_accs(bb_e, ero)
add_accs, add_mx = per_step_accs(bb_a, add)
sft_accs, sft_mx = per_step_accs(bb_s, sft)

print(f"{'step':>4}  {'erosion':>10}  {'additive':>10}  {'softmax-it':>10}")
for t in range(T_STEPS+1):
    print(f"{t:>4}  {ero_accs[t]:>10.3f}  {add_accs[t]:>10.3f}  {sft_accs[t]:>10.3f}")

def monotonic_nonincreasing(mx):
    """Fraction of samples where per-step max-belief is non-INCREASING (erosion's claim)."""
    diffs = np.diff(mx, axis=0)
    return (diffs <= 1e-6).all(axis=0).mean()
def monotonic_nondecreasing(mx):
    diffs = np.diff(mx, axis=0)
    return (diffs >= -1e-6).all(axis=0).mean()

def monotonic_frac(mx):
    # generic: erosion beliefs DECREASE, others INCREASE — report both directions
    return max(monotonic_nonincreasing(mx), monotonic_nondecreasing(mx))

print("\n=== per-sample monotonicity of max-belief value ===")
print(f"  erosion    non-increasing: {monotonic_nonincreasing(ero_mx):.3f}  (claim: should be 1.000, because multiplication by [0,1] only shrinks values)")
print(f"  additive   non-decreasing: {monotonic_nondecreasing(add_mx):.3f}")
print(f"  softmax-it non-decreasing: {monotonic_nondecreasing(sft_mx):.3f}")
print("\n=== per-step accuracy monotonicity across the whole test set ===")
def step_acc_monotonic(accs):
    return all(accs[i+1] >= accs[i] - 1e-4 for i in range(len(accs)-1))
print(f"  erosion    step-acc strictly non-dec: {step_acc_monotonic(ero_accs)}")
print(f"  additive   step-acc strictly non-dec: {step_acc_monotonic(add_accs)}")
print(f"  softmax-it step-acc strictly non-dec: {step_acc_monotonic(sft_accs)}")

# ---------- early-exit analysis ----------
def early_exit_profile(bb, head, conf_thr=0.9):
    """Stop at the first step where max belief > threshold. Measure avg steps and final acc."""
    bb.eval(); head.eval()
    n_correct = 0; n_total = 0; total_steps = 0
    with torch.no_grad():
        for x,y in te_l:
            x,y = x.to(DEV), y.to(DEV)
            z = bb(x)
            _, steps = head.run(z, return_steps=True)
            stack = torch.stack(steps, 0)        # [T+1, B, C]
            probs = stack if stack.max() <= 1.0+1e-3 else F.softmax(stack, -1)
            mx = probs.max(-1).values             # [T+1, B]
            # first step where mx > thr (skipping t=0)
            exit_step = torch.full((y.size(0),), T_STEPS, dtype=torch.long, device=DEV)
            for t in range(1, T_STEPS+1):
                cand = (mx[t] > conf_thr) & (exit_step == T_STEPS)
                exit_step = torch.where(cand, torch.full_like(exit_step, t), exit_step)
            # get predictions at exit step
            preds = torch.stack([stack[exit_step[i], i] for i in range(y.size(0))]).argmax(1)
            n_correct += (preds==y).sum().item()
            n_total += y.size(0)
            total_steps += exit_step.float().sum().item()
    return n_correct/n_total, total_steps/n_total

print("\n=== early-exit profile (conf threshold 0.9) ===")
for name, bb, head in [("erosion",bb_e,ero), ("additive",bb_a,add), ("softmax-it",bb_s,sft)]:
    acc, avg = early_exit_profile(bb, head)
    print(f"  {name:12s} acc={acc:.3f}  avg-steps={avg:.2f}/{T_STEPS}")

# ---------- verdict ----------
print("\n=== VERDICT ===")
# Erosion's advantage claim: (a) monotonic beliefs, (b) early exit works better than unconstrained
ero_final = ero_accs[-1]; add_final = add_accs[-1]; sft_final = sft_accs[-1]
ero_mono = monotonic_frac(ero_mx); add_mono = monotonic_frac(add_mx)

print(f"Final accuracies — erosion {ero_final:.3f}, additive {add_final:.3f}, softmax-it {sft_final:.3f}")
print(f"Monotonicity      — erosion {ero_mono:.3f} (should be 1.000), additive {add_mono:.3f}")

ero_ee, ero_steps = early_exit_profile(bb_e, ero)
add_ee, add_steps = early_exit_profile(bb_a, add)
sft_ee, sft_steps = early_exit_profile(bb_s, sft)
ero_cost = ero_ee / (ero_steps/T_STEPS + 1e-6)
add_cost = add_ee / (add_steps/T_STEPS + 1e-6)
sft_cost = sft_ee / (sft_steps/T_STEPS + 1e-6)

sft_mono = monotonic_frac(sft_mx)
if ero_mono > 0.99 and (add_mono < 0.8 or sft_mono < 0.8):
    print("  >> Monotonicity property holds only for erosion, as designed.")
else:
    print("  ~  Monotonicity property is trivially matched or absent.")

if ero_ee > max(add_ee, sft_ee) + 0.005 and ero_steps < min(add_steps, sft_steps) + 0.1:
    print("  >> Erosion SURVIVES: better early-exit quality at fewer or equal steps.")
elif ero_final >= max(add_final, sft_final) - 0.005 and ero_mono > 0.95:
    print("  ~  Erosion PARTIAL: final acc is competitive and monotonicity is a structural win,")
    print("     but no strict early-exit advantage shown.")
else:
    print("  XX Erosion KILLED: unconstrained iterative matches or beats erosion on final acc and early exit.")

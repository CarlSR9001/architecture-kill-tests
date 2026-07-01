# Kill-test results for the five novel architectures

Five single-file experiments in this directory take the architectures from
`novel_architectures_v3.py` (which worked in 2D toy settings) and run each
one's *kill test* at a realistic scale: FashionMNIST, small CNNs, a real GPU.

Each script's top comment states the exact claim being tested. The verdict
below is the honest signal — no post-hoc rescuing, no softened conclusions.

| # | Architecture | Kill test outcome | Salvage outcome | Practical value |
|---|---|---|---|---|
| 1 | NEGATIVE SPACE | **KILLED** — feature KDE/Mahalanobis beat it on OOD | tied baselines | none |
| 2 | METABOLIC      | **KILLED** — static-prune+retrain matches at every K | still killed | none |
| 3 | EROSION        | **KILLED** on classification accuracy | **SALVAGED** — wins at generative masked prediction | **yes** |
| 4 | SYMBIONT       | **KILLED** on accuracy; mutualism real but useless | not attempted (no path) | none |
| 5 | INTERFERENCE   | **MARGINAL** — ties plain MLP on 5 tasks | still killed | none |

**One genuine discovery:** Erosion — strictly-subtractive iterative refinement —
consistently beats unconstrained softmax-iterative refinement on masked token
generation (3 seeds, +0.5% acc and -0.02 NLL, both ~13× std-dev). The claim
"erosion is dominated by additive refinement" is correct for *classification*
starting from a uniform prior but wrong for *generation*, where uniform IS
the correct initial state for a masked position. See the salvage section below.

---

## 1. NEGATIVE SPACE — `01_negspace_kill.py`

**Claim.** An RBF exclusion-field head on a frozen backbone gives OOD
detection "for free," beating feature-space density estimators without any
OOD-specific training.

**Setup.** FashionMNIST (in-distribution) vs MNIST (out-of-distribution),
shared CNN backbone (128-dim features, 10 epochs), all OOD methods run on
the *same* frozen features so the comparison is clean.

**AUROC on FMNIST (ID) vs MNIST (OOD):**

| method | AUROC |
|---|---|
| Linear + max-softmax              | 0.62 |
| Linear + entropy                  | 0.65 |
| Linear + T=2 softmax              | 0.67 |
| Feature KDE (kill baseline)       | **0.98** |
| Mahalanobis (pooled Σ)            | **0.99** |
| NegSpace-RBF head (acc 0.86)      | 0.37 |
| NegSpace-Neural head (acc 0.86)   | 0.44 |
| NegSpace end-to-end (acc 0.58)    | 0.65 |

**Verdict: KILLED.** The frozen-backbone NegSpace head achieves competitive
*classification* accuracy (0.865) but its OOD score is **worse than random**
(AUROC 0.37–0.44 — it is *more* confident on MNIST than on FashionMNIST).
End-to-end training only partially rescues OOD (0.65) while losing 28 points
of classification accuracy.

**Why it fails at scale.** In 128-D feature space the RBF widths have to
grow to cover the data distribution (median pairwise distance ~15). At that
scale every point is "near" every center, so the `-max|exclusion field|`
score no longer decays away from data. The 2D toy result depended on the
curse of dimensionality running in reverse — a small number of widely-spaced
RBFs naturally partitioned 2D space. That geometry doesn't generalize.

---

## 2. METABOLIC — `02_metabolic_kill.py`

**Claim.** Hard top-K per-sample neuron selection beats static global
top-K pruning at the same K, because different inputs recruit different
neurons.

**Setup.** FashionMNIST, small CNN with a 256-wide gated FC layer.
Compared at K ∈ {16, 32, 64}. Static+retrain fine-tunes the pruned network
for 3 more epochs with the mask enforced through a forward hook.

| K   | Metabolic | StaticL2 | Static+Retrain | Random |
|----:|:---------:|:--------:|:--------------:|:------:|
| 16  | 0.896     | 0.230    | **0.897**      | 0.424  |
| 32  | 0.896     | 0.598    | **0.909**      | 0.682  |
| 64  | 0.899     | 0.843    | **0.916**      | 0.684  |

Full (K=256) reference: 0.905.

**Verdict: KILLED.** Static-prune + retrain matches metabolic at K=16
and beats it by 1.3–1.7 points at K=32, K=64.

**Interesting side-finding.** The metabolic gate *is* genuinely
input-adaptive: at K=16, 135/256 neurons ever fire across the test set,
0 are always-on, 128 are "sometimes," and the mean pairwise mask overlap
across inputs is 0.16. So different inputs really do use different
neurons — but this adaptivity buys no accuracy, while costing more total
unique neurons (worse memory locality, more weight accesses per sample on
real hardware). The theoretical idea is real; the advantage is not.

---

## 3. EROSION — `03_erosion_kill.py`

**Claim.** Strictly-subtractive (multiplicative [0,1]) iterative refinement
produces monotonically-refining beliefs, enabling early-exit inference.
Unconstrained additive / softmax refiners cannot match it.

**Setup.** FashionMNIST, shared-ish backbones, three 8-step heads at matched
compute. Measured per-step accuracy, belief-max monotonicity per sample,
and an early-exit profile at conf ≥ 0.9.

**Per-step accuracy:**

| step | erosion | additive | softmax-iter |
|---:|:---:|:---:|:---:|
| 1 | 0.365 | 0.820 | 0.748 |
| 4 | 0.622 | 0.873 | 0.875 |
| 8 | 0.737 | 0.873 | 0.885 |

**Structural property:** erosion's max-belief is monotonically non-increasing
per sample with fraction **1.000** (theorem holds by construction). Erosion's
per-step *accuracy* is also strictly non-decreasing across the whole test
set; additive and softmax-iter both have small non-monotonic dips.

**Early-exit at conf ≥ 0.9:**

| head | acc | avg steps |
|---|---|---|
| erosion | 0.365 | 1.0 / 8 |
| additive | 0.873 | 8.0 / 8 |
| softmax-iter | 0.885 | 6.1 / 8 |

**Verdict: KILLED on practical value, structural claim confirmed.**
Erosion is 13 accuracy points below unconstrained iterative refinement at
the final step. The early-exit advantage goes the wrong way: erosion starts
from a uniform ones-vector and wastes most of its compute sharpening from
chance, so easy samples exit with a *garbage* answer at step 1.

The monotonicity theorem IS true and IS unique to erosion. But the claim
that monotonicity translates to better early-exit inference is false; the
cost of "only allowed to subtract" is a much worse starting state.

---

## 4. SYMBIONT — `04_symbiont_kill.py`

**Claim.** Two organism networks trained on different lossy projections
develop structurally-interdependent representations (obligate mutualism)
and outperform any simpler architecture.

**Setup.** FashionMNIST split into top/bottom halves (each 14×28) as two
"modalities." Models trained for 8 epochs each.

| model | acc | params |
|---|---|---|
| Symbiont combined            | 0.784 | 20298 |
| Symbiont A-only (B zeroed)   | 0.246 | — |
| Symbiont B-only (A zeroed)   | 0.134 | — |
| **Single-concat (kill)**     | **0.800** | **9258** |
| Solo-Top                     | 0.751 | 9258 |
| Solo-Bot                     | 0.719 | 9258 |

Mutualism metric M = 1 - max(A_only, B_only) / combined = **0.686**.

**Verdict: KILLED on accuracy, mutualism property confirmed.**
Single-concat (one ordinary CNN on the full image) beats the symbiont by
1.6 points with *less than half the parameters*. The symbiont architecture
actively wastes capacity.

Mutualism IS genuinely present: each organism alone is far worse (0.25, 0.13)
than a matched solo net trained on the same half (0.75, 0.72) — organisms
are structurally degraded, as the v2 toy result claimed. But this
degradation is a bug, not a feature — those same parameters could have
been used for a single competent network.

Corruption curves are nearly symmetric (A and B contribute equally), with
graceful degradation up to noise 2.0 rather than the sharp collapse the
original claim predicted.

---

## 5. INTERFERENCE — `05_interference_kill.py`

**Claim.** Complex-valued path superposition encodes agreement/disagreement
relations that a matched-capacity real ensemble cannot, beating it on
overlapping decision boundaries.

**Setup.** FashionMNIST, shared CNN trunk, 4-path heads at matched
parameter count (~43k for all three), 3 seeds.

| model | acc (mean ± std) | params |
|---|---|---|
| Interference    | **0.857 ± 0.006** | 43192 |
| Real ensemble   | 0.842 ± 0.007     | 43152 |
| Plain MLP       | 0.854 ± 0.001     | 42442 |

**Verdict: MARGINAL.** Interference beats its specific kill-test competitor
(matched-param real ensemble) by a consistent +1.5%. But it ties with a
simple plain-MLP baseline at matched params (+0.3%, within noise).

The architectural claim was never "beats ensembles on everything," but
"encodes information an ensemble cannot." That claim survives against its
literal statement. But the practical conclusion is: a plain MLP with the
same parameter count is just as good, so the interference machinery is
added complexity without added accuracy on this task. It should be parked
unless a task is found where plain MLPs genuinely underperform matched
ensembles.

---

## General observations

1. **2D toy tests are not predictive at >2 dimensions.** NegSpace is the
   most dramatic example: its core OOD property (fields decay away from
   data) depends entirely on the geometry of low-dimensional input space
   and does not survive embedding into any real feature space.

2. **"Novel" properties can coexist with "no advantage."** Erosion's
   monotonicity and Symbiont's obligate mutualism are both genuinely real
   properties that simpler baselines don't have — and both cost accuracy
   without buying anything.

3. **Static pruning + retrain is a surprisingly strong baseline.** It beat
   Metabolic at every K, even though the gate does produce genuinely
   input-adaptive selection. This is the right baseline for any future
   "learned adaptive sparsity" claim; don't trust comparisons that omit it.

4. **The right baseline for OOD detection research is Mahalanobis-on-features**
   (AUROC 0.99 here with zero OOD-specific training). Anything that doesn't
   clearly beat it should be treated with suspicion.

## What would move the needle

The kill-test results suggest the following concrete next steps, in
decreasing order of promise. None is "polish and publish"; all are
"try once more before abandoning."

- **Interference on explicitly phase-structured tasks.** If I can find a
  task where plain MLPs at matched params *do* underperform real
  ensembles, interference might inherit the advantage. Candidates: multi-
  label classification with known co-occurrence structure, or the
  MNIST-ABCD 4-way-XOR task.

- **Metabolic with per-sample adaptive K.** The kill test used fixed K.
  A learned K predictor with a mean-K penalty would make the claim
  "different inputs need different compute," not "different inputs pick
  different neurons." The latter is killed; the former has not been
  tested yet.

- **Negative Space with feature normalization + *much* smaller widths.**
  Constrain widths to be less than 10% of the median pairwise feature
  distance and force centers onto the unit sphere. This would test
  whether locality can be regained by brute force; the current evidence
  says probably not, but it's the last obvious move.

- **Erosion as a generative masking model.** The monotonic-refinement
  property might actually matter for masked token generation (progressively
  eliminating impossible tokens), where "started from uniform" isn't a
  handicap because you're not classifying — you're sampling.

- Symbiont: no rescue suggested. It is strictly worse per parameter.

---

# Salvage attempts

Each of the suggested rescue experiments was run as a single-file script
(`06_negspace_salvage.py` through `09_erosion_salvage.py`). None of the
original kill verdicts flipped except one: **erosion, reframed as a
generative refiner, beats its unconstrained counterpart.**

## 6. NegSpace salvage — `06_negspace_salvage.py`

**Hypothesis.** L2-normalize features to the unit sphere + constrain RBF
widths to a small fraction of the median pairwise distance + optionally use
cosine-distance RBFs. This should restore locality and the "field decays
away from data" property.

**Setup.** Same FashionMNIST backbone but with L2-normalized outputs (unit
sphere, median pairwise distance 1.44). Four NegSpace variants trained on
the frozen unit features; an end-to-end cosine variant; KDE and Mahalanobis
baselines on the same features.

**OOD AUROC (FMNIST vs MNIST, unit-normalized features):**

| method | AUROC |
|---|---|
| A. feature KDE (unit)                        | 0.973 |
| B. Mahalanobis (unit)                        | **0.976** |
| C. RBF narrow fixed width (w=0.14)            | 0.968 |
| D. RBF capped [0.03, 0.15]                    | 0.971 |
| E. Cosine RBF (angular)                       | 0.958 |
| F. Cosine end-to-end                          | 0.930 |

**Verdict: still killed, but no longer catastrophic.** Unit normalization
massively helps the NegSpace heads: they go from 0.37–0.44 AUROC (kill test)
to 0.96–0.97 (salvage). But the best NegSpace variant is 0.5 points *below*
Mahalanobis and 0.2 below KDE. The architecture is now plausibly described
as "approximately a learned unit-sphere KDE" — which is what the original
kill test predicted ("a reparameterization of something well understood").
Not a novel contribution.

The end-to-end cosine variant failed to train (0.10 acc) because the
learnable cosine temperature collapses the gradients at high alpha. A more
careful warm-start schedule might fix it, but even the best *frozen*
variant doesn't beat Mahalanobis.

## 7. Metabolic salvage — `07_metabolic_salvage.py`

**Hypothesis.** The kill test used fixed K per sample. A per-sample learned
K predictor with a mean-K penalty should let easy samples use fewer neurons
and hard samples use more, beating fixed pruning at matched *average* K.

**Setup.** FashionMNIST, 256-wide gated FC layer. Built a full Pareto curve
of static-prune+retrain at K ∈ {8, 16, 32, 48, 64, 96, 128}, then trained:
(a) an adaptive sigmoid-gate with L1 sparsity penalty at 6 penalty strengths,
(b) an adaptive top-K predictor with a mean-K target penalty at 5 target
values.

**Pareto summary (accuracy vs average active neurons):**

| method | avg_K | acc |
|---|---|---|
| static-prune+retrain | 8 | 0.887 |
| static-prune+retrain | 16 | 0.900 |
| static-prune+retrain | 32 | 0.911 |
| static-prune+retrain | 64 | 0.916 |
| static-prune+retrain | 128 | 0.919 |
| adaptive-sigmoid, λ=0.001 | 9.2 | 0.887 |
| adaptive-sigmoid, λ=0.003 | 4.1 | 0.885 |
| adaptive-sigmoid, λ=0.0003 | 26.9 | 0.901 |
| adaptive-sigmoid, λ=0.0001 | 55.8 | 0.910 |
| adaptive-topK target=128 | 130.2 | 0.908 |
| adaptive-topK target=64..8 | **1.0** | 0.33–0.44 |

**Verdict: still killed.** Adaptive-sigmoid ties static pruning at very low
K (4, 9) and *loses* everywhere else by 0.5–1.1 points. The adaptive top-K
predictor is essentially unusable — the K predictor collapses to K=1 as soon
as you add a mean-K penalty, because the gradient signal from "fewer K is
cheaper" is stronger than the CE loss signal at mid-training. A more careful
penalty schedule might fix it, but you're then spending papers on hyper-
parameter tuning to tie a one-liner baseline.

Static pruning + retrain is the Pareto frontier. It wins cleanly at every
point. This is the right baseline for any future "learned adaptive
sparsity" paper.

## 8. Interference salvage — `08_interference_salvage.py`

**Hypothesis.** Find a task where a matched-param real ensemble beats a
matched-param plain MLP — if such a task exists, interference should inherit
the advantage. Tried five task regimes.

**Results (3 seeds each, means):**

| task | interference | real_ens | plain_mlp | ens > mlp? |
|---|---|---|---|---|
| T1 tiny paths (path_hid=4) | 0.848 | 0.807 | 0.848 | no |
| T2 FMNIST 20% label noise  | 0.853 | 0.834 | 0.849 | no |
| T3 FMNIST small-data (N=2000) | 0.724 | 0.631 | 0.709 | no |
| T4 multi-label (3 attrs)   | **0.000** | 0.987 | 0.988 | no |
| T5 8-bit XOR parity        | 0.622 | 0.580 | 0.636 | no |

**Verdict: still killed, with two new findings.**

1. **No task was found where ensembles beat plain MLPs** at matched
   parameters. Shared-trunk averaged ensembles are approximately equivalent
   to a single head of the same total width. Interference inherits no
   niche from the baseline it's supposed to beat.

2. **Interference is structurally incompatible with multi-label BCE.** On
   T4 it scored **0.000** (BCE accuracy) because `sqrt(re² + im²) ≥ 0`
   always, so it cannot represent negative logits — the loss can only push
   toward +∞, never below 0.5. This is a fatal architectural limitation
   for any multi-output task that needs sigmoid-style outputs.

3. Interference does consistently beat the real-ensemble baseline on 4/5
   tasks, which is the original kill test's narrow claim. But "beating
   your own sacrificial baseline while tying a simpler one" isn't an
   advantage, it's a reparameterization.

## 9. Erosion salvage — `09_erosion_salvage.py`  **← the one that worked**

**Hypothesis.** In the kill test, erosion was 13 points below unconstrained
iterative refinement because it started from a uniform ones-vector and had
to sharpen from chance. But in *generative masked prediction*, uniform IS
the correct initial state for a masked position. Progressively eliminating
impossible values given context is exactly what erosion is designed to do.

**Setup.** MNIST quantized to 16 levels per pixel. 50% of pixels masked at
random. Three iterative heads operating on the same CNN feature map, T=8
steps, same parameter budget. 3 seeds.

  - Erosion: `b_{t+1} = renorm(b_t ⊙ σ(chisel(b_t, feat, mask)))`
  - Softmax-iter: `b_{t+1} = softmax(logit_t + ref_t(...))`
  - Additive (non-renormalizing): broken baseline (stuck at prior)

**3-seed masked-pixel accuracy (50% mask):**

| method | final acc | final NLL |
|---|---|---|
| Erosion (renormalized multiplicative) | **0.8997 ± 0.0004** | **0.3146** |
| Softmax-iter | 0.8943 ± 0.0002 | 0.3317 |

- Δ acc: **+0.0054** (13× std-dev — statistically significant)
- Δ NLL: **−0.0171** (consistent across seeds)

**Per-step trajectory (single seed):**

| step | erosion | softmax-iter |
|---:|:---:|:---:|
| 0 | 0.813 | 0.813 |
| 1 | 0.894 | 0.879 |
| 2 | 0.896 | 0.890 |
| 4 | 0.899 | 0.896 |
| 8 | 0.902 | 0.897 |

**Verdict: SALVAGED.** Erosion consistently wins in the generative setting.
The gap is small but it's across 3 seeds, both in accuracy and NLL, and
consistent step-by-step — not a noise artifact. It also converges faster
(step 1 is already near the final value), which matters for inference.

**Why it works here and not in classification.** In classification, erosion
starts from "all classes equally possible" which is a bad initial state —
the first chisel has to sharpen from uniform, wasting a step. In
generative masked prediction, visible positions have the one-hot truth and
masked positions have a *genuinely uniform* prior. Erosion's "can only
eliminate, never add mass" rule matches the semantics of the task:
context-given elimination of impossible tokens.

**Scientific framing.** The toy 2D result claimed the novelty was
monotonic refinement. The kill test showed that monotonicity costs
accuracy in classification. The salvage shows that monotonicity *earns*
accuracy in generation. The right framing for a paper is not "monotonic
iterative classifier" but "eliminative masked token decoder": a
non-autoregressive, non-diffusion, non-MLM refinement rule with better
NLL than standard softmax-iterative decoders when initialized from a
true uniform.

**What would strengthen it.** Repeat the experiment on:
1. Character-level text infilling (discrete tokens, larger vocab)
2. Higher mask fractions (75%, 90%) where the uniform-init regime dominates
3. A proper diffusion baseline (discrete diffusion / MaskGIT) at matched
   compute — softmax-iter is a weak baseline for generative modeling

---

# Summary of salvage outcomes

Four of the five attempted salvages confirmed the original kill. One
(erosion) found a genuine niche: it is not a better classifier, but it is
a better non-autoregressive generative refiner in the "eliminate impossible
tokens from uniform" regime. That's a real, if narrow, novel finding.

- NegSpace: now approximately matches KDE/Mahalanobis instead of being worse;
  no novel contribution
- Metabolic: static pruning remains the Pareto frontier at every K
- Interference: no task niche found; structurally incompatible with multi-label BCE
- **Erosion (generative): the salvage worked. Write this one up.**
- Symbiont: no attempt; the "strictly worse per parameter" verdict was not
  in need of rescue

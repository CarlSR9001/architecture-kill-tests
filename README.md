# architecture-kill-tests

Five novel neural-network architectures, each prototyped in a toy 2D setting where
it looked promising — then taken to a realistic scale (FashionMNIST/MNIST, real
CNNs, a real GPU) and subjected to a **kill test**: the single experiment most
likely to prove the idea has no practical advantage over a simple baseline.

The point of this repo is the discipline, not a win. Each script states the exact
claim it tests up front, uses the strongest fair baseline, and reports the honest
verdict with no post-hoc rescuing. Full write-up with every number is in
[`RESULTS.md`](RESULTS.md).

## Outcomes

| # | Architecture   | Kill-test outcome                                   | Practical value |
|---|----------------|-----------------------------------------------------|:---------------:|
| 1 | Negative Space | **Killed** — feature KDE/Mahalanobis beat it on OOD | none |
| 2 | Metabolic      | **Killed** — static-prune+retrain matches at every K| none |
| 3 | Erosion        | **Killed** on classification…                       | **yes** (see below) |
| 4 | Symbiont       | **Killed** — plain CNN beats it with half the params| none |
| 5 | Interference   | **Marginal** — ties a plain MLP at matched params   | none |

**The one that survived:** *Erosion* — strictly-subtractive iterative refinement —
loses badly as a classifier (it starts from a uniform state and wastes compute
sharpening from chance). But reframed as a **generative masked-token decoder**,
where uniform *is* the correct prior for a masked position, it consistently beats
an unconstrained softmax-iterative decoder across 3 seeds (+0.5% accuracy,
−0.017 NLL, both ~13× the std-dev). That's a narrow but real result: a
non-autoregressive, non-diffusion refinement rule that earns its keep only in the
"eliminate impossible tokens from uniform" regime.

## Why publish negative results

Four of five ideas died, and two of the dead ones (Erosion's monotonicity,
Symbiont's obligate mutualism) had genuinely novel *properties* that simply bought
no accuracy. The recurring lessons are in `RESULTS.md` — e.g. 2D toy geometry does
not survive embedding into real feature space, and static pruning + retrain is a
brutally strong baseline that most "learned adaptive sparsity" claims quietly omit.

## Run

```bash
pip install torch torchvision numpy
python 01_negspace_kill.py     # etc. — scripts are standalone
```

Scripts fetch FashionMNIST/MNIST via torchvision on first run. Requires a CUDA GPU.
`novel_architectures_v3.py` holds the original 2D architecture definitions.

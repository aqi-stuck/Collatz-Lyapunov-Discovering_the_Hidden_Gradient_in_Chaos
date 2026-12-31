# Neural potentials on the Collatz map

The Collatz rule sends an even integer `n` to `n/2` and an odd integer `n`
to `3n + 1`. This project asks whether a neural network can learn a scalar
score `V(n)` that tends to decrease along those steps, and whether the
gradient of that score tells the same story.

## How it works

The network sees pairs of integers `(n, T(n))`, where `T(n)` is the rule's
next state. In the paired experiment, it encodes each integer using
logarithmic magnitude, parity, residues modulo 4 and 8, and the number of
trailing binary zeros. The training loss penalizes pairs for which
`V(T(n))` fails to fall below `V(n)` by a margin.

Two checks answer different questions:

- **Value descent:** Is `V(T(n)) < V(n)`? This uses only the scores at the two
  integers.
- **Gradient agreement:** Does a small move down the gradient point toward
  `T(n)`? This depends on how the model's input features are extended
  between integers. A gradient can point toward a successor without the
  score actually decreasing at that successor.

Parity already predicts which way a Collatz step goes. For that reason,
the goal is to understand what the gradient measures, rather than to
outperform parity at predicting direction.

## Current materials

| File | Contents |
| --- | --- |
| [`main.ipynb`](main.ipynb) | Experiment notebook with saved outputs. Section 4.10 compares separately trained Collatz and Juggler models using partial and chain-rule scores. |
| [`paired_collatz.py`](paired_collatz.py) | Standalone experiment that measures descent and gradient agreement on the same ten fitted models and 10,000 held-out transitions. |
| [`paired_collatz_results.csv`](paired_collatz_results.csv) | Joint outcome counts by model seed and parity for the paired experiment. |

## What the experiments show

The paired Collatz experiment measures both checks on the same ten fitted
models and 10,000 test transitions, excluding any transition whose start or
successor appeared in training. Mean neural descent was **54.48%**, versus
**75.23%** for the simple score `ln(n) + 1.2 × (n mod 2)` on the same inputs.
Descent was **18.03 percentage points less frequent**, on average within a
fit, when the gradient agreed with the step direction.

The notebook also studies the Juggler map, whose even and odd branches
use rounded-down powers `n^(1/2)` and `n^(3/2)`. The Juggler models are
trained separately; the comparison asks how the same gradient diagnostics
behave under a different transition rule. The results describe finite test
samples and do not establish the Collatz conjecture or a search advantage.

## Reproduce the paired experiment

From the repository root, with Python, NumPy, and PyTorch installed:

```sh
python paired_collatz.py
```

The reported run used NumPy 2.4.6 and PyTorch 2.16.0 (CPU). The script
regenerates `paired_collatz_results.csv`.

## Earlier pilot

The original TensorFlow scripts and pilot artifacts remain in [`src/`](src),
[`docs/`](docs), and [`output/`](output). The
[archived pilot README](https://github.com/aqi-stuck/Collatz-Lyapunov-Discovering_the_Hidden_Gradient_in_Chaos/blob/a433ed180e00b656ba66f8a82fb2c19771c5447c/README.md)
describes those exploratory runs.

"""Run a new, paired Collatz value and gradient diagnostic (NumPy and PyTorch).

Run with `python paired_collatz.py`. The output contains exact counts for
every seed and parity group. This does not reproduce the archived benchmark.
"""

import csv
from pathlib import Path

import numpy as np
import torch
from torch import nn


TRAIN_SIZE = 10_000
TEST_SIZE = 10_000
EPOCHS = 22
BATCH_SIZE = 512
LOG_SCALE = np.log1p(20_000)
OUTPUT = Path(__file__).with_name("paired_collatz_results.csv")


def collatz(n):
    return np.where(n % 2 == 0, n // 2, 3 * n + 1)


def features(n):
    # The low set bit equals 2**v2(n) for positive integers.
    valuation = np.minimum(np.log2(n & -n), 30) / 10
    return np.column_stack((np.log1p(n) / LOG_SCALE, n % 2, (n % 4) / 4, (n % 8) / 8, valuation))


def feature_tangents(n):
    """Slopes at integer knots of a specified C1 feature extension.

    The log channel is continued analytically. For each remaining channel,
    consecutive integer values are joined by cubic Hermite interpolation,
    with knot slopes given by centered differences of the integer values.
    """
    tangents = (features(n + 1) - features(n - 1)) / 2
    tangents[:, 0] = 1 / ((n + 1) * LOG_SCALE)
    return torch.from_numpy(tangents)


def sample_starts():
    train = np.random.default_rng(1).integers(2, 20_001, size=TRAIN_SIZE)
    seen = np.union1d(train, collatz(train))
    candidates = np.arange(100_000, 1_000_001)
    eligible = candidates[~np.isin(candidates, seen) & ~np.isin(collatz(candidates), seen)]
    test = np.random.default_rng(42).choice(eligible, size=TEST_SIZE, replace=False)
    assert not np.intersect1d(np.union1d(test, collatz(test)), seen).size
    return train, test


def fit(seed, starts, successors):
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(5, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 1))
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    for _ in range(EPOCHS):
        for batch in torch.randperm(len(starts)).split(BATCH_SIZE):
            difference = model(successors[batch]) - model(starts[batch])
            loss = torch.relu(difference + 0.05).square().mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return model.eval()


def score(model, starts, successors, tangents, direction):
    inputs = starts.detach().requires_grad_()
    values = model(inputs).squeeze(-1)
    gradient = torch.autograd.grad(values.sum(), inputs)[0]
    derivative = (gradient.double() * tangents).sum(dim=1).numpy()
    with torch.no_grad():
        descent = (model(successors).squeeze(-1) < values).numpy()
    return descent, np.sign(-derivative) == direction, derivative == 0


def count(seed, group, mask, descent, agrees, zeros, baseline_descent, parity_agrees):
    return {
        "seed": seed,
        "group": group,
        "n": int(mask.sum()),
        "both": int((mask & descent & agrees).sum()),
        "descent_only": int((mask & descent & ~agrees).sum()),
        "agreement_only": int((mask & ~descent & agrees).sum()),
        "neither": int((mask & ~descent & ~agrees).sum()),
        "zero_derivative": int((mask & zeros).sum()),
        "log_parity_descent": int((mask & baseline_descent).sum()),
        "parity_direction_correct": int((mask & parity_agrees).sum()),
    }


def report(rows):
    for group in ("all", "even", "odd"):
        sample = [row for row in rows if row["group"] == group]
        joint_rates = np.array([
            [100 * row[key] / row["n"] for key in ("both", "descent_only", "agreement_only", "neither")]
            for row in sample
        ])
        gaps = []
        for row in sample:
            agree = row["both"] + row["agreement_only"]
            disagree = row["descent_only"] + row["neither"]
            if agree and disagree:
                gaps.append(100 * (row["both"] / agree - row["descent_only"] / disagree))
        print(f"{group}: mean joint percentages {joint_rates.mean(axis=0).round(2)}")
        if len(gaps) > 1:
            print(f"  Within-seed descent gap: {np.mean(gaps):+.2f} pp "
                  f"(SD {np.std(gaps, ddof=1):.2f}, {len(gaps)}/{len(sample)} seeds)")
        elif gaps:
            print(f"  Within-seed descent gap: {gaps[0]:+.2f} pp (one seed)")
        else:
            print("  Within-seed descent gap undefined in all seeds (empty agreement group)")


def main():
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    train, test = sample_starts()
    next_test = collatz(test)
    train_x = torch.from_numpy(features(train)).float()
    train_next = torch.from_numpy(features(collatz(train))).float()
    test_x = torch.from_numpy(features(test)).float()
    test_next = torch.from_numpy(features(next_test)).float()
    tangents = feature_tangents(test)
    direction = np.sign(next_test - test)
    odd = test % 2 == 1
    parity_agrees = np.where(odd, 1, -1) == direction
    baseline_descent = np.log(next_test) + 1.2 * (next_test % 2) < np.log(test) + 1.2 * odd
    groups = (("all", np.ones_like(odd)), ("even", ~odd), ("odd", odd))
    rows = []
    for seed in range(10):
        model = fit(seed, train_x, train_next)
        descent, agrees, zeros = score(model, test_x, test_next, tangents, direction)
        for group, mask in groups:
            rows.append(count(seed, group, mask, descent, agrees, zeros, baseline_descent, parity_agrees))
        print(f"Seed {seed}: descent {descent.mean():.2%}, agreement {agrees.mean():.2%}", flush=True)

    with OUTPUT.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report(rows)
    print(f"PyTorch {torch.__version__}; NumPy {np.__version__}; wrote {OUTPUT}")


if __name__ == "__main__":
    main()

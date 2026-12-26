"""Role C: exact, model-free checks of speculative sampling on a tiny vocabulary."""

import json
from collections import defaultdict
from fractions import Fraction


def given_proposal(p, q, x):
    """Conditional paths given a proposal x with q[x] > 0."""
    accept = min(1, p[x] / q[x])
    if accept:
        yield x, True, accept
    if accept < 1:
        # Only a reachable rejection may divide by the residual mass.
        residual = [max(px - qx, 0) for px, qx in zip(p, q, strict=True)]
        normalizer = sum(residual)
        for y, weight in enumerate(residual):
            if weight:
                yield y, False, (1 - accept) * weight / normalizer


def branches(p, q):
    """Yield (output ID, accepted draft, joint mass) for rational p and q."""
    for x, qx in enumerate(q):
        if qx:
            for y, keep, mass in given_proposal(p, q, x):
                yield y, keep, qx * mass


def total_variation(p, q):
    return sum(abs(x - y) for x, y in zip(p, q, strict=True)) / 2


def check_one_step():
    grid = [
        tuple(Fraction(x, 4) for x in (a, b, 4 - a - b))
        for a in range(5)
        for b in range(5 - a)
    ]
    identical = disjoint = 0
    for p in grid:
        for q in grid:
            output = [Fraction(0)] * len(p)
            accepted = Fraction(0)
            for token, keep, mass in branches(p, q):
                output[token] += mass
                if keep:
                    accepted += mass
            if tuple(output) != p or accepted != 1 - total_variation(p, q):
                raise AssertionError(f"{p=}, {q=}, {output=}, {accepted=}")
            identical += accepted == 1
            disjoint += accepted == 0
    return {
        "vocab_size": 3,
        "denominator": 4,
        "ordered_pairs_checked": len(grid) ** 2,
        "identical": identical,
        "disjoint_support": disjoint,
        "max_tv": 0,
    }


def negative_control():
    """A mistaken fallback to p after rejection must be distinguishable."""
    p = (Fraction(3, 4), Fraction(1, 4))
    q = p[::-1]
    wrong = [Fraction(0)] * len(p)
    for token, keep, mass in branches(p, q):
        if keep:
            wrong[token] += mass
        else:
            for y, py in enumerate(p):
                wrong[y] += mass * py
    tv = total_variation(p, wrong)
    if tv != Fraction(1, 8):
        raise AssertionError(f"Unexpected negative control: {wrong=}, {tv=}")
    return {
        "p": list(map(str, p)),
        "q": list(map(str, q)),
        "resample_from_p": list(map(str, wrong)),
        "tv": str(tv),
    }


# Toy Markov models. Row 0 is the initial state, later rows use the last
# emitted token. An emitted 0 is EOS and never triggers another lookup.
EOS = 0
H, L = Fraction(1, 2), Fraction(1, 4)
TARGET = ((L, H, L), (L, L, H), (H, L, L))
DRAFT = ((H, L, L), (L, H, L), (L, L, H))


def paths(model, state, budget):
    """Enumerate every autoregressive continuation, stopping at EOS or budget."""
    if not budget:
        yield (), Fraction(1)
        return
    for token, prob in enumerate(model[state]):
        if not prob:
            continue
        if token == EOS:
            yield (token,), prob
        else:
            for tail, mass in paths(model, token, budget - 1):
                yield (token,) + tail, prob * mass


def round_paths(state, k, budget):
    """Enumerate entire draft blocks, including suffixes lost to rejection."""
    for block, mass in paths(DRAFT, state, min(k, budget)):
        prev = state
        for i, candidate in enumerate(block):
            keep_prob = 0
            for y, keep, prob in given_proposal(TARGET[prev], DRAFT[prev], candidate):
                if keep:
                    keep_prob = prob
                else:
                    yield block[:i] + (y,), mass * prob
            mass *= keep_prob
            if not mass:
                break
            prev = candidate
        if not mass:
            continue
        if prev == EOS or len(block) == budget:
            yield block, mass
        else:
            for bonus, prob in enumerate(TARGET[prev]):
                if prob:
                    yield block + (bonus,), mass * prob


def check_sequences(k, budget):
    if k < 1 or budget < 0:
        raise ValueError("Expected k >= 1 and budget >= 0")
    actual = defaultdict(Fraction)

    def visit(prefix, mass):
        if len(prefix) == budget or (prefix and prefix[-1] == EOS):
            actual[prefix] += mass
            return
        state = prefix[-1] if prefix else 0
        for emitted, probability in round_paths(state, k, budget - len(prefix)):
            visit(prefix + emitted, mass * probability)

    visit((), Fraction(1))
    expected = dict(paths(TARGET, 0, budget))
    if actual != expected or sum(actual.values()) != 1:
        raise AssertionError(f"Sequence distribution mismatch: {k=}, {budget=}")
    return {"k": k, "budget": budget, "sequences_checked": len(expected), "tv": 0}


def verify_exact():
    return {
        "one_step": check_one_step(),
        "negative_control": negative_control(),
        "sequences": [check_sequences(k, budget=4) for k in (1, 2, 4, 8)],
    }


if __name__ == "__main__":
    print(json.dumps(verify_exact(), indent=2))

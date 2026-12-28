#!/usr/bin/env python3
"""Exact finite checks for personalized learning under Massart noise.

The computations use only integers and fractions from the standard library.
No files, network access, or random sampling are needed. Explicit checks stay
active under python -O. See the accompanying paper for the general proofs.
"""
from collections import Counter
from fractions import Fraction as Q
from itertools import product
from math import comb, prod


def check(condition, label):
    if not condition:
        raise AssertionError(label)


def dot(a, x):
    return bin(a & x).count("1") & 1


def h(a, x, y):
    return dot(a, x) * dot(a, y)


def tv(left, right):
    n = sum(left.values())
    check(n == sum(right.values()) and n > 0, "unequal tape totals")
    return Q(sum(abs(left[t] - right[t]) for t in left.keys() | right.keys()), 2 * n)


def binary():
    V = range(64)
    units = tuple(1 << j for j in range(6))
    tab = [[h(a, x, y) for x in V for y in V] for a in V]
    check(Counter(map(sum, tab)) == {0: 1, 1024: 63}, "positive cells")
    patterns = {tuple(row[x * 64 + x] for x in units) for row in tab}
    check(patterns == set(product(range(2), repeat=6)), "shattering")
    check(
        {(row[65], 0) for row in tab} | {(0, row[65]) for row in tab}
        == {(0, 0), (1, 0), (0, 1)},
        "two-block control",
    )

    def law(rows):
        return Counter(tuple(h(a, x, y) for x, y in zip(rows[::2], rows[1::2])) for a in V)

    # Every invertible row change is a composition of these generators by
    # Gaussian elimination. Each must permute the 64 dot-product strings.
    expected = Counter({v: pow(3, 3 - sum(v)) for v in product(range(2), repeat=3)})
    check(law(units) == expected, "basis label law")
    generators = 0
    for i, j in product(range(6), repeat=2):
        if i == j:
            continue
        add = list(units)
        add[i] ^= add[j]
        swap = list(units)
        swap[i], swap[j] = swap[j], swap[i]
        for rows in (add, swap) if i < j else (add,):
            image = [sum(dot(a, r) << j for j, r in enumerate(rows)) for a in V]
            check(sorted(image) == list(V), "non-permuting row operation")
            check(law(rows) == expected, "changed basis law")
            generators += 1
    check(generators == 45, "all elementary operations")

    # Exact enumeration of all independent ordered row prefixes, grouped
    # by their span. Keep a representative for each reachable subspace.
    counts = {frozenset([0]): 1}
    witness = {frozenset([0]): ()}
    spaces = [1]
    for r in range(1, 7):
        nxt, representatives = Counter(), {}
        for span, n in counts.items():
            for x in V:
                if x not in span:
                    new = span.union(v ^ x for v in span)
                    nxt[new] += n
                    representatives.setdefault(new, witness[span] + (x,))
        counts, witness = nxt, representatives
        spaces.append(len(counts))
        check(sum(counts.values()) == prod(64 - pow(2, j) for j in range(r)), "rank DP")
        if r % 2 == 0:
            j = r // 2
            want = {
                v: pow(2, 6 - r) * pow(3, j - sum(v)) for v in product(range(2), repeat=j)
            }
            for rows in witness.values():
                check(law(rows) == want, "even-dimensional representative")
    check(spaces == [1, 63, 651, 1395, 651, 63, 1], "binary subspace counts")
    bases = sum(counts.values())
    check(bases == 20158709760, "ordered bases")
    repeat = law((1, 2) * 3)
    check(repeat == {(0, 0, 0): 48, (1, 1, 1): 16}, "repeated pair")
    check(tv(repeat, expected) == Q(9, 16), "repeat TV")
    # Conditioning on the rule 'stay at or below the cap iff label 1 is 1'
    # changes that bit's marginal even with an invertible feature matrix.
    stay = {v: n for v, n in expected.items() if v[0] == 1}
    check(sum(stay.values()) == 16 and all(v[0] for v in stay), "selection bias")
    nz = expected.copy()
    nz[(0, 0, 0)] -= 1
    check(Q(nz[(0, 0, 0)], 63) != Q(27, 64), "zero key exclusion must change law")
    print("PASS d=6 | 64 keys x 4096 pairs | counts", list(expected.values()))
    print(
        "PASS rank |", bases, "ordered bases via span DP | 45 generators | repeat TV 9/16"
    )


def cap_constants():
    worst = Q(4, 5) - Q(1, pow(2, 64)) - Q(1, 32) - Q(1, pow(2, 32))
    check(worst > Q(3, 4), "uniform crossing margin")
    for d in [64, 65, 66, 67, 95, 128, 257]:
        for eps in [Q(1, 64), Q(13, 1000), Q(1, 128), Q(1, 4096), Q(5, 1234567)]:
            pre = Q(d, 4096) / eps
            b = int(pre)
            check(1 <= b <= pre < b + 1, "floor")
            bound = b * 32 * eps / Q(d, 4)
            rank = Q(pow(2, 2 * (d // 4)) - 1, pow(2, d))
            check(bound <= Q(1, 32) and rank <= Q(1, pow(2, 32)), "tape tail")
            check(Q(4, 5) - Q(1, pow(2, d)) - bound - rank >= worst, "crossing")
            check((b + 1) * Q(3, 4) > Q(3 * d, 16384) / eps, "sample conversion")
            k = pow(2, d)
            check(1 + k * (pow(2, d) - 1) <= pow(2, 2 * d), "class size")
    # Exact feature-bad probability at a nontrivial binomial cap.
    d, eps = 64, Q(1, 4096)
    b, rare = int(Q(d, 4096) / eps), 32 * eps
    good, total = Q(0), Q(0)
    for j in range(b + 1):
        mass = comb(b, j) * pow(rare, j) * pow(1 - rare, b - j)
        total += mass
        if 4 * j <= d:
            good += mass * prod(1 - Q(pow(2, i), pow(2, d)) for i in range(2 * j))
    check(total == 1 and 0 < 1 - good < Q(1, 32) + Q(1, pow(2, 32)), "exact bad tape")
    # Positive prediction masses in units of epsilon, including default.
    for hit, false, default in product(range(17), range(49), range(5)):
        tp, fp, extra = Q(hit, 2), Q(false, 2), Q(default, 2)
        m = tp + fp + extra
        check((tp + fp) / 2 + extra > 1 or m <= 2, "null risk")
        check(8 - tp + fp + extra > 1 or m >= 7, "switch risk")
    # In units of epsilon the all-zero rule has risk 8 on BOTH sources
    # after a nonzero switch, yet the Bayes risks are 0 and 8.
    own_risks = (0, 8)
    zero_risks = (32 * Q(1, 4), 32 * Q(1, 4))
    check(
        max(zero_risks) == max(own_risks) and zero_risks[0] > own_risks[0] + 1,
        "worst-source control",
    )
    print(
        "PASS binary cap | exact binomial/rank sum, floors, 2 vs 7 separation, crossing > 3/4"
    )


def cap_event(tape, seed, other, capped):
    """A two-source adaptive learner. Capped mode receives just two entries."""
    pos = 0

    def answer():
        nonlocal pos
        check(not capped or pos < 2, "read beyond the cap")
        value = tape[pos]
        pos += 1
        return value

    # Start with i. Either stop at once or consult another source, then i.
    x, y, first = answer()
    if first and not seed:
        return False, bool(x & 1)
    if other and x == 0:
        return False, bool(seed)
    u, v, second = answer()
    if (second ^ other ^ seed) == 0:
        return False, bool(first or (u == v))
    # The request has been made. No access to its answer is allowed here.
    if capped:
        return True, True
    z, w, third = answer()
    return True, bool(third ^ (z == w))


def stopped():
    # d=3, two rare observations. Weights have denominator 16*8^4.
    P, R = Counter(), Counter()
    V = range(8)
    for x, y, u, v in product(V, repeat=4):
        for a, b in product(range(2), repeat=2):
            P[((x, y, a), (u, v, b))] += pow(3, 2 - a - b)
        for key in V:
            R[((x, y, h(key, x, y)), (u, v, h(key, u, v)))] += 2

    def early(law):
        out = Counter()
        for tape, weight in law.items():
            x, _, first = tape[0]
            out[tape[:1] if first or x == 0 else tape] += weight
        return out

    raw, short = tv(P, R), tv(early(P), early(R))
    check((raw, short) == (Q(3577, 16384), Q(2675, 16384)), "two rare tapes")
    check(tv(Counter({8: 1}), Counter({0: 1})) == 1 > raw, "risk disclosure")

    # Exhaust every possible two-entry prefix plus both seeds and other bits.
    # The cap simulator is supplied no third entry. Compare against uncapped
    # runs with changed labels and features after the request.
    weights = [0, 0]
    outcomes, leaked = set(), 0
    for tape in P:
        for seed, other in product(range(2), repeat=2):
            cross, bit = cap_event(tape, seed, other, True)
            outcomes.add((cross, bit))
            post = set()
            for tail in [(0, 1, 0), (0, 1, 1), (2, 2, 0), (2, 2, 1)]:
                asked, final = cap_event(tape + (tail,), seed, other, False)
                check(asked == cross and bit == (asked or final), "cap invariance")
                post.add(final)
            if len(post) > 1:
                leaked += 1
            check((len(post) > 1) == cross, "post-cap output control")
            factor = pow(3, 1 - other)  # other tape Bernoulli(1/4), seed fair
            weights[0] += P[tape] * factor * bit
            weights[1] += R[tape] * factor * bit
    check(outcomes == {(True, True), (False, False), (False, True)}, "all branches")
    gap = Q(abs(weights[0] - weights[1]), 8 * sum(P.values()))
    check(0 < gap <= raw and leaked > 0, "data processing and negative control")
    check(gap == Q(3, 2048) and leaked == 23040, "adaptive event counts")

    # None represents a path that never returns a predictor. A crossing
    # settles the capped event even if the original run never finishes.
    for cross, result in product((False, True), (None, False, True)):
        test = int(result is True)
        accept = 1 if cross else int(result is not None and result)
        check(test <= accept <= test + int(cross), "pathwise cap inequality")
        if result is None:
            check(test == 0 and accept == int(cross), "nontermination")

    # Fixed d=6 tape. Three independent pairs agree in law exactly. A
    # fourth pair repeating the first makes an illicit equality test separate.
    rows = [(1, 2), (4, 8), (16, 32), (1, 2)]
    alt = Counter(tuple(h(a, x, y) for x, y in rows) for a in range(64))
    null = Counter({v: pow(3, 4 - sum(v)) for v in product(range(2), repeat=4)})

    def equality_rate(law):
        return Q(sum(n for v, n in law.items() if v[0] == v[3]), sum(law.values()))

    check(equality_rate(alt) == 1 and equality_rate(null) == Q(5, 8), "leak control")
    print("PASS stopped | full TV", raw, "| early TV", short, "| adaptive gap", gap)
    print(
        "PASS cap |",
        len(P) * 4,
        "branch inputs | 0 suffix leaks |",
        leaked,
        "post-cap outputs changed (control)",
    )


def mul8(a, b):
    # Polynomial basis modulo z^3+z+1. Addition is XOR.
    acc = 0
    while b:
        if b & 1:
            acc ^= a
        b >>= 1
        a <<= 1
        if a & 8:
            a ^= 0b1011
    return acc


def graphs():
    F = range(8)
    for a, b, c in product(F, repeat=3):
        check(mul8(a, b) == mul8(b, a), "commutativity")
        check(mul8(a, b ^ c) == mul8(a, b) ^ mul8(a, c), "distributivity")
        check(mul8(a, mul8(b, c)) == mul8(mul8(a, b), c), "associativity")
    for a in range(1, 8):
        check(mul8(a, 1) == a and {mul8(a, b) for b in F} == set(F), "field")
    keys = list(product(F, repeat=2))
    graphs = [[mul8(a, x) ^ mul8(b, y) for x, y in keys] for a, b in keys]
    check(len(set(map(tuple, graphs))) == 64, "64 graphs")
    check(
        {(g[8] == 0, g[1] == 0) for g in graphs} == set(product(range(2), repeat=2)),
        "graph shattering",
    )
    r, p = Q(1, 4), Q(1, 8)
    beta = (r - p) / (1 - p)
    check(
        beta == Q(1, 7) and p + (1 - p) * beta == r and (1 - p) * beta == r - p,
        "background",
    )
    check(0 <= beta <= r and p >= 8 * Q(1, 64), "graph separation")
    # Average the likelihood products by the four joint membership cells.
    S = [beta, Q(1)]
    coeff = {
        (i, j): S[i] * S[j] / r + (1 - S[i]) * (1 - S[j]) / (1 - r)
        for i, j in product(range(2), repeat=2)
    }
    powers = [Q(0)] * 5
    for a, g in enumerate(graphs):
        for b, f in enumerate(graphs):
            hits = sum(x == y for x, y in zip(g, f))
            check(hits == (64 if a == b else 8), "pair incidence")
            cells = {(1, 1): hits, (1, 0): 64 - hits, (0, 1): 64 - hits, (0, 0): 384 + hits}
            u = sum(cells[c] * coeff[c] for c in cells) / 512
            check(u == (Q(10, 7) if a == b else 1), "likelihood cross moment")
            for n in range(5):
                powers[n] += pow(u, n)
    for n in range(5):
        check(
            powers[n] / pow(64, 2) - 1 == (pow(Q(10, 7), n) - 1) / 64, "average of products"
        )
    # Independent brute force over one-dimensional keys and all two-draw
    # feature-label tapes. Compare the second moment of the actual mixture.
    null, mix = [], []
    for x, z, label in product(F, F, range(2)):
        null.append((r if label else 1 - r) / 64)
        probs = [S[mul8(a, x) == z] for a in F]
        mix.append([(s if label else 1 - s) / 64 for s in probs])
    check(sum(null) == 1 and all(sum(col) == 1 for col in zip(*mix)), "normalization")
    moment = Q(0)
    for i, j in product(range(len(null)), repeat=2):
        w = sum(x * y for x, y in zip(mix[i], mix[j])) / 8
        moment += w * w / (null[i] * null[j])
    check(moment - 1 == (pow(Q(10, 7), 2) - 1) / 8, "direct tape moment")
    for d, t in product((64, 65, 127), (3, 4, 5, 6)):
        q = pow(2, t)
        b = (q - 1) * d * t // 12
        check(12 * b <= (q - 1) * d * t < 12 * (b + 1), "graph floor")
        chi = (pow(1 + Q(3, q - 1), b) - 1) / pow(q, d)
        check(
            0 < chi and pow(chi, 2) <= Q(1, pow(q, d)) and chi / 4 < pow(Q(1, 20), 2),
            "graph chi-square and TV",
        )
    print(
        "PASS GF(8) | 4096 graph pairs | cross 1, diagonal 10/7 |",
        "16384 two-draw tapes | graph cap",
    )


def upper():
    u = Q(3, 2)
    check(Q(3, 4) / u + Q(1, 4) * u == Q(7, 8), "loss exponential moment")
    # Inactive pooled screen. Marginals may differ, individual rows are
    # (probability of support, probability of label 1 conditional on support).
    rows = list(product((Q(0), Q(1, 8), Q(1, 2), Q(1)), (Q(0), Q(1, 4))))
    laws = []
    for p, noise in rows:
        law = {-1: p * (1 - noise), 0: 1 - p, 1: p * noise}
        moment = sum(prob * pow(u, z) for z, prob in law.items())
        check(moment <= 1 - p / 8, "inactive mgf")
        laws.append((p, law, moment))
    for data in product(laws, repeat=3):
        direct, listed = Q(0), Q(0)
        for z in product((-1, 0, 1), repeat=3):
            prob = prod(row[1][v] for row, v in zip(data, z))
            count = sum(abs(v) for v in z)
            direct += prob * count * pow(u, sum(z))
            if sum(z) >= 1:
                listed += prob * count
        factor = sum(
            u * row[0] * prod(w[2] for j, w in enumerate(data) if j != i)
            for i, row in enumerate(data)
        )
        check(listed * u <= direct <= factor, "distinguished count inequality")
    # Rational comparisons behind the tournament and VC bounds.
    check(Q(1, 6) - Q(4, 64) > 0, "lineage score")
    check(Q(32, 12800) == Q(1, 400), "score deviation budget")
    check(Q(24, 10000) + 3 * Q(1, 100) < Q(1, 10), "total failure")
    for a in range(1, 2000):
        size, s = a, 1
        while size > 1:
            check(size == (a + (1 << (s - 1)) - 1) // (1 << (s - 1)), "rounding")
            check(size * (1 << (s - 1)) <= 2 * a, "bracket size")
            size, s = (size + 1) // 2, s + 1
    check(pow(Q(8, 3), 8) > 2050 and Q(1024, 36) - 5 > 1, "VC constants")
    for m in range(1, 25):
        for d in range(1, m + 1):
            s = sum(comb(m, v) for v in range(d + 1))
            check(s * pow(Q(d, m), d) <= pow(1 + Q(d, m), m), "trace sum")
    print("PASS upper | 512 heterogeneous screens | 1999 brackets | trace counts")


if __name__ == "__main__":
    binary()
    cap_constants()
    stopped()
    graphs()
    upper()
    print("PASS all finite checks | exact arithmetic only")

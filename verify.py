#!/usr/bin/env python3
"""Exact finite checks for personalized learning under Massart noise.

The computations use only integers and fractions from the standard library.
No files, network access, or random sampling are needed. Explicit checks stay
active under python -O. See the accompanying paper for the general proofs.
"""
from collections import Counter, defaultdict
from fractions import Fraction as Q
from functools import lru_cache
from itertools import combinations, permutations, product
from math import comb, factorial, prod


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


def mixtures():
    """Average conditional label products directly, with zero excluded."""
    for d in range(1, 5):
        space = range(1 << d)
        keys = list(space)[1:]
        support = {
            a: {(x, y) for x, y in product(space, repeat=2) if h(a, x, y)}
            for a in keys
        }
        total = len(space) ** 2
        for a, c in product(keys, repeat=2):
            both = len(support[a] & support[c])
            neither = total - len(support[a] | support[c])
            # Under the reference only agreement of the two deterministic
            # alternatives contributes. The reciprocal masses are 4 and 4/3.
            cross = Q(4 * both, total) + Q(4 * neither, 3 * total)
            check(cross == 1 + int(a == c), "binary conditional moment")
            for eps in (Q(1, 64), Q(1, 97), Q(1, 32), Q(1, 17)):
                rare = min(32 * eps, Q(1))
                mass = Q(len(support[a]), total) * rare
                check(4 * eps < mass == rare / 4 <= 8 * eps, "signal")
                check(1 + rare * (cross - 1) == 1 + rare * (a == c),
                      "binary marginal moment")
    # Verify saturation and dyadic rounding right up to the excluded endpoint.
    for den in range(17, 2049):
        eps = Q(1, den)
        q = 4
        while 2 * q <= Q(den, 8):
            q *= 2
        p = Q(1, q)
        check(4 * eps < p < 16 * eps and p <= Q(1, 4), "dyadic mass")
        check(0 <= (Q(1, 4) - p) / (1 - p) <= Q(1, 4), "compensation")
        check(Q(3, q - 1) <= 64 * eps, "diagonal bound")
    eps = Q(1, 16)
    mass = Q(1, 4)
    check(mass / 2 == 2 * eps and Q(1, 2) * mass / 2 == eps,
          "half prediction on a set of mass four epsilon")
    # Disjoint singleton changes. Include all remaining mass at the default.
    for m in range(1, 9):
        p, r = Q(1, 8), Q(1, 4)
        weights = [p] * m + [1 - m * p]
        alt = [[Q(1) if j == a else (r - p) / (1 - p) for j in range(m + 1)]
               for a in range(m)]
        for a, c in product(range(m), repeat=2):
            value = sum(w * (x * y / r + (1 - x) * (1 - y) / (1 - r))
                        for w, x, y in zip(weights, alt[a], alt[c]))
            check(value == (1 + 3 * p / (1 - p) if a == c
                            else 1 - 3 * (p / (1 - p)) ** 2), "disjoint moment")
    print("PASS mixtures | nonzero binary keys, disjoint singleton changes")


def prefix_thresholds():
    """Find the largest integer b by powering, without logarithms."""
    floors = set()
    for m in (1, 2, 7, 8, 63, 64, 127, 128, 512, 2**64 - 1):
        for v in (Q(1, 2), Q(1, 8), Q(3, 7), Q(3, 31)):
            b, power = 0, Q(1)
            while (power * (1 + v) - 1) * 128 <= m:
                power *= 1 + v
                b += 1
            floors.add(b)
            check(128 * (power - 1) <= m < 128 * (power * (1 + v) - 1),
                  "prefix floor")
            check((power - 1) / (4 * m) < Q(1, 20)**2, "prefix variation")
    check(0 in floors and max(floors) > 1, "zero and positive caps")
    # Small-accuracy subrange with positive mass exactly 8 epsilon.
    # Use half-epsilon units and test both kinds of change.
    for hit, false, default in product(range(17), range(49), range(5)):
        tp, fp, extra = Q(hit, 2), Q(false, 2), Q(default, 2)
        mass = tp + fp + extra
        check((tp + fp) / 2 + extra > 1 or mass <= 2, "null risk")
        check((8 - tp + fp) / 2 + extra > 1 or mass >= 6, "noisy change")
        check(8 - tp + fp + extra > 1 or mass >= 7, "deterministic change")
    print("PASS prefix | integer thresholds including zero, risk separation")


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
    print(
        "PASS GF(8) | 4096 graph pairs | cross 1, diagonal 10/7 |",
        "16384 two-draw tapes",
    )


def allocation():
    """A two-batch rule with a data-dependent second allocation."""
    # Atom 0 is outside the signal. Atoms 1 and 2 are signal with Y=0,1.
    for p in (Q(1, 8), Q(1, 4)):
        null = (1 - p, 3 * p / 4, p / 4)
        alt = (1 - p, p / 4, 3 * p / 4)
        lr = [a / z for a, z in zip(alt, null)]
        moment = sum(z * u * u for z, u in zip(null, lr))
        check(moment == 1 + 4 * p / 3, "allocation second moment")
        check(min(lr) == Q(1, 3), "confidence ratio")
        # First batch: one observation here and a binary auxiliary draw.
        # The second batch uses only those two values to set its size.
        # Sum the entire four-entry tape, including unused suffixes, under
        # each law. Compare to the probability from the prefix alone.
        for cut in range(1, 5):
            prefix = [Q(0), Q(0)]
            full = [Q(0), Q(0)]
            wrong = [Q(0), Q(0)]
            for other, aux in enumerate((Q(3, 4), Q(1, 4))):
                for first in range(3):
                    count = 1 + (first + 2 * other) % 4
                    for idx, law in enumerate((null, alt)):
                        prefix[idx] += aux * law[first] * (count > cut)
                for tape in product(range(3), repeat=4):
                    requested = (tape[0] + 2 * other) % 4
                    for idx, law in enumerate((null, alt)):
                        mass = aux * prod(law[x] for x in tape)
                        full[idx] += mass * (1 + requested > cut)
                        # Negative control: decide using the second answer.
                        wrong[idx] += mass * (tape[1] == 2)
            check(full == prefix, "second batch prefix invariance")
            check(full[1]**2 <= full[0] * moment, "prefix comparison")
            check(wrong == [p / 4, 3 * p / 4], "suffix control")
    print("PASS allocation | noisy switch and two-batch prefix bound")


def upper():
    u = Q(3, 2)
    check(Q(3, 4) / u + Q(1, 4) * u == Q(7, 8), "loss exponential moment")
    # Conditional on feature counts, directly sum the pooled label tail.
    # The pass threshold is j = n*epsilon/16, taken integral here.
    for counts in product(range(5), repeat=3):
        total = sum(counts)
        for j in range(1, 4):
            tail = sum(Q(comb(total, t) * 3**(total - t), 4**total)
                       for t in range(total + 1) if 2 * t - total >= j)
            listed = sum(c >= j for c in counts) * tail
            upper_bound = Q(total, j) * Q(7, 8)**total / u**j
            check(listed <= upper_bound, "conditional inactive list")
    for active, inactive, twice_threshold in product(range(10), repeat=3):
        if 2 * inactive <= twice_threshold and active + inactive > twice_threshold:
            check(active > inactive, "oversized list majority")
        if 2 * inactive <= twice_threshold < 2:
            check(inactive == 0, "final list")
    # Exact binomial probabilities for the independent comparison sample.
    for eps in (Q(1, 64), Q(1, 80), Q(1, 32), Q(1, 17)):
        for n in (64, 128, 256):
            for p, miss in ((eps / 4, False), (7 * eps / 8, True)):
                error = sum(comb(n, j) * p**j * (1 - p)**(n-j)
                            for j in range(n + 1) if (2 * j <= n * eps) == miss)
                # e^(-x) >= 1-x, a stronger check on this finite grid.
                check(error <= 1 - n * eps / 32, "comparison tails")
    check(Q(1, 4) + Q(4, 100) <= Q(1, 2), "screening failure")
    check(Q(128, 48) >= 2 and Q(130, 1000) / 3 < Q(1, 2), "batch errors")
    check(Q(256, 36) > 6 and Q(8, 3)**7 > 514, "VC constants")
    for m in range(1, 25):
        for d in range(1, m + 1):
            count = sum(comb(m, v) for v in range(d + 1))
            check(count * Q(d, m)**d <= (1 + Q(d, m))**m, "trace sum")
    for k in range(1, 40):
        for size in range(2, 2 * k * k + 3):
            if size < k * k:
                check((1 + min(size - 1, k))**2 >= size, "placement")
            else:
                m = (size - 1) // k
                check(1 + k * m <= size and m >= 1 and 16 * m*m >= size,
                      "retained graphs")
    # Uniform loss and local screen at a single source. Express the
    # loss bounds in units of n*epsilon, including the empirical slack.
    check(u * Q(7, 8)**4 < 1, "conditional label moment with margin")
    check(Q(36, 16) + 3 <= 6 and 6 * 120 * 4096 < 2**30, "uniform slack")
    check(16 * (Q(1, 1024) + Q(1, 4096)) < Q(1, 32), "version set radius")
    check(Q(1, 64) - Q(1, 4096) > Q(1, 128), "retention of large errors")
    check(Q(1, 256) + Q(1, 4096) < Q(1, 128), "small error cutoff")
    check(Q(2, 3) / 256 - Q(1, 1024) >= Q(5, 3072), "small error exponent")
    check(Q(1, 8) - Q(3, 4) / 8 >= Q(1, 32), "mass test lower tail")
    check(Q(2, 3) / 8 - Q(1, 32) >= Q(1, 32), "mass test upper tail")
    check(100 * 8194 < 160**4, "reserve overflow constant")
    check(100 * 4097 * 64 < 160**8, "reserve label error constant")
    check(Q(128, 4096) <= Q(1, 4), "ideal mixture risk constant")
    print("PASS upper | pooled lists, comparison tails, size, screen and repair margins")


def bits(x):
    return bin(x).count("1")


def add_laws(left, right):
    out = Counter()
    for x, u in left.items():
        for y, v in right.items():
            out[x + y] += u * v
    return out


def power(law, count):
    out = Counter({0: 1})
    for _ in range(count):
        out = add_laws(out, law)
    return out


def row_law(plant, gate, n):
    # epsilon=1/32, tau=1/128. Integer scores are in units of 1/(128*n).
    mass = {-1: 1, 0: 12, 1: 3} if plant else {-1: 3, 0: 12, 1: 1}
    before = power(mass, gate)
    passes = sum(cnt for s, cnt in before.items() if not gate or 128*s > gate)
    group = Counter({0: (16**gate - passes) * 16**n})
    for s, cnt in power(mass, n).items():
        group[max(0, 128*s - n)] += passes * cnt
    # Potential scores before any global cap. Enumerate second samples
    # even on paths on which the first gate rejects the row.
    direct = Counter()
    for seq in product(mass, repeat=gate+n):
        kept = not gate or 128*sum(seq[:gate]) > gate
        score = max(0, 128*sum(seq[gate:]) - n) if kept else 0
        direct[score] += prod(mass[g] for g in seq)
    check(group == direct and sum(direct.values()) == 16**(gate+n), "row law")
    return group


def check_scores():
    for gate, n, t, m in [(0, 3, 2, 3), (2, 3, 2, 3), (1, 2, 3, 4)]:
        law = power(row_law(False, gate, n), t)
        planted = power(row_law(True, gate, n), t)
        z = sum(law.values())
        check(z == sum(planted.values()), "plant normalization")
        top, pair = Counter(), Counter()
        for draws in product(law, repeat=m):
            w = prod(law[x] for x in draws)
            x, y = sorted(draws)[-2:]
            top[y] += w
            pair[x+y] += w

        def cdf(twice_cut):
            return sum(w for x, w in law.items() if 2*x <= twice_cut)

        cuts = set(top) | set(pair) | set(planted)
        for cut in cuts | {c-1 for c in cuts}:
            eq_a = cdf(2*cut)**m
            eq_b = cdf(cut)**m + m*sum(
                w*cdf(2*(cut-x))**(m-1) for x, w in law.items() if 2*x > cut)
            check(eq_a == sum(w for x, w in top.items() if x <= cut), "CDF A")
            check(eq_b == sum(w for x, w in pair.items() if x <= cut), "CDF B")
        wins = sum(w*cdf(2*(s-1))**m for s, w in planted.items())
        check(0 < wins < z**(m+1), "nontrivial plant versus null")
        check(sum(top.values()) == sum(pair.values()) == z**m, "order stats")

    # r=exp(theta/128). Multiply the tilt equation by 16*r^128.
    lo = Q(100915998374932, 10**14)
    hi = Q(100915998374933, 10**14)

    def polynomial(r):
        return r**256 - 16*r**129 + 12*r**128 + 3

    def slope(r):
        return (r**256 - 3)/(r**256 + 12*r**128 + 3)

    def log_series(r, degree):
        return sum((-1)**(i+1)*(r-1)**i/i for i in range(1, degree+1))

    check(polynomial(lo) < 0 < polynomial(hi), "tilt polynomial")
    low = 128*log_series(lo, 8)
    high = 128*log_series(hi, 9)
    check(Q("1.1671405492") < low < high < Q("1.1671405494"), "theta")
    check(Q("0.1411462029") < slope(lo) < slope(hi) < Q("0.1411462031"), "u")
    check(Q("0.13677428") < 15*low/128 < 15*high/128 < Q("0.13677429"),
          "score exponent")
    check(Q("0.22847") < 4/(15*high) < 4/(15*low) < Q("0.22849"),
          "critical coefficient")
    # m=2^(2^64), T=2^32, k=(m+1)*T. Upper bounds on a2 and a3
    # are 65 and 5 since ln k < 2^65, ln 2 < 1 and e^5 > 65.
    # At c1=c2=8 even the all-positive path has huge multiplicity.
    log2_expected_lower = 2**64 - 4*(8*32*(65+5))*2**32
    check(log2_expected_lower > 2**63, "saturation witness")


def vc_dim(rules, length):
    for size in range(min(length, len(rules).bit_length()-1), -1, -1):
        for ix in combinations(range(length), size):
            mask = sum(1 << i for i in ix)
            if len({r & mask for r in rules}) == 1 << size:
                return size
    raise AssertionError("empty class")


def lines(q, t):
    # Used only for prime q.
    return [sum(1 << (x*q+(a*x+b) % q) for x in range(t))
            for a in range(q) for b in range(q)]


def check_overlap():
    for q, t in [(3, 3), (5, 3), (5, 5)]:
        family = lines(q, t)
        check(len(set(family)) == q*q, "distinct lines")
        check(all(bits(a) == t for a in family), "line sizes")
        check(all(bits(a & b) <= 1 for a, b in combinations(family, 2)), "meet")
        check(all(sum((a >> i) & 1 for a in family) == q
                  for i in range(q*t)), "incidence")
        holed = {0, *family}
        for line in family:
            holed.update(line ^ (1 << i) for i in range(q*t) if line >> i & 1)
        check(vc_dim({0, *family}, q*t) == 2, "line VC")
        check(len(holed) == 1 + q*q*(t+1), "distinct single deletions")
        check(vc_dim(holed, q*t) == 3, "punctured line VC")
        check(sum(not (a & family[0]) for a in family) >= q*q-q*t,
              "away from plant")

    # Complete null law at q=T=3 with one Bernoulli success per row.
    family = lines(3, 3)
    first = second = 0
    for mask in range(512):
        weight = 15**(9-bits(mask))  # denominator 16^9
        count = sum(mask & line == line for line in family)
        first += weight*count
        second += weight*count**2
    check(Q(first, 16**9) == Q(9, 16**3), "line first moment")
    target = sum(Q(1, 16**bits(a | b)) for a in family for b in family)
    check(Q(second, 16**9) == target, "line joint moment")


def check_anchors():
    # Cluster representatives by a coarse trace. Each coordinate has
    # a private heavy input and a common input of mass eps/16.
    k, m = 9, 3
    base = lines(3, 3)
    coarse = {0, *base}
    coarse.update(a ^ (1 << i) for a in base for i in range(k) if a >> i & 1)
    rules = {a | (z << k) for a in coarse for z in (0, 1)}
    eps = Q(1, 32)

    def p(a, i):
        return ((a >> i) & 1)*8*eps + ((a >> k) & 1)*eps/16

    trace_groups = defaultdict(list)
    for rule in rules:
        trace_groups[rule % (1 << k)].append(rule)
    for upper in [(1 << k)-1, 0b101111010, 0b111, 0]:
        forced = []
        for group in trace_groups.values():
            bad = {i for i in range(k) if upper >> i & 1
                   and any(p(h, i) > eps/4 for h in group)}
            check(all(p(h, i) > eps/8 for i in bad for h in group),
                  "all representatives constrained")
            forced.append((bad, group))
        subsets = list(map(set, combinations(range(k), m)))
        for bad, group in forced:
            misses = 0
            for subset in subsets:
                misses += not (subset & bad)
                for h in group:
                    if all(p(h, i) <= eps/32 for i in subset if upper >> i & 1):
                        check(not subset & bad, "an adaptive representative")
            check(misses == comb(k-len(bad), m), "miss count")
            check(Q(misses, len(subsets)) <= Q(k-len(bad), k)**m, "miss tail")

    # Two successive constraint sets. All compatible choices are permitted.
    # Off the union, g and the newest fit agree; residuals shrink monotonically.
    full = (1 << k)-1
    for truth in base:
        for first in base:
            for other in coarse:
                missing = truth & ~(first | other) & full
                check(missing & ~(truth & ~first) == 0, "nested residual")
                check(missing & ~(truth ^ other) == 0, "latest disagreement")
                repaired = (first | other) & truth
                check((repaired | missing) == truth, "inside and outside")


def peel(family, width):
    residual = set(family)
    degree = {v: sum((v ^ (1 << i)) in residual for i in range(width))
              for v in residual}
    edges = sum(degree.values())//2
    order = {}
    maximum = 0
    while residual:
        v = min(residual, key=lambda a: (degree[a], a))
        maximum = max(maximum, degree[v])
        order[v] = len(order)
        residual.remove(v)
        for i in range(width):
            u = v ^ (1 << i)
            if u in residual:
                degree[u] -= 1
    return edges, maximum, order


def check_one_inclusion():
    # Exhaust all 255 nonempty binary trace families on three positions.
    width = 3
    for mask in range(1, 1 << (1 << width)):
        family = {v for v in range(8) if mask >> v & 1}
        d = vc_dim(family, width)
        edges, degree, _ = peel(family, width)
        check(edges <= d*len(family), "edge count")
        check(degree <= 2*d, "orientation outdegree")
        errors = Counter()
        for perm in permutations(range(width)):
            transform = {v: sum(((v >> j) & 1) << i for i, j in enumerate(perm))
                         for v in family}
            traces = set(transform.values())
            _, _, ranks = peel(traces, width)
            for v, a in transform.items():
                for i, j in enumerate(perm):
                    neighbor = a ^ (1 << i)
                    if neighbor in ranks and ranks[neighbor] > ranks[a]:
                        errors[v, j] += 1
        for v in family:
            check(sum(errors[v, j] for j in range(width)) <= 2*d*factorial(width),
                  "permutation-averaged omissions")
            check(sum(2*errors[v, j] >= factorial(width) for j in range(width))
                  <= 4*d, "majority omissions")

    # Exact reverse conditioning and prefix-majority conversion on an
    # ordered i.i.d. law with repeated features. H is zero plus singletons.
    @lru_cache(None)
    def predict(counts, query):
        # Consistent singleton if a positive is seen. With an all-zero
        # prefix, predict zero (one-inclusion star oriented to the center).
        return int(query == 1 and counts[1] > 0)

    n = 6
    hist = defaultdict(list)
    for seq in product(range(3), repeat=n):
        err, qsum = 0, Q(0)
        forecasts = []
        for t in range(n//2, n):
            counts = tuple(seq[:t].count(j) for j in range(3))
            pred = tuple(predict(counts, j) for j in range(3))
            forecasts.append(pred)
            next_error = int(pred[seq[t]] != int(seq[t] == 1))
            err += next_error
            qsum += Q(sum(pred[j] != (j == 1) for j in range(3)), 3)
            hist[t, tuple(sorted(seq[:t+1])), seq[t+1:]].append(next_error)
        majority_err = Q(sum((sum(p[j] for p in forecasts) >= 2) != (j == 1)
                             for j in range(3)), 3)
        check(majority_err <= 2*qsum/len(forecasts), "majority conversion")
        check(err <= 1, "singleton online errors")
    for (t, _, _), indicators in hist.items():
        check(sum(indicators)*(t+1) <= len(indicators), "reverse conditioning")


if __name__ == "__main__":
    binary()
    mixtures()
    prefix_thresholds()
    stopped()
    graphs()
    allocation()
    upper()
    check_scores()
    print("PASS check_scores | potential row scores, order statistics and tilt")
    check_overlap()
    print("PASS check_overlap | affine lines, punctured lines and joint moments")
    check_anchors()
    print("PASS check_anchors | sampled constraints and uncovered sources")
    check_one_inclusion()
    print("PASS check_one_inclusion | 255 trace families and 729 ordered samples")
    print("PASS all finite checks | exact arithmetic only")

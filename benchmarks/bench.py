"""Benchmark tables for stimforge-lab.  All numbers exact (Fraction)."""

import sys
from fractions import Fraction
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from stimforge_lab import (
    alphabet_variants,
    branch_depth,
    coverage_distribution,
    credit_sign_flips,
    default_alphabet,
    estimator_bias,
    first_stall_depth,
    hole_probability,
    independent_outcomes,
    popcount,
    run_paths,
    stall_probability,
    stall_steps,
    strategy_outcomes,
    tree_sims,
)

M, L, B = 6, 4, 12
RULES = ["root", "last", "stall", "stall_or_root", "lowest", "entropy", "random"]


def fmt(x):
    return f"{x} ({float(x):.4f})" if isinstance(x, Fraction) else str(x)


def main():
    alpha = default_alphabet(M)
    paths = list(run_paths(alpha, L))

    print("== 1. One run: final coverage distribution (M=6, L=4) ==")
    dist = coverage_distribution(alpha, L)
    for c in sorted(dist):
        print(f"  cov={c}: {fmt(dist[c])}")
    print(f"  E[cov]={fmt(sum(c*p for c,p in dist.items()))}  P(full)={fmt(dist.get(M, Fraction(0)))}")

    print("\n== 2. Stall anatomy of one run ==")
    p_any_stall = Fraction(0)
    p_break = Fraction(0)
    depth_dist = {}
    n_stalls = Fraction(0)
    first_cov = {}
    for prob, states in paths:
        steps = stall_steps(states)
        n_stalls += prob * len(steps)
        if steps:
            p_any_stall += prob
            d = steps[0] - 1
            depth_dist[d] = depth_dist.get(d, Fraction(0)) + prob
            c = popcount(states[d])
            first_cov[c] = first_cov.get(c, Fraction(0)) + prob
        if any(states[t] == 0 and states[t - 1] != 0 for t in range(1, L + 1)):
            p_break += prob
    print(f"  P(>=1 stall)={fmt(p_any_stall)}  E[#stalls]={fmt(n_stalls)}  P(break)={fmt(p_break)}")
    print("  first-stall depth:", {d: fmt(depth_dist[d]) for d in sorted(depth_dist)})
    print("  coverage at first stall:", {c: fmt(first_cov[c]) for c in sorted(first_cov)})

    print("\n== 3. Equal budget B=12, L=4: branch rules vs independent ==")
    e, p, s = independent_outcomes(alpha, L, B, M)
    print(f"  independent   E[best]={fmt(e)} P(full)={fmt(p)} sims={s}")
    for rule in RULES:
        e, p, s = strategy_outcomes(alpha, L, B, rule, M)
        print(f"  {rule:<14} E[best]={fmt(e)} P(full)={fmt(p)} E[sims]={fmt(s)}")

    print("\n== 4. Budget sweep: stall vs random vs independent ==")
    for budget in (8, 12, 16, 24, 66):
        ei, pi, _ = independent_outcomes(alpha, L, budget, M)
        es, ps, ss = strategy_outcomes(alpha, L, budget, "stall", M)
        er, pr, _ = strategy_outcomes(alpha, L, budget, "random", M)
        print(
            f"  B={budget:<3} indep E={float(ei):.4f} P={float(pi):.4f} | "
            f"stall E={float(es):.4f} P={float(ps):.4f} sims={float(ss):.2f} | "
            f"random E={float(er):.4f} P={float(pr):.4f}"
        )

    print("\n== 5. Alphabet regimes (B=12): who wins? ==")
    for name, a in alphabet_variants(M).items():
        ei, pi, _ = independent_outcomes(a, L, B, M)
        es, ps, _ = strategy_outcomes(a, L, B, "stall", M)
        er, pr, _ = strategy_outcomes(a, L, B, "random", M)
        el, pl, _ = strategy_outcomes(a, L, B, "lowest", M)
        print(
            f"  {name:<12} indep {float(ei):.4f}/{float(pi):.4f}  stall {float(es):.4f}/{float(ps):.4f}"
            f"  random {float(er):.4f}/{float(pr):.4f}  lowest {float(el):.4f}/{float(pl):.4f}"
        )

    print("\n== 6. Run length sweep (B=24) ==")
    for length in (2, 3, 4, 6, 8):
        ei, pi, _ = independent_outcomes(alpha, length, 24, M)
        es, ps, ss = strategy_outcomes(alpha, length, 24, "stall", M)
        print(
            f"  L={length} indep E={float(ei):.4f} P={float(pi):.4f} | stall E={float(es):.4f} "
            f"P={float(ps):.4f} E[sims]={float(ss):.2f}"
        )

    print("\n== 7. Prefix reuse arithmetic: sims for k leaves, depth 6 ==")
    for s in range(0, 6):
        row = [tree_sims(6, s, k) for k in (2, 4, 8)]
        print(f"  branch at depth {s}: k=2,4,8 -> {row} (independent {[6*k for k in (2,4,8)]})")

    print("\n== 8. Stall probability by current coverage (all 64 states) ==")
    by_cov = {}
    for state in range(1 << M):
        by_cov.setdefault(popcount(state), []).append(stall_probability(alpha, state))
    for c in sorted(by_cov):
        vals = by_cov[c]
        print(
            f"  cov={c}: min={fmt(min(vals))} max={fmt(max(vals))} "
            f"mean={fmt(sum(vals)/len(vals))}"
        )

    print("\n== 9. Coverage holes after one run ==")
    for b in range(M):
        print(f"  bin {b}: P(uncovered)={fmt(hole_probability(alpha, L, b))}")

    print("\n== 10. Credit sign flips: per-run vs tree (binary leaf census) ==")
    for shape in ([1, 1], [4, 1], [4, 4], [2, 1, 1], [3, 1, 1], [4, 1, 1], [3, 2, 1], [4, 2, 1], [5, 1, 1], [4, 4, 1]):
        total, flips, prz, trz = credit_sign_flips(shape)
        print(
            f"  groups={shape}: total={total} sign flips={flips} "
            f"per-run 0/tree !=0: {prz}  tree 0/per-run !=0: {trz}"
        )

    print("\n== 11. Estimator bias: pooled per-run mean minus tree mean ==")
    for n1, n2 in ((1, 1), (2, 1), (4, 1), (8, 1), (4, 2)):
        row = []
        for v1, v2 in ((Fraction(1), Fraction(0)), (Fraction(3, 4), Fraction(1, 4))):
            row.append(str(estimator_bias(n1, n2, v1, v2)))
        print(f"  n=({n1},{n2}): bias v=(1,0) {row[0]}   v=(3/4,1/4) {row[1]}")

    print("\n== 12. Branch depth actually chosen, by rule ==")
    for rule in RULES[:-1]:
        dist_d = {}
        for prob, states in paths:
            d = branch_depth(rule, alpha, states)
            dist_d[d] = dist_d.get(d, Fraction(0)) + prob
        print(f"  {rule:<14}", {d: fmt(dist_d[d]) for d in sorted(dist_d)})


if __name__ == "__main__":
    main()

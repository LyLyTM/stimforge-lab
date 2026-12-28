import sys
import unittest
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from stimforge_lab import (
    _best_of_leaves,
    alphabet_variants,
    apply_action,
    branch_depth,
    coverage_distribution,
    credit_sign_flips,
    default_alphabet,
    estimator_bias,
    final_distribution,
    first_stall_depth,
    hole_probability,
    independent_outcomes,
    per_run_credit,
    popcount,
    run_paths,
    stall_probability,
    stall_steps,
    strategy_outcomes,
    tree_credit,
    tree_sims,
)

M, L, B = 6, 4, 12
ALPHA = default_alphabet(M)
RULES = ["root", "last", "stall", "stall_or_root", "lowest", "entropy", "random"]


def brute_strategy(alphabet, length, budget, rule, m=M):
    """Reference implementation: enumerate paths, no DP."""
    e_best = p_full = e_sims = Fraction(0)
    for prob, states in run_paths(alphabet, length):
        if rule == "random":
            depths = [(d, Fraction(1, length)) for d in range(length)]
        else:
            depths = [(branch_depth(rule, alphabet, states), Fraction(1))]
        for depth, w in depths:
            suffix = length - depth
            branches = (budget - length) // suffix
            leaf = coverage_distribution(alphabet, suffix, states[depth])
            dist = _best_of_leaves(popcount(states[-1]), leaf, branches)
            e_best += prob * w * sum(c * p for c, p in dist.items())
            p_full += prob * w * dist.get(m, Fraction(0))
            e_sims += prob * w * (length + branches * suffix)
    return e_best, p_full, e_sims


class TestDynamics(unittest.TestCase):
    def test_apply_action(self):
        self.assertEqual(apply_action(0b1010, (0b1111, 0b0101, 1)), 0b1111)
        self.assertEqual(apply_action(0b1010, (0, 0, 1)), 0)  # break
        self.assertEqual(apply_action(0b1010, (0b0101, 0, 1)), 0)  # churn loss

    def test_distributions_sum_to_one(self):
        self.assertEqual(sum(final_distribution(ALPHA, L).values()), 1)
        self.assertEqual(sum(coverage_distribution(ALPHA, L).values()), 1)
        self.assertEqual(sum(p for p, _ in run_paths(ALPHA, 3)), 1)

    def test_one_run_exact(self):
        dist = coverage_distribution(ALPHA, L)
        self.assertEqual(dist[M], Fraction(333, 8192))
        self.assertEqual(
            sum(c * p for c, p in dist.items()), Fraction(212769, 65536)
        )

    def test_stall_anatomy_exact(self):
        p_any = Fraction(0)
        depth0 = Fraction(0)
        for prob, states in run_paths(ALPHA, L):
            if stall_steps(states):
                p_any += prob
            if first_stall_depth(states) == 0:
                depth0 += prob
        self.assertEqual(p_any, Fraction(7499, 8192))
        self.assertEqual(depth0, Fraction(3, 16))

    def test_stall_probability_by_coverage(self):
        self.assertEqual(stall_probability(ALPHA, 0), Fraction(3, 16))
        self.assertEqual(stall_probability(ALPHA, (1 << M) - 1), 1)
        # Mean stall probability rises with coverage: a stall is mostly
        # saturation, not being stuck low.
        means = []
        for c in range(M + 1):
            vals = [
                stall_probability(ALPHA, s)
                for s in range(1 << M)
                if popcount(s) == c
            ]
            means.append(sum(vals) / len(vals))
        self.assertEqual(means, sorted(means))
        self.assertEqual(means[5], Fraction(13, 16))

    def test_hole_asymmetry(self):
        # The churn action re-adds bins {1,3} only, so bin 5 is the
        # hardest hole to close and bins 1/3 the easiest.
        holes = [hole_probability(ALPHA, L, b) for b in range(M)]
        self.assertEqual(holes[5], Fraction(34999, 65536))
        self.assertEqual(holes[1], holes[3])
        self.assertEqual(max(holes), holes[5])
        self.assertEqual(min(holes), holes[1])


class TestStrategies(unittest.TestCase):
    def test_dp_matches_brute_force(self):
        for rule in RULES:
            self.assertEqual(
                strategy_outcomes(ALPHA, 3, 9, rule, M),
                brute_strategy(ALPHA, 3, 9, rule),
                rule,
            )

    def test_root_branching_is_independent(self):
        self.assertEqual(
            strategy_outcomes(ALPHA, L, B, "root", M),
            independent_outcomes(ALPHA, L, B, M),
        )

    def test_stall_wins_at_equal_budget(self):
        e_ind, p_ind, _ = independent_outcomes(ALPHA, L, B, M)
        e_stall, p_stall, sims = strategy_outcomes(ALPHA, L, B, "stall", M)
        e_rand, p_rand, _ = strategy_outcomes(ALPHA, L, B, "random", M)
        self.assertEqual(e_stall, Fraction(661723402758089, 140737488355328))
        self.assertGreater(e_stall, e_rand)
        self.assertGreater(e_rand, e_ind)
        self.assertGreater(p_stall, p_rand)
        self.assertGreater(p_rand, p_ind)
        # Stall branching wins while using *fewer* sims than budget
        # (leftover sims cannot buy a whole branch).
        self.assertEqual(sims, Fraction(183, 16))
        self.assertLess(sims, B)

    def test_lowest_loses_entropy_wastes_budget(self):
        e_ind, p_ind, _ = independent_outcomes(ALPHA, L, B, M)
        e_low, p_low, sims_low = strategy_outcomes(ALPHA, L, B, "lowest", M)
        self.assertLess(e_low, e_ind)
        self.assertLess(p_low, p_ind)
        # Entropy branching barely beats independent while wasting
        # budget on leftovers, and loses to random branching.
        e_ent, _, sims_ent = strategy_outcomes(ALPHA, L, B, "entropy", M)
        e_rand, _, _ = strategy_outcomes(ALPHA, L, B, "random", M)
        self.assertGreater(e_ent, e_ind)
        self.assertLess(e_ent, e_rand)
        self.assertLess(sims_low, B)
        self.assertLess(sims_ent, B)

    def test_stall_wins_every_alphabet_regime(self):
        for name, alpha in alphabet_variants(M).items():
            e_ind, p_ind, _ = independent_outcomes(alpha, L, B, M)
            e_stall, p_stall, _ = strategy_outcomes(alpha, L, B, "stall", M)
            e_rand, _, _ = strategy_outcomes(alpha, L, B, "random", M)
            self.assertGreater(e_stall, e_rand, name)
            self.assertGreater(e_stall, e_ind, name)
            self.assertGreater(p_stall, p_ind, name)

    def test_budget_66_and_random_trap(self):
        e_ind, p_ind, _ = independent_outcomes(ALPHA, L, 66, M)
        e_stall, p_stall, _ = strategy_outcomes(ALPHA, L, 66, "stall", M)
        e_rand, p_rand, _ = strategy_outcomes(ALPHA, L, 66, "random", M)
        self.assertGreater(e_stall, e_ind)
        self.assertGreater(p_stall, p_ind)
        # Random branching at large budget is worse than independent:
        # it commits the whole budget to one shared prefix.
        self.assertLess(e_rand, e_ind)
        self.assertLess(p_rand, p_ind)

    def test_short_runs_stall_loses(self):
        # L=2: branches are too shallow to beat fresh independent runs.
        e_ind, _, _ = independent_outcomes(ALPHA, 2, 24, M)
        e_stall, _, _ = strategy_outcomes(ALPHA, 2, 24, "stall", M)
        self.assertLess(e_stall, e_ind)
        for length in (3, 4, 6, 8):
            e_ind, _, _ = independent_outcomes(ALPHA, length, 24, M)
            e_stall, _, _ = strategy_outcomes(ALPHA, length, 24, "stall", M)
            self.assertGreater(e_stall, e_ind, length)

    def test_tree_sims_prefix_reuse(self):
        self.assertEqual(tree_sims(6, 0, 8), 48)  # = independent
        self.assertEqual(tree_sims(6, 3, 8), 27)
        self.assertEqual(tree_sims(6, 5, 8), 13)
        for s in range(6):
            self.assertEqual(tree_sims(6, s, 1), 6)


class TestCredit(unittest.TestCase):
    def test_per_run_and_tree_credit_values(self):
        self.assertEqual(
            per_run_credit([1, 1, 1, 0]),
            [Fraction(1, 4)] * 3 + [Fraction(-3, 4)],
        )
        # Groups [1,1] and [0]: tree credit counts each subtree once.
        self.assertEqual(
            tree_credit([[1, 1], [0]]), [Fraction(1, 2), Fraction(-1, 2)]
        )
        # Per-run credit for the shared prefix scales with multiplicity:
        # two leaves at +1/3 each vs tree credit +1/2 for the subtree.
        per = per_run_credit([1, 1, 0])
        self.assertEqual(sum(per[:2]), Fraction(2, 3))

    def test_two_groups_never_flip_sign(self):
        for shape in ([1, 1], [4, 1], [3, 2], [4, 4], [5, 1]):
            total, flips, prz, trz = credit_sign_flips(shape)
            self.assertEqual((flips, prz, trz), (0, 0, 0), shape)

    def test_three_groups_can_flip(self):
        total, flips, prz, trz = credit_sign_flips([4, 4, 1])
        self.assertEqual((total, flips, trz), (512, 56, 60))
        # Some shapes only produce zero/nonzero disagreements.
        self.assertEqual(credit_sign_flips([3, 2, 1])[2], 18)
        self.assertEqual(credit_sign_flips([4, 2, 1])[3], 28)

    def test_estimator_bias_closed_form(self):
        for n1 in range(1, 9):
            for n2 in range(1, 9):
                for v1, v2 in (
                    (Fraction(1), Fraction(0)),
                    (Fraction(3, 4), Fraction(1, 4)),
                    (Fraction(1, 5), Fraction(4, 5)),
                ):
                    self.assertEqual(
                        estimator_bias(n1, n2, v1, v2),
                        Fraction(n1 - n2, 2 * (n1 + n2)) * (v1 - v2),
                    )
        self.assertEqual(
            estimator_bias(8, 1, Fraction(1), Fraction(0)), Fraction(7, 18)
        )


if __name__ == "__main__":
    unittest.main()

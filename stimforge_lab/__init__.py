"""stimforge-lab: exact toy of stall-guided branching + tree credit.

Inspired only by the abstract of arXiv:2612.40530 (StimForge).  A closure
run is a sequence of testbench refinements over M coverage bins.  Each
refinement action is a pair (keep, add) of bitmasks: the new coverage state
is ``(state & keep) | add`` -- a refinement can grow coverage, stall (no
increase), churn (lose some bins, gain others) or break the flow (keep=0,
add=0, coverage collapses to zero).  Actions are drawn i.i.d. with rational
weights, so every distribution below is enumerated exactly with Fraction:
no sampling anywhere.

Two mechanisms from the abstract are formalised:

* stall-guided branching -- spend the remaining simulation budget on
  branches grown from the state where coverage first stalled, reusing the
  shared prefix instead of paying for it again in independent runs;
* tree-normalised credit -- a testbench shared by several runs is credited
  with all of their outcomes, normalised over the whole branched tree,
  instead of per-run credit that weights a shared prefix by how many runs
  happen to pass through it.
"""

from fractions import Fraction
from itertools import product
from math import log2

__all__ = [
    "popcount",
    "apply_action",
    "default_alphabet",
    "alphabet_variants",
    "run_paths",
    "final_distribution",
    "coverage_distribution",
    "stall_steps",
    "first_stall_depth",
    "branch_depth",
    "strategy_outcomes",
    "independent_outcomes",
    "expected_best",
    "tree_sims",
    "per_run_credit",
    "tree_credit",
    "credit_sign_flips",
    "estimator_bias",
    "stall_probability",
    "hole_probability",
]

# An action is (keep, add, weight).  Weights are positive integers; the draw
# probability is weight / total weight.
Action = tuple  # (keep: int, add: int, weight: int)


def popcount(x):
    return bin(x).count("1")


def apply_action(state, action):
    keep, add = action[0], action[1]
    return (state & keep) | add


def default_alphabet(m=6, break_weight=1, noop_weight=2, churn=True):
    """Refinement alphabet over m bins (m even).

    Grow-by-pair (weight 2 each), grow-by-singleton (weight 1 each), a
    no-op stall, a flow-breaking rewrite, and optionally a churn action
    that keeps only the even bins while adding an odd pair.
    """
    full = (1 << m) - 1
    acts = []
    for i in range(0, m, 2):
        acts.append((full, (1 << i) | (1 << (i + 1)), 2))
    for i in range(m):
        acts.append((full, 1 << i, 1))
    if noop_weight:
        acts.append((full, 0, noop_weight))
    if break_weight:
        acts.append((0, 0, break_weight))
    if churn:
        even = sum(1 << i for i in range(0, m, 2))
        acts.append((even, (1 << 1) | (1 << 3), 1))
    return acts


def alphabet_variants(m=6):
    """Named regimes used by the census: how the alphabet changes the winner."""
    return {
        "default": default_alphabet(m),
        "no_break": default_alphabet(m, break_weight=0),
        "break_heavy": default_alphabet(m, break_weight=4),
        "no_noop": default_alphabet(m, noop_weight=0),
        "noop_heavy": default_alphabet(m, noop_weight=6),
        "no_churn": default_alphabet(m, churn=False),
    }


def _total_weight(alphabet):
    return sum(a[2] for a in alphabet)


def run_paths(alphabet, length, start=0):
    """Yield (probability, states) for every action sequence of `length`.

    states[0] is the start state; states[t+1] is after t+1 refinements.
    Probabilities are exact Fractions summing to 1.
    """
    total = _total_weight(alphabet)
    for seq in product(range(len(alphabet)), repeat=length):
        prob = Fraction(1)
        states = [start]
        state = start
        for idx in seq:
            act = alphabet[idx]
            prob *= Fraction(act[2], total)
            state = apply_action(state, act)
            states.append(state)
        yield prob, states


def final_distribution(alphabet, length, start=0):
    """Exact distribution of the final coverage *mask* after `length` steps."""
    dist = {}
    # DP over states instead of enumerating paths: exact and fast.
    cur = {start: Fraction(1)}
    total = _total_weight(alphabet)
    for _ in range(length):
        nxt = {}
        for state, p in cur.items():
            for act in alphabet:
                ns = apply_action(state, act)
                nxt[ns] = nxt.get(ns, Fraction(0)) + p * Fraction(act[2], total)
        cur = nxt
    return cur


def coverage_distribution(alphabet, length, start=0):
    """Exact distribution of final coverage *count* (popcount)."""
    dist = {}
    for mask, p in final_distribution(alphabet, length, start).items():
        c = popcount(mask)
        dist[c] = dist.get(c, Fraction(0)) + p
    return dist


def stall_steps(states):
    """Steps t (1-based action index) where coverage did not increase."""
    return [
        t
        for t in range(1, len(states))
        if popcount(states[t]) <= popcount(states[t - 1])
    ]


def first_stall_depth(states):
    """Depth of the state *before* the first stalling refinement.

    Branching rewrites from that closure state, so the branch point is
    states[depth].  Returns None when the run never stalls.
    """
    steps = stall_steps(states)
    return steps[0] - 1 if steps else None


def _next_gain_entropy(alphabet, state):
    """Entropy (bits, float) of the next coverage gain from `state`."""
    total = _total_weight(alphabet)
    dist = {}
    for act in alphabet:
        gain = popcount(apply_action(state, act)) - popcount(state)
        dist[gain] = dist.get(gain, 0.0) + act[2] / total
    return -sum(p * log2(p) for p in dist.values() if p > 0)


def branch_depth(rule, alphabet, states):
    """Branch depth chosen by `rule` on a finished run (states length L+1).

    Depths range over 0..L-1 (branching at depth L would grow a suffix of
    length 0).  Rules:
      root    -- always 0 (reproduces independent runs exactly)
      last    -- L-1, extend the final testbench
      stall   -- first stall state; if the run never stalled, the last state
      stall_or_root -- first stall state; if none, the root
      lowest  -- non-root state with lowest coverage (ties: earliest);
                 including the root would always pick it (coverage 0)
      entropy -- state whose next-gain distribution has max entropy
                 (ties: earliest); float entropy, exact tie-break by depth
    """
    length = len(states) - 1
    if rule == "root":
        return 0
    if rule == "last":
        return length - 1
    if rule in ("stall", "stall_or_root"):
        d = first_stall_depth(states)
        if d is None:
            return length - 1 if rule == "stall" else 0
        return min(d, length - 1)
    if rule == "lowest":
        return min(range(1, length), key=lambda d: (popcount(states[d]), d))
    if rule == "entropy":
        return max(
            range(length),
            key=lambda d: (_next_gain_entropy(alphabet, states[d]), -d),
        )
    raise ValueError(f"unknown rule {rule!r}")


def _best_of_leaves(final_cov, leaf_dist, branches):
    """(E[best], P(best == full)) given one finished run + iid branch leaves.

    leaf_dist maps coverage count -> probability for one branch leaf.
    `full` is inferred as the max key the caller cares about via closure in
    strategy_outcomes; here we return the full distribution of the best.
    """
    # CDF of one leaf
    counts = sorted(leaf_dist)
    cdf = {}
    acc = Fraction(0)
    for c in counts:
        acc += leaf_dist[c]
        cdf[c] = acc
    dist = {}
    prev = Fraction(0)
    # P(best <= x) = [final_cov <= x] * F_leaf(x)^branches
    xs = sorted(set(counts) | {final_cov})
    for x in xs:
        f = cdf.get(x, Fraction(1) if x >= counts[-1] else Fraction(0))
        p_le = (Fraction(1) if final_cov <= x else Fraction(0)) * f ** branches
        dist[x] = p_le - prev
        prev = p_le
    return dist


def _joint_branch_final(alphabet, length, rule, fixed_depth=None):
    """Exact joint distribution of (branch depth, branch mask, final cov).

    DP over (current mask, recorded branch candidate) instead of
    enumerating paths, so long runs stay cheap.  The candidate update
    mirrors branch_depth() on a realised path; tests cross-check the two.
    With fixed_depth set, the candidate is the state at that depth
    (used for the random rule, averaged over depths).
    """
    total = _total_weight(alphabet)
    # key: (mask, candidate) where candidate is (depth, branch_mask) or None
    if rule == "root":
        init = (0, 0)
    elif rule == "stall_or_root":
        init = (0, 0)
    else:
        init = None
    cur = {(0, init): Fraction(1)}
    for depth in range(length):
        nxt = {}
        for (mask, cand), p in cur.items():
            # Record arrival at this depth (branch candidates are depths
            # 0..length-1) before choosing the next refinement.
            if fixed_depth is not None:
                if depth == fixed_depth:
                    cand = (depth, mask)
            elif rule == "last":
                if depth == length - 1:
                    cand = (depth, mask)
            elif rule == "lowest":
                if depth >= 1 and (
                    cand is None or popcount(mask) < popcount(cand[1])
                ):
                    cand = (depth, mask)
            elif rule == "entropy":
                if cand is None or _next_gain_entropy(
                    alphabet, mask
                ) > _next_gain_entropy(alphabet, cand[1]):
                    cand = (depth, mask)
            elif rule == "stall":
                if cand is None and depth == length - 1:
                    cand = (depth, mask)
            for act in alphabet:
                nmask = apply_action(mask, act)
                ncand = cand
                if rule in ("stall", "stall_or_root") and fixed_depth is None:
                    stalled = popcount(nmask) <= popcount(mask)
                    # First stall wins and locks the candidate (3-tuple
                    # marker); stall_or_root's root placeholder and
                    # stall's last-state fallback are 2-tuples, so a
                    # stall can still replace them exactly once.
                    if stalled and not _stall_locked(cand, rule):
                        ncand = (depth, mask, True)
                key = (nmask, ncand)
                nxt[key] = nxt.get(key, Fraction(0)) + p * Fraction(
                    act[2], total
                )
        cur = nxt
    joint = {}
    for (mask, cand), p in cur.items():
        depth, branch_mask = cand[0], cand[1]
        key = (depth, branch_mask, popcount(mask))
        joint[key] = joint.get(key, Fraction(0)) + p
    return joint


def _stall_locked(cand, rule):
    """True when the candidate already came from a stall (3-tuple marker)."""
    return cand is not None and len(cand) == 3


def strategy_outcomes(alphabet, length, budget, rule, m=6):
    """Exact (E[best coverage], P(full coverage), E[sims used]) for a rule.

    Spend `length` sims on one run, then grow branches from the chosen
    branch state; each branch costs (length - depth) sims to reach the
    same depth, and as many whole branches as the remaining budget allows
    are grown (leftover sims are reported via sims used < budget).  The
    score is the best final coverage over the original run and all branch
    leaves.  Rule "random" averages uniformly over branch depths 0..L-1.
    """
    if budget < length:
        raise ValueError("budget must cover the first run")
    leaf_cache = {}

    def leaf_dist(start, suffix):
        key = (start, suffix)
        if key not in leaf_cache:
            leaf_cache[key] = coverage_distribution(alphabet, suffix, start)
        return leaf_cache[key]

    if rule == "random":
        joints = [
            (_joint_branch_final(alphabet, length, rule, fixed_depth=d),
             Fraction(1, length))
            for d in range(length)
        ]
    else:
        joints = [(_joint_branch_final(alphabet, length, rule), Fraction(1))]

    e_best = Fraction(0)
    p_full = Fraction(0)
    e_sims = Fraction(0)
    for joint, w in joints:
        for (depth, branch_mask, final_cov), prob in joint.items():
            suffix = length - depth
            branches = (budget - length) // suffix
            dist = _best_of_leaves(
                final_cov, leaf_dist(branch_mask, suffix), branches
            )
            e_best += prob * w * sum(c * p for c, p in dist.items())
            p_full += prob * w * dist.get(m, Fraction(0))
            e_sims += prob * w * (length + branches * suffix)
    return e_best, p_full, e_sims


def independent_outcomes(alphabet, length, budget, m=6):
    """Exact outcomes for budget//length independent runs (best of them)."""
    runs = budget // length
    dist = coverage_distribution(alphabet, length)
    counts = sorted(dist)
    cdf = {}
    acc = Fraction(0)
    for c in counts:
        acc += dist[c]
        cdf[c] = acc
    e_best = Fraction(0)
    prev = Fraction(0)
    for c in counts:
        p_le = cdf[c] ** runs
        e_best += c * (p_le - prev)
        prev = p_le
    p_full = 1 - cdf.get(m - 1, Fraction(0)) ** runs if m in dist else Fraction(0)
    return e_best, p_full, Fraction(runs * length)


def expected_best(dist):
    return sum(c * p for c, p in dist.items())


def tree_sims(depth, branch_depth_at, leaves):
    """Sims to obtain `leaves` runs of the given depth sharing a prefix.

    Independent runs cost leaves*depth.  Branching at depth s: pay the
    shared prefix once, then (depth - s) per leaf.
    """
    return branch_depth_at + leaves * (depth - branch_depth_at)


def per_run_credit(leaf_rewards):
    """Per-run advantage: each leaf's reward minus the mean over all runs.

    A shared prefix testbench appears in every run through it, so its
    total credit is the sum over those runs -- weighted by multiplicity.
    """
    mean = Fraction(sum(leaf_rewards), len(leaf_rewards))
    return [Fraction(r) - mean for r in leaf_rewards]


def tree_credit(groups):
    """Tree-normalised credit per group (subtree) of leaves.

    groups: list of leaf-reward lists, one per child subtree of a shared
    node.  Each subtree is credited with its own mean outcome minus the
    mean of subtree means -- every subtree counts once, however many runs
    pass through it.
    """
    means = [Fraction(sum(g), len(g)) for g in groups]
    grand = sum(means) / len(means)
    return [mu - grand for mu in means]


def credit_sign_flips(group_sizes):
    """Census over all binary leaf-reward assignments for a tree shape.

    Compares, for the first group, the sign of its per-run credit (sum of
    per-run advantages over its leaves) with the sign of its tree credit.
    Returns (total, flips, per_run_zero_tree_nonzero, tree_zero_per_run_nonzero).
    """
    n = sum(group_sizes)
    first = group_sizes[0]
    total = flips = prz = trz = 0
    for bits in product((0, 1), repeat=n):
        groups = []
        i = 0
        for size in group_sizes:
            groups.append(list(bits[i : i + size]))
            i += size
        per = sum(per_run_credit(list(bits))[:first])
        tree = tree_credit(groups)[0]
        total += 1
        sp = (per > 0) - (per < 0)
        st = (tree > 0) - (tree < 0)
        if sp * st < 0:
            flips += 1
        if sp == 0 and st != 0:
            prz += 1
        if st == 0 and sp != 0:
            trz += 1
    return total, flips, prz, trz


def estimator_bias(n1, n2, v1, v2):
    """Bias of the per-run pooled mean as an estimate of the tree mean.

    Two subtrees with true values v1, v2 and leaf counts n1, n2 (branching
    decides the counts).  Per-run pooling weights by leaf count; the tree
    mean weights subtrees equally.  Returns pooled - tree, exact.
    """
    pooled = (n1 * v1 + n2 * v2) / (n1 + n2)
    tree = (v1 + v2) / 2
    return pooled - tree


def stall_probability(alphabet, state):
    """P(next refinement does not increase coverage | state), exact."""
    total = _total_weight(alphabet)
    bad = sum(
        a[2]
        for a in alphabet
        if popcount(apply_action(state, a)) <= popcount(state)
    )
    return Fraction(bad, total)


def hole_probability(alphabet, length, bin_index):
    """P(bin_index is still uncovered after a full run), exact."""
    dist = final_distribution(alphabet, length)
    return sum(p for mask, p in dist.items() if not (mask >> bin_index) & 1)

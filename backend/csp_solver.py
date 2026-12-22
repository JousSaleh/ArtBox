"""csp_solver.py - ArtBox Technique 1: CSP with backtracking search (owner: Asayil, P3).

CSP formulation
  Variables : one per artwork (N variables)
  Domain    : the K groups {0, ..., K-1}
  C1        : each artwork gets exactly one group  -> true by construction (one value per variable)
  C2        : group size <= capacity                -> global counting constraint
  C3        : two artworks with similarity < threshold never share a group -> binary constraints

Search = backtracking. Improvements (each can be switched on/off for the comparison):
  mrv         : choose the artwork with the fewest legal groups left (ties: most conflicts)
  fc          : forward checking - after each assignment, if some unassigned artwork has no
                legal group left, backtrack immediately
  symmetry    : groups are interchangeable, so only ONE empty group is ever tried
  value_order : try the group whose current members are most similar to the artwork first
A time limit stops the search; a run that hits it is a failed run.
"""
import sys, time
import numpy as np

sys.setrecursionlimit(10000)


class _Timeout(Exception):
    pass


def csp_solve(S, K, capacity, threshold, seed=0, time_limit=60.0,
              mrv=True, fc=True, symmetry=True, value_order=True):
    """Backtracking CSP on a precomputed similarity matrix S (N x N).
    Returns a dict: assign (np.array or None), status ('solved' / 'no_solution' / 'timeout'),
    runtime (s), nodes (assignments tried), backtracks."""
    N = len(S)
    rng = np.random.RandomState(seed)
    order = rng.permutation(N)                    # the seed changes the order of ties between runs
    incompatible = [np.flatnonzero(S[i] < threshold) for i in range(N)]
    degree = np.array([len(x) for x in incompatible])

    assign = np.full(N, -1)
    size = np.zeros(K, dtype=int)                 # current group sizes (for C2)
    conf = np.zeros((N, K), dtype=int)            # conf[j, g] = members of g that conflict with j (C3)
    simsum = np.zeros((K, N))                     # simsum[g, j] = sum of similarity of j to members of g
    stats = {'nodes': 0, 'backtracks': 0}
    deadline = time.perf_counter() + time_limit

    def legal_matrix():
        # legal[j, g] is True when artwork j can still go into group g without breaking C2 or C3
        return (conf == 0) & (size < capacity)[None, :]

    def candidate_groups(i):
        legal = np.flatnonzero((conf[i] == 0) & (size < capacity))
        if symmetry:                              # keep all used groups + only the first empty one
            empty = legal[size[legal] == 0]
            legal = np.concatenate([legal[size[legal] > 0], empty[:1]])
        if value_order and len(legal) > 1:
            score = np.where(size[legal] > 0, simsum[legal, i] / np.maximum(size[legal], 1), threshold)
            legal = legal[np.argsort(-score, kind='stable')]
        return legal

    def select_variable(depth):
        if not mrv:
            return order[depth]                   # static order
        un = assign == -1
        n_legal = legal_matrix().sum(axis=1)
        key = np.where(un, n_legal * (N + 1) - degree, np.iinfo(np.int64).max)
        return int(order[np.argmin(key[order])])  # ties broken by the seeded order

    def place(i, g, sign):
        assign[i] = g if sign > 0 else -1
        size[g] += sign
        conf[incompatible[i], g] += sign
        simsum[g] += sign * S[i]

    def backtrack(depth):
        if depth == N:
            return True
        if time.perf_counter() > deadline:
            raise _Timeout
        i = select_variable(depth)
        for g in candidate_groups(i):
            stats['nodes'] += 1
            place(i, g, +1)
            ok = True
            if fc:                                # forward checking: any unassigned artwork left with no group?
                un = assign == -1
                if un.any() and (legal_matrix()[un].sum(axis=1) == 0).any():
                    ok = False
            if ok and backtrack(depth + 1):
                return True
            place(i, g, -1)
            stats['backtracks'] += 1
        return False

    t0 = time.perf_counter()
    try:
        found = backtrack(0)
        status = 'solved' if found else 'no_solution'
    except _Timeout:
        found, status = False, 'timeout'
    runtime = time.perf_counter() - t0
    return {'assign': assign.copy() if found else None, 'status': status, 'runtime': runtime, **stats}


def solve(df, K, capacity, threshold, seed=0, time_limit=60.0, **options):
    """Team contract: solve(df, K, capacity, threshold, seed, time_limit) -> (assignment or None, runtime)."""
    try:
        from .artbox_core import similarity_matrix
    except ImportError:
        from artbox_core import similarity_matrix
    r = csp_solve(similarity_matrix(df), K, capacity, threshold, seed, time_limit, **options)
    return r['assign'], r['runtime']
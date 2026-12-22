"""ga_solver.py - ArtBox Technique 2: Genetic Algorithm (owner: Roaa, P4).

Same problem as the CSP (Part 3), same contract, same shared metrics (artbox_core).

Chromosome : integer array of length N, cell i = group (0..K-1) of artwork i.   -> C1 holds by design
Fitness    : quality(a) - penalty * (C2 + C3)       (penalty = params.json 'ga_penalty_weight' = 1.0)
Operators  : tournament selection, uniform or one-point crossover,
             mutation (moves an artwork to a different group), elitism (best `elite` survive).
Mutation   : the rate per gene is moves_per_child / N, so a child changes about the same number of
             artworks at every N. (A fixed rate of 0.02 means 2 moves at N = 100 but 10 at N = 500.)
Restarts   : when the best fitness of the current population has not improved for `patience`
             generations, a new random population is started. The best grouping of all restarts is
             returned. `generations` counts all restarts together.
Stopping   : `generations` reached, or `time_limit` seconds (then status = 'timeout').

Speed: the fitness of the WHOLE population is computed with one matrix product per generation
(`population_fitness`). It is the same definition as artbox_core.quality / artbox_core.violations
(checked against them in the notebook unit test), only vectorised, because calling
artbox_core 100 times per generation at N = 500 would not fit in the 60 s limit.
"""
import time
import numpy as np

DEFAULTS = dict(pop_size=100, generations=3000, moves_per_child=1.0, patience=200, crossover='uniform',
                crossover_rate=0.9, tournament_k=3, elite=2, penalty=1.0)


def _prepare(S, threshold):
    """Zero-diagonal copies of the similarity matrix and of the 'forbidden pair' matrix (S < threshold)."""
    S0 = np.array(S, dtype=float)
    np.fill_diagonal(S0, 0.0)
    B = (np.asarray(S) < threshold).astype(float)
    np.fill_diagonal(B, 0.0)
    return S0, B


def population_fitness(pop, S0, B, K, capacity, penalty):
    """Fitness of every chromosome of `pop` (P x N). Returns fitness, quality, C2, C3 (each length P).
    pairs in a group = size*(size-1)/2 ; sum of similarities / pairs = artbox_core.quality
    C2 = sum over groups of max(0, size - capacity) ; C3 = pairs in a group with S < threshold."""
    P, N = pop.shape
    onehot = np.zeros((P, N, K))
    onehot[np.arange(P)[:, None], np.arange(N)[None, :], pop] = 1.0
    sizes = onehot.sum(axis=1)                                   # P x K
    M = onehot.transpose(1, 0, 2).reshape(N, P * K)              # N x (P*K)
    sim_sum = ((M * (S0 @ M)).sum(axis=0).reshape(P, K) / 2).sum(axis=1)
    c3 = ((M * (B @ M)).sum(axis=0).reshape(P, K) / 2).sum(axis=1)
    c2 = np.clip(sizes - capacity, 0, None).sum(axis=1)
    pairs = (sizes * (sizes - 1) / 2).sum(axis=1)
    quality = np.where(pairs > 0, sim_sum / np.maximum(pairs, 1), 0.0)
    return quality - penalty * (c2 + c3), quality, c2, c3


def ga_solve(S, K, capacity, threshold, seed=0, time_limit=60.0, **options):
    """Run the GA on a precomputed similarity matrix S (N x N).
    Returns a dict: assign, status ('returned' / 'timeout'), runtime (s), generations (reached),
    evaluations (fitness evaluations = 'nodes' in the results file), history (best fitness per
    generation over all restarts, index 0 = initial population), restarts, best_quality, best_C2, best_C3."""
    o = {**DEFAULTS, **options}
    N = len(S)
    rng = np.random.RandomState(seed)
    t0 = time.perf_counter()                                     # timer includes the preparation
    S0, B = _prepare(S, threshold)
    P, E = o['pop_size'], min(o['elite'], o['pop_size'] - 1)

    rate = min(1.0, o['moves_per_child'] / N)                    # mutation rate per gene, scaled with N

    def evaluate(pop):
        return population_fitness(pop, S0, B, K, capacity, o['penalty'])

    pop = rng.randint(0, K, size=(P, N))
    fit, qua, c2, c3 = evaluate(pop)
    evals = P
    history = [float(fit.max())]
    gen, status, restarts = 0, 'returned', 0
    local_best, stale = history[0], 0                            # best of the current population, generations without progress

    def champion():
        b = int(np.argmax(fit))
        return float(fit[b]), pop[b].copy(), float(qua[b]), int(c2[b]), int(c3[b])
    best = champion()                                            # best grouping over all restarts
    cols = np.arange(N)[None, :]

    while gen < o['generations']:
        if time.perf_counter() - t0 > time_limit:
            status = 'timeout'
            break
        if o['patience'] and stale >= o['patience']:             # stuck: start again from a random population
            pop = rng.randint(0, K, size=(P, N))
            fit, qua, c2, c3 = evaluate(pop)
            evals += P; restarts += 1
            local_best, stale = float(fit.max()), 0
        order = np.argsort(-fit, kind='stable')
        elite_pop = pop[order[:E]]
        elite_fit, elite_qua, elite_c2, elite_c3 = fit[order[:E]], qua[order[:E]], c2[order[:E]], c3[order[:E]]

        n_child = P - E
        # --- selection: tournament (k random individuals, the fittest wins)
        cand = rng.randint(0, P, size=(2 * n_child, o['tournament_k']))
        winners = cand[np.arange(2 * n_child), np.argmax(fit[cand], axis=1)]
        p1, p2 = pop[winners[:n_child]], pop[winners[n_child:]]
        # --- crossover (with probability crossover_rate, otherwise the child is a copy of parent 1)
        if o['crossover'] == 'uniform':
            take1 = rng.rand(n_child, N) < 0.5
        else:                                                    # one-point
            take1 = cols < rng.randint(1, N, size=(n_child, 1))
        take1 |= (rng.rand(n_child, 1) >= o['crossover_rate'])
        child = np.where(take1, p1, p2)
        # --- mutation: each gene moves its artwork to a DIFFERENT group with probability rate
        mut = rng.rand(n_child, N) < rate
        child = np.where(mut, (child + rng.randint(1, K, size=(n_child, N))) % K, child) if K > 1 else child

        cfit, cqua, cc2, cc3 = evaluate(child)
        evals += n_child
        pop = np.vstack([elite_pop, child])
        fit = np.concatenate([elite_fit, cfit]); qua = np.concatenate([elite_qua, cqua])
        c2 = np.concatenate([elite_c2, cc2]);    c3 = np.concatenate([elite_c3, cc3])
        gen += 1
        top = float(fit.max())
        if top > local_best + 1e-12:
            local_best, stale = top, 0
        else:
            stale += 1
        if top > best[0]:
            best = champion()
        history.append(best[0])

    return {'assign': best[1], 'status': status, 'runtime': time.perf_counter() - t0,
            'generations': gen, 'evaluations': evals, 'history': np.array(history),
            'restarts': restarts, 'best_quality': best[2], 'best_C2': best[3], 'best_C3': best[4]}


def solve(df, K, capacity, threshold, seed=0, time_limit=60.0, **options):
    """Team contract (same as csp_solver.solve): -> (assignment, runtime).
    The GA always returns its best grouping, even if it still has violations."""
    try:
        from .artbox_core import similarity_matrix
    except ImportError:
        from artbox_core import similarity_matrix
    r = ga_solve(similarity_matrix(df), K, capacity, threshold, seed, time_limit, **options)
    solve.last = r                                               # generations, history, ... of the last call
    return r['assign'], r['runtime']
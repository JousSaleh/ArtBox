"""artbox_core.py - shared module for ArtBox (owner: Asayil, P3).

Used by BOTH solvers (CSP and GA) and by the evaluation, so the comparison is fair:
same similarity, same constraint checks, same quality measure, same parameters.

Assignment format (the solver contract): a list / numpy array `assign` of length N,
where assign[i] = group number (0 .. K-1) of artwork i (row i of the subset DataFrame).
"""
import math
import numpy as np
import pandas as pd

FEATURES = ['medium', 'theme', 'color', 'style']
VALUES = {
    'medium': ['Oil', 'Acrylic', 'Watercolor', 'Pastel'],
    'theme':  ['Heritage', 'Nature', 'People', 'Architecture', 'Daily Life'],
    'color':  ['Warm', 'Cool', 'Neutral'],
    'style':  ['Realism', 'Abstract', 'Impressionism', 'Expressionism'],
}


# ---------------------------------------------------------------- data
def load_features(path):
    """Read features.csv or a subset_N*.csv and check the contract (columns + spelling)."""
    df = pd.read_csv(path, dtype={'id': str})
    missing = [c for c in ['id', 'image_file'] + FEATURES if c not in df.columns]
    assert not missing, f'missing columns: {missing}'
    for f in FEATURES:
        bad = set(df[f].dropna()) - set(VALUES[f])
        assert not bad, f'bad spelling in {f}: {bad}'
    assert df[FEATURES].notna().all().all(), 'empty feature values'
    return df.reset_index(drop=True)


def encode(df):
    """DataFrame -> integer matrix N x 4 (one code per characteristic)."""
    return np.stack([df[f].map({v: k for k, v in enumerate(VALUES[f])}).to_numpy()
                     for f in FEATURES], axis=1).astype(np.int8)


# ---------------------------------------------------------------- similarity
def similarity(a, b):
    """similarity(a, b) = number of shared characteristics / 4  ->  0, 0.25, 0.5, 0.75, 1.
    a and b are rows (dict / Series) with the 4 feature columns."""
    return sum(a[f] == b[f] for f in FEATURES) / len(FEATURES)


def similarity_matrix(df):
    """N x N matrix of pairwise similarities (computed once, reused by both solvers)."""
    X = encode(df)
    return (X[:, None, :] == X[None, :, :]).mean(axis=2)


# ---------------------------------------------------------------- parameters
def default_params(N, K=4, cap_factor=1.2, threshold=0.5):
    """Team contract: capacity = ceil(1.2 * N / K). K * capacity must be >= N."""
    capacity = math.ceil(cap_factor * N / K)
    assert K * capacity >= N, 'K * capacity < N: no solution can exist'
    return {'K': K, 'capacity': capacity, 'threshold': threshold}


# ---------------------------------------------------------------- constraints + quality
def check_c1(assign, N, K):
    """C1: every artwork has exactly one group in 0..K-1 (true by design in both solvers)."""
    a = np.asarray(assign)
    return a.shape == (N,) and bool(np.all((a >= 0) & (a < K)))


def violations(assign, S, capacity, threshold):
    """Count constraint violations of an assignment.
    C2 = number of artworks above capacity, summed over groups (a group of capacity+3 counts 3).
    C3 = number of PAIRS in the same group whose similarity is below the threshold."""
    a = np.asarray(assign)
    sizes = np.bincount(a)
    c2 = int(np.clip(sizes - capacity, 0, None).sum())
    same = a[:, None] == a[None, :]
    bad = same & (S < threshold)
    c3 = int(np.triu(bad, k=1).sum())
    return {'C2': c2, 'C3': c3, 'total': c2 + c3}


def quality(assign, S):
    """Grouping quality = average similarity over ALL pairs of artworks that share a group.
    (Groups of size 1 have no pairs and add nothing.)"""
    a = np.asarray(assign)
    same = np.triu(a[:, None] == a[None, :], k=1)
    n_pairs = same.sum()
    return float(S[same].sum() / n_pairs) if n_pairs else 0.0


def evaluate(assign, S, K, capacity, threshold):
    """All metrics for one returned grouping. assign=None means the solver returned nothing."""
    if assign is None:
        return {'returned': False, 'quality': np.nan, 'C2': np.nan, 'C3': np.nan,
                'violations': np.nan, 'valid': False}
    v = violations(assign, S, capacity, threshold)
    ok_c1 = check_c1(assign, len(S), K)
    return {'returned': True, 'quality': quality(assign, S), 'C2': v['C2'], 'C3': v['C3'],
            'violations': v['total'], 'valid': ok_c1 and v['total'] == 0}


def group_table(df, assign):
    """Readable summary: size and most common value of each characteristic per group."""
    d = df.assign(group=np.asarray(assign))
    rows = []
    for g, part in d.groupby('group'):
        row = {'group': g, 'size': len(part)}
        for f in FEATURES:
            top = part[f].value_counts()
            row[f] = f'{top.index[0]} ({top.iloc[0]}/{len(part)})'
        rows.append(row)
    return pd.DataFrame(rows).set_index('group')
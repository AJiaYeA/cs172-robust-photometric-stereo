"""Light-subset designs for stage 6: nested permutations, R, and K=12 groups."""

import numpy as np


def make_permutations(trials=10, lights=96, seed=172):
    rng = np.random.default_rng(seed)
    return [rng.permutation(np.arange(1, lights + 1)).astype(np.int64)
            for _ in range(trials)]


def sample_key(trial, lights, q):
    return f"t{trial:02d}_K{lights}_q{q:.2f}"


def make_random_retain(permutations, sizes, q_values, seed=1720, lights=96):
    """Draw R once per trial, K and q; save the retained original light ids."""
    rng = np.random.default_rng(seed)
    samples = []
    for trial, permutation in enumerate(permutations, start=1):
        for K in (lights, *sizes):
            current = permutation[:K]
            for q in q_values:
                trim = int(np.floor(q * K))
                count = K - 2 * trim
                chosen = np.sort(current[rng.choice(K, size=count, replace=False)])
                samples.append({
                    "trial": trial,
                    "K": int(K),
                    "q": float(q),
                    "count": int(count),
                    "key": sample_key(trial, K, q),
                    "lights": [int(value) for value in chosen],
                })
    return samples


def nearest_ids(directions, start, count=12):
    """Start plus the directions with the smallest angle to the start."""
    start_index = int(start) - 1
    cosine = directions @ directions[start_index]
    order = np.argsort(-cosine, kind="stable")
    chosen = [int(start)]
    for index in order:
        light_id = int(index) + 1
        if light_id not in chosen:
            chosen.append(light_id)
        if len(chosen) == count:
            break
    return chosen


def dispersed_ids(directions, start, count=12):
    """Start plus greedy farthest-point sampling by minimum angular distance."""
    selected = [int(start) - 1]
    while len(selected) < count:
        similarity = directions @ directions[selected].T
        worst = similarity.max(axis=1)
        worst[selected] = np.inf
        order = np.lexsort((np.arange(len(directions)), worst))
        selected.append(int(order[0]))
    return [int(index) + 1 for index in selected]


def k12_groups(directions, permutation):
    start = int(permutation[0])
    return {
        "concentrated": nearest_ids(directions, start),
        "random": [int(value) for value in permutation[:12]],
        "dispersed": dispersed_ids(directions, start),
    }


def geometry(directions, ids):
    """Two-norm light-matrix geometry and pairwise angular separation."""
    L = directions[np.asarray(ids, dtype=np.int64) - 1]
    singular = np.linalg.svd(L, compute_uv=False)
    minimum = float(singular[-1])
    condition = float(singular[0] / singular[-1]) if singular[-1] > 0 else np.inf
    cosine = np.clip(L @ L.T, -1.0, 1.0)
    np.fill_diagonal(cosine, -1.0)
    maximum_cosine = float(cosine.max())
    minimum_angle = float(np.degrees(np.arccos(maximum_cosine)))
    upper = np.triu_indices(len(ids), 1)
    mean_angle = float(np.degrees(np.arccos(cosine[upper])).mean())
    return {
        "min_singular": minimum,
        "condition": condition,
        "min_pair_angle_deg": minimum_angle,
        "mean_pair_angle_deg": mean_angle,
    }

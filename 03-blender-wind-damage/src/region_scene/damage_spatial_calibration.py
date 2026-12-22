"""Compare spatial damage assignments with xBD distance-band agreement."""
from collections import Counter
from math import inf

import numpy as np


# Mean within-image excess over shuffling, xBD hurricane train, 570 images.
XBD_BANDS = ((0, 25, .1755), (25, 50, .0981), (50, 100, .0481),
             (100, 150, .0192), (150, 250, -.0093))


def _feasible_targets(targets, totals, all_pairs, all_matches):
    """Keep the distance trend when fixed grade counts bound total agreement."""
    covered = int(totals.sum())
    minimum = max(0, all_matches - (all_pairs - covered))
    maximum = min(covered, all_matches)
    requested = float(targets @ totals)
    feasible = min(max(requested, minimum), maximum)
    if abs(requested - feasible) < 1e-9:
        return targets

    # Move the curve by a common offset, accounting for the rate limits at 0 and 1.
    lower, upper = -1., 1.
    for _ in range(32):
        offset = (lower + upper) / 2
        adjusted = np.clip(targets + offset, 0, 1)
        if adjusted @ totals < feasible:
            lower = offset
        else:
            upper = offset
    return np.clip(targets + (lower + upper) / 2, 0, 1)


def _distance_bands(centers):
    count = len(centers)
    stops = np.asarray([upper for _, upper, _ in XBD_BANDS])
    centers = np.asarray(centers, dtype=float)
    distances = np.empty((count, count), dtype=np.uint8)
    for start in range(0, count, 128):
        end = min(count, start + 128)
        offsets = centers[start:end, None, :] - centers[None, :, :]
        lengths_squared = np.einsum('ijk,ijk->ij', offsets, offsets)
        distances[start:end] = np.searchsorted(stops**2, lengths_squared, side='right')
    np.fill_diagonal(distances, len(stops))
    return distances


def select_xbd_perlin_field(centers, candidates, report=None):
    """Choose a whole field by its distance fit, keeping its threshold grades intact."""
    count = len(centers)
    if count < 2 or not any(len(set(grades)) > 1 for grades in candidates):
        if report is not None:
            report.update(status='insufficient_grade_variation', bands=[])
        return 0

    distances = _distance_bands(centers)
    band_count = len(XBD_BANDS)
    totals = np.bincount(distances.ravel(), minlength=band_count + 1)[:band_count] // 2
    if not totals.any():
        if report is not None:
            report.update(status='no_pairs_in_distance_bands', bands=[])
        return 0

    all_pairs = count * (count - 1) // 2
    excess = np.array([value for _, _, value in XBD_BANDS])
    weights = 1 / (np.maximum(totals, 1) * (totals + 32))
    results = []
    for candidate in candidates:
        labels = np.asarray(candidate, dtype=np.uint8)
        matches = np.zeros(band_count, dtype=np.int64)
        for start in range(0, count, 128):
            portion = labels[start:start + 128, None] == labels[None, :]
            matches += np.bincount(distances[start:start + 128][portion], minlength=band_count + 1)[:band_count]
        matches //= 2
        sizes = np.bincount(labels, minlength=4).astype(np.int64)
        all_matches = int((sizes * (sizes - 1)).sum() // 2)
        baseline = all_matches / all_pairs
        target = np.clip(baseline + excess, 0, 1)
        feasible = _feasible_targets(target, totals, all_pairs, all_matches)
        error = float(np.sum(weights * (matches - feasible * totals)**2)) if all_matches < all_pairs else inf
        results.append((error, baseline, target, feasible, matches))

    chosen = min(range(len(results)), key=lambda index: results[index][0])
    if report is not None:
        _, baseline, targets, feasible, matches = results[chosen]
        report.update(status='threshold_fitted', grade_assignment_swaps=0, candidate_field_count=len(results),
                      shuffled_expectation_pct=round(100 * baseline, 4),
                      bands=[dict(min_m=low, max_m_exclusive=high, pair_count=int(pairs),
                                  target_excess_pp=round(100 * wanted, 2),
                                  target_pct=round(100 * float(target), 4),
                                  feasible_target_pct=round(100 * float(fitted_target), 4),
                                  initial_perlin_pct=round(100 * int(before) / int(pairs), 4),
                                  fitted_pct=round(100 * int(after) / int(pairs), 4))
                             for (low, high, wanted), pairs, target, fitted_target, before, after
                             in zip(XBD_BANDS, totals, targets, feasible, results[0][4], matches) if pairs])
    return chosen


def fit_xbd_agreement(ranked_centers, initial_grades, seed, report=None):
    """Return assignment indices. Swaps preserve every original grade count."""
    count = len(initial_grades)
    assignments = np.arange(count)
    grades = np.asarray(initial_grades, dtype=np.intp).copy()
    histogram = Counter(initial_grades)
    if count < 2 or len(histogram) < 2:
        if report is not None:
            report.update(status='insufficient_grade_variation', bands=[])
        return assignments

    band_count = len(XBD_BANDS)
    band_ids = np.arange(band_count)
    distances = _distance_bands(ranked_centers)
    totals = np.bincount(distances.ravel(), minlength=band_count + 1)[:band_count] // 2
    if not totals.any():
        if report is not None:
            report.update(status='no_pairs_in_distance_bands', bands=[])
        return assignments

    # A row stores the number of neighbors of each grade in each distance band.
    neighbors = np.zeros((count, 4, band_count + 1), dtype=np.int32)
    rows = np.arange(count)
    for index in rows:
        np.add.at(neighbors[index], (grades, distances[index]), 1)
    same = neighbors[rows, grades, :band_count].sum(axis=0) // 2
    initial_same = same.copy()
    all_matches = sum(n * (n - 1) // 2 for n in histogram.values())
    all_pairs = count * (count - 1) // 2
    baseline = all_matches / all_pairs
    targets = np.clip(baseline + np.asarray([excess for _, _, excess in XBD_BANDS]), 0, 1)
    fit_targets = _feasible_targets(targets, totals, all_pairs, all_matches)
    desired = fit_targets * totals
    # Reduce the influence of sparse bands whose measured rates move in large steps.
    weights = 1 / (np.maximum(totals, 1) * (totals + 32))
    error = float(np.sum(weights * (same - desired)**2))
    rng = np.random.default_rng(seed)
    swaps = 0
    stalled = 0
    while swaps < min(count, 160) and stalled < 3:
        left, right = rng.integers(count, size=(2, min(2048, max(96, count * 12))))
        different = grades[left] != grades[right]
        left, right = left[different], right[different]
        if not len(left):
            stalled += 1
            continue
        gleft, gright = grades[left], grades[right]
        delta = (neighbors[left, gright, :band_count] - neighbors[left, gleft, :band_count]
                 + neighbors[right, gleft, :band_count] - neighbors[right, gright, :band_count])
        # A swapped pair stays unequal, so remove the two apparent new matches.
        delta -= 2 * (distances[left, right, None] == band_ids)
        errors = np.sum(weights * (same + delta - desired)**2, axis=1)
        best = int(errors.argmin())
        if errors[best] >= error - 1e-12:
            stalled += 1
            continue
        a, b = left[best], right[best]
        ga, gb = grades[a], grades[b]
        for index, old, new in ((a, ga, gb), (b, gb, ga)):
            neighbors[rows, old, distances[index]] -= 1
            neighbors[rows, new, distances[index]] += 1
        grades[a], grades[b] = gb, ga
        assignments[a], assignments[b] = assignments[b], assignments[a]
        same += delta[best]
        error = float(errors[best])
        swaps += 1
        stalled = 0

    if report is not None:
        report.update(
            status='fitted', grade_assignment_swaps=swaps,
            shuffled_expectation_pct=round(100 * baseline, 4),
            bands=[
                dict(min_m=low, max_m_exclusive=high, pair_count=int(pairs),
                     target_excess_pp=round(100 * excess, 2), target_pct=round(100 * float(target), 4),
                     feasible_target_pct=round(100 * float(fit_target), 4),
                     initial_perlin_pct=round(100 * int(before) / int(pairs), 4),
                     fitted_pct=round(100 * int(after) / int(pairs), 4))
                for (low, high, excess), pairs, target, fit_target, before, after
                in zip(XBD_BANDS, totals, targets, fit_targets, initial_same, same) if pairs
            ],
        )
    return assignments

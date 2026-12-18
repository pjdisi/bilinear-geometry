"""Dual probe answer sets for held-out mixed relation sequences."""

import numpy as np
import torch

from .objectives import training_words
from .paths import compose_targets


def continuous_probabilities(logits, words):
    """Multiply transition matrices in word order. Self returns remain valid."""
    primitive = logits.double().softmax(-1)
    n = logits.shape[-1]
    cache = {(): torch.eye(n, device=logits.device, dtype=torch.float64).expand(len(logits), n, n)}
    for word in words:
        for length in range(1, len(word) + 1):
            prefix = word[:length]
            if prefix not in cache:
                cache[prefix] = cache[prefix[:-1]] @ primitive[:, prefix[-1]]
    result = torch.stack([cache[w] for w in words])
    if not torch.isfinite(result).all() or (result < -1e-12).any() or (result > 1 + 1e-12).any():
        raise FloatingPointError("Invalid continuous composition probabilities")
    return result.clamp(0., 1.)


def _stratum_weights(mask, clusters):
    """Give equal weight to supported words, then graphs, then query rows."""
    weights = np.zeros(mask.shape, dtype=np.float64)
    supported_words = [w for w in range(mask.shape[0]) if mask[w].any()]
    for word in supported_words:
        supported_graphs = [indexes for indexes in clusters if mask[word, indexes].any()]
        for indexes in supported_graphs:
            active = mask[word, indexes]
            weight = 1. / (len(supported_words) * len(supported_graphs) * int(active.sum()))
            weights[word, indexes] = active * weight
    return weights


def _fit_probability_threshold(scores, target, clusters):
    """Find one cutoff maximizing balanced exact recovery of answer sets.

    A row is correct for every threshold in (max_negative, min_positive].
    Sweep the endpoints of these intervals, weighted equally across supported
    empty and nonempty strata. The highest threshold wins ties.
    """
    nonempty = target.any(-1)
    strata = [_stratum_weights(mask, clusters) for mask in (nonempty, ~nonempty) if mask.any()]
    weights = sum(strata) / len(strata)
    lower = np.where(~target, scores, -np.inf).max(-1)
    upper = np.where(target, scores, np.inf).min(-1)
    # A threshold just above one allows the decoder to predict all empty sets.
    sentinel = np.nextafter(1., np.inf)
    candidates = np.unique(np.concatenate(([0., sentinel], upper[np.isfinite(upper)])))
    possible = (lower < upper) & (weights > 0)
    starts = np.searchsorted(candidates, lower[possible], side="right")
    stops = np.searchsorted(candidates, upper[possible], side="right")
    changes = np.zeros(len(candidates) + 1, dtype=np.float64)
    np.add.at(changes, starts, weights[possible])
    np.add.at(changes, stops, -weights[possible])
    objective = np.cumsum(changes[:-1])
    selected = int(np.flatnonzero(objective >= objective.max() - 1e-12)[-1])
    return float(candidates[selected])


def calibrate(logits, gold, clusters, inverse_pairs):
    """Only supervised words contribute validation answer labels."""
    trained, _ = training_words(gold.shape[1], inverse_pairs)
    scores = continuous_probabilities(logits, trained).numpy()
    targets = torch.stack([compose_targets(gold, word) for word in trained]).numpy()
    return dict(fit_split="validation", words=[list(word) for word in trained],
                threshold=_fit_probability_threshold(scores, targets, clusters))


def _nonempty_accuracy(predicted, target, clusters):
    """Within a word, average exact set recovery over supported graphs."""
    exact = (predicted == target).all(-1).numpy()
    nonempty = target.any(-1).numpy()
    rates = [exact[idx][nonempty[idx]].mean() for idx in clusters if nonempty[idx].any()]
    return float(np.mean(rates)) if rates else None


def evaluate(logits, gold, clusters, inverse_pairs, calibration):
    """Use one frozen cutoff on final probabilities at all three hop lengths."""
    trained, vocabulary = training_words(gold.shape[1], inverse_pairs)
    if (calibration.get("fit_split") != "validation"
            or calibration.get("words") != [list(word) for word in trained]
            or not np.isfinite(calibration["threshold"])):
        raise ValueError("Expected a frozen cutoff for the supervised validation words")
    heldout = tuple(w for w in vocabulary if len(set(w)) > 1 and w not in trained)
    predictions = continuous_probabilities(logits, heldout) >= calibration["threshold"]
    groups = {}
    for hop in (2, 3, 4):
        rates = [_nonempty_accuracy(pred, compose_targets(gold, word), clusters)
                 for word, pred in zip(heldout, predictions) if len(word) == hop]
        supported = [value for value in rates if value is not None]
        groups[f"heldout_mixed_hop{hop}"] = dict(
            destination_set_exact_nonempty=float(np.mean(supported)) if supported else None,
            n_words=len(rates), n_supported_words=len(supported))
    return groups

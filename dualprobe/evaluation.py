"""Fit the graph and composition decoders on validation, then freeze them."""

import numpy as np
import torch

from . import composition
from .objectives import primitive_logits, signed_prototypes


def _predictions(model, features, dataset, kind):
    """Keep the original projection batches of 100, including at evaluation."""
    examples = dataset.examples
    if not examples or len(features) != len(examples) or features.ndim != 3:
        raise ValueError("Expected one [entities, width] feature matrix per description")
    gold = torch.stack([row["adjacency"] for row in examples]).cpu()
    n = features.shape[1]
    if (gold.dtype != torch.bool or gold.shape != (len(features), 2 * len(dataset.inverse_pairs), n, n)
            or gold.diagonal(dim1=-2, dim2=-1).any()):
        raise ValueError("Expected Boolean relation matrices without self edges")
    groups = {}
    for i, row in enumerate(examples):
        graph_id = row["graph_id"]
        if not isinstance(graph_id, str) or not graph_id:
            raise ValueError("Expected one graph identifier per description")
        groups.setdefault(graph_id, []).append(i)
    clusters = [np.asarray(indexes) for indexes in groups.values()]

    model.eval()
    batches = features.split(100)
    if kind == "polar":
        prototypes = signed_prototypes(gold.shape[1], dataset.inverse_pairs,
                                       device=features.device, dtype=features.dtype)
        scores = torch.cat([torch.einsum("bkij,rk->brij", model.relation_scores(x), prototypes)
                            for x in batches]).cpu()
        distance = torch.cat([model.distances(x) for x in batches]).cpu()
        if not torch.isfinite(distance).all():
            raise ValueError("Nonfinite Polar distances")
    elif kind in ("qk_cosine", "shared_raw"):
        # Compute raw logits in one batch after concatenating the projections.
        z = torch.cat([model.project(x) for x in batches])
        scores = primitive_logits(model, z).cpu()
        distance = None
    else:
        raise ValueError(f"Unknown probe {kind}")
    if scores.shape != gold.shape or not torch.isfinite(scores).all():
        raise ValueError("Expected finite scores aligned with the gold relations")
    return scores, distance, gold, list(groups), clusters


def _fit_binary_threshold(scores, gold, scope, gate=None):
    """Maximize balanced accuracy, choosing the highest cutoff on ties."""
    positive = int((gold & scope).sum())
    negative = int((~gold & scope).sum())
    # A rejected pair stays negative and still counts in the denominators.
    active = scope if gate is None else gate & scope
    values, order = scores[active].double().sort(descending=True)
    if not len(values):
        return 0.
    labels = gold[active][order]
    tp = labels.long().cumsum(0).double()
    fp = (~labels).long().cumsum(0).double()
    n_classes = (positive > 0) + (negative > 0)
    ba = ((tp / positive if positive else torch.zeros_like(tp)) +
          ((negative - fp) / negative if negative else torch.zeros_like(fp))) / n_classes
    ends = torch.cat((values[:-1] != values[1:], torch.ones(1, dtype=torch.bool)))
    indexes = ends.nonzero().flatten()
    best = int(indexes[ba[indexes].argmax()])
    if float(negative > 0) / n_classes >= float(ba[best]):
        return float(values[0]) + max(1e-12, abs(float(values[0])) * 1e-7)
    return float(values[best])


@torch.inference_mode()
def calibrate(model, features, dataset, kind):
    """Pass the validation split only. Reuse this record unchanged on all tests."""
    if dataset.split != "validation":
        raise ValueError("Calibration requires the validation split")
    scores, distance, gold, ids, clusters = _predictions(model, features, dataset, kind)
    scope = ~torch.eye(gold.shape[-1], dtype=torch.bool)[None].expand(len(gold), -1, -1)
    result = dict(kind=kind, fit_split="validation", source_graph_ids=ids,
                  inverse_pairs=[list(pair) for pair in dataset.inverse_pairs])
    gate = None
    if kind == "polar":
        cutoff = _fit_binary_threshold(-distance, gold.any(1), scope)
        result["negative_distance_threshold"] = cutoff
        gate = -distance >= cutoff
    result["thresholds"] = [_fit_binary_threshold(scores[:, r], gold[:, r], scope, gate)
                            for r in range(gold.shape[1])]
    if kind == "qk_cosine":
        result["composition"] = composition.calibrate(scores, gold, clusters, dataset.inverse_pairs)
    return result


@torch.inference_mode()
def evaluate(model, features, dataset, kind, calibration):
    """Return rates in [0, 1]. Each graph has equal weight in exact match."""
    if (calibration.get("fit_split") != "validation" or calibration.get("kind") != kind
            or calibration.get("inverse_pairs") != [list(pair) for pair in dataset.inverse_pairs]):
        raise ValueError("Expected matching, frozen validation thresholds")
    scores, distance, gold, ids, clusters = _predictions(model, features, dataset, kind)
    # The Polar decoder compares at native precision. Raw logits use float64
    # to retain the all-negative cutoff just above the largest validation score.
    if kind != "polar":
        scores = scores.double()
    levels = scores.new_tensor(calibration["thresholds"])
    if levels.shape != (scores.shape[1],) or not torch.isfinite(levels).all():
        raise ValueError("Expected one finite threshold per relation")
    decoded = scores >= levels[None, :, None, None]
    if kind == "polar":
        cutoff = calibration["negative_distance_threshold"]
        if not np.isfinite(cutoff):
            raise ValueError("Expected a finite distance threshold")
        decoded &= (-distance >= cutoff)[:, None]
    decoded &= ~torch.eye(gold.shape[-1], dtype=torch.bool)

    exact = (decoded == gold).all(dim=(1, 2, 3)).numpy()
    # Micro F1 pools all directed nonself relation memberships.
    tp = int((decoded & gold).sum())
    fp = int((decoded & ~gold).sum())
    fn = int((~decoded & gold).sum())
    denominator = 2 * tp + fp + fn
    result = dict(typed_graph_exact=float(np.mean([exact[idx].mean() for idx in clusters])),
                  edge_f1=2 * tp / denominator if denominator else None,
                  n_examples=len(gold), n_graphs=len(ids))
    if kind == "qk_cosine":
        result["composition"] = composition.evaluate(
            scores, gold, clusters, dataset.inverse_pairs, calibration["composition"])
    return result

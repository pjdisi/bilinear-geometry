"""Supervision for the two main probes and the Social Bilinear control."""
from itertools import product
import math

import torch
from torch.nn import functional as F

from .paths import compose_log_probabilities
from .probes import QKCosine, PolarProbe, SharedBilinear


def signed_prototypes(n_relations, inverse_pairs, *, device=None, dtype=torch.float32):
    pairs = tuple(tuple(pair) for pair in inverse_pairs)
    flattened = [r for pair in pairs for r in pair]
    if any(len(pair) != 2 for pair in pairs) or sorted(flattened) != list(range(n_relations)):
        raise ValueError("Converse pairs must partition all relation channels")
    vectors = torch.zeros(n_relations, len(pairs), device=device, dtype=dtype)
    for axis, (forward, converse) in enumerate(pairs):
        vectors[forward, axis], vectors[converse, axis] = 1., -1.
    return vectors


def training_words(n_relations, inverse_pairs):
    """The 20 supervised sequences and full vocabulary for four channels."""
    signed_prototypes(n_relations, inverse_pairs)
    pure = tuple((relation,) * length for relation in range(n_relations) for length in range(1, 5))
    returns = tuple(word for a, b in inverse_pairs for word in ((a, b), (b, a)))
    evaluation = tuple(word for length in range(1, 5) for word in product(range(n_relations), repeat=length))
    return pure + returns, evaluation


def word_ce_loss(logits, gold):
    """Uniform-positive destination CE, valid rows, then equal word weighting.

    A singleton gold set is exactly ordinary softmax cross-entropy. For
    branching, every gold destination contributes; minimizing log total gold
    mass instead would permit assigning all mass to just one valid branch.
    Unsupported words are excluded, not assigned perfect accuracy/zero loss.
    """
    if logits.ndim != 4 or logits.shape != gold.shape or gold.dtype != torch.bool:
        raise ValueError("Expected matching [word,batch,source,destination] tensors")
    counts = gold.sum(-1)
    valid = counts > 0
    per_row = -(F.log_softmax(logits, dim=-1) * gold).sum(-1) / counts.clamp_min(1)
    per_word = (per_row * valid).sum((1, 2)) / valid.sum((1, 2)).clamp_min(1)
    supported = valid.any((1, 2))
    if not supported.any():
        raise ValueError("No valid supervised word/source query")
    return per_word[supported].mean()


def score_words(model, z, words):
    """Return [word, batch, source, destination] scores."""
    if isinstance(model, QKCosine):
        logp = F.log_softmax(model.onehop_logits_projected(z), dim=-1)
        return compose_log_probabilities(logp, words)
    if not isinstance(model, SharedBilinear) or not words:
        raise ValueError("Expected a Dual or Bilinear probe and nonempty words")

    # The Bilinear control composes latent operators, with identity padding.
    width = max(map(len, words))
    indices = torch.tensor([list(w) + [model.n_relations] * (width - len(w))
                            for w in words], device=z.device)
    identity = torch.eye(model.rank, dtype=z.dtype, device=z.device)[None]
    selected = torch.cat((model.relation_matrices, identity))[indices]
    operators = selected[:, 0]
    for step in range(1, width):
        operators = operators @ selected[:, step]
    return (z[None] @ operators[:, None]) @ z.transpose(-1, -2)[None] / model.temperature


def primitive_logits(model, z):
    """Return raw [batch, relation, source, destination] one-hop scores.

    In particular, the path probes' ``score_projected`` output is a log
    destination probability and must not be used as a binary logit here.
    """
    if isinstance(model, QKCosine):
        return model.onehop_logits_projected(z)
    if isinstance(model, SharedBilinear):
        model._check_projected(z)
        return torch.einsum("bni,rij,bmj->brnm", z, model.relation_matrices, z) / model.temperature
    raise TypeError("Expected a shared bilinear or Q/K cosine probe")


def _primitive_terms(logits, adjacency):
    if (not torch.is_tensor(logits) or not logits.is_floating_point()
            or logits.ndim != 4 or min(logits.shape) < 1
            or logits.shape[-1] != logits.shape[-2] or logits.shape[-1] < 2
            or not torch.is_tensor(adjacency) or adjacency.shape != logits.shape
            or adjacency.dtype != torch.bool or adjacency.device != logits.device):
        raise ValueError("Expected matching floating logits and Boolean adjacency [batch,relation,N,N], N>=2")
    nonself = ~torch.eye(logits.shape[-1], dtype=torch.bool, device=logits.device)
    positive = adjacency & nonself
    negative = ~adjacency & nonself
    # masked_fill also prevents irrelevant diagonal infinities from entering
    # the reductions. Only nonself scores belong to the primitive objective.
    positive_losses = F.softplus(-logits).masked_fill(~positive, 0.)
    negative_losses = F.softplus(logits).masked_fill(~negative, 0.)
    return positive_losses, negative_losses, positive, negative


def _primitive_mean(positive_sums, negative_sums, positive_counts, negative_counts):
    positive_mean = positive_sums / positive_counts.clamp_min(1)
    negative_mean = negative_sums / negative_counts.clamp_min(1)
    strata = (positive_counts > 0).to(positive_sums.dtype) + (negative_counts > 0).to(positive_sums.dtype)
    supported = strata > 0
    if not supported.any():
        raise ValueError("No supervised nonself primitive pairs")
    per_relation = (positive_mean + negative_mean) / strata.clamp_min(1)
    return per_relation[supported].mean()


def primitive_bce_loss(logits, adjacency):
    """Relation-macro, positive/negative-balanced BCE including empty rows."""
    positive_loss, negative_loss, positive, negative = _primitive_terms(logits, adjacency)
    axes = (0, 2, 3)
    return _primitive_mean(positive_loss.sum(axes), negative_loss.sum(axes),
                           positive.sum(axes), negative.sum(axes))


def bilinear_loss(model, x, adjacency, words, gold):
    """Uniform-positive destination CE plus equally weighted one-hop BCE."""
    z = model.project(x)
    ce = word_ce_loss(score_words(model, z, words), gold)
    bce = primitive_bce_loss(primitive_logits(model, z), adjacency)
    return ce + bce, {"destination_ce": ce, "primitive_absence_bce": bce}


def polar_targets(adjacency, inverse_pairs):
    """All five domains share the graph-distance targets of the Social experiment."""
    batch, relations, n, _ = adjacency.shape
    prototypes = signed_prototypes(relations, inverse_pairs, device=adjacency.device)
    zero_mask = torch.zeros(batch, n, n, dtype=torch.bool, device=adjacency.device)
    edges = adjacency.any(1)
    edges = edges | edges.transpose(-1, -2)
    distance = torch.full((batch, n, n), float("inf"), device=adjacency.device)
    distance[edges] = 1.
    distance.diagonal(dim1=-2, dim2=-1).zero_()
    for node in range(n):
        distance = torch.minimum(distance, distance[:, :, node, None] + distance[:, None, node, :])
    return dict(distance=distance, relation_masks=adjacency.clone(), zero_mask=zero_mask,
                prototypes=prototypes)


def slice_targets(targets, indices):
    return {key: value[indices] if key in ("distance", "relation_masks", "zero_mask") else value
            for key, value in targets.items()}


def _soft_rank(values, regularization_strength):
    # Match the established genuine Blondel/torchsort backend and preserve
    # autograd across the CPU copy. No hard-rank or smooth-pairwise fallback.
    import torchsort
    return torchsort.soft_rank(values.cpu(), regularization="l2",
                               regularization_strength=regularization_strength)


def per_graph_structure_rank_loss(prediction, target, *, regularization_strength=.001):
    """Mean 1-rho, with each graph ranked separately over pairs i < j.

    Infinite gold distances (disconnected components) are outside the scope.
    Every graph must have at least two finite pairs and nonconstant gold ranks;
    undefined correlations fail explicitly instead of changing graph weights.
    A constant predicted rank vector is assigned rho=0, as in legacy training.
    """
    if (prediction.ndim != 3 or prediction.shape != target.shape
            or prediction.shape[-1] != prediction.shape[-2] or not len(prediction)):
        raise ValueError("Expected matching nonempty [graph,entity,entity] distances")
    if not math.isfinite(regularization_strength) or regularization_strength <= 0:
        raise ValueError("Rank regularization strength must be finite and positive")
    n = prediction.shape[-1]
    upper = torch.triu_indices(n, n, offset=1, device=prediction.device)
    predicted = prediction[:, upper[0], upper[1]]
    gold = target.to(prediction)[:, upper[0], upper[1]]
    if torch.isnan(gold).any() or (gold < 0).any():
        raise ValueError("Gold distances must be nonnegative and cannot contain NaNs")
    finite = torch.isfinite(gold)
    if not torch.isfinite(predicted).all():
        raise FloatingPointError("Nonfinite predicted upper-triangle distances")
    counts = finite.sum(-1)
    if (counts < 2).any():
        raise ValueError("Each graph needs at least two finite upper-triangle pairs")

    # Batch graphs with equal support for the real torchsort 2D operator.
    # Rows stay independent even when their finite pair masks differ.
    losses = []
    for count in counts.unique().tolist():
        selected = counts == count
        selected_mask = finite[selected]
        p = predicted[selected][selected_mask].reshape(-1, count)
        g = gold[selected][selected_mask].reshape(-1, count)
        if (g.max(-1).values == g.min(-1).values).any():
            raise ValueError("Spearman is undefined for constant gold distances")
        p_rank = _soft_rank(p, regularization_strength)
        g_rank = _soft_rank(g, regularization_strength)
        p_rank = p_rank - p_rank.mean(-1, keepdim=True)
        g_rank = g_rank - g_rank.mean(-1, keepdim=True)
        p_rank = p_rank / p_rank.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        g_rank = g_rank / g_rank.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        losses.append(1 - (p_rank * g_rank).sum(-1))
    return torch.cat(losses).mean().to(prediction.device)


def polar_loss(probe, x, targets):
    """Add the per-graph distance rank loss to five times the angular MSE."""
    if not isinstance(probe, PolarProbe):
        raise TypeError("Polar loss requires a PolarProbe")
    structure = per_graph_structure_rank_loss(probe.distances(x), targets["distance"])
    predicted = probe.relation_scores(x)
    prototypes = targets["prototypes"].to(predicted)
    squared = (predicted[:, None] - prototypes[None, :, :, None, None]).square().mean(2)
    masks = targets["relation_masks"].to(device=predicted.device)
    zero = targets["zero_mask"].to(device=predicted.device)
    denominator = masks.sum((1, 2, 3)) + zero.sum((1, 2))
    if (denominator == 0).any():
        raise ValueError("Each graph requires supervised angular occurrences")
    numerator = ((squared * masks).sum((1, 2, 3))
                 + (predicted.square().mean(1) * zero).sum((1, 2)))
    angular = (numerator / denominator).mean()
    loss = structure + 5 * angular
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite Polar loss")
    return loss, {"structure_rank": structure, "type_mse": angular}

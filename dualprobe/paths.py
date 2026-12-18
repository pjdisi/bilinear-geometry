"""Boolean target paths and differentiable products of transition matrices."""
from numbers import Integral

import torch


def _word(word, n_relations):
    if not isinstance(word, (tuple, list)):
        raise ValueError("A relation word must be a tuple/list of channel indices")
    if any(isinstance(r, bool) or not isinstance(r, Integral) or not 0 <= r < n_relations
           for r in word):
        raise ValueError("Relation indices must be integers within the channel range")
    return tuple(int(r) for r in word)


def compose_targets(adjacency, word):
    """Boolean reachability for a word, preserving branches and empty rows.

    An empty word is the identity relation, including every diagonal. Products
    are thresholded after *each* step: multiple paths remain one positive
    target, path counts cannot overflow with longer words, and a dead prefix
    cannot become valid again. Returns need not be identity for branching or
    many-to-one relations, even when another channel is an exact converse.
    """
    if (not isinstance(adjacency, torch.Tensor) or adjacency.dtype != torch.bool
            or adjacency.ndim != 4 or min(adjacency.shape) < 1
            or adjacency.shape[-1] != adjacency.shape[-2]):
        raise ValueError("Adjacency must be Boolean [batch, relation, N, N], with positive sizes")
    word = _word(word, adjacency.shape[1])
    batch, _, n, _ = adjacency.shape
    result = torch.eye(n, dtype=torch.bool, device=adjacency.device).expand(batch, n, n)
    for relation in word:
        # Boolean matmul is not supported on every PyTorch device. Each float
        # product sums at most N binary terms, then returns to Boolean support.
        result = torch.bmm(result.float(), adjacency[:, relation].float()) > 0
    return result


def _log_matrix_product(left, right):
    """Broadcasted log-semiring product, with zero-mass paths kept at -inf."""
    terms = left.unsqueeze(-1) + right.unsqueeze(-3)
    supported = torch.isfinite(terms).any(-2)
    # logsumexp of only -inf has undefined derivatives. Replace that reduction
    # input before selecting its constant -inf result, so gradients remain zero.
    safe = torch.where(supported.unsqueeze(-2), terms, torch.zeros_like(terms))
    reduced = torch.logsumexp(safe, dim=-2)
    return torch.where(supported, reduced, torch.full_like(reduced, -torch.inf))


def compose_log_probabilities(log_probabilities, words):
    """Compose relation words, sharing prefix calculations between words.

    Input is ``[batch, relation, source, destination]`` log probabilities;
    output is ``[word, batch, source, destination]``. The empty word is the
    identity distribution. It is supported for inspection, but callers must
    not multiply its negative infinities by zero targets in an unmasked CE.
    Input rows must be normalized by their producer; this function neither
    recalibrates nor renormalizes the supplied transition distributions.
    """
    if (not isinstance(log_probabilities, torch.Tensor)
            or not log_probabilities.is_floating_point()
            or log_probabilities.ndim != 4 or min(log_probabilities.shape) < 1
            or log_probabilities.shape[-1] != log_probabilities.shape[-2]):
        raise ValueError("Expected floating [batch,relation,N,N] log probabilities")
    if not words:
        raise ValueError("At least one relation word is required")
    words = tuple(_word(word, log_probabilities.shape[1]) for word in words)
    batch, _, n, _ = log_probabilities.shape
    identity = torch.full((batch, n, n), -torch.inf,
                          dtype=log_probabilities.dtype, device=log_probabilities.device)
    identity.diagonal(dim1=-2, dim2=-1).zero_()
    prefixes = {word[:length] for word in words for length in range(1, len(word) + 1)}
    cache = {(): identity}
    for relation in sorted({word[0] for word in prefixes}):
        cache[(relation,)] = log_probabilities[:, relation]
    for length in range(2, max(map(len, words)) + 1):
        selected = sorted(prefix for prefix in prefixes if len(prefix) == length)
        left = torch.stack([cache[prefix[:-1]] for prefix in selected])
        right = torch.stack([log_probabilities[:, prefix[-1]] for prefix in selected])
        composed = _log_matrix_product(left, right)
        cache.update(zip(selected, composed.unbind(0)))
    return torch.stack([cache[word] for word in words])

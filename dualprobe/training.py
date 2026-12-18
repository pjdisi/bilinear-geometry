"""Fit one probe to the frozen entity representations of one training split."""
import torch

from .objectives import (bilinear_loss, polar_loss,
                         polar_targets, slice_targets, training_words)
from .paths import compose_targets
from .probes import make_probe


def fit(features, dataset, kind, *, rank, seed, lr, steps=6000, batch_size=100,
        weight_decay=0.01, temperature=0.1):
    """Use the paper's AdamW updates and seeded permutations of descriptions.

    Each row in features has one vector per entity, in dataset order. The
    backbone stays outside this function. Validation is reserved for decoding.
    """
    if dataset.split != "train":
        raise ValueError("Probe fitting requires the training split")
    device = features.device
    adjacency = torch.stack([row["adjacency"] for row in dataset.examples]).to(device)
    if features.ndim != 3 or features.shape[:2] != (len(dataset), adjacency.shape[2]):
        raise ValueError("Expected one feature vector per description and entity")
    relations = adjacency.shape[1]
    model = make_probe(kind, features.shape[-1], rank, relations, dataset.inverse_pairs,
                       seed=seed, temperature=temperature).to(device)
    if kind == "polar":
        targets = polar_targets(adjacency, dataset.inverse_pairs)
    else:
        words, _ = training_words(relations, dataset.inverse_pairs)
        gold = torch.stack([compose_targets(adjacency, word) for word in words])

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    generator = torch.Generator().manual_seed(seed)
    order, offset = None, 0
    model.train()
    for step in range(steps):
        if order is None or offset >= len(features):
            order, offset = torch.randperm(len(features), generator=generator), 0
        indices = order[offset:offset + batch_size].to(device)
        offset += len(indices)
        x = features[indices]
        if kind == "polar":
            loss, _ = polar_loss(model, x, slice_targets(targets, indices))
        else:
            loss, _ = bilinear_loss(model, x, adjacency[indices], words, gold[:, indices])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if not torch.isfinite(loss) or any(
            p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()
        ):
            raise FloatingPointError(f"Nonfinite optimization at step {step + 1}")
        optimizer.step()
    return model.eval()

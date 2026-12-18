"""Typed graph storage, Boolean traversal and the original Social renderer.

Rows and columns follow ascending vocabulary IDs. Channel axes encode
stated directed edges and their explicit converses.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import random

import torch


SPLITS = ("train", "validation", "test")
NAME_VOCABULARY = tuple("""
Adrian Alice Amelia Andrew Anna Arthur Ben Betty Blake Bob Brenda Brian
Caleb Carol Chloe Clara Daniel Daisy David Diana Dylan Edgar Edith Edward
Elena Elisa Ella Emily Emma Eric Esther Ethan Felix Fiona Frank Freya
George Grace Harold Hazel Henry Holly Hugo Irene Isaac Ivan Jack James
Jane Jason John Julia Karen Kate Kevin Laura Leo Lily Lucy Luke
Maria Mark Mary Megan Michael Nancy Nina Nora Oliver Oscar Owen Paul
""".split())

RELATIONS = {
    "social": (("likes", "trusts", "liked_by", "trusted_by"), ((0, 2), (1, 3)), (0, 1)),
}


def _hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    ensure_ascii=True, allow_nan=False).encode()).hexdigest()


def _rng(seed, *parts):
    return random.Random(int(_hash([seed, *parts]), 16))


@dataclass
class TypedGraphDataset:
    examples: list[dict]
    graphs: list[torch.Tensor]
    graph_ids: tuple[str, ...]
    graph_entity_ids: tuple[tuple[int, ...], ...]
    n_sentences: int
    vocabulary: tuple[str, ...]
    relation_names: tuple[str, ...]
    inverse_pairs: tuple[tuple[int, int], ...]
    split: str | None = None

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        return self.examples[index]


def compose_adjacency(adjacency, word):
    """Boolean path existence for a nonempty sequence of channel indices.

    Threshold after each multiplication: distinct walks to one destination
    remain a single positive label and cannot overflow on longer sequences.
    """
    if adjacency.dtype != torch.bool or adjacency.ndim != 3 or adjacency.shape[-1] != adjacency.shape[-2]:
        raise ValueError("Expected boolean adjacency [relation, source, destination]")
    word = tuple(word)
    if not word or any(not isinstance(r, int) or not 0 <= r < len(adjacency) for r in word):
        raise ValueError("A nonempty word of valid integer channel indices is required")
    result = adjacency[word[0]].clone()
    for relation in word[1:]:
        result = (result.long() @ adjacency[relation].long()) > 0
    return result


def _fact(domain, relation, source, target, paraphrase, rng):
    if domain != "social":
        raise ValueError("This renderer only handles Social facts")
    if relation == 0:
        templates = (("{s} is fond of {t}.", "{t} appeals to {s}.") if paraphrase else
                     ("{s} likes {t}.", "{t} is liked by {s}."))
    else:
        templates = (("{s} has confidence in {t}.", "{s} considers {t} trustworthy.") if paraphrase else
                     ("{s} trusts {t}.", "{t} is trusted by {s}."))
    return rng.choice(templates).format(s=source, t=target)


def _descriptions(domain, adjacency, ids, vocabulary, n, paraphrase, rng):
    facts = [(r, i, j) for r in RELATIONS[domain][2]
             for i, j in adjacency[r].nonzero().tolist()]
    result = []
    seen = set()
    for _ in range(max(2000, n * 100)):
        order = facts.copy()
        rng.shuffle(order)
        text = " ".join(_fact(domain, r, vocabulary[ids[i]], vocabulary[ids[j]], paraphrase, rng)
                        for r, i, j in order)
        if text not in seen:
            seen.add(text)
            result.append(text)
            if len(result) == n:
                return result
    raise ValueError("Requested too many distinct descriptions for this graph")


def _cycle(adjacency):
    """One deterministic directed cycle witness, including its repeated start."""
    def visit(node, path):
        for target in adjacency[node].nonzero().flatten().tolist():
            if target in path:
                return path[path.index(target):] + [target]
            found = visit(target, path + [target])
            if found:
                return found
        return None
    for start in range(len(adjacency)):
        found = visit(start, [start])
        if found:
            return found
    return None


def _audit(dataset, primitive):
    out = dict(n_graphs=len(dataset.graphs), n_examples=len(dataset),
               relation_edge_counts=[0] * len(dataset.relation_names),
               primitive_fact_counts=[], graphs_with_same_type_cycle=0,
               graphs_with_asymmetric_same_type_cycle=0,
               primitive_reciprocal_pairs=0, primitive_multi_target_rows=0,
               primitive_multi_source_columns=0, overlapping_primitive_pairs=0,
               noncommuting_query_rows=0, disjoint_order_query_rows=0,
               same_type_cycle_example=None, asymmetric_same_type_cycle_example=None,
               two_hop_query_coverage={f"{dataset.relation_names[a]}->{dataset.relation_names[b]}":
                                       dict(nonempty_rows=0, total_source_rows=0)
                                       for a in primitive for b in primitive})
    for adjacency, ids, graph_id in zip(dataset.graphs, dataset.graph_entity_ids, dataset.graph_ids):
        out["relation_edge_counts"] = [a + b for a, b in zip(out["relation_edge_counts"], adjacency.sum((1, 2)).tolist())]
        selected = adjacency[list(primitive)]
        out["primitive_fact_counts"].append(int(selected.sum()))
        out["primitive_reciprocal_pairs"] += int((selected & selected.transpose(-1, -2)).sum()) // 2
        out["primitive_multi_target_rows"] += int((selected.sum(-1) > 1).sum())
        out["primitive_multi_source_columns"] += int((selected.sum(-2) > 1).sum())
        out["overlapping_primitive_pairs"] += int((selected.sum(0) > 1).sum())
        cycle_found = False
        asymmetric_cycle_found = False
        for r in primitive:
            cycle = _cycle(adjacency[r])
            if cycle:
                cycle_found = True
                if out["same_type_cycle_example"] is None:
                    out["same_type_cycle_example"] = dict(graph_id=graph_id, relation=dataset.relation_names[r],
                                                         entity_ids=[ids[i] for i in cycle],
                                                         names=[dataset.vocabulary[ids[i]] for i in cycle])
            asymmetric_cycle = _cycle(adjacency[r] & ~adjacency[r].T)
            if asymmetric_cycle:
                asymmetric_cycle_found = True
                if out["asymmetric_same_type_cycle_example"] is None:
                    out["asymmetric_same_type_cycle_example"] = dict(
                        graph_id=graph_id, relation=dataset.relation_names[r],
                        entity_ids=[ids[i] for i in asymmetric_cycle],
                        names=[dataset.vocabulary[ids[i]] for i in asymmetric_cycle],
                        certificate="Every cycle edge is present and every reversed edge is absent in this relation.")
        out["graphs_with_same_type_cycle"] += int(cycle_found)
        out["graphs_with_asymmetric_same_type_cycle"] += int(asymmetric_cycle_found)
        for a in primitive:
            for b in primitive:
                coverage = out["two_hop_query_coverage"][f"{dataset.relation_names[a]}->{dataset.relation_names[b]}"]
                coverage["nonempty_rows"] += int(compose_adjacency(adjacency, (a, b)).any(-1).sum())
                coverage["total_source_rows"] += adjacency.shape[-1]
        for ri, a in enumerate(primitive):
            for b in primitive[ri + 1:]:
                ab, ba = compose_adjacency(adjacency, (a, b)), compose_adjacency(adjacency, (b, a))
                out["noncommuting_query_rows"] += int((ab != ba).any(-1).sum())
                out["disjoint_order_query_rows"] += int((ab.any(-1) & ba.any(-1) & ~(ab & ba).any(-1)).sum())
    return out

"""Six-person Social graphs used as the parent data for smaller graphs.

Topology names describe the two stated forward relations. Adding explicit
converse channels creates return paths in every topology.
"""
from __future__ import annotations

import json

import torch

from .typed_graphs import (
    NAME_VOCABULARY, RELATIONS, SPLITS, TypedGraphDataset,
    _audit, _cycle, _descriptions, _hash, _rng, compose_adjacency,
)


SOCIAL_PROPERTY_VERSION = "typed-social-properties-v1"
SOCIAL_PROPERTY_CONDITIONS = (
    "chains", "cycles", "commuting", "noncommuting",
    "one_to_many", "many_to_one", "many_to_many",
)

# Slots are semantic roles only while constructing a graph. Every graph
# randomly binds people to slots and then sorts tensor rows by vocabulary ID.
_TAIL = ((2, 3), (3, 4), (4, 5))
_GRID_LIKES = ((0, 1), (1, 2), (3, 4), (4, 5))
_EDGES = {
    "chains": (((0, 1), (1, 2)), _TAIL),
    "cycles": (((0, 1), (1, 2), (2, 0)), _TAIL),
    "commuting": (_GRID_LIKES, ((0, 3), (1, 4), (2, 5))),
    "noncommuting": (_GRID_LIKES, ((0, 4), (1, 3), (2, 5))),
    "one_to_many": (((0, 1), (0, 2)), _TAIL),
    "many_to_one": (((1, 0), (2, 0)), _TAIL),
    "many_to_many": (((0, 2), (0, 3), (1, 2), (1, 3)), ((3, 4), (4, 5))),
}
_NOTES = {
    "chains": "A connected five-edge directed path: two likes steps followed by three trusts steps. There is no branching within a relation and no directed cycle. It is a sparse sequential control, not a test with two interchangeable relation directions.",
    "cycles": "The chains template plus one likes edge closing a strict three-person directed likes cycle; all reversed likes edges are absent. This intervention adds a sixth fact and changes degrees, density, distances and supported hops. It does not isolate cycles from every other statistic.",
    "commuting": "A two-by-three grid: four likes facts along its rows and three trusts facts between rows. The two forward Boolean products commute, with two sources supporting both orders. It is an additive graph control expressed entirely in social language.",
    "noncommuting": "The commuting grid with two trusts destinations exchanged. Both orders are valid and disjoint at two sources. Entity/fact counts, per-relation in/out-degree multisets, acyclicity and absence of per-type branching match the commuting control; graph distances and topology need not match.",
    "one_to_many": "Rewire the two likes edges of chains into a two-target fork; retain the three-edge trusts tail. Entity count, fact count, per-type edge counts and forward acyclicity match chains. Branching alone is not an impossibility result for polar: several targets can lie along the same direction at different distances.",
    "many_to_one": "Reverse the two likes edges in one_to_many, retaining the trusts tail. With explicit converse channels, one-to-many and many-to-one are dual descriptions of branching, not independent representational obstructions. This condition also changes which mixed paths are supported.",
    "many_to_many": "Four likes facts form a complete two-source/two-target bipartite relation, followed by a two-edge trusts tail. Likes has branching and merging without a directed cycle. Its six facts and changed relation balance prevent interpreting its contrast with chains or one_to_many as a density-matched causal estimate.",
}


def canonical_social_adjacency(condition):
    """Return a fresh [4,6,6] template in semantic-slot order for auditing."""
    if condition not in SOCIAL_PROPERTY_CONDITIONS:
        raise ValueError(f"Unknown social graph condition: {condition}")
    adjacency = torch.zeros(4, 6, 6, dtype=torch.bool)
    for relation, edges in enumerate(_EDGES[condition]):
        for source, target in edges:
            adjacency[relation, source, target] = True
    for direct, converse in RELATIONS["social"][1]:
        adjacency[converse] = adjacency[direct].T
    return adjacency


def social_property_signature(adjacency):
    """Permutation-invariant graph statistics, excluding converse channels."""
    if adjacency.dtype != torch.bool or tuple(adjacency.shape) != (4, 6, 6):
        raise ValueError("Expected boolean social adjacency [4,6,6]")
    forward = adjacency[:2]
    ab = compose_adjacency(adjacency, (0, 1))
    ba = compose_adjacency(adjacency, (1, 0))
    connected = forward.any(0)
    connected = connected | connected.T | torch.eye(6, dtype=torch.bool)
    for _ in range(5):
        connected = (connected.long() @ connected.long()) > 0
    return dict(
        n_entities=6, n_forward_facts=int(forward.sum()),
        forward_relation_edge_counts=forward.sum((1, 2)).tolist(),
        forward_in_degree_multisets=[sorted(x) for x in forward.sum(-2).tolist()],
        forward_out_degree_multisets=[sorted(x) for x in forward.sum(-1).tolist()],
        forward_same_type_cycles=[_cycle(row) is not None for row in forward],
        forward_union_has_cycle=_cycle(forward.any(0)) is not None,
        forward_multi_target_rows=int((forward.sum(-1) > 1).sum()),
        forward_multi_source_columns=int((forward.sum(-2) > 1).sum()),
        overlapping_forward_pairs=int((forward.sum(0) > 1).sum()),
        connected_undirected_union=bool(connected.all()),
        forward_products_commute=bool(torch.equal(ab, ba)),
        both_orders_supported_rows=int((ab.any(-1) & ba.any(-1)).sum()),
        disjoint_order_query_rows=int((ab.any(-1) & ba.any(-1) & ~(ab & ba).any(-1)).sum()),
    )


def social_property_spec(condition):
    adjacency = canonical_social_adjacency(condition)
    signature = social_property_signature(adjacency)
    assert signature["connected_undirected_union"]
    assert not adjacency.diagonal(dim1=-2, dim2=-1).any()
    return dict(
        condition=condition, signature=signature,
        forward_template_edges={name: [list(edge) for edge in edges]
                                for name, edges in zip(("likes", "trusts"), _EDGES[condition])},
        interpretation=_NOTES[condition],
        property_scope="Stated forward likes/trusts channels only; converse-induced returns are not cycle witnesses.",
        matching_scope="All conditions have six entities. Only explicitly identified comparisons match facts/degrees. These are not mutually exclusive or orthogonal graph properties.",
    )


def build_social_property_splits(condition, seed=0, n_train=300, n_validation=50,
                                 n_test=50, n_sentences=20, name_split="shared",
                                 paraphrase=False):
    """Build disjoint labeled-graph splits using the existing dataset contract.

    Graph shape is fixed within a condition. Names, their semantic assignment,
    active/passive wording and fact order vary. Disjoint-name and paraphrase
    variants preserve the legacy OOD conventions; no OOD data calibrate fits.
    """
    spec = social_property_spec(condition)
    counts = (n_train, n_validation, n_test)
    if any(type(value) is not int or value < 1 for value in (*counts, n_sentences)):
        raise ValueError("Split sizes and descriptions per graph must be positive integers")
    if type(seed) is not int or type(paraphrase) is not bool:
        raise ValueError("seed must be an integer and paraphrase a boolean")
    if name_split not in {"shared", "disjoint"}:
        raise ValueError("name_split must be shared or disjoint")
    relations, inverse_pairs, primitive = RELATIONS["social"]
    datasets, used_graphs = {}, set()
    for split_index, (split, count) in enumerate(zip(SPLITS, counts)):
        start = split_index * 24 if name_split == "disjoint" else 0
        rng = _rng(seed, SOCIAL_PROPERTY_VERSION, condition, split, "graphs")
        examples, graphs, graph_ids, entity_ids = [], [], [], []
        for _ in range(count * 1000):
            assigned = rng.sample(range(start, start + 24), 6)
            order = sorted(range(6), key=assigned.__getitem__)
            ids = tuple(assigned[i] for i in order)
            adjacency = canonical_social_adjacency(condition)[:, order][:, :, order].contiguous()
            graph_id = _hash(dict(relation_names=relations, entity_ids=ids,
                                  adjacency=adjacency.to(torch.uint8).tolist()))
            if graph_id in used_graphs:
                continue
            used_graphs.add(graph_id)
            texts = _descriptions("social", adjacency, ids, NAME_VOCABULARY,
                                  n_sentences, paraphrase,
                                  _rng(seed, SOCIAL_PROPERTY_VERSION, split, graph_id, "render"))
            graphs.append(adjacency)
            graph_ids.append(graph_id)
            entity_ids.append(ids)
            examples.extend(dict(text=text, entity_ids=ids, adjacency=adjacency,
                                 graph_id=graph_id) for text in texts)
            if len(graphs) == count:
                break
        if len(graphs) != count:
            raise RuntimeError("Could not sample enough distinct labeled social graphs")
        datasets[split] = TypedGraphDataset(examples, graphs, tuple(graph_ids), tuple(entity_ids),
                                           n_sentences, NAME_VOCABULARY, relations, inverse_pairs)
    graph_sets = {split: set(data.graph_ids) for split, data in datasets.items()}
    text_sets = {split: {row["text"] for row in data.examples} for split, data in datasets.items()}
    pairs = [(a, b) for index, a in enumerate(SPLITS) for b in SPLITS[index + 1:]]
    graph_overlap = {f"{a}:{b}": len(graph_sets[a] & graph_sets[b]) for a, b in pairs}
    text_overlap = {f"{a}:{b}": len(text_sets[a] & text_sets[b]) for a, b in pairs}
    assert not any(graph_overlap.values()) and not any(text_overlap.values())
    graph_hash = _hash({split: list(data.graph_ids) for split, data in datasets.items()})
    text_hash = _hash({split: [row["text"] for row in data.examples] for split, data in datasets.items()})
    metadata = dict(
        generator_version=SOCIAL_PROPERTY_VERSION,
        config=dict(domain="social", condition=condition, seed=seed, n_train=n_train,
                    n_validation=n_validation, n_test=n_test, n_sentences=n_sentences,
                    name_split=name_split, paraphrase=paraphrase),
        n_entities=6, vocabulary=list(NAME_VOCABULARY), relation_names=list(relations),
        inverse_pairs=[list(pair) for pair in inverse_pairs],
        primitive_relation_indices=list(primitive),
        adjacency_convention="boolean [relation, source, destination]; rows follow ascending global entity ID",
        inverse_semantics="Converse channels are graph transposes, not algebraic inverses or guaranteed identity returns.",
        composition_semantics="Boolean path existence; neither transitive social truth nor counts of walks.",
        heldout_scope="Labeled graphs and descriptions; each condition has one fixed unlabeled shape. This does not test unseen-topology generalization. Names are shared unless name_split=disjoint.",
        control_note=spec["interpretation"], graph_property=spec,
        graph_data_sha256=graph_hash, descriptions_sha256=text_hash,
        data_sha256=_hash(dict(version=SOCIAL_PROPERTY_VERSION, condition=condition,
                              graphs=graph_hash, descriptions=text_hash)),
        split_audit=dict(graph_overlap=graph_overlap, description_overlap=text_overlap,
                         unique_descriptions={split: len(texts) for split, texts in text_sets.items()}),
        structural_audit={split: _audit(data, primitive) for split, data in datasets.items()},
    )
    json.dumps(metadata, allow_nan=False)
    return datasets, metadata

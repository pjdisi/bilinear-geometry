"""Five-person analogues of the seven fixed social graph families.

Names, parent graph order and splits are inherited from the six-person data.
The chain route is exactly the previously evaluated N5 chain adapter. Other
families retain semantic roles 0..4, with an explicit noncommuting redesign
because simply deleting a corner of its grid destroys the two-order witness.
New descriptions always require new frozen-model activations.
"""
from __future__ import annotations

from functools import lru_cache
from itertools import permutations
import json
import math

import torch

from .chain_size_control import (
    _check_text, _graph_id, _hashes, _split_audit, resize_chain_splits,
)
from .social_properties import (
    SOCIAL_PROPERTY_CONDITIONS, SOCIAL_PROPERTY_VERSION, canonical_social_adjacency,
)
from .typed_graphs import (
    RELATIONS, SPLITS, TypedGraphDataset, _audit, _cycle, _descriptions,
    _hash, _rng, compose_adjacency,
)


FIVE_ENTITY_VERSION = "social-five-entity-families-v1"
_ROLES = (0, 1, 2, 3, 4)
_NOTES = {
    "chains": "Original N5 AABB chain control, with exactly the existing data and rendering identity.",
    "cycles": "Keep the strict three-person directed likes cycle and shorten its trusts tail to two edges.",
    "commuting": "Delete grid corner 5: likes 0->1->2 and 3->4, trusts 0->3 and 1->4. AB=BA={0->4}; both orders have one supported source.",
    "noncommuting": "Keep likes 0->1->2 and 3->4, rebuild trusts as 3->0 and 4->2. AB={3->2}, BA={3->1}. Both orders are valid and disjoint at one source. Counts, per-relation degree multisets and forward acyclicity match the five-person commuting control. This is a topology redesign, not an induced subgraph of the six-person noncommuting graph.",
    "one_to_many": "Keep the two-target likes fork and shorten the trusts tail to two edges.",
    "many_to_one": "Keep the two-source likes merge and shorten the trusts tail to two edges.",
    "many_to_many": "Keep the complete two-source/two-target likes relation and shorten its trusts tail to one edge.",
}


def canonical_five_entity_adjacency(condition):
    """Fresh [4,5,5] adjacency in canonical semantic-role order."""
    if condition not in SOCIAL_PROPERTY_CONDITIONS:
        raise ValueError(f"Unknown social graph condition: {condition}")
    graph = canonical_social_adjacency(condition)[:, :5, :5].clone().contiguous()
    if condition == "noncommuting":
        graph[1].zero_()
        graph[1, 3, 0] = True
        graph[1, 4, 2] = True
        graph[3] = graph[1].T
    return graph


def family_signature(adjacency):
    """Permutation-invariant signature on the two stated forward relations."""
    if (not torch.is_tensor(adjacency) or adjacency.dtype != torch.bool
            or tuple(adjacency.shape) not in ((4, 5, 5), (4, 6, 6))):
        raise ValueError("Expected Boolean social adjacency [4,N,N], N=5 or 6")
    graph = adjacency.detach().cpu()
    n = graph.shape[-1]
    if graph.diagonal(dim1=-2, dim2=-1).any():
        raise ValueError("Social families cannot have self edges")
    if not torch.equal(graph[2], graph[0].T) or not torch.equal(graph[3], graph[1].T):
        raise ValueError("Inverse channels must be exact graph transposes")
    forward = graph[:2]
    ab, ba = (compose_adjacency(graph, word) for word in ((0, 1), (1, 0)))
    connected = forward.any(0)
    connected = connected | connected.T | torch.eye(n, dtype=torch.bool)
    for _ in range(n - 1):
        connected = (connected.long() @ connected.long()) > 0
    return dict(n_entities=n, n_forward_facts=int(forward.sum()),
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
        disjoint_order_query_rows=int((ab.any(-1) & ba.any(-1) & ~(ab & ba).any(-1)).sum()))


def five_entity_family_spec(condition):
    graph = canonical_five_entity_adjacency(condition)
    signature = family_signature(graph)
    if not signature["connected_undirected_union"]:
        raise AssertionError("Five-entity templates must remain connected")
    facts = signature["n_forward_facts"]
    return dict(condition=condition, n_entities=5, parent_n_entities=6,
        semantic_roles=list(_ROLES), signature=signature,
        forward_template_edges={name: graph[r].nonzero().tolist()
            for r, name in enumerate(("likes", "trusts"))},
        forward_relation_edge_counts=signature["forward_relation_edge_counts"],
        n_forward_facts=facts, n_positive_typed_memberships=2 * facts,
        n_nonself_typed_memberships=80,
        maximum_unique_standard_descriptions=math.factorial(facts) * 2 ** facts,
        induced_subgraph_of_parent=condition != "noncommuting",
        interpretation=_NOTES[condition],
        property_scope="Stated forward likes/trusts channels only; converse-induced returns are not cycle witnesses.",
        matching_scope="Fixed-form family analogues, not an isolated causal size intervention. Context length, fact counts, relation balance, density and path support change; noncommuting also rebuilds trusts topology.")


def _adjacency_key(graph):
    return bytes(graph.flatten().tolist())


@lru_cache(maxsize=7)
def _semantic_orders(condition):
    """Exact template lookup; automorphisms use the least tensor-index order.

    Any template automorphism must produce the same labeled child, including
    the same retained tensor indices. Check this once for every permutation.
    """
    template = canonical_social_adjacency(condition)
    child = canonical_five_entity_adjacency(condition)
    result, descendants = {}, {}
    for row_roles in permutations(range(6)):
        parent = template[:, row_roles][:, :, row_roles]
        order = tuple(row_roles.index(role) for role in range(6))
        indices = tuple(sorted(order[role] for role in _ROLES))
        child_roles = tuple(order.index(index) for index in indices)
        descendant = child[:, child_roles][:, :, child_roles]
        key = _adjacency_key(parent)
        expected = (indices, _adjacency_key(descendant))
        if key in descendants and descendants[key] != expected:
            raise ValueError("Parent automorphism makes the five-entity mapping ambiguous")
        descendants[key] = expected
        result[key] = min(result.get(key, order), order)
    return result


def family_semantic_order(adjacency, condition):
    """Recover semantic roles from the exact original six-person template."""
    if tuple(adjacency.shape) != (4, 6, 6):
        raise ValueError("Source must contain original six-entity social graphs")
    family_signature(adjacency)
    try:
        return _semantic_orders(condition)[_adjacency_key(adjacency)]
    except KeyError as exc:
        raise ValueError(f"Source graph does not match original {condition} template") from exc


def _validate_source(dataset, split, condition):
    if not isinstance(dataset, TypedGraphDataset):
        raise TypeError(f"{split}: expected TypedGraphDataset")
    if (tuple(dataset.relation_names) != RELATIONS["social"][0]
            or tuple(map(tuple, dataset.inverse_pairs)) != RELATIONS["social"][1]):
        raise ValueError("Preserve original social relation channels and inverse pairs")
    if (not dataset.graphs or type(dataset.n_sentences) is not int or dataset.n_sentences < 1
            or len(dataset.graphs) != len(dataset.graph_ids)
            or len(dataset.graphs) != len(dataset.graph_entity_ids)
            or len(dataset.examples) != len(dataset.graphs) * dataset.n_sentences):
        raise ValueError(f"{split}: inconsistent graph/description counts")
    if (len(set(dataset.vocabulary)) != len(dataset.vocabulary)
            or any(not isinstance(name, str) or not name for name in dataset.vocabulary)):
        raise ValueError("Vocabulary must have distinct nonempty names")
    orders = []
    for index, (graph, ids, graph_id) in enumerate(zip(
            dataset.graphs, dataset.graph_entity_ids, dataset.graph_ids)):
        order = family_semantic_order(graph, condition)
        ids = tuple(ids)
        if (len(ids) != 6 or len(set(ids)) != 6 or ids != tuple(sorted(ids))
                or any(type(x) is not int or not 0 <= x < len(dataset.vocabulary) for x in ids)):
            raise ValueError("Source rows must follow six distinct ascending global entity IDs")
        if graph_id != _graph_id(graph, ids, dataset.relation_names):
            raise ValueError("Source graph identity does not match its labels and names")
        for row in dataset.examples[index * dataset.n_sentences:(index + 1) * dataset.n_sentences]:
            if (row["graph_id"] != graph_id or tuple(row["entity_ids"]) != ids
                    or not torch.equal(row["adjacency"], graph)):
                raise ValueError("Example order or labels differ from source graph metadata")
            _check_text(row["text"], graph, ids, dataset.vocabulary)
        orders.append(order)
    return orders


def resize_family_splits(datasets, condition, n_entities=5):
    """Return (datasets, audit), preserving all parent splits and graph counts.

    Colliding children fail, rather than being resampled or assigned fake IDs.
    The chain return is byte-for-byte identical in audit and descriptions to
    ``resize_chain_splits(datasets, 5)`` so its fitted probes can be reused.
    """
    if type(n_entities) is not int or n_entities != 5:
        raise ValueError("This family comparison requires exactly five entities")
    if condition not in SOCIAL_PROPERTY_CONDITIONS:
        raise ValueError(f"Unknown social graph condition: {condition}")
    if condition == "chains":
        return resize_chain_splits(datasets, 5)
    if not isinstance(datasets, dict) or set(datasets) != set(SPLITS):
        raise ValueError("Expected exactly train, validation and test source splits")
    spec = five_entity_family_spec(condition)
    orders = {split: _validate_source(datasets[split], split, condition) for split in SPLITS}
    vocabulary, n_sentences = datasets["train"].vocabulary, datasets["train"].n_sentences
    if any(data.vocabulary != vocabulary or data.n_sentences != n_sentences for data in datasets.values()):
        raise ValueError("All source splits must share vocabulary and description count")
    if n_sentences > spec["maximum_unique_standard_descriptions"]:
        raise ValueError("Requested descriptions exceed distinct standard texts")
    source_audit = _split_audit(datasets, source=True)
    source_graph_hash, source_text_hash = _hashes(datasets)
    source_data_hash = _hash(dict(version=SOCIAL_PROPERTY_VERSION, condition=condition,
                                  graphs=source_graph_hash, descriptions=source_text_hash))
    canonical = canonical_five_entity_adjacency(condition)
    resized, mappings = {}, {}
    for split in SPLITS:
        source = datasets[split]
        examples, graphs, graph_ids, entity_ids = [], [], [], []
        mappings[split] = []
        for index, (parent, parent_ids, parent_id, order) in enumerate(zip(
                source.graphs, source.graph_entity_ids, source.graph_ids, orders[split])):
            indices = tuple(sorted(order[role] for role in _ROLES))
            child_roles = tuple(order.index(i) for i in indices)
            ids = tuple(parent_ids[i] for i in indices)
            child = canonical[:, child_roles][:, :, child_roles].contiguous()
            if family_signature(child) != spec["signature"]:
                raise AssertionError("Child graph changed its family properties")
            if condition != "noncommuting" and not torch.equal(child, parent[:, indices][:, :, indices]):
                raise AssertionError("Declared induced subgraph mapping changed")
            child_id = _graph_id(child, ids, source.relation_names)
            mappings[split].append(dict(source_graph_index=index, parent_graph_id=parent_id,
                graph_id=child_id, parent_tensor_indices=list(indices),
                parent_semantic_order=list(order), child_tensor_semantic_roles=list(child_roles),
                source_entity_ids=list(parent_ids), entity_ids=list(ids)))
            texts = _descriptions("social", child, ids, vocabulary, n_sentences, False,
                _rng(0, FIVE_ENTITY_VERSION, condition, 5, split, parent_id, "render"))
            for text in texts:
                _check_text(text, child, ids, vocabulary)
            graphs.append(child)
            graph_ids.append(child_id)
            entity_ids.append(ids)
            examples.extend(dict(text=text, entity_ids=ids, adjacency=child,
                graph_id=child_id, parent_graph_id=parent_id) for text in texts)
        resized[split] = TypedGraphDataset(examples, graphs, tuple(graph_ids), tuple(entity_ids),
            n_sentences, vocabulary, source.relation_names, source.inverse_pairs)
    child_audit = _split_audit(resized, source=False)
    graph_hash, text_hash = _hashes(resized)
    audit = dict(adapter_version=FIVE_ENTITY_VERSION, **spec, n_sentences=n_sentences,
        source_generator_version=SOCIAL_PROPERTY_VERSION, source_condition=condition, target_domain="social",
        relation_names=list(datasets["train"].relation_names),
        inverse_pairs=[list(pair) for pair in datasets["train"].inverse_pairs],
        primitive_relation_indices=[0, 1], parent_child_mappings=mappings,
        alignment_audit=dict(parent_graph_order_preserved=True, parent_split_membership_preserved=True,
            retained_name_ids_preserved=True, ascending_name_tensor_order_preserved=True,
            relation_channels_preserved=True, inverse_transposes_preserved=True,
            graph_counts_preserved=source_audit["n_graphs"] == child_audit["n_graphs"],
            description_counts_preserved=source_audit["n_descriptions"] == child_audit["n_descriptions"]),
        source_split_audit=source_audit, split_audit=child_audit,
        source_graph_data_sha256=source_graph_hash, graph_data_sha256=graph_hash,
        source_descriptions_sha256=source_text_hash, descriptions_sha256=text_hash,
        source_data_sha256=source_data_hash,
        data_sha256=_hash(dict(version=FIVE_ENTITY_VERSION, condition=condition,
            n_entities=5, parent_data_sha256=source_data_hash, graphs=graph_hash, descriptions=text_hash)),
        rendering=dict(unchanged_renderer="dualprobe.typed_graphs._descriptions", paraphrase=False,
            shorter_texts="fresh deterministic renderings; not cropped or description-paired",
            seed_rule="_rng(0, adapter_version, condition, 5, split, parent_graph_id, 'render')",
            parent_graph_pairing="one child per original graph, in original split/order"),
        feature_reuse=dict(shorter_contexts_require_new_extraction=True,
            reason="New five-entity contexts require fresh activations; six-entity feature rows are invalid"),
        heldout_scope="Distinct labeled graphs and descriptions with inherited parent splits; one fixed shape per family, not unseen-topology generalization",
        structural_audit={split: _audit(data, (0, 1)) for split, data in resized.items()})
    audit["audit_sha256"] = _hash(audit)
    json.dumps(audit, allow_nan=False)
    return resized, audit

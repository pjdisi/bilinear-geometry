"""Nested four/five-node social chains paired to the original six-node data.

The six-node route is an exact pass-through. Smaller chains retain contiguous
semantic roles and their original names/split assignments, but receive new
label-based graph IDs and fresh descriptions from the unchanged renderer.
Each new description receives its own language model forward pass.
"""
from __future__ import annotations

from collections import Counter
import json
import math
import re

import torch

from .social_properties import SOCIAL_PROPERTY_VERSION
from .typed_graphs import RELATIONS, SPLITS, TypedGraphDataset, _audit, _descriptions, _hash, _rng


CHAIN_SIZE_VERSION = "nested-social-chain-size-v1"
_ROLES = {4: (1, 2, 3, 4), 5: (0, 1, 2, 3, 4), 6: (0, 1, 2, 3, 4, 5)}
_WORDS = {4: (0, 1, 1), 5: (0, 0, 1, 1), 6: (0, 0, 1, 1, 1)}


def chain_size_spec(n_entities):
    """The prespecified nested role windows, with both relation types present."""
    if type(n_entities) is not int or n_entities not in _ROLES:
        raise ValueError("n_entities must be one of the integers 4, 5, 6")
    word = _WORDS[n_entities]
    return dict(n_entities=n_entities, parent_n_entities=6,
        semantic_roles=list(_ROLES[n_entities]), forward_relation_word=list(word),
        forward_relation_edge_counts=[word.count(0), word.count(1)],
        n_forward_facts=n_entities - 1, n_positive_typed_memberships=2 * (n_entities - 1),
        n_nonself_typed_memberships=4 * n_entities * (n_entities - 1),
        maximum_unique_standard_descriptions=math.factorial(n_entities - 1) * 2 ** (n_entities - 1))


def chain_semantic_order(adjacency):
    """Return tensor-row indices in the declared directed chain order.

    Validate the entire four-channel graph, including inverse channels, no
    overlap, and the size-specific word ABB/AABB/AABBB. Tensor rows themselves
    must never be mistaken for semantic roles: they follow global name IDs.
    """
    if (not torch.is_tensor(adjacency) or adjacency.dtype != torch.bool or adjacency.ndim != 3
            or adjacency.shape[0] != 4 or adjacency.shape[-1] != adjacency.shape[-2]
            or adjacency.shape[-1] not in _ROLES):
        raise ValueError("Expected Boolean four-channel chain adjacency with 4, 5 or 6 entities")
    graph = adjacency.detach().cpu()
    n = graph.shape[-1]
    if graph.diagonal(dim1=-2, dim2=-1).any():
        raise ValueError("Chain cannot have self edges")
    if not torch.equal(graph[2], graph[0].T) or not torch.equal(graph[3], graph[1].T):
        raise ValueError("Inverse channels must be exact graph transposes")
    if (graph[0] & graph[1]).any() or int(graph[:2].sum()) != n - 1:
        raise ValueError("Chain requires exactly N-1 distinct primitive facts")
    forward = graph[:2].any(0)
    if (forward.sum(0) > 1).any() or (forward.sum(1) > 1).any():
        raise ValueError("Chain cannot branch or merge")
    starts = ((forward.sum(0) == 0) & (forward.sum(1) == 1)).nonzero().flatten().tolist()
    if len(starts) != 1:
        raise ValueError("Chain requires a unique directed start")
    order, word, current = [], [], starts[0]
    while current not in order:
        order.append(current)
        targets = forward[current].nonzero().flatten().tolist()
        if not targets:
            break
        target = targets[0]
        word.append(int(graph[:2, current, target].nonzero().item()))
        current = target
    if len(order) != n or tuple(word) != _WORDS[n]:
        raise ValueError("Chain must span every entity with the declared size-specific relation word")
    return tuple(order)


def _graph_id(adjacency, ids, relation_names):
    # Exactly the original generator's labeled-graph identity. Parent identity
    # is deliberately excluded: two equal children are a real collision.
    return _hash(dict(relation_names=relation_names, entity_ids=ids,
                      adjacency=adjacency.to(device="cpu", dtype=torch.uint8).tolist()))


def _check_text(text, adjacency, ids, vocabulary):
    """Verify every standard active/passive primitive fact appears once."""
    if not isinstance(text, str):
        raise ValueError("Expected a standard social description string")
    facts = [piece.strip() for piece in re.findall(r"[^.]+\.", text)]
    if " ".join(facts) != text:
        raise ValueError("Description must consist of complete standard fact sentences")
    lookup = {}
    expected = []
    for relation, source, target in adjacency[:2].nonzero().tolist():
        a, b = vocabulary[ids[source]], vocabulary[ids[target]]
        edge = (relation, source, target)
        surfaces = (f"{a} likes {b}.", f"{b} is liked by {a}.") if relation == 0 else (
                    f"{a} trusts {b}.", f"{b} is trusted by {a}.")
        for surface in surfaces:
            if surface in lookup:
                raise ValueError("Ambiguous name assignment in source facts")
            lookup[surface] = edge
        expected.append(edge)
    if any(fact not in lookup for fact in facts) or Counter(lookup[fact] for fact in facts) != Counter(expected):
        raise ValueError("Each description must state each primitive fact once using the original non-paraphrase templates")


def _validate_source(dataset, split):
    if not isinstance(dataset, TypedGraphDataset):
        raise TypeError(f"{split}: expected TypedGraphDataset")
    if tuple(dataset.relation_names) != RELATIONS["social"][0] or tuple(map(tuple, dataset.inverse_pairs)) != RELATIONS["social"][1]:
        raise ValueError("Preserve the original social relation channels and inverse pairs")
    if (not dataset.graphs or type(dataset.n_sentences) is not int or dataset.n_sentences < 1
            or len(dataset.graphs) != len(dataset.graph_ids) or len(dataset.graphs) != len(dataset.graph_entity_ids)
            or len(dataset.examples) != len(dataset.graphs) * dataset.n_sentences):
        raise ValueError(f"{split}: inconsistent graph/description counts")
    if (len(set(dataset.vocabulary)) != len(dataset.vocabulary)
            or any(not isinstance(name, str) or not name for name in dataset.vocabulary)):
        raise ValueError("Vocabulary must have distinct nonempty names")
    orders = []
    for index, (adjacency, ids, graph_id) in enumerate(zip(dataset.graphs, dataset.graph_entity_ids, dataset.graph_ids)):
        if tuple(adjacency.shape) != (4, 6, 6):
            raise ValueError("The source must contain original six-entity chains")
        order = chain_semantic_order(adjacency)
        ids = tuple(ids)
        if (len(ids) != 6 or len(set(ids)) != 6 or ids != tuple(sorted(ids))
                or any(type(value) is not int or not 0 <= value < len(dataset.vocabulary) for value in ids)):
            raise ValueError("Source tensor rows must follow six distinct ascending global entity IDs")
        if graph_id != _graph_id(adjacency, ids, dataset.relation_names):
            raise ValueError("Source graph identity does not match its labels and names")
        for row in dataset.examples[index * dataset.n_sentences:(index + 1) * dataset.n_sentences]:
            if (row["graph_id"] != graph_id or tuple(row["entity_ids"]) != ids
                    or not torch.equal(row["adjacency"], adjacency)):
                raise ValueError("Example order or labels differ from source graph metadata")
            _check_text(row["text"], adjacency, ids, dataset.vocabulary)
        orders.append(order)
    return orders


def _split_audit(datasets, *, source):
    graphs = {split: set(data.graph_ids) for split, data in datasets.items()}
    texts = {split: {row["text"] for row in data.examples} for split, data in datasets.items()}
    for split, data in datasets.items():
        if len(graphs[split]) != len(data.graphs):
            raise ValueError(f"{'Source' if source else 'Child'} graph collision within split {split}")
        if len(texts[split]) != len(data.examples):
            raise ValueError(f"{'Source' if source else 'Child'} descriptions are not unique within split {split}")
    pairs = [(a, b) for i, a in enumerate(SPLITS) for b in SPLITS[i + 1:]]
    graph_overlap = {f"{a}:{b}": len(graphs[a] & graphs[b]) for a, b in pairs}
    text_overlap = {f"{a}:{b}": len(texts[a] & texts[b]) for a, b in pairs}
    if any(graph_overlap.values()):
        raise ValueError(f"{'Source' if source else 'Child'} cross-split graph collision: {graph_overlap}")
    if any(text_overlap.values()):
        raise ValueError(f"{'Source' if source else 'Child'} cross-split description collision: {text_overlap}")
    return dict(n_graphs={name: len(data.graphs) for name, data in datasets.items()},
        n_descriptions={name: len(data.examples) for name, data in datasets.items()},
        unique_graphs={name: len(values) for name, values in graphs.items()},
        unique_descriptions={name: len(values) for name, values in texts.items()},
        graph_overlap=graph_overlap, description_overlap=text_overlap)


def _hashes(datasets):
    return (_hash({split: list(data.graph_ids) for split, data in datasets.items()}),
            _hash({split: [row["text"] for row in data.examples] for split, data in datasets.items()}))


def resize_chain_splits(datasets, n_entities):
    """Return (datasets, JSON audit), preserving parent order and split.

    Accept exactly train/validation/test; arbitrary positive graph counts allow
    the runner's bounded smoke subset. Main counts remain 300/50/50 with 20
    descriptions per graph because the input counts are never changed. N6
    returns the original mapping and dataset objects, without modifying rows.
    N4/N5 render 20 (or the input count of) distinct descriptions independently
    of surrounding dataset size. Child IDs exclude parents and split names;
    collisions fail rather than being relabeled, resampled or moved.
    """
    spec = chain_size_spec(n_entities)
    if not isinstance(datasets, dict) or set(datasets) != set(SPLITS):
        raise ValueError("Expected exactly train, validation and test source splits")
    orders = {split: _validate_source(datasets[split], split) for split in SPLITS}
    vocabulary = datasets["train"].vocabulary
    n_sentences = datasets["train"].n_sentences
    if any(data.vocabulary != vocabulary or data.n_sentences != n_sentences for data in datasets.values()):
        raise ValueError("All source splits must share the vocabulary and description count")
    if n_sentences > spec["maximum_unique_standard_descriptions"]:
        raise ValueError("Requested descriptions exceed the number of distinct standard texts at this size")
    source_audit = _split_audit(datasets, source=True)
    source_graph_hash, source_text_hash = _hashes(datasets)
    source_data_hash = _hash(dict(version=SOCIAL_PROPERTY_VERSION, condition="chains",
                                  graphs=source_graph_hash, descriptions=source_text_hash))
    resized = datasets if n_entities == 6 else {}
    mappings = {}
    for split in SPLITS:
        source = datasets[split]
        mappings[split] = []
        examples, graphs, graph_ids, entity_ids = [], [], [], []
        for index, (parent, parent_ids, parent_id, semantic_order) in enumerate(zip(
                source.graphs, source.graph_entity_ids, source.graph_ids, orders[split])):
            indices = tuple(sorted(semantic_order[role] for role in _ROLES[n_entities]))
            ids = tuple(parent_ids[i] for i in indices)
            child = parent if n_entities == 6 else parent[:, list(indices)][:, :, list(indices)].contiguous()
            child_id = parent_id if n_entities == 6 else _graph_id(child, ids, source.relation_names)
            child_order = chain_semantic_order(child)
            if tuple(indices[i] for i in child_order) != tuple(semantic_order[role] for role in _ROLES[n_entities]):
                raise AssertionError("Child chain no longer matches its retained semantic roles")
            mappings[split].append(dict(source_graph_index=index, parent_graph_id=parent_id, graph_id=child_id,
                parent_tensor_indices=list(indices), parent_semantic_order=list(semantic_order),
                source_entity_ids=list(parent_ids), entity_ids=list(ids)))
            if n_entities == 6:
                continue
            texts = _descriptions("social", child, ids, vocabulary, n_sentences, False,
                                  _rng(0, CHAIN_SIZE_VERSION, n_entities, split, parent_id, "render"))
            for text in texts:
                _check_text(text, child, ids, vocabulary)
            graphs.append(child)
            graph_ids.append(child_id)
            entity_ids.append(ids)
            examples.extend(dict(text=text, entity_ids=ids, adjacency=child,
                                 graph_id=child_id, parent_graph_id=parent_id) for text in texts)
        if n_entities != 6:
            resized[split] = TypedGraphDataset(examples, graphs, tuple(graph_ids), tuple(entity_ids),
                n_sentences, vocabulary, source.relation_names, source.inverse_pairs)
    child_audit = _split_audit(resized, source=False)
    graph_hash, text_hash = _hashes(resized)
    alignment = dict(parent_graph_order_preserved=True, parent_split_membership_preserved=True,
        retained_name_ids_preserved=True, ascending_name_tensor_order_preserved=True,
        relation_channels_preserved=True, inverse_transposes_preserved=True,
        graph_counts_preserved=source_audit["n_graphs"] == child_audit["n_graphs"],
        description_counts_preserved=source_audit["n_descriptions"] == child_audit["n_descriptions"])
    audit = dict(adapter_version=CHAIN_SIZE_VERSION, **spec, n_sentences=n_sentences,
        source_generator_version=SOCIAL_PROPERTY_VERSION, source_condition="chains", target_domain="social",
        relation_names=list(datasets["train"].relation_names),
        inverse_pairs=[list(pair) for pair in datasets["train"].inverse_pairs],
        primitive_relation_indices=[0, 1], parent_child_mappings=mappings,
        alignment_audit=alignment, n6_exact_passthrough=n_entities == 6 and resized is datasets,
        source_split_audit=source_audit, split_audit=child_audit,
        source_graph_data_sha256=source_graph_hash, graph_data_sha256=graph_hash,
        source_descriptions_sha256=source_text_hash, descriptions_sha256=text_hash,
        source_data_sha256=source_data_hash,
        data_sha256=source_data_hash if n_entities == 6 else _hash(dict(version=CHAIN_SIZE_VERSION,
            n_entities=n_entities, parent_data_sha256=source_data_hash, graphs=graph_hash, descriptions=text_hash)),
        rendering=dict(unchanged_renderer="dualprobe.typed_graphs._descriptions",
            paraphrase=False, n6_texts_unchanged=n_entities == 6, shorter_texts="fresh deterministic renderings; not cropped or description-paired",
            seed_rule="_rng(0, adapter_version, n_entities, split, parent_graph_id, 'render')",
            parent_graph_pairing="one child per original graph, in original split/order"),
        feature_reuse=dict(n6_unchanged_cache_valid=n_entities == 6,
            shorter_contexts_require_new_extraction=n_entities != 6,
            reason="Entity count changes the facts and question; six-node activation rows are not interchangeable"),
        heldout_scope="Distinct labeled child graphs and descriptions, with inherited parent splits; fixed shape per size, not unseen-topology generalization",
        interpretation="Graph size also changes fact count, relation balance, context length, positive/negative prevalence and supported path lengths; EM has more candidate memberships at larger N",
        structural_audit={split: _audit(data, (0, 1)) for split, data in resized.items()})
    if n_entities == 6 and (source_graph_hash != graph_hash or source_text_hash != text_hash):
        raise AssertionError("Six-node pass-through changed data identity")
    audit["audit_sha256"] = _hash(audit)
    json.dumps(audit, allow_nan=False)
    return resized, audit

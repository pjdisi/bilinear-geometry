"""Recreate the paper's labeled graphs and relationship questions.

Each split groups the descriptions of a labeled graph together. Probes fit
on train and thresholds are selected on validation. The optional names and
paraphrase splits evaluate the same fitted probes on shifted inputs.
"""
from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path

from .chain_size_control import resize_chain_splits
from .five_entity_families import resize_family_splits
from .semantic_domain_catalogue import DOMAINS, TOPOLOGIES
from .semantic_domain_data import build_semantic_splits, make_prompt
from .semantic_domain_generalization_data import build_shifted_datasets
from .social_properties import build_social_property_splits
from .typed_graphs import RELATIONS, TypedGraphDataset, _descriptions, _rng


_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "data.json"
_SOCIAL_SHIFT_PROTOCOL = "five-entity-paper-backbones-v1"


def _label_splits(datasets):
    for name, dataset in datasets.items():
        dataset.split = name
    return datasets


def datasets_for(domain: str, topology: str, *, shifts: bool = False) -> dict[str, TypedGraphDataset]:
    """Return train, validation and test, optionally with names and paraphrase.

    The original Social graphs inherit the six-entity sampling order. The
    other four domains use the same five-entity motifs with separate draws
    from their audited identifier pools.
    """
    if domain not in DOMAINS or topology not in TOPOLOGIES:
        raise ValueError(f"Unknown domain or topology: {domain}/{topology}")
    if domain == "social":
        return social_splits(topology, shifts=shifts)

    config = json.loads(_CONFIG.read_text(encoding="utf-8"))
    vocabulary = config["vocabulary"][domain]
    datasets, _ = build_semantic_splits(
        domain, topology, vocabulary=vocabulary["ordinary"], **config["splits"]
    )
    if shifts:
        shifted, _ = build_shifted_datasets(
            datasets, domain, topology, vocabulary["names"], seed=config["splits"]["seed"]
        )
        datasets.update(shifted)
    return _label_splits(datasets)


def social_splits(
    topology: str, *, n_entities: int = 5, shifts: bool = False
) -> dict[str, TypedGraphDataset]:
    """Build the Social data, including the paired 4/5/6-entity chain control."""
    if n_entities not in (4, 5, 6) or (n_entities == 4 and topology != "chains"):
        raise ValueError("Social uses five or six entities, with four also available for chains")
    if shifts and n_entities == 4:
        raise ValueError("The four-entity chain control has no shifted evaluations")

    settings = json.loads(_CONFIG.read_text(encoding="utf-8"))["splits"]
    parent, _ = build_social_property_splits(topology, **settings)
    if n_entities == 4:
        return _label_splits(resize_chain_splits(parent, 4)[0])
    if n_entities == 6:
        if shifts:
            names, _ = build_social_property_splits(topology, name_split="disjoint", **settings)
            wording, _ = build_social_property_splits(topology, paraphrase=True, **settings)
            parent.update(names=names["test"], paraphrase=wording["test"])
        return _label_splits(parent)

    datasets, _ = resize_family_splits(parent, topology)
    if shifts:
        disjoint, _ = build_social_property_splits(topology, name_split="disjoint", **settings)
        names, _ = resize_family_splits(disjoint, topology)
        train = datasets["train"]
        if (train.graph_ids != names["train"].graph_ids or
                [r["text"] for r in train.examples] != [r["text"] for r in names["train"].examples]):
            raise ValueError("The new-name split changed training examples")
        used = {i for ids in train.graph_entity_ids for i in ids}
        if any(used.intersection(ids) for ids in names["test"].graph_entity_ids):
            raise ValueError("New-name evaluation reuses a training name")
        datasets.update(names=names["test"], paraphrase=_social_paraphrase(datasets["test"], topology))
    return _label_splits(datasets)


def _social_paraphrase(test: TypedGraphDataset, topology: str) -> TypedGraphDataset:
    """Reword each original five-entity test graph with its original rendering seed."""
    rows = []
    for graph, ids, graph_id in zip(test.graphs, test.graph_entity_ids, test.graph_ids):
        rng = _rng(0, _SOCIAL_SHIFT_PROTOCOL, topology, "paraphrase", graph_id, "render")
        texts = _descriptions("social", graph, ids, test.vocabulary, test.n_sentences, True, rng)
        rows.extend(dict(text=text, entity_ids=ids, adjacency=graph, graph_id=graph_id) for text in texts)
    if {r["text"] for r in rows} & {r["text"] for r in test.examples}:
        raise ValueError("A paraphrase duplicates ordinary test text")
    return replace(test, examples=rows)


def prompt_for(
    dataset: TypedGraphDataset, row: dict
) -> tuple[str, tuple[int, ...], tuple[tuple[int, int], ...]]:
    """Return full text, vocabulary IDs and half-open spans in the final question.

    IDs and spans follow adjacency tensor order. Explicit offsets avoid
    matching an identifier such as the variable 'a' inside ordinary prose.
    """
    ids = tuple(row["entity_ids"])
    if dataset.relation_names == RELATIONS["social"][0]:
        prompt, spans, _ = make_prompt(None, row["text"], dataset.vocabulary, ids)
    else:
        prompt, spans = row["prompt"], row["entity_spans"]
    if len(spans) != len(ids) or any(
        prompt[start:end] != dataset.vocabulary[i] for i, (start, end) in zip(ids, spans)
    ):
        raise ValueError("Question spans disagree with entity order")
    return prompt, ids, tuple(spans)

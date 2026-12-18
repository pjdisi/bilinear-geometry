"""Render five-entity graphs in Family, Math, Spatial and Transport.

Gold labels cover directed stated facts plus their explicit converses.
Recording spans during rendering disambiguates identifiers such as 'a'.
"""
from __future__ import annotations

import hashlib
import json
import random
import string

import torch

from .typed_graphs import TypedGraphDataset
from .semantic_domain_catalogue import get_cell, canonical_adjacency, validate_cell

VERSION = "semantic-domains-stated-five-v2"
INVERSE_PAIRS = ((0, 2), (1, 3))


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    allow_nan=False).encode()).hexdigest()


def render_template(template, source, target):
    """Render one fact and preserve exact source/target character spans."""
    text, spans = "", []
    for literal, field, spec, conversion in string.Formatter().parse(template):
        text += literal
        if field is not None:
            if field not in ("source", "target") or spec or conversion:
                raise ValueError("Only plain source/target placeholders are supported")
            name = source if field == "source" else target
            begin = len(text)
            text += name
            spans.append((field, begin, len(text)))
    if sorted(s[0] for s in spans) != ["source", "target"]:
        raise ValueError("Every fact must name each endpoint exactly once")
    return text, spans


def make_prompt(cell, sentence, vocabulary, ids, fact_spans=()):
    """Append the relationship question. The Social renderer passes cell=None."""
    if cell is None or cell.domain == "social":
        prefix = ("**Social relationships**\n"
                  "The following facts describe who likes whom and who trusts whom.\n"
                  "Determine the relationships between the named people.\n"
                  "**Facts:**\n")
    else:
        kind = {"family": "people", "math": "variables",
                "spatial": "objects", "transport": "places"}[cell.domain]
        prefix = (f"**{cell.domain.title()} relationships**\n"
                  f"{cell.context.strip()}\n"
                  f"Determine the stated relationships between the named {kind}.\n"
                  "**Facts:**\n")
    text = prefix + sentence + " What are the relationships between "
    query_spans = []
    for position, index in enumerate(ids):
        if position:
            text += " and " if position == len(ids) - 1 else ", "
        begin = len(text)
        text += vocabulary[index]
        query_spans.append((begin, len(text)))
    mentions = [(index, begin + len(prefix), end + len(prefix))
                for index, begin, end in fact_spans]
    mentions += [(index, begin, end) for index, (begin, end) in zip(ids, query_spans)]
    return text + "?", query_spans, mentions


def render_graph(cell, graph, ids, vocabulary, rng, *, paraphrase=False):
    facts = [(relation, i, j) for relation in (0, 1)
             for i, j in graph[relation].nonzero().tolist()]
    rng.shuffle(facts)
    text, mentions, render_records = "", [], []
    for relation, i, j in facts:
        spec = cell.relations[relation]
        reverse = bool(rng.randrange(2))
        if paraphrase:
            template = spec.paraphrase_reverse if reverse else spec.paraphrase_forward
        else:
            template = spec.reverse_template if reverse else spec.forward_template
        fact, spans = render_template(template, vocabulary[ids[i]], vocabulary[ids[j]])
        if text:
            text += " "
        offset = len(text)
        text += fact
        for role, begin, end in spans:
            mentions.append((ids[i if role == "source" else j], offset + begin, offset + end))
        render_records.append(dict(relation=relation, source=i, target=j,
                                   template=template, start=offset, end=len(text)))
    return text, mentions, render_records


def validate_example(row, cell, vocabulary):
    """Reconstruct stated edges from the actual rendered fact strings."""
    ids, graph = tuple(row["entity_ids"]), row["adjacency"]
    order = row["canonical_role_order"]
    if (len(ids) != 5 or ids != tuple(sorted(set(ids)))
            or any(type(i) is not int or not 0 <= i < len(vocabulary) for i in ids)
            or sorted(order) != list(range(5))):
        raise ValueError("Invalid entity identities or canonical role order")
    expected_graph = canonical_adjacency(cell)[:, order][:, :, order]
    if graph.dtype != torch.bool or not torch.equal(graph, expected_graph):
        raise ValueError("Gold graph differs from the saved paper template")
    expected_id = digest([cell.domain, cell.topology, cell.relation_names, ids, graph.tolist()])
    if row["graph_id"] != expected_id:
        raise ValueError("Labeled graph identity changed")
    recovered = torch.zeros_like(graph)
    last_end, fact_mentions = 0, []
    for record in row["render_records"]:
        r, i, j = record["relation"], record["source"], record["target"]
        if r not in (0, 1) or not (0 <= i < 5 and 0 <= j < 5):
            raise ValueError("Invalid fact endpoints or relation")
        spec = cell.relations[r]
        if record["template"] not in (spec.forward_template, spec.reverse_template,
                                      spec.paraphrase_forward, spec.paraphrase_reverse):
            raise ValueError("Unknown rendering template")
        expected, spans = render_template(record["template"], vocabulary[ids[i]], vocabulary[ids[j]])
        if row["text"][record["start"]:record["end"]] != expected:
            raise ValueError("Rendered text does not express its recorded edge")
        if record["start"] != last_end + bool(last_end) or recovered[r, i, j]:
            raise ValueError("Duplicate facts or unrecorded description content")
        recovered[r, i, j] = True
        fact_mentions.extend((ids[i if role == "source" else j],
            begin + record["start"], end + record["start"]) for role, begin, end in spans)
        last_end = record["end"]
    if last_end != len(row["text"]):
        raise ValueError("Unrecorded trailing description")
    recovered[2], recovered[3] = recovered[0].T, recovered[1].T
    if not torch.equal(recovered, graph):
        raise ValueError("Rendered facts and gold graph disagree")
    prompt, query_spans, mentions = make_prompt(cell, row["text"], vocabulary, ids, fact_mentions)
    if (row["prompt"] != prompt or row["entity_spans"] != query_spans
            or row["mention_spans"] != mentions):
        raise ValueError("Prompt, readout spans or fact mentions differ from the rendered facts")
    for index, begin, end in row["mention_spans"]:
        if row["prompt"][begin:end] != vocabulary[index]:
            raise ValueError("An entity span points outside its identifier")
    if len(row["entity_spans"]) != 5:
        raise ValueError("Readout must contain all five names")


def build_semantic_splits(domain, topology, *, vocabulary, seed=0, n_train=300,
                          n_validation=50, n_test=50, n_sentences=20, validate=True):
    """Sample disjoint labeled graphs from a fixed motif and render each graph.

    The vocabulary comes from the paper's tokenizer audit. Token counts are
    checked separately during feature extraction.
    """
    cell = get_cell(domain, topology)
    semantic_audit = validate_cell(cell)
    vocabulary = tuple(vocabulary)
    counts = (n_train, n_validation, n_test)
    if (len(vocabulary) < 7 or len(set(vocabulary)) != len(vocabulary)
            or any(not isinstance(v, str) or not v or v.strip() != v for v in vocabulary)
            or any(type(n) is not int or n < 1 for n in (*counts, n_sentences))):
        raise ValueError("Invalid vocabulary or split sizes")
    relation_names = tuple(r.key for r in cell.relations) + tuple(r.converse_key for r in cell.relations)
    if len(set(relation_names)) != 4:
        raise ValueError("Four distinct directed channel names are required")
    template = canonical_adjacency(cell)
    # Same identity assignments across comparable domains that use the same vocabulary.
    rng = random.Random(int(digest([VERSION, topology, seed, vocabulary]), 16))
    seen, datasets = set(), {}
    for split, count in zip(("train", "validation", "test"), counts):
        graphs, graph_ids, entity_ids, examples = [], [], [], []
        for _ in range(count):
            for attempt in range(100000):
                role_ids = rng.sample(range(len(vocabulary)), 5)
                order = sorted(range(5), key=lambda role: role_ids[role])
                ids = tuple(role_ids[role] for role in order)
                graph = template[:, order][:, :, order].clone().contiguous()
                structure_id = digest([ids, graph.tolist()])
                if structure_id not in seen:
                    seen.add(structure_id)
                    break
            else:
                raise ValueError("Cannot sample enough distinct labeled graphs")
            graph_id = digest([domain, topology, relation_names, ids, graph.tolist()])
            render_rng = random.Random(int(digest([VERSION, seed, domain, topology, graph_id]), 16))
            descriptions = set()
            for attempt in range(max(2000, n_sentences * 100)):
                text, fact_spans, records = render_graph(cell, graph, ids, vocabulary, render_rng)
                if text in descriptions:
                    continue
                descriptions.add(text)
                prompt, query_spans, mentions = make_prompt(cell, text, vocabulary, ids, fact_spans)
                row = dict(text=text, entity_ids=ids, adjacency=graph, graph_id=graph_id,
                           prompt=prompt, entity_spans=query_spans, mention_spans=mentions,
                           render_records=records, canonical_role_order=order)
                if validate:
                    validate_example(row, cell, vocabulary)
                examples.append(row)
                if len(descriptions) == n_sentences:
                    break
            else:
                raise ValueError("Not enough distinct descriptions")
            graphs.append(graph)
            graph_ids.append(graph_id)
            entity_ids.append(ids)
        datasets[split] = TypedGraphDataset(examples, graphs, tuple(graph_ids), tuple(entity_ids),
            n_sentences, vocabulary, relation_names, INVERSE_PAIRS)
    audit = dict(version=VERSION, domain=domain, topology=topology, seed=seed,
        relation_names=list(relation_names), inverse_pairs=[list(p) for p in INVERSE_PAIRS],
        n_entities=5, nonself_typed_decisions=80, vocabulary=list(vocabulary),
        graphs={s: len(d.graphs) for s, d in datasets.items()},
        descriptions={s: len(d) for s, d in datasets.items()},
        split_graph_ids_disjoint=True, all_renderings_grouped_by_graph=True,
        semantic_audit=semantic_audit, single_token_verified=False,
        readout="last token of each of five explicitly recorded post-description entity spans",
        target_scope=cell.target_scope,
        split_hashes={s: digest([[r["graph_id"], r["text"], r["prompt"], r["entity_spans"]]
                                  for r in d.examples]) for s, d in datasets.items()})
    audit["data_sha256"] = digest(audit)
    return datasets, audit

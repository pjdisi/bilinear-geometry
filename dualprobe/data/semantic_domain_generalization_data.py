"""Frozen-template new-name and new-wording evaluations; no fitting or calibration."""
from __future__ import annotations

from dataclasses import replace
import random
import torch
from .typed_graphs import TypedGraphDataset
from .semantic_domain_catalogue import get_cell, canonical_adjacency
from .semantic_domain_data import digest, render_graph, make_prompt, validate_example

VERSION = 'semantic-domains-generalization-five-v1'


def _render_rows(cell, graph, ids, graph_id, role_order, vocabulary, count, rng, paraphrase):
    rows, seen = [], set()
    for _ in range(max(2000, count * 100)):
        text, mentions, records = render_graph(cell, graph, ids, vocabulary, rng, paraphrase=paraphrase)
        if text in seen:
            continue
        seen.add(text)
        prompt, spans, mentions = make_prompt(cell, text, vocabulary, ids, mentions)
        row = dict(text=text, entity_ids=ids, adjacency=graph, graph_id=graph_id,
                   canonical_role_order=role_order, prompt=prompt, entity_spans=spans,
                   mention_spans=mentions, render_records=records)
        validate_example(row, cell, vocabulary)
        rows.append(row)
        if len(rows) == count:
            return rows
    raise ValueError('Insufficient distinct shifted descriptions')


def build_shifted_datasets(ordinary, domain, topology, heldout_vocabulary, seed=0):
    """Keep ordinary probes/data fixed; evaluate unseen identifiers and wording.

    Paraphrases use the exact original test graphs and entity orders. New-name
    graphs use the same canonical topology and test count with an entirely
    disjoint identifier pool. Both retain twenty descriptions per graph (or the
    input test dataset's explicit count). Gold remains directed stated facts.
    """
    cell = get_cell(domain, topology)
    original = ordinary['test']
    base = tuple(ordinary['train'].vocabulary)
    heldout = tuple(heldout_vocabulary)
    if (len(heldout) < 7 or len(set(heldout)) != len(heldout)
            or set(base) & set(heldout) or any(not x or x.strip() != x for x in heldout)):
        raise ValueError('Need at least seven distinct heldout identifiers disjoint from the entire training vocabulary')
    if any(tuple(d.vocabulary) != base for d in ordinary.values()):
        raise ValueError('Ordinary splits differ in vocabulary')
    vocabulary = base + heldout
    count, n_sentences = len(original.graphs), original.n_sentences
    rng = random.Random(int(digest([VERSION, domain, topology, seed, heldout, 'names']), 16))
    template = canonical_adjacency(cell)
    graphs, graph_ids, entity_ids, rows, seen = [], [], [], [], set()
    for _ in range(count):
        for _attempt in range(100000):
            role_ids = rng.sample(range(len(base), len(vocabulary)), 5)
            order = sorted(range(5), key=lambda r: role_ids[r])
            ids = tuple(role_ids[r] for r in order)
            graph = template[:, order][:, :, order].clone().contiguous()
            graph_id = digest([domain, topology, cell.relation_names, ids, graph.tolist()])
            if graph_id not in seen:
                seen.add(graph_id)
                break
        else:
            raise ValueError('Cannot generate enough distinct heldout-name graphs')
        render_rng = random.Random(int(digest([VERSION, seed, graph_id, 'names-render']), 16))
        rows.extend(_render_rows(cell, graph, ids, graph_id, order, vocabulary, n_sentences, render_rng, False))
        graphs.append(graph)
        graph_ids.append(graph_id)
        entity_ids.append(ids)
    names = TypedGraphDataset(rows, graphs, tuple(graph_ids), tuple(entity_ids), n_sentences,
                              vocabulary, original.relation_names, original.inverse_pairs)
    paraphrase_rows = []
    for i, (graph, ids, graph_id) in enumerate(zip(original.graphs, original.graph_entity_ids, original.graph_ids)):
        order = original.examples[i * n_sentences]['canonical_role_order']
        render_rng = random.Random(int(digest([VERSION, seed, domain, topology, graph_id, 'paraphrase']), 16))
        paraphrase_rows.extend(_render_rows(cell, graph, ids, graph_id, order, vocabulary, n_sentences, render_rng, True))
    paraphrase = replace(original, examples=paraphrase_rows, vocabulary=vocabulary)
    if {r['text'] for r in paraphrase_rows} & {r['text'] for r in original.examples}:
        raise ValueError('New-wording descriptions duplicate ordinary test wording')
    for a, b in zip(original.examples, paraphrase_rows):
        if not (a['graph_id'] == b['graph_id'] and a['entity_ids'] == b['entity_ids']
                and torch.equal(a['adjacency'], b['adjacency'])):
            raise ValueError('Paraphrase changed original heldout graph/order')
    datasets = dict(names=names, paraphrase=paraphrase)
    audit = dict(protocol=VERSION, domain=domain, topology=topology, seed=seed,
                 training_vocabulary=list(base), heldout_vocabulary=list(heldout),
                 names_disjoint_from_training_vocabulary=True,
                 paraphrase_same_test_graphs_and_entity_order=True,
                 no_shifted_training_or_calibration=True,
                 target_scope=cell.target_scope,
                 graphs_per_split=count, descriptions_per_graph=n_sentences,
                 split_hashes={s: digest([[r['graph_id'],r['text'],r['prompt'],r['entity_spans']]
                                         for r in d.examples]) for s,d in datasets.items()})
    audit['data_sha256'] = digest(audit)
    return datasets, audit

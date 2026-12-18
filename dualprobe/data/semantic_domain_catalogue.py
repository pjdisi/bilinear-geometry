"""Templates for five domains, including the semantic consistency checks.

The target contains each directed fact stated in the description and its
explicit converse. For symmetric or transitive predicates the consistency
checks also identify omitted implications. The underlying numbers, coordinates
and additional pedigree members do not appear in the model inputs.
"""
from __future__ import annotations

from dataclasses import dataclass
import copy
import hashlib
import json
import math
from typing import Any

import torch

from .five_entity_families import canonical_five_entity_adjacency, family_signature
from .social_properties import SOCIAL_PROPERTY_CONDITIONS


CATALOGUE_VERSION = "semantic-domain-catalogue-v2"
DOMAINS = ("social", "family", "math", "spatial", "transport")
TOPOLOGIES = SOCIAL_PROPERTY_CONDITIONS
INVERSE_PAIRS = ((0, 2), (1, 3))
TARGET_SCOPE = "directed_stated_facts_plus_explicit_converses"


@dataclass(frozen=True)
class RelationSpec:
    key: str
    converse_key: str
    forward_template: str
    reverse_template: str
    paraphrase_forward: str
    paraphrase_reverse: str
    symmetric: bool = False
    transitive: bool = False

    def render(self, source: str, target: str, *, reverse: bool = False,
               paraphrase: bool = False) -> str:
        template = ((self.paraphrase_reverse if reverse else self.paraphrase_forward)
                    if paraphrase else
                    (self.reverse_template if reverse else self.forward_template))
        return template.format(source=source, target=target)


@dataclass(frozen=True)
class CellSpec:
    domain: str
    topology: str
    relations: tuple[RelationSpec, RelationSpec]
    entity_kind: str
    world: dict[str, Any]
    predicate_kinds: tuple[str, str]
    predicate_parameters: tuple[dict[str, Any], dict[str, Any]]
    notes: tuple[str, ...]
    context: str
    target_scope: str = TARGET_SCOPE
    status: str = "ready_statement_scope"

    @property
    def relation_names(self) -> tuple[str, str, str, str]:
        first, second = self.relations
        return first.key, second.key, first.converse_key, second.converse_key

    @property
    def inverse_pairs(self) -> tuple[tuple[int, int], ...]:
        return INVERSE_PAIRS


def _relation(key, converse, forward, reverse, paraphrase_forward=None,
              paraphrase_reverse=None, *, symmetric=False, transitive=False):
    return RelationSpec(key, converse, forward, reverse,
                        paraphrase_forward or forward,
                        paraphrase_reverse or reverse, symmetric, transitive)


_LIKES = _relation("likes", "liked_by", "{source} likes {target}.",
                   "{target} is liked by {source}.",
                   "{source} is fond of {target}.",
                   "{target} appeals to {source}.")
_TRUSTS = _relation("trusts", "trusted_by", "{source} trusts {target}.",
                    "{target} is trusted by {source}.",
                    "{source} has confidence in {target}.",
                    "{target} is considered trustworthy by {source}.")
_PARENT = _relation("parent_of", "child_of", "{source} is a parent of {target}.",
                    "{target} is a child of {source}.",
                    "{source} has {target} as a child.",
                    "{target} has {source} as a parent.")
_SIBLING = _relation("sibling_of", "has_sibling", "{source} is a sibling of {target}.",
                     "{target} has {source} as a sibling.",
                     "{source} is one of {target}'s siblings.",
                     "{target} has a sibling named {source}.", symmetric=True)
_BUS = _relation("direct_bus_to", "direct_bus_from",
                 "A direct bus runs from {source} to {target}.",
                 "{target} receives a direct bus from {source}.",
                 "There is a nonstop bus service from {source} to {target}.",
                 "{target} can be reached from {source} on a direct bus.")
_TRAIN = _relation("direct_train_to", "direct_train_from",
                   "A direct train runs from {source} to {target}.",
                   "{target} receives a direct train from {source}.",
                   "There is a nonstop train service from {source} to {target}.",
                   "{target} can be reached from {source} on a direct train.")
_SUCCESSOR = _relation("successor", "predecessor",
                       "{target} equals {source} plus one.",
                       "{source} equals {target} minus one.",
                       "{target} is one greater than {source}.",
                       "{source} is one less than {target}.")
_DOUBLE = _relation("double", "half", "{target} is twice {source}.",
                    "{source} is half of {target}.",
                    "{target} equals two times {source}.",
                    "{source} equals {target} divided by two.")
_ADD_FOUR = _relation("plus_four", "minus_four",
                      "{target} equals {source} plus four.",
                      "{source} equals {target} minus four.",
                      "{target} is four greater than {source}.",
                      "{source} is four less than {target}.")
_EQUALS = _relation("equals", "equal_to",
                    "{source} equals {target}.",
                    "{target} has the same value as {source}.",
                    "{source} is equal to {target}.",
                    "{target}'s value is the same as that of {source}.", symmetric=True, transitive=True)
_DIVIDES = _relation("divides", "multiple_of",
                     "{source} divides {target}.",
                     "{target} is a multiple of {source}.",
                     "{source} goes into {target} exactly.",
                     "{target} can be divided by {source} with no remainder.", transitive=True)
_MULTIPLE = _relation("multiple_of", "divides",
                      "{source} is a multiple of {target}.",
                      "{target} divides {source}.",
                      "{source} can be divided by {target} with no remainder.",
                      "{target} goes into {source} exactly.", transitive=True)
_NEXT_TO = _relation("next_to", "has_next_to",
                     "{source} is next to {target}.",
                     "{target} has {source} next to it.",
                     "{source} is adjacent to {target}.",
                     "{target} has {source} as a neighbor.", symmetric=True)
_ABOVE = _relation("above", "below",
                   "{source} is above {target}.",
                   "{target} is below {source}.",
                   "{source} is higher than {target}.",
                   "{target} is lower than {source}.", transitive=True)


def _template_edges(topology):
    adjacency = canonical_five_entity_adjacency(topology)
    return tuple(tuple(tuple(pair) for pair in channel.nonzero().tolist())
                 for channel in adjacency[:2])


def _family_world(topology):
    """Construct a finite acyclic pedigree, including unmentioned relatives.

    Private common parents witness stated sibling relationships. They are not
    text entities and introduce no extra query candidates or gender labels.
    """
    first, second = _template_edges(topology)
    nodes = [f"person_{i}" for i in range(5)]
    parents = []
    if topology in {"cycles", "many_to_many"}:
        count = 3 if topology == "cycles" else 4
        parents.extend(("shared_parent", nodes[i]) for i in range(count))
        parents.extend((nodes[i], nodes[j]) for i, j in second)
        kinds = ("sibling", "parent")
        relations = (_SIBLING, _PARENT)
    else:
        parents.extend((nodes[i], nodes[j]) for i, j in first)
        for i, j in second:
            common_parent = f"shared_parent_{i}_{j}"
            parents.extend(((common_parent, nodes[i]), (common_parent, nodes[j])))
        kinds = ("parent", "sibling")
        relations = (_PARENT, _SIBLING)
    world = dict(kind="pedigree", entities=nodes,
                 parent_edges=[list(edge) for edge in parents],
                 sibling_definition="distinct people sharing at least one parent",
                 gender_roles_assigned=False)
    return relations, world, kinds


def _math_cell(topology):
    # Values are assigned to canonical semantic slots, never experimental IDs.
    if topology == "chains":
        return (_SUCCESSOR, _DOUBLE), [10, 11, 12, 24, 48], ("affine", "affine"), ({"a": 1, "b": 1}, {"a": 2, "b": 0})
    if topology == "cycles":
        return (_EQUALS, _SUCCESSOR), [0, 0, 0, 1, 2], ("equal_value", "affine"), ({}, {"a": 1, "b": 1})
    if topology == "commuting":
        return (_SUCCESSOR, _ADD_FOUR), [0, 1, 2, 4, 5], ("affine", "affine"), ({"a": 1, "b": 1}, {"a": 1, "b": 4})
    if topology == "noncommuting":
        return (_SUCCESSOR, _DOUBLE), [20, 21, 22, 10, 11], ("affine", "affine"), ({"a": 1, "b": 1}, {"a": 2, "b": 0})
    if topology in {"one_to_many", "many_to_one"}:
        inverse = topology == "many_to_one"
        return (_MULTIPLE if inverse else _DIVIDES, _SUCCESSOR), [3, 15, 21, 22, 23], ("multiple" if inverse else "divisor", "affine"), ({}, {"a": 1, "b": 1})
    return (_DIVIDES, _SUCCESSOR), [3, 5, 30, 45, 46], ("divisor", "affine"), ({}, {"a": 1, "b": 1})


def _spatial_cell(topology):
    # The proximity convention is a hidden consistency witness, not extra text.
    # Above compares vertical positions; horizontal alignment is not required.
    layouts = {
        "chains": [[0, 3], [1, 3], [2, 3], [2, 1.5], [2, 0]],
        "cycles": [[0, 3], [1, 3], [.5, 2.2], [.5, .7], [.5, -.8]],
        "commuting": [[0, 2], [1, 2], [2, 2], [0, 0], [1, 0]],
        "noncommuting": [[0, 0], [1, 0], [2, 0], [0, 2], [1, 2]],
        "one_to_many": [[0, 3], [-1, 3], [1, 3], [1, 1.5], [1, 0]],
        "many_to_one": [[0, 3], [-1, 3], [1, 3], [1, 1.5], [1, 0]],
        "many_to_many": [[0, 1], [1, 0], [0, 0], [1, 1], [1, -1.5]],
    }
    return (_NEXT_TO, _ABOVE), layouts[topology], ("nearby", "above"), ({"maximum_distance": 1.1}, {})


def get_cell(domain: str, topology: str) -> CellSpec:
    """Return a fresh witness, preventing accidental mutation across callers."""
    if domain not in DOMAINS or topology not in TOPOLOGIES:
        raise ValueError(f"Unknown semantic cell: {domain}/{topology}")
    notes = ["Relation pairs may vary by topology: this catalogue tests coverage, not an isolated topology intervention.",
             "Gold contains directed stated facts and explicit converses; unstated semantic implications are audited separately."]
    if domain in {"social", "transport"}:
        relations = (_LIKES, _TRUSTS) if domain == "social" else (_BUS, _TRAIN)
        world = dict(kind="declared_relations", entities=list(range(5)),
                     relation_edges=[[list(pair) for pair in edges] for edges in _template_edges(topology)])
        kinds, parameters = ("declared", "declared"), ({"channel": 0}, {"channel": 1})
        entity_kind = "people" if domain == "social" else "places"
        context = ("The following facts describe relations among people." if domain == "social" else
                   "The facts describe direct bus and train services between fictional places.")
    elif domain == "family":
        relations, world, kinds = _family_world(topology)
        parameters, entity_kind = ({}, {}), "people"
        context = "The facts describe family relationships."
        notes.extend(("Siblinghood is semantically symmetric and can include half-siblings. The supervised orientations are selected stated facts, not the complete kinship graph.",
                      "The unchanged signed Polar target adapter is a directed-statement adaptation for this symmetric predicate; it is not a symmetry-aware kinship decoder.",
                      "Anonymous parents can witness sibling relationships; named participants need not exhaust the family. No gender roles are inferred from names."))
        if topology in {"cycles", "many_to_many"}:
            if topology == "cycles":
                notes.append("The strict directed cycle belongs to the stated graph only; the full sibling relation also contains its reverse edges.")
    elif domain == "math":
        relations, values, kinds, parameters = _math_cell(topology)
        world, entity_kind = dict(kind="integers", entities=list(range(5)), values=values), "variables"
        context = "The facts describe mathematical relationships between variables."
        notes.append("Latent integer values certify consistency but are not experimental entity labels or text inputs.")
        if topology == "cycles":
            notes.extend(("Distinct variable identifiers can have equal values. The equality cycle and successor tail are selected stated facts; equality reversals and additional true successor edges are omitted and audited.",
                          "Equality is symmetric and reflexive. Primitive self-pairs remain excluded, and the unchanged signed Polar targets apply to stated orientations, not a full equality relation."))
    else:
        relations, points, kinds, parameters = _spatial_cell(topology)
        world, entity_kind = dict(kind="plane", entities=list(range(5)), points=points,
            next_to_convention="distinct locations at Euclidean distance at most 1.1 in the hidden witness",
            above_convention="strictly greater vertical coordinate; horizontal alignment is not required"), "objects"
        context = "The facts describe where the labeled objects are."
        notes.extend(("Latent coordinates certify the stated facts but are not rendered. The proximity radius is an audit convention for next-to, not a universal lexical definition.",
                      "Next-to is symmetric and above is transitive. Gold preserves stated orientations only; reverse and additional true spatial edges are reported separately.",
                      "The signed Polar targets concern directed statement orientations; they are not a symmetry-aware decoder of complete spatial truth."))
    return CellSpec(domain, topology, relations, entity_kind, copy.deepcopy(world),
                    kinds, copy.deepcopy(parameters), tuple(notes), context)


def list_cells() -> tuple[CellSpec, ...]:
    return tuple(get_cell(domain, topology) for domain in DOMAINS for topology in TOPOLOGIES)


def canonical_adjacency(cell: CellSpec) -> torch.Tensor:
    return canonical_five_entity_adjacency(cell.topology)


def _predicate(cell: CellSpec, relation: int, source: int, target: int) -> bool:
    kind, parameters, world = cell.predicate_kinds[relation], cell.predicate_parameters[relation], cell.world
    if kind == "declared":
        return [source, target] in world["relation_edges"][parameters["channel"]]
    if kind in {"parent", "sibling"}:
        first, second = world["entities"][source], world["entities"][target]
        parents = {tuple(edge) for edge in world["parent_edges"]}
        def siblings(a, b):
            return a != b and bool({p for p, c in parents if c == a} & {p for p, c in parents if c == b})
        if kind == "parent":
            return (first, second) in parents
        return siblings(first, second)
    if kind in {"affine", "equal_value", "divisor", "multiple"}:
        first, second = world["values"][source], world["values"][target]
        if kind == "equal_value":
            return first == second
        if kind == "affine":
            value = parameters["a"] * first + parameters["b"]
            return value == second
        if kind == "multiple":
            first, second = second, first
        return first > 0 and second > 0 and second % first == 0
    first, second = world["points"][source], world["points"][target]
    if kind == "nearby":
        return source != target and math.dist(first, second) <= parameters["maximum_distance"]
    if kind == "above":
        return first[1] > second[1]
    raise ValueError(f"Unknown semantic predicate: {kind}")


def semantic_adjacency(cell: CellSpec, *, include_self: bool = False) -> torch.Tensor:
    """Evaluate every pair in the latent world, independently of stated labels."""
    adjacency = torch.zeros((4, 5, 5), dtype=torch.bool)
    for relation in range(2):
        for source in range(5):
            for target in range(5):
                if include_self or source != target:
                    adjacency[relation, source, target] = _predicate(cell, relation, source, target)
        adjacency[relation + 2] = adjacency[relation].T
    return adjacency


def _logical_closure(cell, forward):
    """Sound declared-rule closure, distinct from the chosen world's truth.

    This is not a complete solver for arithmetic or spatial entailment.
    Its extra edges follow from symmetry, transitivity, shared parenthood,
    or equality substitution in the statements themselves.
    """
    result = forward.clone()
    diagonal = torch.eye(5, dtype=torch.bool)
    names = [relation.key for relation in cell.relations]
    for _ in range(50):
        before = result.clone()
        for index, relation in enumerate(cell.relations):
            if relation.symmetric:
                result[index] = result[index] | result[index].T
            if relation.transitive:
                result[index] |= result[index].long() @ result[index].long() > 0
        if cell.domain == "family" and "parent_of" in names:
            parents = result[names.index("parent_of")]
            result[names.index("sibling_of")] |= parents.T.long() @ parents.long() > 0
        if "equals" in names:
            equals = result[names.index("equals")] | diagonal
            for index in range(2):
                result[index] |= equals.long() @ result[index].long() @ equals.long() > 0
        result &= ~diagonal[None]
        if torch.equal(before, result):
            return result
    raise AssertionError("Finite semantic closure did not converge")


def _validate_world(cell):
    world = cell.world
    if len(world.get("entities", ())) != 5 or len(set(world["entities"])) != 5:
        raise ValueError("A semantic world requires five distinct named entities")
    if world["kind"] == "integers":
        values = world.get("values", ())
        if len(values) != 5 or any(type(x) is not int for x in values):
            raise ValueError("Math witnesses require five integer values; distinct identifiers may share values")
    elif world["kind"] == "plane":
        points = world.get("points", ())
        if (len(points) != 5 or any(len(point) != 2 or not all(math.isfinite(x) for x in point) for point in points)
                or len({tuple(point) for point in points}) != 5):
            raise ValueError("Spatial witnesses require five distinct finite points")
    elif world["kind"] == "pedigree":
        edges = [tuple(edge) for edge in world["parent_edges"]]
        if len(edges) != len(set(edges)) or any(parent == child for parent, child in edges):
            raise ValueError("Pedigree parent edges must be distinct and nonself")
        nodes = set(world["entities"]) | {node for edge in edges for node in edge}
        if any(sum(child == node for _, child in edges) > 2 for node in nodes):
            raise ValueError("Pedigree witness assigns more than two parents")
        children = {node: [] for node in nodes}
        for parent, child in edges:
            children[parent].append(child)
        active, finished = set(), set()
        def visit(node):
            if node in active:
                raise ValueError("Pedigree ancestry must be acyclic")
            if node in finished:
                return
            active.add(node)
            for child in children[node]:
                visit(child)
            active.remove(node)
            finished.add(node)
        for node in nodes:
            visit(node)
    elif world["kind"] != "declared_relations":
        raise ValueError("Unknown world kind")


def validate_cell(cell: CellSpec) -> dict[str, Any]:
    """Validate stated facts and separately expose semantic closure omissions."""
    if cell.domain not in DOMAINS or cell.topology not in TOPOLOGIES:
        raise ValueError("Unknown catalogue cell")
    if cell.target_scope != TARGET_SCOPE or len(cell.relations) != 2 or len(set(cell.relation_names)) != 4:
        raise ValueError("Expected two primitive channels and distinct explicit converse labels")
    _validate_world(cell)
    gold, full = canonical_adjacency(cell), semantic_adjacency(cell)
    unsupported = gold[:2] & ~full[:2]
    if unsupported.any():
        raise ValueError(f"Stated facts are false in {cell.domain}/{cell.topology}: {unsupported.nonzero().tolist()}")
    omitted = full[:2] & ~gold[:2]
    logical = _logical_closure(cell, gold[:2])
    if (logical & ~full[:2]).any():
        raise ValueError("Chosen world violates a declared implication of its statements")
    symmetry = {relation.key: relation.symmetric for relation in cell.relations}
    for index, relation in enumerate(cell.relations):
        if relation.symmetric and not torch.equal(full[index], full[index].T):
            raise ValueError("A declared symmetric predicate is not symmetric in its world")
        for template in (relation.forward_template, relation.reverse_template,
                         relation.paraphrase_forward, relation.paraphrase_reverse):
            if template.count("{source}") != 1 or template.count("{target}") != 1:
                raise ValueError("Every rendering must retain each original role exactly once")
            template.format(source="EntityA", target="EntityB")
    payload = dict(domain=cell.domain, topology=cell.topology,
                   relation_names=list(cell.relation_names), world=cell.world,
                   predicate_kinds=list(cell.predicate_kinds), predicate_parameters=list(cell.predicate_parameters),
                   target_scope=cell.target_scope)
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    def edge_rows(mask):
        return [dict(relation=cell.relations[r].key, source=i, target=j)
                for r, i, j in mask.nonzero().tolist()]
    omitted_rows = edge_rows(omitted)
    reverse_mask = torch.stack([gold[r].T & ~gold[r] if relation.symmetric else torch.zeros_like(gold[r])
                                for r, relation in enumerate(cell.relations)])
    implied_rows = edge_rows(logical & ~gold[:2])
    witness_rows = edge_rows(full[:2] & ~logical)
    return dict(version=CATALOGUE_VERSION, domain=cell.domain, topology=cell.topology,
                status=cell.status, target_scope=cell.target_scope,
                relation_names=list(cell.relation_names), inverse_pairs=[list(pair) for pair in INVERSE_PAIRS],
                all_stated_edges_semantically_true=True,
                exact_full_semantics=bool(torch.equal(gold, full)),
                semantic_symmetry=symmetry,
                semantic_transitivity={relation.key: relation.transitive for relation in cell.relations},
                omitted_semantic_forward_edge_count=len(omitted_rows),
                omitted_semantic_forward_edges=omitted_rows,
                omitted_symmetric_closure_edges=edge_rows(reverse_mask),
                omitted_logically_implied_forward_edges=implied_rows,
                omitted_logically_implied_forward_edge_count=len(implied_rows),
                additional_witness_forward_edges=witness_rows,
                additional_witness_forward_edge_count=len(witness_rows),
                logical_closure_scope="symmetry, transitivity, common-parent siblinghood and equality substitution; a sound subset, not a complete entailment solver",
                full_world_scope="all true edges in this chosen consistency witness; additional witness edges are not asserted to follow from the stated facts alone",
                semantic_self_edges_excluded=int(semantic_adjacency(cell, include_self=True).diagonal(dim1=-2, dim2=-1).sum()),
                distinct_latent_values=(len(set(cell.world["values"])) if cell.world["kind"] == "integers" else None),
                n_forward_facts=int(gold[:2].sum()), n_nonself_typed_decisions=80,
                signature=family_signature(gold), witness_sha256=digest,
                numerical_tolerance=0,
                latent_world_rendered=False, notes=list(cell.notes))


def validate_catalogue() -> dict[str, Any]:
    audits = [validate_cell(cell) for cell in list_cells()]
    return dict(version=CATALOGUE_VERSION, target_scope=TARGET_SCOPE,
                n_domains=len(DOMAINS), n_topologies=len(TOPOLOGIES), n_cells=len(audits),
                all_stated_edges_semantically_true=all(row["all_stated_edges_semantically_true"] for row in audits),
                exact_full_semantic_cells=sum(row["exact_full_semantics"] for row in audits), cells=audits)

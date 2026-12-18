"""Dual, Polar and the unnormalized Bilinear control.

Polar architecture adapted from pjdisi/DualProbe, commit
69b5c5750f27ace13871fdc8f67d57169500fa1c. The paper uses Euclidean distances.
"""
import math
from numbers import Integral

import torch
from torch import nn
from torch.nn import functional as F

from .paths import _word, compose_log_probabilities


class _ProjectedEntities(nn.Module):
    def __init__(self, input_dim, rank, n_relations, normalize, temperature):
        super().__init__()
        for name, value in (("input_dim", input_dim), ("rank", rank), ("n_relations", n_relations)):
            if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if not isinstance(normalize, bool):
            raise ValueError("normalize must be Boolean")
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("Temperature must be positive and finite")
        self.input_dim = int(input_dim)
        self.rank = int(rank)
        self.n_relations = int(n_relations)
        self.normalize = normalize
        self.temperature = float(temperature)
        # Construct and initialize U first, so the same seed gives identical
        # projections for all models and endpoint normalization conditions.
        self.projection = nn.Linear(self.input_dim, self.rank, bias=False)
        nn.init.uniform_(self.projection.weight, -1e-4, 1e-4)

    def project(self, x):
        if x.ndim != 3 or x.shape[-1] != self.input_dim:
            raise ValueError("Inputs must have shape [batch, N, input_dim]")
        z = self.projection(x)
        return F.normalize(z, dim=-1, eps=1e-12) if self.normalize else z

    def _check_projected(self, z):
        if z.ndim != 3 or z.shape[-1] != self.rank:
            raise ValueError("Projected entities must have shape [batch, N, rank]")

    def score(self, x, word):
        return self.score_projected(self.project(x), word)

    def forward(self, x, word):
        return self.score(x, word)


class QKCosine(_ProjectedEntities):
    """Common U, relation-specific source Q and destination K, cosine readout.

    ``z_i = U h_i``; ``score_r(i,j) = cosine(Q_r z_i, K_r z_j) / T``.
    Q and K are independent rank-by-rank matrices. Normalization is applied
    after the role maps. There are no biases, tied inverses, or symmetry
    constraints. Orthogonal initialization does not constrain optimization.
    ``score_projected`` returns *log destination probabilities*, including
    for one-hop words, so all words use the same stochastic path semantics.
    """

    composition_family = "endpoint_probability_paths"
    kind = "qk_cosine"

    def __init__(self, input_dim, rank, n_relations, temperature=.1):
        super().__init__(input_dim, rank, n_relations, False, temperature)
        self.query_matrices = nn.Parameter(torch.empty(n_relations, rank, rank))
        self.key_matrices = nn.Parameter(torch.empty(n_relations, rank, rank))
        for matrices in (self.query_matrices, self.key_matrices):
            for matrix in matrices:
                nn.init.orthogonal_(matrix)

    def normalized_roles_projected(self, z):
        """Unit source and target vectors used for both training and Figure 2."""
        self._check_projected(z)
        # Row-vector convention: z @ Q.T represents the column-vector Q z.
        query = F.normalize(torch.einsum("bnd,red->brne", z, self.query_matrices),
                            dim=-1, eps=1e-12)
        key = F.normalize(torch.einsum("bnd,red->brne", z, self.key_matrices),
                          dim=-1, eps=1e-12)
        return query, key

    def onehop_logits_projected(self, z):
        query, key = self.normalized_roles_projected(z)
        return torch.einsum("brnd,brmd->brnm", query, key) / self.temperature

    def score_projected(self, z, word):
        logp = F.log_softmax(self.onehop_logits_projected(z), dim=-1)
        return compose_log_probabilities(logp, (word,))[0]


class PolarProbe(nn.Module):
    """Euclidean distances and projections onto learned relation directions."""

    def __init__(self, in_dim, rank, n_relations):
        super().__init__()
        self.proj = nn.Linear(in_dim, rank, bias=False)
        self.n_relations = n_relations
        self.relation_dirs = nn.Parameter(torch.empty(n_relations, rank))

        nn.init.uniform_(self.proj.weight, -0.0001, 0.0001)
        nn.init.uniform_(self.relation_dirs, -0.0001, 0.0001)

    def forward(self, x):
        return self.proj(x)

    def distances(self, x):
        z = self(x)
        return torch.cdist(z, z)

    def relation_scores(self, x):
        z = self(x)
        # At [i, j] this is z_i - z_j. The paper's forward u_r is
        # -relation_dirs[r], so both sign conventions give the same cosine.
        diff = z.unsqueeze(-2) - z.unsqueeze(-3)
        diff = F.normalize(diff, p=2, dim=-1)
        directions = F.normalize(self.relation_dirs, p=2, dim=-1)
        return torch.einsum("...nmd,cd->...cnm", diff, directions)


def initialize_v2(probe, in_dim, rank, n_relations, seed):
    """Match legacy CPU initialization, including QR-initialized prototypes."""
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        linear = nn.Linear(rank, in_dim, bias=False)
        nn.init.uniform_(linear.weight, -0.0001, 0.0001)
        directions, _ = torch.linalg.qr(torch.rand(rank, n_relations))
        with torch.no_grad():
            probe.proj.weight.copy_(linear.weight.T)
            if hasattr(probe, 'relation_dirs'):
                if directions.shape != (rank, n_relations):
                    raise ValueError('V2 QR initialization requires rank >= n_relations')
                probe.relation_dirs.copy_(directions.T)


class SharedBilinear(_ProjectedEntities):
    """One U and independent W_r, with unrestricted learned matrix products.

    ``score(i,j,word) = z_i W_r1 ... W_rk z_j.T / temperature``.
    Orthogonality is an initialization, never a training constraint. No tying,
    inverses, symmetry, intermediate normalization, or word-specific biases.
    The Social rank control uses unnormalized projected entities.
    """

    def __init__(self, input_dim, rank, n_relations, normalize=True, temperature=.1):
        super().__init__(input_dim, rank, n_relations, normalize, temperature)
        self.relation_matrices = nn.Parameter(torch.empty(self.n_relations, self.rank, self.rank))
        for matrix in self.relation_matrices:
            nn.init.orthogonal_(matrix)

    def operator(self, word):
        word = _word(word, self.n_relations)
        if not word:
            return torch.eye(self.rank, dtype=self.relation_matrices.dtype,
                             device=self.relation_matrices.device)
        product = self.relation_matrices[word[0]]
        for relation in word[1:]:
            product = product @ self.relation_matrices[relation]
        return product

    def score_projected(self, z, word):
        self._check_projected(z)
        return z @ self.operator(word) @ z.transpose(-1, -2) / self.temperature


def make_probe(kind, input_dim, rank, n_relations, inverse_pairs, *, seed=0, temperature=0.1):
    """Use the original CPU initialization before moving the probe to the device."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        if kind == "qk_cosine":
            return QKCosine(input_dim, rank, n_relations, temperature=temperature)
        if kind == "polar":
            model = PolarProbe(input_dim, rank, len(inverse_pairs))
            initialize_v2(model, input_dim, rank, len(inverse_pairs), seed)
            return model
        if kind == "shared_raw":
            return SharedBilinear(input_dim, rank, n_relations, normalize=False,
                                  temperature=temperature)
        raise ValueError(f"Unknown probe {kind!r}")

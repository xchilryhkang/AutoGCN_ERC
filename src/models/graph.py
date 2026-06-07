import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class EnhancedFilterModule(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.gate = nn.Sequential(nn.Linear(hidden_size, hidden_size), nn.Sigmoid())

    def forward(self, x):
        return self.gate(x) * x


class DynamicSymmetricLowHighAutoGCN(nn.Module):
    """Dynamic symmetric low/high AutoGCN-style graph filtering block.

    Inputs:
        x:   [B, L, D] node/utterance representations.
        adj: [B, L, L] semantic adjacency. Values 1..5 are relation IDs
             (self / intra-past / intra-future / inter-future / inter-past),
             not edge weights.

    The block converts relation IDs into a binary undirected mask, removes self
    loops, learns dynamic non-negative symmetric edge weights inside that mask,
    then applies graph filters.

    Two experimental axes (defaults reproduce the original behaviour):

      filter_mode:
        - "dual" : low + high filters combined by a complementary gate (baseline)
        - "low"  : low-pass filter only (no gate)
        - "high" : high-pass filter only (no gate)

      base_mode:
        - "overparam": K=num_bases bases, alpha = fixed linspace over
                       [-alpha_eps, 1+alpha_eps], gamma learnable (ReLU at forward)
        - "single"   : K=1, a single learnable alpha per branch, alpha = sigmoid(theta)
    """

    def __init__(
        self,
        nfeat,
        nhid,
        num_bases=32,
        edge_hidden=None,
        eps=1e-8,
        alpha_eps=0.0,
        use_dynamic_edges=True,
        use_residual=True,
        negative_slope=0.2,
        filter_mode="dual",
        base_mode="overparam",
    ):
        super().__init__()
        assert filter_mode in ("dual", "low", "high"), filter_mode
        assert base_mode in ("overparam", "single"), base_mode
        self.nfeat = nfeat
        self.nhid = nhid
        self.num_bases = num_bases
        self.eps = eps
        self.alpha_eps = alpha_eps
        self.use_dynamic_edges = use_dynamic_edges
        self.use_residual = use_residual
        self.negative_slope = negative_slope
        self.filter_mode = filter_mode
        self.base_mode = base_mode
        self.branches = ["low", "high"] if filter_mode == "dual" else [filter_mode]

        # Memory-safe factorized dynamic edge scorer (independent of filter/base mode).
        edge_hidden = edge_hidden or min(max(nhid // 4, 32), 128)
        self.edge_proj = nn.Sequential(
            nn.Linear(nfeat, edge_hidden),
            nn.LeakyReLU(negative_slope=negative_slope),
            nn.Linear(edge_hidden, edge_hidden),
            nn.LeakyReLU(negative_slope=negative_slope),
        )
        self.edge_bias = nn.Linear(edge_hidden, 1, bias=False)
        self.edge_temperature = nn.Parameter(torch.tensor(1.0))

        # Per-branch feature projection (only the active branches are built).
        if "low" in self.branches:
            self.low_linear = nn.Linear(nfeat, nhid, bias=False)
        if "high" in self.branches:
            self.high_linear = nn.Linear(nfeat, nhid, bias=False)
        self.residual_proj = nn.Identity() if nfeat == nhid else nn.Linear(nfeat, nhid, bias=False)

        # Filter coefficients.
        if base_mode == "overparam":
            # Fixed alpha linspace + learnable gamma (AutoGCN repo style).
            alpha_values = torch.linspace(-alpha_eps, 1.0 + alpha_eps, steps=num_bases, dtype=torch.float32)
            self.register_buffer("alpha_values", alpha_values)
            if "low" in self.branches:
                self.low_gamma = nn.Parameter(torch.full((num_bases,), 1.0 / float(num_bases)))
            if "high" in self.branches:
                self.high_gamma = nn.Parameter(torch.full((num_bases,), 1.0 / float(num_bases)))
        else:
            # K=1: a single learnable alpha per branch, alpha = sigmoid(theta), theta init 0 -> alpha=0.5.
            if "low" in self.branches:
                self.low_alpha_logit = nn.Parameter(torch.zeros(()))
            if "high" in self.branches:
                self.high_alpha_logit = nn.Parameter(torch.zeros(()))

    @staticmethod
    def _semantic_adj_to_mask(adj):
        """Convert a semantic adjacency / relation-id matrix into an undirected edge mask.

        Relation IDs (1 = self-loop, 2..5 = temporal speaker relations) encode
        edge types, not edge weights, so they must not be fed into the graph
        filter as numeric weights. Here we keep only their support as a 0/1 mask.
        Already-binary adjacency matrices are also supported.
        """
        adj_float = adj.float()
        max_per_graph = adj_float.detach().amax(dim=(-1, -2), keepdim=True)
        multi_rel_mask = (adj_float > 1).float()   # relation-id graph: remove self-loop ID=1
        binary_mask = (adj_float > 0).float()      # binary graph: keep edges, remove diagonal below
        use_multi = (max_per_graph > 1).float()
        mask = use_multi * multi_rel_mask + (1.0 - use_multi) * binary_mask

        # Remove self-loops; the low/high filters already have the I term.
        length = adj.size(-1)
        eye = torch.eye(length, device=adj.device, dtype=mask.dtype).unsqueeze(0)
        mask = mask * (1.0 - eye)

        # Force undirected support.
        mask = ((mask + mask.transpose(-1, -2)) > 0).float()
        return mask

    def _dynamic_symmetric_adj(self, x, semantic_adj):
        mask = self._semantic_adj_to_mask(semantic_adj).to(x.device)
        if self.use_dynamic_edges:
            z = self.edge_proj(x)
            z = F.normalize(z, p=2, dim=-1)
            sim = torch.bmm(z, z.transpose(1, 2))                 # symmetric pair score z_i^T z_j
            bias = self.edge_bias(z).squeeze(-1)
            scores = sim + 0.5 * (bias.unsqueeze(1) + bias.unsqueeze(2))   # symmetric node bias
            temperature = F.softplus(self.edge_temperature).clamp_min(1e-4)
            weights = torch.sigmoid(scores / temperature)
            adj = weights * mask
        else:
            adj = mask
        adj = 0.5 * (adj + adj.transpose(-1, -2))
        return adj

    def _normalize_adj(self, adj):
        degree = adj.sum(dim=-1).clamp_min(self.eps)
        d_inv_sqrt = torch.rsqrt(degree)
        return adj * d_inv_sqrt.unsqueeze(-1) * d_inv_sqrt.unsqueeze(-2)

    def _low_high_filter(self, x_support, adj_hat, branch):
        # branch in {"low","high"}.
        #   low:  coeff_self * H + coeff_neigh * (A_hat H)
        #   high: coeff_self * H - coeff_neigh * (A_hat H)
        neigh = torch.bmm(adj_hat, x_support)
        if self.base_mode == "overparam":
            alpha = self.alpha_values.to(x_support.device)
            gamma = F.relu(self.low_gamma if branch == "low" else self.high_gamma)
            coeff_self = torch.dot(1.0 - alpha, gamma)
            coeff_neigh = torch.dot(alpha, gamma)
        else:  # single base, K=1, learnable alpha in (0,1)
            logit = self.low_alpha_logit if branch == "low" else self.high_alpha_logit
            coeff_neigh = torch.sigmoid(logit)
            coeff_self = 1.0 - coeff_neigh
        if branch == "high":
            coeff_neigh = -coeff_neigh
        return coeff_self * x_support + coeff_neigh * neigh

    def forward(self, x, adj):
        residual = self.residual_proj(x)
        adj_hat = self._normalize_adj(self._dynamic_symmetric_adj(x, adj))

        if self.filter_mode == "dual":
            h_low = self._low_high_filter(self.low_linear(x), adj_hat, "low")
            h_high = self._low_high_filter(self.high_linear(x), adj_hat, "high")
            # complementary gate: low gated by high, high gated by low.
            h = h_low * torch.sigmoid(h_high) + h_high * torch.sigmoid(h_low)
        elif self.filter_mode == "low":
            h = self._low_high_filter(self.low_linear(x), adj_hat, "low")
        else:  # "high"
            h = self._low_high_filter(self.high_linear(x), adj_hat, "high")

        out = F.leaky_relu(h, negative_slope=self.negative_slope)
        if self.use_residual:
            out = residual + out
        return out

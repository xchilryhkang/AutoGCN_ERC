import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class MultiHeadedAttention(nn.Module):
    def __init__(self, head_count, model_dim, attn_dropout=0.0):
        assert model_dim % head_count == 0
        super(MultiHeadedAttention, self).__init__()
        self.dim_per_head = model_dim // head_count
        self.model_dim = model_dim
        self.head_count = head_count
        self.linear_k = nn.Linear(model_dim, head_count * self.dim_per_head)
        self.linear_v = nn.Linear(model_dim, head_count * self.dim_per_head)
        self.linear_q = nn.Linear(model_dim, head_count * self.dim_per_head)
        self.softmax = nn.Softmax(dim=-1)
        self.dropout = nn.Dropout(attn_dropout)
        self.linear = nn.Linear(model_dim, model_dim)

    def forward(self, x, mask=None):
        batch_size = x.size(0)
        dim_per_head = self.dim_per_head
        head_count = self.head_count

        key = self.linear_k(x).view(batch_size, -1, head_count, dim_per_head).transpose(1, 2)
        value = self.linear_v(x).view(batch_size, -1, head_count, dim_per_head).transpose(1, 2)
        query = self.linear_q(x).view(batch_size, -1, head_count, dim_per_head).transpose(1, 2)

        query = query / math.sqrt(dim_per_head)
        scores = torch.matmul(query, key.transpose(2, 3))
        if mask is not None:
            mask = mask.unsqueeze(1).expand_as(scores)
            scores = scores.masked_fill(mask, -1e10)
        attn = self.softmax(scores)
        drop_attn = self.dropout(attn)
        context = torch.matmul(drop_attn, value).transpose(1, 2).contiguous().view(
            batch_size, -1, head_count * dim_per_head
        )
        output = self.linear(context)
        return output


class DifferentialMultiHeadedAttention(nn.Module):
    """Multi-head differential self-attention
    (Ye et al., DIFF Transformer, ICLR 2025), faithful to eq.(1)-(3) / Fig.2.

    forward(x, mask) -> output.

    Layout: keep `head_count` heads. Per-head query/key sub-dim d = model_dim/(2*head_count);
    two groups give Q1,Q2 / K1,K2. Per-head value dim is 2d so that concatenating all heads
    returns model_dim. lambda is re-parameterized (eq.2) and lambda_init is set per layer.
    """
    def __init__(self, head_count, model_dim, attn_dropout=0.0, layer_idx=1):
        super(DifferentialMultiHeadedAttention, self).__init__()
        assert model_dim % (2 * head_count) == 0, \
            "model_dim must be divisible by 2*head_count for differential attention"
        self.head_count = head_count
        self.model_dim = model_dim
        self.d = model_dim // (2 * head_count)   # query/key head dim
        self.dv = 2 * self.d                      # value head dim

        self.linear_q = nn.Linear(model_dim, 2 * head_count * self.d)
        self.linear_k = nn.Linear(model_dim, 2 * head_count * self.d)
        self.linear_v = nn.Linear(model_dim, head_count * self.dv)
        self.linear = nn.Linear(head_count * self.dv, model_dim)  # W_O

        self.softmax = nn.Softmax(dim=-1)
        self.dropout = nn.Dropout(attn_dropout)

        # lambda_init per layer (Sec. 2.1); layer_idx is 1-based.
        self.lambda_init = 0.8 - 0.6 * math.exp(-0.3 * (layer_idx - 1))
        # Re-parameterization vectors in R^d (eq. 2).
        self.lambda_q1 = nn.Parameter(torch.empty(self.d).normal_(0, 0.1))
        self.lambda_k1 = nn.Parameter(torch.empty(self.d).normal_(0, 0.1))
        self.lambda_q2 = nn.Parameter(torch.empty(self.d).normal_(0, 0.1))
        self.lambda_k2 = nn.Parameter(torch.empty(self.d).normal_(0, 0.1))

        # Per-head normalization over the value dim, with a fixed (1 - lambda_init) scale.
        if hasattr(nn, "RMSNorm"):
            self.head_norm = nn.RMSNorm(self.dv, eps=1e-6, elementwise_affine=False)
        else:
            self.head_norm = None
        self.eps = 1e-6

    def _rmsnorm(self, x):
        if self.head_norm is not None:
            return self.head_norm(x)
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def _compute_lambda(self):
        return (torch.exp(torch.dot(self.lambda_q1, self.lambda_k1))
                - torch.exp(torch.dot(self.lambda_q2, self.lambda_k2))
                + self.lambda_init)

    def forward(self, x, mask=None):
        B = x.size(0)
        h, d, dv = self.head_count, self.d, self.dv

        q = self.linear_q(x).view(B, -1, h, 2 * d).transpose(1, 2)  # [B,h,L,2d]
        k = self.linear_k(x).view(B, -1, h, 2 * d).transpose(1, 2)  # [B,h,L,2d]
        v = self.linear_v(x).view(B, -1, h, dv).transpose(1, 2)     # [B,h,L,dv]

        q1, q2 = q[..., :d], q[..., d:]
        k1, k2 = k[..., :d], k[..., d:]

        scale = 1.0 / math.sqrt(d)
        a1 = torch.matmul(q1, k1.transpose(-2, -1)) * scale  # [B,h,L,L]
        a2 = torch.matmul(q2, k2.transpose(-2, -1)) * scale

        if mask is not None:
            # mask: [B,1,L] (True at padding) -> broadcast to [B,1,1,L]
            m = mask.unsqueeze(1)
            a1 = a1.masked_fill(m, -1e10)
            a2 = a2.masked_fill(m, -1e10)

        a1 = self.softmax(a1)
        a2 = self.softmax(a2)
        lam = self._compute_lambda()
        attn = a1 - lam * a2                       # differential attention map
        drop_attn = self.dropout(attn)

        ctx = torch.matmul(drop_attn, v)           # [B,h,L,dv]
        ctx = self._rmsnorm(ctx)                   # per-head RMSNorm over dv
        ctx = ctx * (1.0 - self.lambda_init)       # fixed multiplier (gradient alignment)
        ctx = ctx.transpose(1, 2).contiguous().view(B, -1, h * dv)  # concat heads
        output = self.linear(ctx)                  # W_O
        return output



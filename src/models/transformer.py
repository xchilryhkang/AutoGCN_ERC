import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .attention import MultiHeadedAttention, DifferentialMultiHeadedAttention

def gelu(x):
    return 0.5 * x * (1 + torch.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * torch.pow(x, 3))))


class PositionwiseFeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.1):
        super(PositionwiseFeedForward, self).__init__()
        self.w_1 = nn.Linear(d_model, d_ff)
        self.w_2 = nn.Linear(d_ff, d_model)
        self.layer_norm = nn.LayerNorm(d_model, eps=1e-6)
        self.actv = gelu
        self.dropout_1 = nn.Dropout(dropout)
        self.dropout_2 = nn.Dropout(dropout)

    def forward(self, x):
        inter = self.dropout_1(self.actv(self.w_1(self.layer_norm(x))))
        output = self.dropout_2(self.w_2(inter))
        return output + x



class PositionalEncoding(nn.Module):
    def __init__(self, dim, max_len=512):
        super(PositionalEncoding, self).__init__()
        pe = torch.zeros(max_len, dim)
        position = torch.arange(0, max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, dim, 2, dtype=torch.float) * -(math.log(10000.0) / dim))
        pe[:, 0::2] = torch.sin(position.float() * div_term)
        pe[:, 1::2] = torch.cos(position.float() * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer("pe", pe)

    def forward(self, x, speaker_emb):
        length = x.size(1)
        return x + self.pe[:, :length] + speaker_emb


class TransformerEncoderLayer(nn.Module):
    def __init__(self, d_model, heads, d_ff, dropout, use_diff_attn=False, layer_idx=1, attn_dropout=0.0):
        super(TransformerEncoderLayer, self).__init__()
        if use_diff_attn:
            self.self_attn = DifferentialMultiHeadedAttention(heads, d_model, attn_dropout=attn_dropout, layer_idx=layer_idx)
        else:
            self.self_attn = MultiHeadedAttention(heads, d_model, attn_dropout=attn_dropout)
        self.feed_forward = PositionwiseFeedForward(d_model, d_ff, dropout)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask):
        context = self.self_attn(x, mask.unsqueeze(1))
        out = self.dropout(context) + x
        return self.feed_forward(out)


class TransformerEncoder(nn.Module):
    def __init__(self, d_model, d_ff, heads, layers, dropout=0.1, use_diff_attn=False, attn_dropout=0.0):
        super(TransformerEncoder, self).__init__()
        self.pos_emb = PositionalEncoding(d_model)
        self.transformer_inter = nn.ModuleList(
            [TransformerEncoderLayer(d_model, heads, d_ff, dropout,
                                     use_diff_attn=use_diff_attn, layer_idx=i + 1,
                                     attn_dropout=attn_dropout)
             for i in range(layers)]
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x_b, mask, speaker_emb=None):
        if speaker_emb is not None:
            x_b = self.pos_emb(x_b, speaker_emb)
        x_b = self.dropout(x_b)
        for layer in self.transformer_inter:
            x_b = layer(x_b, mask.eq(0))
        return x_b



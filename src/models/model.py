import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .transformer import TransformerEncoder
from .graph import DynamicSymmetricLowHighAutoGCN, EnhancedFilterModule

class Model(nn.Module):
    def __init__(
        self,
        D_text,
        D_visual,
        D_audio,
        n_head,
        n_classes,
        hidden_dim,
        n_speakers,
        dropout,
        use_swd=True,
        swd_k=90,
        use_diff_attn=True,
        attn_dropout=0.0,
        filter_mode="dual",
        base_mode="overparam",
        num_bases=32, 
        graph_order="incremental",
        use_audio_trans=True,
        use_visual_trans=True,
        modalities="tav",
        disable_graph=False,
    ):
        super(Model, self).__init__()
        self.n_classes = n_classes
        self.n_speakers = n_speakers

        padding_idx = 2 if self.n_speakers == 2 else 9 if self.n_speakers == 9 else self.n_speakers
        self.speaker_embeddings = nn.Embedding(n_speakers + 1, hidden_dim, padding_idx)

        # Active modalities (subset of text/audio/visual).
        self.use_text = "t" in modalities
        self.use_audio = "a" in modalities
        self.use_visual = "v" in modalities
        assert (self.use_text or self.use_audio or self.use_visual), \
            "modalities must select at least one of t/a/v"
        self.use_audio_trans = use_audio_trans
        self.use_visual_trans = use_visual_trans
        self.disable_graph = disable_graph

        # Graph traversal strategy (ignored entirely when disable_graph=True).
        #   incremental / reincremental / wo_inter (intra only) / wo_intra (inter only)
        assert graph_order in ("incremental", "reincremental", "wo_inter", "wo_intra"), graph_order
        self.graph_order = graph_order
        self.use_inter = graph_order in ("incremental", "reincremental", "wo_intra")
        self.use_intra = graph_order in ("incremental", "reincremental", "wo_inter")
        build_inter = self.use_inter and not disable_graph
        build_intra = self.use_intra and not disable_graph
        gcn_kwargs = dict(filter_mode=filter_mode, base_mode=base_mode, num_bases=num_bases)

        def _gcn():
            return DynamicSymmetricLowHighAutoGCN(hidden_dim, hidden_dim, **gcn_kwargs)

        # ---- Text branch (no difTrans, no gate) ----
        self.textf_input = nn.Linear(D_text, hidden_dim) if self.use_text else None
        self.text_cross = _gcn() if (self.use_text and build_inter) else None
        self.text_self = _gcn() if (self.use_text and build_intra) else None
        self.t_output_layer = nn.Sequential(nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden_dim, n_classes)) if self.use_text else None

        # ---- Audio branch (difTrans + gate) ----
        self.acouf_input = nn.Linear(D_audio, hidden_dim) if self.use_audio else None
        self.a_a = TransformerEncoder(d_model=hidden_dim, d_ff=hidden_dim, heads=n_head, layers=1, dropout=dropout, use_diff_attn=use_diff_attn, attn_dropout=attn_dropout) if (self.use_audio and use_audio_trans) else None
        self.agate = EnhancedFilterModule(hidden_dim) if self.use_audio else None
        self.audio_cross = _gcn() if (self.use_audio and build_inter) else None
        self.audio_self = _gcn() if (self.use_audio and build_intra) else None
        self.a_output_layer = nn.Sequential(nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden_dim, n_classes)) if self.use_audio else None

        # ---- Visual branch (difTrans + gate) ----
        self.visuf_input = nn.Linear(D_visual, hidden_dim) if self.use_visual else None
        self.v_v = TransformerEncoder(d_model=hidden_dim, d_ff=hidden_dim, heads=n_head, layers=1, dropout=dropout, use_diff_attn=use_diff_attn, attn_dropout=attn_dropout) if (self.use_visual and use_visual_trans) else None
        self.vgate = EnhancedFilterModule(hidden_dim) if self.use_visual else None
        self.visual_cross = _gcn() if (self.use_visual and build_inter) else None
        self.visual_self = _gcn() if (self.use_visual and build_intra) else None
        self.v_output_layer = nn.Sequential(nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden_dim, n_classes)) if self.use_visual else None

        self.use_swd = use_swd
        self.swd_k = 90 if swd_k is None else swd_k
        self.use_diff_attn = use_diff_attn

    def _swd_align_loss(self, hT, others, umask):
        """Text-anchored Sliced Wasserstein alignment.

        Pulls each modality in `others` toward the text anchor hT via SWD with
        semantics-driven projection directions (top-k right singular vectors of
        the detached text-minus-other difference). Both theta and the text
        anchor are detached, so only the `others` branches are pulled to text.

        hT: [B, L, D] text anchor; others: list of [B, L, D]; umask: [B, L].
        """
        B, L, D = hT.shape
        valid = umask.reshape(-1).bool()
        fT = hT.reshape(-1, D)[valid]
        Nv = fT.shape[0]
        if Nv < 2 or len(others) == 0:
            return hT.new_zeros(())

        k = int(min(self.swd_k, D, Nv))
        anchor = fT.detach()

        def swd_to_anchor(fX):
            with torch.no_grad():
                diff = (anchor - fX.detach())
                try:
                    _, _, Vh = torch.linalg.svd(diff, full_matrices=False)
                except Exception:
                    return hT.new_zeros(())
                theta = Vh[:k]  # [k, D], orthonormal, detached

            proj_x = fX @ theta.t()        # grad flows into fX
            proj_t = anchor @ theta.t()    # anchor detached -> one-directional pull
            sx, _ = torch.sort(proj_x, dim=0)
            st, _ = torch.sort(proj_t, dim=0)
            return (sx - st).abs().mean()

        total = hT.new_zeros(())
        for h in others:
            fX = h.reshape(-1, D)[valid]
            total = total + swd_to_anchor(fX)
        return total

    def _prepare_speaker_embeddings(self, qmask, dia_len):
        spk_idx = torch.argmax(qmask, -1)
        origin_spk_idx = spk_idx.clone()
        if self.n_speakers == 2:
            pad_id = 2
        elif self.n_speakers == 9:
            pad_id = 9
        else:
            pad_id = self.n_speakers
        for i, length in enumerate(dia_len):
            if length < origin_spk_idx[i].size(0):
                spk_idx[i, length:] = pad_id
        return self.speaker_embeddings(spk_idx)

    def _apply_graphs(self, x, cross_block, self_block, cross_adj, self_adj):
        # Order the inter/cross and intra/self graph passes per self.graph_order.
        if self.graph_order == "incremental":      # inter -> intra
            x = cross_block(x, cross_adj)
            x = self_block(x, self_adj)
        elif self.graph_order == "reincremental":  # intra -> inter
            x = self_block(x, self_adj)
            x = cross_block(x, cross_adj)
        elif self.graph_order == "wo_inter":       # intra only
            x = self_block(x, self_adj)
        else:                                      # wo_intra: inter only
            x = cross_block(x, cross_adj)
        return x

    def forward(
        self,
        textf,
        visuf,
        acouf,
        u_mask,
        qmask,
        dia_len,
        Self_semantic_adj,
        Cross_semantic_adj,
    ):
        need_spk = (self.use_audio and self.a_a is not None) or (self.use_visual and self.v_v is not None)
        spk_embeddings = self._prepare_speaker_embeddings(qmask, dia_len) if need_spk else None

        feats = {}  # active modality -> pre-head representation

        if self.use_text:
            h = self.textf_input(textf.permute(1, 0, 2))  # [B, L, D]
            if not self.disable_graph:
                h = self._apply_graphs(h, self.text_cross, self.text_self,
                                       Cross_semantic_adj, Self_semantic_adj)
            feats["t"] = h

        if self.use_audio:
            h = self.acouf_input(acouf.permute(1, 0, 2))
            if self.a_a is not None:
                h = self.a_a(h, u_mask, spk_embeddings)
            if not self.disable_graph:
                h = self._apply_graphs(h, self.audio_cross, self.audio_self,
                                       Cross_semantic_adj, Self_semantic_adj)
            feats["a"] = self.agate(h)

        if self.use_visual:
            h = self.visuf_input(visuf.permute(1, 0, 2))
            if self.v_v is not None:
                h = self.v_v(h, u_mask, spk_embeddings)
            if not self.disable_graph:
                h = self._apply_graphs(h, self.visual_cross, self.visual_self,
                                       Cross_semantic_adj, Self_semantic_adj)
            feats["v"] = self.vgate(h)

        # Per-modality logits; final = sum of active modalities.
        heads = {"t": self.t_output_layer, "a": self.a_output_layer, "v": self.v_output_layer}
        sub_log_prog = []
        all_final_out = None
        for m in ("t", "a", "v"):
            if m in feats:
                logit = heads[m](feats[m])
                sub_log_prog.append(F.log_softmax(logit, dim=-1))
                all_final_out = logit if all_final_out is None else all_final_out + logit

        # Text-anchored SWD: only when text is present and >= 2 modalities are active.
        swd_loss = all_final_out.new_zeros(())
        if self.use_swd and self.training and "t" in feats and len(feats) >= 2:
            others = [feats[m] for m in ("a", "v") if m in feats]
            swd_loss = self._swd_align_loss(feats["t"], others, u_mask)

        all_log_prob = F.log_softmax(all_final_out, dim=-1)
        all_prob = F.softmax(all_final_out, dim=-1)
        return sub_log_prog, all_log_prob, all_prob, all_final_out, swd_loss

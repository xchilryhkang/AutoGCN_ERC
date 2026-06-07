import random
import numpy as np
import torch


def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


# Per-dataset constants. Feature dims: text=RoBERTa(1024), visual=DenseNet(342),
# audio=OpenSmile (IS10=1582 for IEMOCAP, 300 for MELD). loss_weights = inverse
# class frequency (None = unweighted).
DATASETS = {
    "IEMOCAP": {
        "D_text": 1024, "D_visual": 342, "D_audio": 1582,
        "n_classes": 6, "n_speakers": 2, "default_swd_k": 120,
        "pkl": "data/iemocap_multimodal_features.pkl",
        "loss_weights": [1 / 0.086747, 1 / 0.144406, 1 / 0.227883,
                         1 / 0.160585, 1 / 0.127711, 1 / 0.252668],
    },
    "MELD": {
        "D_text": 1024, "D_visual": 342, "D_audio": 300,
        "n_classes": 7, "n_speakers": 9, "default_swd_k": 90,
        "pkl": "data/meld_multimodal_features.pkl",
        "loss_weights": None,
    },
}

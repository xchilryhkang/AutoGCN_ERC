# trainer/predict.py — load a checkpoint and evaluate on the test set.
import os, sys, argparse
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
import torch
from sklearn.metrics import classification_report

from src.config import DATASETS
from src.data.loaders import get_IEMOCAP_loaders, get_MELD_loaders
from src.models import Model, MaskedNLLLoss
from src.engine import train_or_eval_model


def build_args():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', default='./IEMOCAP/bestModel.pth', type=str, help='path to checkpoint .pth')
    p.add_argument('--Dataset', default=None, choices=list(DATASETS),
                   help='override dataset (default: read from checkpoint)')
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--windows', type=int, default=20)
    p.add_argument('--no-cuda', action='store_true', default=False)
    return p.parse_args()


def main():
    args = build_args()
    cuda = torch.cuda.is_available() and not args.no_cuda
    print('Running on GPU' if cuda else 'Running on CPU')

    ckpt = torch.load(args.checkpoint, map_location='cuda' if cuda else 'cpu')
    if not isinstance(ckpt, dict) or "state_dict" not in ckpt:
        raise ValueError("Checkpoint must be saved by trainer/train.py "
                         "(a dict with 'state_dict' and 'model_config').")

    dataset = args.Dataset or ckpt.get("dataset", "IEMOCAP")
    cfg = DATASETS[dataset]
    print(f"Loaded checkpoint: {args.checkpoint} | dataset: {dataset}")

    model = Model(**ckpt["model_config"])
    model.load_state_dict(ckpt["state_dict"])
    if cuda:
        model.cuda()

    weights = cfg["loss_weights"]
    if weights is not None:
        w = torch.FloatTensor(weights)
        loss_function = MaskedNLLLoss(w.cuda() if cuda else w)
    else:
        loss_function = MaskedNLLLoss()

    loaders = get_MELD_loaders if dataset == 'MELD' else get_IEMOCAP_loaders
    _, _, test_loader = loaders(valid=0.0, batch_size=args.batch_size, num_workers=0, windows=args.windows)

    loss, acc, label, pred, mask, fscore, _, _, _, _, _ = \
        train_or_eval_model(model, loss_function, test_loader, train=False, cuda=cuda)

    print('\n' + '=' * 80)
    print('Test results:')
    print(f'  loss: {loss}   wa-ACC: {acc}   wa-F1: {fscore}')
    print(classification_report(label, pred, sample_weight=mask, digits=4, zero_division=0))


if __name__ == '__main__':
    main()

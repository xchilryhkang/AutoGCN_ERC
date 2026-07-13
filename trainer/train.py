# trainer/train.py — train a Model and save the best checkpoint.
import os, sys, argparse, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
import numpy as np
import torch
import torch.optim as optim
from sklearn.metrics import classification_report

from src.config import seed_everything, DATASETS
from src.data.loaders import get_IEMOCAP_loaders, get_MELD_loaders
from src.models import Model, MaskedNLLLoss
from src.engine import train_or_eval_model
from src import profiling


def build_args():
    p = argparse.ArgumentParser()
    p.add_argument('--no-cuda', action='store_true', default=False, help='does not use GPU')
    p.add_argument('--lr', type=float, default=0.000068, help='learning rate')
    p.add_argument('--dropout', type=float, default=0.5, help='dropout rate')
    p.add_argument('--l2', type=float, default=0.00005, help='L2 weight decay')
    p.add_argument('--batch-size', type=int, default=16, help='batch size')
    p.add_argument('--hidden_dim', type=int, default=512, help='hidden size')
    p.add_argument('--n_head', type=int, default=8, help='number of attention heads')
    p.add_argument('--epochs', type=int, default=100, help='number of epochs')
    p.add_argument('--windows', type=int, default=20, help='context window size')
    p.add_argument('--Dataset', default='IEMOCAP', choices=list(DATASETS), help='dataset')
    p.add_argument('--save_model_path', default=None, type=str, help='checkpoint dir (default ./<Dataset>)')
    p.add_argument('--disable_swd', action='store_true', default=False, help='disable SWD alignment loss')
    p.add_argument('--swd_k', type=int, default=None, help='SWD projection directions (default: per-dataset)')
    p.add_argument('--swd_lambda', type=float, default=1.0, help='weight of the SWD alignment loss')
    p.add_argument('--uni_lambda', type=float, default=0.1, help='weight of the unimodal (per-modality) loss term')
    p.add_argument('--disable_diff_attn', action='store_true', default=False, help='use vanilla softmax attention')
    p.add_argument('--attn_dropout', type=float, default=0.0, help='dropout on the attention map')
    p.add_argument('--filter_mode', default='dual', choices=['dual', 'low', 'high'],
                   help='graph filter: dual (low+high+gate, baseline) | low | high')
    p.add_argument('--base_mode', default='overparam', choices=['overparam', 'single'],
                   help='filter coefficients: overparam (K bases, fixed alpha + learnable gamma) | single (K=1, learnable alpha)')
    p.add_argument('--graph_order', default='incremental',
                   choices=['incremental', 'reincremental', 'wo_inter', 'wo_intra'],
                   help='graph traversal: incremental (inter->intra) | reincremental (intra->inter) | wo_inter (intra only) | wo_intra (inter only)')
    p.add_argument('--disable_audio_trans', action='store_true', default=False,
                   help='disable the differential Transformer encoder (difTrans) for the audio branch')
    p.add_argument('--disable_visual_trans', action='store_true', default=False,
                   help='disable the differential Transformer encoder (difTrans) for the visual branch')
    p.add_argument('--modalities', default='tav', choices=['t','a','v','ta','tv','av','tav'],
                   help='active modalities (subset of text/audio/visual); logits are summed over active ones')
    p.add_argument('--disable_graph', action='store_true', default=False,
                   help='disable ALL graph modules (overrides graph_order/filter_mode/base_mode)')
    p.add_argument('--num_bases', type=int, default=32,
               help='num_bases in graph')
    p.add_argument('--seed', type=int, default=42, help='random seed for reproducibility')
    return p.parse_args()


def main():
    args = build_args()
    print(args)
    seed_everything(args.seed)
    cuda = torch.cuda.is_available() and not args.no_cuda
    print('Running on GPU' if cuda else 'Running on CPU')

    cfg = DATASETS[args.Dataset]
    if args.swd_k is None:
        args.swd_k = cfg["default_swd_k"]

    model_config = dict(
        D_text=cfg["D_text"], D_visual=cfg["D_visual"], D_audio=cfg["D_audio"],
        n_head=args.n_head, n_classes=cfg["n_classes"], hidden_dim=args.hidden_dim,
        n_speakers=cfg["n_speakers"], dropout=args.dropout,
        use_swd=not args.disable_swd, swd_k=args.swd_k,
        use_diff_attn=not args.disable_diff_attn, attn_dropout=args.attn_dropout,
        filter_mode=args.filter_mode, base_mode=args.base_mode, num_bases=args.num_bases, graph_order=args.graph_order,
        use_audio_trans=not args.disable_audio_trans, use_visual_trans=not args.disable_visual_trans,
        modalities=args.modalities, disable_graph=args.disable_graph,
    )
    model = Model(**model_config)
    print('total parameters: {}'.format(profiling.count_parameters(model)))
    print('training parameters: {}'.format(profiling.count_parameters(model, trainable_only=True)))
    if cuda:
        model.cuda()

    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.l2)

    weights = cfg["loss_weights"]
    if weights is not None:
        w = torch.FloatTensor(weights)
        loss_function = MaskedNLLLoss(w.cuda() if cuda else w)
    else:
        loss_function = MaskedNLLLoss()

    loaders = get_MELD_loaders if args.Dataset == 'MELD' else get_IEMOCAP_loaders
    train_loader, valid_loader, test_loader = loaders(
        valid=0.0, batch_size=args.batch_size, num_workers=0, windows=args.windows)

    # One-shot FLOPs/params (Table-8 style); reusable via src.profiling.
    model.eval()
    with torch.no_grad():
        sd = next(iter(train_loader))
        sd = [d.cuda() for d in sd] if cuda else sd
        textf, visuf, acouf, qmask, umask, label, Sadj, Cadj = sd
        qmask = qmask.permute(1, 0, 2)
        lengths = [(umask[j] == 1).nonzero().tolist()[-1][0] + 1 for j in range(len(umask))]
        model_flops = profiling.compute_flops(model, (textf, visuf, acouf, umask, qmask, lengths, Sadj, Cadj))
    print(f"FLOPs: {profiling.format_flops(model_flops)}")

    save_dir = args.save_model_path or os.path.join('.', args.Dataset)
    os.makedirs(save_dir, exist_ok=True)

    best_fscore, best = None, None
    all_fscore = []
    epoch_times, batch_times, infer_times, mem_usage = [], [], [], []

    for e in range(args.epochs):
        t0 = time.time()
        train_loss, train_acc, _, _, _, train_fscore, _, _, train_bt, _, train_mem = \
            train_or_eval_model(model, loss_function, train_loader, optimizer, True, cuda=cuda, swd_lambda=args.swd_lambda, uni_lambda=args.uni_lambda)
        _, _, _, _, _, _, _, _, _, _, _ = \
            train_or_eval_model(model, loss_function, valid_loader, train=False, cuda=cuda, uni_lambda=args.uni_lambda)
        test_loss, test_acc, test_label, test_pred, test_mask, test_fscore, _, _, _, test_it, test_mem = \
            train_or_eval_model(model, loss_function, test_loader, train=False, cuda=cuda, uni_lambda=args.uni_lambda)
        et = time.time() - t0
        all_fscore.append(test_fscore)
        epoch_times.append(et); batch_times.append(train_bt); infer_times.append(test_it)
        mem_usage.append(max(train_mem, test_mem))

        if best_fscore is None or best_fscore < test_fscore:
            best_fscore = test_fscore
            best = (test_label, test_pred, test_mask)
            torch.save({"state_dict": model.state_dict(),
                        "model_config": model_config,
                        "dataset": args.Dataset},
                       os.path.join(save_dir, "bestModel.pth"))

        print('epoch: {}, train_loss: {}, train_acc: {}, train_fscore: {}, '
              'test_loss: {}, test_acc: {}, test_fscore: {}, epoch_time: {:.2f} sec'.format(
                  e + 1, train_loss, train_acc, train_fscore, test_loss, test_acc, test_fscore, et))
        print('  Compute - train/epoch: {:.4f} sec, train/batch: {:.4f} sec, inference: {:.4f} sec, '
              'memory: {:.2f} MB, FLOPs: {}'.format(
                  et, train_bt, test_it, max(train_mem, test_mem), profiling.format_flops(model_flops)))

    print('\n' + '=' * 80)
    print('Model Performance:')
    print('Best_Test-FScore-epoch_index: {}'.format(all_fscore.index(max(all_fscore)) + 1))
    print('Best_Test_F-Score: {}'.format(max(all_fscore)))
    print(classification_report(best[0], best[1], sample_weight=best[2], digits=4, zero_division=0))

    print('\n' + '=' * 80)
    print('Final compute-overhead summary:')
    print('-' * 80)
    print(f'1. Training time:')
    print(f'   - avg per epoch: {np.mean(epoch_times):.4f} s')
    print(f'   - avg per batch: {np.mean(batch_times):.4f} s')
    print(f'   - total: {sum(epoch_times):.2f} s ({sum(epoch_times)/60:.2f} min)')
    print(f'\n2. Inference time:')
    print(f'   - avg inference: {np.mean(infer_times):.4f} s/sample')
    print(f'\n3. GPU memory:')
    print(f'   - avg: {np.mean(mem_usage):.2f} MB')
    print(f'   - peak: {np.max(mem_usage):.2f} MB')
    print(f'\n4. FLOPs:')
    print(f'   - model FLOPs: {profiling.format_flops(model_flops)}')
    print('=' * 80)


if __name__ == '__main__':
    main()

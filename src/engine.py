import time
import numpy as np
import torch
from sklearn.metrics import f1_score, accuracy_score

def train_or_eval_model(model, loss_function, dataloader, optimizer=None, train=False, cuda=False, swd_lambda=1.0, uni_lambda=0.1):
    losses, preds, labels, masks, all_transformer_outs, umasks = [], [], [], [], [], []

    assert not train or optimizer!=None
    if train:
        model.train()
    else:
        model.eval()

    # timing metrics
    batch_times = []
    inference_times = []
    total_samples = 0  # for average inference time per sample
    
    # reset peak GPU memory stats
    if cuda:
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.empty_cache()

    for data in dataloader:
        batch_start_time = time.time()
        if train:
            optimizer.zero_grad()

        textf, visuf, acouf, qmask, umask, label, Self_semantic_adj, Cross_semantic_adj\
            = [d.cuda() for d in data] if cuda else data

        umasks.append(umask)
        qmask = qmask.permute(1, 0, 2)
        lengths = [(umask[j] == 1).nonzero().tolist()[-1][0] + 1 for j in range(len(umask))]
        
        # number of valid utterances in this batch
        batch_sample_count = umask.sum().item()
        total_samples += batch_sample_count
        
        # record forward inference time
        if not train:
            inference_start = time.time()
        
        log_prob, all_log_prob, all_prob, all_final_out, swd_loss = \
            model(textf, visuf, acouf, umask, qmask, lengths, Self_semantic_adj, Cross_semantic_adj)
        
        if not train:
            inference_time = time.time() - inference_start
            # average inference time per sample (sec/sample)
            # avoid division by zero
            if batch_sample_count > 0:
                inference_times.append(inference_time / batch_sample_count)
            else:
                # fall back to batch_size if count is 0
                batch_size_actual = textf.size(0) if textf is not None else 1
                if batch_size_actual > 0:
                    inference_times.append(inference_time / batch_size_actual)
        lp_all = all_log_prob.view(-1, all_log_prob.size()[-1])
        labels_ = label.view(-1)
        umask_ = umask.view(-1)

        # fusion loss
        fusion_loss = loss_function(lp_all, labels_, umask_)
        # unimodal losses (sum over however many modalities are active)
        loss = fusion_loss
        for slp in log_prob:
            sub_loss = loss_function(slp.view(-1, slp.size()[-1]), labels_, umask_)
            loss = loss + sub_loss * (sub_loss * uni_lambda)

        # MSE (text-anchored SWD) alignment loss, only during training.
        if train and torch.is_tensor(swd_loss):
            loss = loss + swd_lambda * swd_loss

        lp_ = all_prob.view(-1, all_prob.size()[-1])
        pred_ = torch.argmax(lp_, 1)
        preds.append(pred_.data.cpu().numpy())
        all_transformer_outs.append(all_final_out)
        labels.append(labels_.data.cpu().numpy())
        masks.append(umask_.cpu().numpy())

        losses.append(loss.item()*masks[-1].sum())
        if train:
            loss.backward()
            optimizer.step()
        
        # record per-batch time
        batch_time = time.time() - batch_start_time
        batch_times.append(batch_time)
    
    # peak GPU memory (MB)
    peak_memory_mb = 0
    if cuda:
        peak_memory_bytes = torch.cuda.max_memory_allocated()
        peak_memory_mb = peak_memory_bytes / (1024 ** 2)  # convert to MB
    
    if preds!=[]:
        preds = np.concatenate(preds)
        labels = np.concatenate(labels)
        masks = np.concatenate(masks)
    else:
        return float('nan'), float('nan'), [], [], [], float('nan'), [], [], 0, 0, 0

    avg_loss = round(np.sum(losses)/np.sum(masks), 4)
    avg_accuracy = round(accuracy_score(labels, preds, sample_weight=masks)*100, 2)
    avg_fscore = round(f1_score(labels, preds, sample_weight=masks, average='weighted')*100, 2)
    
    # average timing metrics
    avg_batch_time = np.mean(batch_times) if batch_times else 0
    # average inference time (sec/sample)
    if inference_times:
        avg_inference_time = np.mean(inference_times)
    else:
        # if no inference time was recorded, estimate from batch time
        # happens in train mode or with malformed data
        avg_inference_time = 0
        if not train and batch_times:
            # in eval mode, estimate from batch time if not recorded separately
            # assume batch time is dominated by inference
            avg_batch_time_for_inference = np.mean(batch_times)
            # estimate per-sample inference time (needs avg batch size)
            if total_samples > 0:
                avg_inference_time = avg_batch_time_for_inference / (total_samples / len(batch_times)) if len(batch_times) > 0 else 0
    
    return avg_loss, avg_accuracy, labels, preds, masks, avg_fscore, all_transformer_outs, umasks, avg_batch_time, avg_inference_time, peak_memory_mb

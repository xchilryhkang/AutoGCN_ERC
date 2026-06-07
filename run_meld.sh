python trainer/train.py \
  --lr=0.00005 \
  --dropout=0.11 \
  --l2=0.000075 \
  --batch-size=64 \
  --hidden_dim=512 \
  --n_head=8 \
  --epochs=20 \
  --windows=6 \
  --Dataset=MELD \
  --save_model_path=./MELD \
  --attn_dropout 0.0 \
  --swd_lambda 1.0 \
  --swd_k 90


# ./run_meld.sh
# seed = 2094
# Namespace(no_cuda=False, lr=5e-05, dropout=0.11, l2=7.5e-05, batch_size=64, hidden_dim=512, n_head=8, epochs=20, windows=6, class_weight=True, Dataset='MELD', save_model_path='./MELD', disable_modality_dropout=False, q_base=0.2, lam=0.9, p_exe=0.2, warm_up_epochs=0)
# Running on GPU
# total parameters: 12481973
# training parameters: 12481973
# Total parameters: 12,481,973
# FLOPs (thop): 9,108,253,184.0 (9.108G)
# ================================================================================
# Model Performance:
# Best_Test-FScore-epoch_index: 19
# Best_Test_F-Score: 66.06
#               precision    recall  f1-score   support

#            0     0.7493    0.8567    0.7994    1256.0
#            1     0.5948    0.5694    0.5818     281.0
#            2     0.2857    0.1200    0.1690      50.0
#            3     0.5763    0.3269    0.4172     208.0
#            4     0.6460    0.6219    0.6337     402.0
#            5     0.4000    0.2059    0.2718      68.0
#            6     0.5465    0.5449    0.5457     345.0

#     accuracy                         0.6751    2610.0
#    macro avg     0.5427    0.4637    0.4884    2610.0
# weighted avg     0.6582    0.6751    0.6606    2610.0


# ================================================================================
# Final compute-overhead summary:
# --------------------------------------------------------------------------------
# 1. Training time:
#    - avg per epoch: 9.5278 s
#    - avg per batch: 0.2123 s
#    - total: 285.83 s (4.76 min)

# 2. Inference time:
#    - avg inference: 0.0001 s/sample

# 3. GPU memory:
#    - avg: 5724.74 MB
#    - peak: 6743.90 MB

# 4. FLOPs:
#    - model FLOPs: 9
# ================================================================================

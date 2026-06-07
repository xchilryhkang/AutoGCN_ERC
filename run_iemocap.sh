python trainer/train.py \
--lr=0.0001 \
--dropout=0.5 \
--l2=1e-4 \
--batch-size=32 \
--hidden_dim=512 \
--n_head=8 \
--epochs=100 \
--windows=16 \
--Dataset=IEMOCAP \
--save_model_path=./IEMOCAP \
--attn_dropout 0.5 \
--swd_lambda 1.0 \
--swd_k 120
# --disable_diff_attn \
# --disable_swd \

# ./run_iemocap.sh
# seed = 2094
# Namespace(no_cuda=False, lr=6.8e-05, dropout=0.5, l2=5e-05, batch_size=16, hidden_dim=512, n_head=8, epochs=61, windows=20, class_weight=True, Dataset='IEMOCAP', save_model_path='./IEMOCAP', disable_modality_dropout=False, q_base=0.3, lam=0.9, p_exe=0.5, warm_up_epochs=60)
# Running on GPU
# total parameters: 13133234
# training parameters: 13133234
# Total parameters: 13,133,234
# FLOPs (thop): 9,561,135,744.0 (9.561G)

# ================================================================================
# Model Performance:
# Best_Test-FScore-epoch_index: 61
# Best_Test_F-Score: 75.67
#               precision    recall  f1-score   support

#            0     0.5838    0.7500    0.6565     144.0
#            1     0.8326    0.8122    0.8223     245.0
#            2     0.7344    0.7995    0.7656     384.0
#            3     0.6952    0.7647    0.7283     170.0
#            4     0.8975    0.7324    0.8066     299.0
#            5     0.7486    0.6877    0.7168     381.0

#     accuracy                         0.7548    1623.0
#    macro avg     0.7487    0.7578    0.7494    1623.0
# weighted avg     0.7652    0.7548    0.7567    1623.0

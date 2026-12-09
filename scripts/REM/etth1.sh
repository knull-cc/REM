# Main results on ETTh1: GTR backbone + REM. K and the weights are chosen on validation,
# then applied once to the test split.
# Backbone hyper-parameters are those of scripts/GTR/etth1.sh.

model_name=GTR

root_path_name=./dataset/ETT-small
data_path_name=ETTh1.csv
model_id_name=ETTh1
data_name=ETTh1

seq_len=96
for pred_len in 96 192 336 720
do
for random_seed in 2024
do
    # Train only if this backbone has no checkpoint yet (same name as run.py uses).
    setting=$model_id_name'_'$seq_len'_'$pred_len'_'$model_name'_'$data_name'_ftM_sl'$seq_len'_pl'$pred_len'_cycle24_seed'$random_seed
    if [ -f ./checkpoints/$setting/checkpoint.pth ]; then is_training=0; else is_training=1; fi

    python -u run_rem.py \
      --is_training $is_training \
      --root_path $root_path_name \
      --data_path $data_path_name \
      --model_id $model_id_name'_'$seq_len'_'$pred_len \
      --model $model_name \
      --data $data_name \
      --features M \
      --seq_len $seq_len \
      --pred_len $pred_len \
      --enc_in 7 \
      --cycle 24 \
      --train_epochs 30 \
      --patience 5 \
      --dropout 0.5 \
      --itr 1 --batch_size 256 --learning_rate 0.001 --random_seed $random_seed \
      --rem_stage all --rem_suite main
done
done

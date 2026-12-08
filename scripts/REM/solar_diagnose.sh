# Stage 1 on Solar: train the frozen GTR backbone (if needed), cache its forecasts, then run
# the validation-only diagnostics. No test metric of the plug-in is computed.
# Backbone hyper-parameters are those of scripts/GTR/solar.sh.

model_name=GTR

root_path_name=./dataset/Solar
data_path_name=solar_AL.txt
model_id_name=Solar
data_name=Solar


seq_len=96
for pred_len in 96 192 336 720
do
for random_seed in 2024
do
    # Train only if this backbone has no checkpoint yet (same name as run.py uses).
    setting=$model_id_name'_'$seq_len'_'$pred_len'_'$model_name'_'$data_name'_ftM_sl'$seq_len'_pl'$pred_len'_cycle144_seed'$random_seed
    if [ -f ./checkpoints/$setting/checkpoint.pth ]; then is_training=0; else is_training=1; fi

    # Exp_Main.test keeps every forecast in RAM: skip it for long horizons, where
    # the cache stage scores the test split batch by batch instead. At 720 the
    # data loader also needs --num_workers 0 on a standard Colab runtime.
    extra=""
    if [ $pred_len -ge 336 ]; then extra="--rem_skip_official_test"; fi
    if [ $pred_len -ge 720 ]; then extra="$extra --num_workers 0"; fi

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
      --enc_in 137 \
      --cycle 144 \
      --train_epochs 30 \
      --patience 5 \
      --use_revin 0 \
      --itr 1 --batch_size 64 --learning_rate 0.003 --random_seed $random_seed \
      --rem_stage diagnose $extra
done
done

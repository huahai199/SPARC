#!/bin/bash
# Many-shot ablation (10 epochs, as the final combo): A2 alone, then router alone.
P=/root/miniconda3/envs/agiclass/bin/python
D=/root/autodl-tmp/feta_data/car_manuals_data/car_manuals_data.pkl
L=/root/autodl-tmp/feta_runs/line_clip
R=/root/autodl-tmp/feta_runs
SRC=/root/autodl-tmp/FETA-main/src
CALIB=/root/autodl-tmp/feta_calib
BASE="--exp_mode many --fold 2 --data_mode cm --batch-size 128 --warmup 200 --model RN50 \
--workers 4 --save-frequency 1 --world_size 1 --freeze_bn --lr 5e-4 --epochs 10 --seed 0 \
--init_ckpt /root/autodl-fs/cm_many/2.pt"

run_arm () {
  n=$1; shift
  cd $SRC
  $P -m training.main $BASE --name $n --logs $L --train-data $D "$@" > $R/$n.log 2>&1
  if [ -f $L/$n/checkpoints/epoch_10.pt ]; then
    cd $CALIB
    echo "--- $n e10 ---"
    $P eval_many_shot.py --data-root /root/autodl-tmp/feta_data --models-root /root/autodl-fs \
       --code-root $SRC --checkpoint $L/$n/checkpoints/epoch_10.pt \
       --out $R/${n}_e10.json --device cuda:0 2>&1 | tail -2
    rm -rf $L/$n
  else
    echo "--- $n NO CKPT ---"
  fi
}

run_arm many10_a2    --line_conv a2 --line_conv_mid 128 --gate
run_arm many10_router --text_mod router --text_mod_heads 4 --gate
echo OK > /tmp/manyab.done

#!/bin/bash
# Seed replication for A2 + router (two-sided gated), seeds 1 and 2, five folds.
P=/root/miniconda3/envs/agiclass/bin/python
D=/root/autodl-tmp/feta_data/car_manuals_data/car_manuals_data.pkl
L=/root/autodl-tmp/feta_runs/line_clip
R=/root/autodl-tmp/feta_runs
SRC=/root/autodl-tmp/FETA-main/src
CALIB=/root/autodl-tmp/feta_calib
COMMON="--exp_mode zero --data_mode cm --batch-size 128 --warmup 200 --model RN50 --workers 4 --save-frequency 1 --world_size 1 --freeze_bn --lr 5e-4 --epochs 2 --line_conv a2 --line_conv_mid 128 --text_mod router --text_mod_heads 4 --gate"

for s in 1 2; do
  for f in 0 1 2 3 4; do
    n=a2r_s${s}_f${f}
    cd $SRC
    $P -m training.main $COMMON --seed $s --fold $f \
       --init_ckpt /root/autodl-fs/cm_zero/${f}.pt --name $n --logs $L --train-data $D \
       > $R/$n.log 2>&1
    if [ -f $L/$n/checkpoints/epoch_2.pt ]; then
      cd $CALIB
      echo "--- $n ---"
      $P eval_official_ckpt.py --data-root /root/autodl-tmp/feta_data --models-root /root/autodl-fs \
         --code-root $SRC --checkpoint $L/$n/checkpoints/epoch_2.pt --fold $f \
         --out $R/${n}_e2.json --device cuda:0 2>&1 | tail -2
      rm -rf $L/$n
    else
      echo "--- $n NO CKPT ---"
    fi
  done
done
echo OK > /tmp/seeds.done

#!/bin/bash
# Many-shot, A2 + router (two-sided gated), 10 epochs; evaluate e5..e10.
P=/root/miniconda3/envs/agiclass/bin/python
D=/root/autodl-tmp/feta_data/car_manuals_data/car_manuals_data.pkl
L=/root/autodl-tmp/feta_runs/line_clip
R=/root/autodl-tmp/feta_runs
SRC=/root/autodl-tmp/FETA-main/src
CALIB=/root/autodl-tmp/feta_calib
n=many10_a2r

cd $SRC
$P -m training.main --exp_mode many --fold 2 --data_mode cm --batch-size 128 --warmup 200 \
   --model RN50 --workers 4 --save-frequency 1 --world_size 1 --freeze_bn --lr 5e-4 \
   --epochs 10 --seed 0 --line_conv a2 --line_conv_mid 128 --text_mod router \
   --text_mod_heads 4 --gate --init_ckpt /root/autodl-fs/cm_many/2.pt \
   --name $n --logs $L --train-data $D > $R/$n.log 2>&1

cd $CALIB
for e in 5 6 7 8 9 10; do
  if [ -f $L/$n/checkpoints/epoch_$e.pt ]; then
    echo "--- $n e$e ---"
    $P eval_many_shot.py --data-root /root/autodl-tmp/feta_data --models-root /root/autodl-fs \
       --code-root $SRC --checkpoint $L/$n/checkpoints/epoch_$e.pt \
       --out $R/${n}_e${e}.json --device cuda:0 2>&1 | tail -2
  fi
done
rm -rf $L/$n
echo OK > /tmp/many10.done

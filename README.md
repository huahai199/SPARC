# SPARC

Training and evaluation code for a lightweight dual-module adaptation of FETA CLIP-MIL
on automotive repair manuals.

- Image side: an A2 double-attention residual block between the third and fourth
  ResNet-50 stages.
- Text side: a sparse semantic-slot router applied to text tokens before [EOS] pooling.
- Both branches use zero-initialised output projections and sample-wise scalar gates.
  Encoders and BatchNorm statistics stay frozen.

## Layout

```
src/training/   training entry point, loop, arguments
src/clip/       visual/text modules and CLIP backbone (incl. LoRA variant)
eval/           feature dump + official-protocol retrieval evaluation
scripts/        zero-shot, one-shot and many-shot runs
figures/        architecture figures
```

## Environment

Python 3.11, PyTorch 2.5 (CUDA 12.1), NumPy 1.26, scikit-learn 1.9, loralib 0.1.1.
The code extends the FETA codebase: place `src/training` and `src/clip` under
`FETA-main/src`, keeping FETA's `training/data.py`, `training/scheduler.py`, and
`training/test_defs.py`.

## Data and weights

Uses the FETA car-manual pkl and the released CLIP-MIL checkpoints
(`cm_zero/{0..4}.pt`, `cm_one/{0..4}.pt`, `cm_many/2.pt`). Paths in the scripts are
placeholders; update them before running.

## Training

The final configuration is A2 + router with two-sided gates:

```bash
--line_conv a2 --line_conv_mid 128 --text_mod router --text_mod_heads 4 --gate
```

Example runs are in `scripts/`:

- `run_seeds.sh`: zero-shot, five folds, seeds 0-2.
- `run_one_s3.sh`: one-shot, five folds, seeds 0-2.
- `run_one10.sh`: one-shot, 10 epochs.
- `run_many10.sh`: many-shot, 10 epochs.
- `run_many_ablate.sh`: many-shot single-module ablations.

## Evaluation

`eval/` reproduces the official metric (`calc_nn_feta`, correlation kNN on 1024-d
features). Pass `--models-root` to the directory containing
`<maker>/<document>/metadata.pkl`, otherwise identical-figure merging is disabled.

```bash
python eval/eval_official_ckpt.py --data-root DATA --models-root MODELS \
  --code-root FETA-main/src --checkpoint CKPT --fold F --out out.json
```

`eval_one_shot.py` and `eval_many_shot.py` use the corresponding document splits.
For LoRA runs, merge the adapter first with `eval/merge_lora.py`, then evaluate the
merged checkpoint.

## Figures

![Overall architecture](figures/fig2_overall_framework.png)

![Image-side module](figures/fig3_image_module.png)

![Text-side module](figures/fig4_text_module.png)

## Related work

This code builds on FETA (Alfassy et al., NeurIPS 2022 Datasets and Benchmarks),
https://github.com/alfassy/FETA. The data pipeline, CLIP-MIL baseline, and evaluation
protocol come from that repository; the initial weights are the released FETA checkpoints.

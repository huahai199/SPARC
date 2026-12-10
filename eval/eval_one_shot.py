import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, "/root/autodl-tmp/feta_calib")
sys.path.insert(0, "/root/autodl-tmp/FETA-main/src")

from common import build_doc_records, doc_names, load_pickle, set_seed
from dump_official_features import dump_split, load_official_model, write_subset
from training.test_defs import calc_nn_feta

FOLD_MAKER = {0: "chevrolet", 1: "mazda", 2: "nissan", 3: "renault", 4: "toyota"}
SEED_FOLD = {0: 2, 1: 1, 2: 2, 3: 4, 4: 0}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", required=True)
    p.add_argument("--models-root", required=True)
    p.add_argument("--code-root", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--fold", type=int, required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    set_seed(args.seed)

    car_dir = os.path.join(os.path.abspath(args.data_root), "car_manuals_data")
    data = load_pickle(os.path.join(car_dir, "car_manuals_data.pkl"))
    names = doc_names(data)

    # same ordering/selection as data.py's one-shot split
    all_docs = []
    for entry in data.values():
        name = entry["figures"][0]["img_path"].split("/")[-2]
        if name not in all_docs:
            all_docs.append(name)
    maker = FOLD_MAKER[args.fold]
    maker_docs = [d for d in all_docs if d.lower().startswith(maker)]
    rng = np.random.RandomState(SEED_FOLD[args.fold])
    test_docs = set(rng.choice(maker_docs, len(maker_docs) - 1, replace=False))
    held_out = sorted(set(maker_docs) - test_docs)
    print(f"fold={args.fold} maker={maker} docs={len(maker_docs)} "
          f"test={len(test_docs)} held_out_for_training={held_out}")

    pkl_path = os.path.join(car_dir, f"one_shot_tmp_f{args.fold}.pkl")
    write_subset(data, names, test_docs, pkl_path)
    model, preprocess = load_official_model(args.code_root, args.checkpoint, args.device)
    img_feats, txt_feats = dump_split(
        "test", test_docs, pkl_path, preprocess, args.code_root, model, args, args.device
    )

    records = build_doc_records(data, car_dir, args.models_root, test_docs,
                                merge_identical=True)
    name_to_ind = {v: k for k, v in names.items()}
    img_d, txt_d, gt_d, paths = {}, {}, {}, {}
    for k, rec in enumerate(records):
        di = name_to_ind[rec["doc"]]
        img_d[k] = torch.cat(img_feats[di], 0).numpy()
        txt_d[k] = torch.cat(txt_feats[di], 0).numpy()
        n, t = len(rec["fig_paths"]), len(rec["texts"])
        assert img_d[k].shape[0] == n and txt_d[k].shape[0] == t, rec["doc"]
        gt = torch.zeros((n, t), dtype=torch.int)
        for i, ps in enumerate(rec["fig_pos"]):
            for ti in ps:
                if 0 <= ti < t:
                    gt[i, ti] = 1
        gt_d[k] = gt.numpy()
        paths[k] = rec["fig_paths"]

    i2t = calc_nn_feta(txt_d, img_d, search_labels=None, query_labels=gt_d,
                       metric="correlation", i2t=True, output_path=None, image_paths=paths)
    t2i = calc_nn_feta(img_d, txt_d, search_labels=gt_d, query_labels=None,
                       metric="correlation", i2t=False, output_path=None, image_paths=paths)
    print(f"i2t acc 1,5,10: {i2t['acc1']:.4f}, {i2t['acc5']:.4f}, {i2t['acc10']:.4f}")
    print(f"t2i acc 1,5,10: {t2i['acc1']:.4f}, {t2i['acc5']:.4f}, {t2i['acc10']:.4f}")
    json.dump({"i2t": i2t, "t2i": t2i, "checkpoint": args.checkpoint,
               "held_out": held_out}, open(args.out, "w"), indent=2)


if __name__ == "__main__":
    main()

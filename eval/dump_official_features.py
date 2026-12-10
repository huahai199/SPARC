import argparse
import os
import pickle
import sys
from collections import defaultdict
from types import SimpleNamespace

import numpy as np

import torch
from torch.utils.data import DataLoader

from common import (
    build_doc_records,
    doc_names,
    load_pickle,
    select_val_docs,
    set_seed,
    torch_load,
)


FOLD_MAKER = {0: "chevrolet", 1: "mazda", 2: "nissan", 3: "renault", 4: "toyota"}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", required=True)
    p.add_argument("--models-root", required=True)
    p.add_argument("--code-root", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--fold", type=int, required=True, choices=[0, 1, 2, 3, 4])
    p.add_argument("--mode", default="zero", choices=["zero", "many", "few", "one"])
    p.add_argument("--val-docs", type=int, default=20)
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--num-workers", type=int, default=16)
    p.add_argument("--limit-docs", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def add_code_root(code_root):
    src = os.path.join(code_root, "src")
    if src not in sys.path:
        sys.path.insert(0, src)


def write_subset(data, names, docs, path):
    docs = set(docs)
    items = [(k, v) for k, v in data.items() if names.get(v.get("doc_ind")) in docs]
    sub = {i: v for i, (k, v) in enumerate(items)}
    with open(path, "wb") as f:
        pickle.dump(sub, f, protocol=pickle.HIGHEST_PROTOCOL)
    return path


def load_official_model(code_root, checkpoint, device):
    add_code_root(code_root)
    from clip.clip import load

    model, _, preprocess = load(
        "RN50",
        device=device,
        jit=False,
        is_train=True,
        args=SimpleNamespace(lora_r=0),
    )
    ckpt = torch_load(checkpoint)
    sd = ckpt.get("state_dict", ckpt)
    sd = {(k[len("module."):] if k.startswith("module.") else k): v for k, v in sd.items()}
    sd = {k: v for k, v in sd.items() if not k.startswith("attn_mil") and not k.startswith("ot_")}
    if "visual.line_conv.kind_id" in sd:
        from clip.attn_blocks import AttnResidualBlock, infer_config as attn_infer
        model.visual.line_conv = AttnResidualBlock(**attn_infer(sd)).to(device)
    if "text_gate.0.weight" in sd:
        import torch.nn as _nn
        _w = int(sd["text_gate.0.weight"].shape[1]) // 2
        model.text_gate = _nn.Sequential(
            _nn.Linear(2 * _w, 128), _nn.GELU(), _nn.Linear(128, 1)
        ).to(device)
    if "text_module.kind_id" in sd:
        from clip.text_modules import build_text_module, infer_config as tm_infer
        model.text_module = build_text_module(**tm_infer(sd)).to(device)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if unexpected:
        raise RuntimeError(f"unexpected keys: {unexpected[:5]}")
    bad = [k for k in missing if "lora" not in k]
    if bad:
        raise RuntimeError(f"missing keys: {bad[:5]}")
    model.float().eval()
    return model, preprocess


def dump_split(split, docs, subset_path, preprocess, code_root, model, args, device):
    add_code_root(code_root)
    from training.data import PklDataset

    ds_args = SimpleNamespace(
        data_mode="cm",
        fold=-1,
        exp_mode="zero",
        all_page_texts=False,
        choose_one_baseline=False,
        batch_mode="mix",
        seed=args.seed,
        token_stats=False,
        word_stats=False,
        save_vis=False,
        tmp_dir=args.out,
        image_font_path=os.path.join(code_root, "src", "ocr_utils", "arial.ttf"),
    )
    ds = PklDataset(subset_path, preprocess, is_train=False, args=ds_args)
    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=ds.collate_fn_val(),
    )
    image_feats = defaultdict(list)
    text_feats = defaultdict(list)
    print(f"[{split}] docs={len(docs)} batches={len(loader)}", flush=True)
    done = 0
    for bi, batch in enumerate(loader, 1):
        images, texts, ilabels, tlabels, _, _ = batch
        images = images.to(device, non_blocking=True)
        texts = texts.to(device, non_blocking=True)
        with torch.no_grad():
            imf, tf, _ = model(images, texts)
        for doc in ilabels.unique().tolist():
            image_feats[int(doc)].append(imf[ilabels == doc].cpu())
        for doc in tlabels.unique().tolist():
            text_feats[int(doc)].append(tf[tlabels == doc].cpu())
        done += len(ilabels)
        if bi % 20 == 0:
            print(f"[{split}] batch {bi}/{len(loader)} images={done}", flush=True)
    return image_feats, text_feats


def main():
    args = parse_args()
    set_seed(args.seed)
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        print("[warn] CUDA unavailable, using CPU")
        args.device = "cpu"

    data_root = os.path.abspath(args.data_root)
    models_root = os.path.abspath(args.models_root)
    car_dir = os.path.join(data_root, "car_manuals_data")
    data = load_pickle(os.path.join(car_dir, "car_manuals_data.pkl"))
    names = doc_names(data)
    if args.mode == "one":
        all_docs = []
        for entry in data.values():
            name = entry["figures"][0]["img_path"].split("/")[-2]
            if name not in all_docs:
                all_docs.append(name)
        maker = FOLD_MAKER[args.fold]
        maker_docs = [d for d in all_docs if d.lower().startswith(maker)]
        seed = {0: 2, 1: 1, 2: 2, 3: 4, 4: 0}[args.fold]
        rng = np.random.RandomState(seed)
        test_docs = set(rng.choice(maker_docs, len(maker_docs) - 1, replace=False))
        pool = set(all_docs) - test_docs
        val_n = min(args.val_docs, len(pool))
        val_docs = set(sorted(pool)[::max(1, len(pool) // val_n)][:val_n])
        train_docs = pool - val_docs
    elif args.mode == "zero":
        all_docs = set(names.values())
        maker = FOLD_MAKER[args.fold]
        test_docs = {d for d in all_docs if d.lower().startswith(maker)}
        train_docs = all_docs - test_docs
        val_docs = select_val_docs(train_docs, 1)
        train_docs -= val_docs
    elif args.mode == "few":
        all_docs = []
        for entry in data.values():
            name = entry["figures"][0]["img_path"].split("/")[-2]
            if name not in all_docs:
                all_docs.append(name)
        maker = FOLD_MAKER[args.fold]
        maker_docs = [d for d in all_docs if d.lower().startswith(maker)]
        inner = {0: 1, 1: 4, 2: 2, 3: 1, 4: 3}[args.fold]
        k = int(len(maker_docs) / 5)
        test_docs = set(maker_docs[inner * k:(inner + 1) * k])
        pool = [d for d in maker_docs if d not in test_docs]
        val_n = min(args.val_docs, max(1, len(pool) // 5))
        step = max(1, len(pool) // val_n)
        val_docs = set(sorted(pool)[::step][:val_n])
        train_docs = set(pool) - val_docs
    else:
        all_docs = []
        for entry in data.values():
            name = entry["figures"][0]["img_path"].split("/")[-2]
            if name not in all_docs:
                all_docs.append(name)
        nissan = [d for d in all_docs if d.startswith("nissan")]
        inner = {0: 1, 1: 4, 2: 2, 3: 1, 4: 3}[args.fold]
        k = int(len(nissan) / 5)
        test_docs = set(nissan[inner * k:(inner + 1) * k])
        pool = [d for d in nissan if d not in test_docs]
        val_docs = set(sorted(pool)[::max(1, len(pool) // args.val_docs)][:args.val_docs])
        train_docs = set(pool) - val_docs

    if args.limit_docs > 0:
        train_docs = set(sorted(train_docs)[: args.limit_docs])
        val_docs = set(sorted(val_docs)[: args.limit_docs])
        test_docs = set(sorted(test_docs)[: args.limit_docs])

    print(f"mode={args.mode} fold={args.fold}")
    print(f"train={len(train_docs)} val={len(val_docs)} test={len(test_docs)}")
    if not test_docs:
        raise RuntimeError("empty test docs")

    os.makedirs(args.out, exist_ok=True)
    subsets = {}
    splits = [("train", train_docs), ("test", test_docs)]
    if val_docs:
        splits.insert(1, ("val", val_docs))
    for split, docs in splits:
        p = os.path.join(car_dir, f"official_tmp_f{args.fold}_{split}.pkl")
        subsets[split] = (write_subset(data, names, docs, p), docs)

    model, preprocess = load_official_model(args.code_root, args.checkpoint, args.device)
    name_to_ind = {v: k for k, v in names.items()}

    for split, (pkl_path, docs) in subsets.items():
        img_feats, txt_feats = dump_split(
            split, docs, pkl_path, preprocess, args.code_root, model, args, args.device
        )
        records = build_doc_records(
            data, car_dir, models_root, set(docs), merge_identical=True
        )
        out_docs = []
        for rec in records:
            di = name_to_ind[rec["doc"]]
            imf = torch.cat(img_feats[di], dim=0) if img_feats.get(di) else torch.empty(0)
            tf = torch.cat(txt_feats[di], dim=0) if txt_feats.get(di) else torch.empty(0)
            if len(imf) != len(rec["fig_paths"]) or len(tf) != len(rec["texts"]):
                raise RuntimeError(
                    f"{rec['doc']}: feat counts imf={len(imf)}/{len(rec['fig_paths'])} "
                    f"tf={len(tf)}/{len(rec['texts'])}"
                )
            rec["image_feats"] = imf
            rec["text_feats"] = tf
            out_docs.append(rec)
        path = os.path.join(args.out, f"{split}.pt")
        torch.save(
            {
                "docs": out_docs,
                "split": split,
                "official": True,
                "checkpoint": args.checkpoint,
                "args": vars(args),
            },
            path,
        )
        print(
            f"saved {split}: docs={len(out_docs)} "
            f"images={sum(len(r['image_feats']) for r in out_docs)} "
            f"texts={sum(len(r['text_feats']) for r in out_docs)} -> {path}",
            flush=True,
        )


if __name__ == "__main__":
    main()

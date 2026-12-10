import json
import os
import pickle
import random
import sys
from collections import defaultdict

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

KS = (1, 5, 10)
STATS_DIM = 8


def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def torch_load(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def load_pickle(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def doc_names(data):
    names = {}
    for entry in data.values():
        figs = entry.get("figures") or []
        di = entry.get("doc_ind")
        if di is None or di in names or not figs:
            continue
        rel = figs[0]["img_path"].replace("\\", "/")
        names[di] = rel.split("/")[-2]
    return names


def resolve_image(car_dir, rel):
    rel = rel.replace("\\", "/")
    for p in (
        os.path.join(car_dir, "images", rel),
        os.path.join(car_dir, rel),
        rel,
    ):
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"image not found: {rel}")


def load_test_docs(car_dir, pkl_name):
    if not os.path.isabs(pkl_name):
        pkl_name = os.path.join(car_dir, pkl_name)
    res = load_pickle(pkl_name)
    docs = set()
    for p in res["doc_paths"]:
        p = p.replace("\\", "/").rstrip("/")
        docs.add(os.path.basename(p))
    return docs


def manufacturer(doc):
    return doc.split("_")[0].lower()


def build_split_docs(all_docs, test_docs, setting):
    if setting == "many":
        makers = {manufacturer(d) for d in test_docs}
        return {d for d in all_docs if manufacturer(d) in makers and d not in test_docs}
    return set(all_docs) - set(test_docs)


def select_val_docs(train_docs, per_maker):
    if per_maker <= 0:
        return set()
    groups = defaultdict(list)
    for d in train_docs:
        groups[manufacturer(d)].append(d)
    val = set()
    for maker in sorted(groups):
        val.update(sorted(groups[maker])[:per_maker])
    return val


def text_stats(text):
    text = str(text or "")
    n = max(len(text), 1)
    words = text.split()
    digits = sum(c.isdigit() for c in text) / n
    uppers = sum(c.isupper() for c in text) / n
    alphas = sum(c.isalpha() for c in text) / n
    punct = sum((not c.isalnum()) and (not c.isspace()) for c in text) / n
    short_code = 1.0 if len(text) <= 12 and any(c.isdigit() for c in text) else 0.0
    has_digit = 1.0 if any(c.isdigit() for c in text) else 0.0
    return [
        min(len(text) / 200.0, 1.0),
        min(len(words) / 50.0, 1.0),
        digits,
        uppers,
        alphas,
        punct,
        short_code,
        has_digit,
    ]


def stats_tensor(texts, device):
    return torch.tensor([text_stats(t) for t in texts], dtype=torch.float32, device=device)


class ResidualHead(nn.Module):
    def __init__(self, dim, stats_dim=STATS_DIM, hidden=256, dropout=0.1):
        super().__init__()
        self.dim = dim
        self.stats_dim = stats_dim
        self.net = nn.Sequential(
            nn.Linear(4 * dim + stats_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward_pairs(self, img, txt, stats):
        x = torch.cat([img, txt, img * txt, (img - txt).abs(), stats], dim=-1)
        return self.net(x).squeeze(-1)

    def forward(self, img, txt, stats):
        b, d = img.shape
        t = txt.shape[0]
        i = img.unsqueeze(1).expand(b, t, d)
        j = txt.unsqueeze(0).expand(b, t, d)
        s = stats.unsqueeze(0).expand(b, t, stats.shape[1])
        return self.forward_pairs(
            i.reshape(-1, d), j.reshape(-1, d), s.reshape(-1, stats.shape[1])
        ).reshape(b, t)


def mil_nce_loss(scores, pos_mask):
    scores = scores.float()
    pos = pos_mask.bool()
    loss_i2t = -(
        torch.logsumexp(scores.masked_fill(~pos, -1e4), dim=1)
        - torch.logsumexp(scores, dim=1)
    ).mean()
    st = scores.t()
    pt = pos.t()
    loss_t2i = -(
        torch.logsumexp(st.masked_fill(~pt, -1e4), dim=1)
        - torch.logsumexp(st, dim=1)
    ).mean()
    return 0.5 * (loss_i2t + loss_t2i)


def hard_negative_loss(scores, pos_mask, margin=0.1):
    pos = pos_mask.bool()
    neg = scores.masked_fill(pos, -1e4).max(dim=1).values
    posmax = scores.masked_fill(~pos, -1e4).max(dim=1).values
    return F.relu(neg - posmax + margin).mean()


def calibrate_full(head, img, txt, stats, chunk=8):
    n, d = img.shape
    t = txt.shape[0]
    f = stats.shape[1]
    out = torch.empty((n, t), dtype=torch.float32, device=img.device)
    with torch.no_grad():
        for s in range(0, n, chunk):
            e = min(s + chunk, n)
            b = e - s
            i = img[s:e].unsqueeze(1).expand(b, t, d)
            j = txt.unsqueeze(0).expand(b, t, d)
            st = stats.unsqueeze(0).expand(b, t, f)
            out[s:e] = head.forward_pairs(
                i.reshape(-1, d), j.reshape(-1, d), st.reshape(-1, f)
            ).reshape(b, t)
    return out


def _recall_from_indices(ranked, pos_lists, ks=KS):
    ranked = ranked.cpu()
    hits = {k: [] for k in ks}
    n = 0
    for i, pos in enumerate(pos_lists):
        if not pos:
            continue
        pset = {int(x) for x in pos}
        row = ranked[i].tolist()
        n += 1
        for k in ks:
            hits[k].append(1.0 if any(int(c) in pset for c in row[:k]) else 0.0)
    return {f"R@{k}": (sum(v) / len(v) if v else 0.0) for k, v in hits.items()}, n


def recall_from_scores(scores, pos_lists, ks=KS):
    k = min(max(ks), scores.size(1))
    top = scores.topk(k, dim=1).indices
    return _recall_from_indices(top, pos_lists, ks)


def recall_from_topk(scores, top_idx, pos_lists, ks=KS):
    order = scores.argsort(dim=1, descending=True).cpu()
    ranked = top_idx.cpu().gather(1, order)
    return _recall_from_indices(ranked, pos_lists, ks)


def eval_doc(doc, head, device, topk=20, ks=KS):
    img = doc["image_feats"].to(device)
    txt = doc["text_feats"].to(device)
    stats = stats_tensor(doc["texts"], device)
    n, d = img.shape
    t = txt.shape[0]
    f = stats.shape[1]
    base = img @ txt.t()
    head.eval()
    with torch.no_grad():
        if topk and topk > 0:
            k = min(topk, t)
            top = base.topk(k, dim=1).indices
            p = n * k
            img_rep = img.unsqueeze(1).expand(n, k, d).reshape(p, d)
            txt_rep = txt[top.reshape(-1)]
            stats_rep = stats.unsqueeze(0).expand(n, k, f).reshape(p, f)
            r = head.forward_pairs(img_rep, txt_rep, stats_rep).reshape(n, k)
            s2 = base.gather(1, top) + r
            m_i2t, n_i2t = recall_from_topk(s2, top.cpu(), doc["fig_pos"], ks)

            k2 = min(topk, n)
            top2 = base.t().topk(k2, dim=1).indices
            p2 = t * k2
            txt_rep = txt.unsqueeze(1).expand(t, k2, d).reshape(p2, d)
            img_rep = img[top2.reshape(-1)]
            stats_rep = stats.unsqueeze(1).expand(t, k2, f).reshape(p2, f)
            r2 = head.forward_pairs(img_rep, txt_rep, stats_rep).reshape(t, k2)
            s2t = base.t().gather(1, top2) + r2
            m_t2i, n_t2i = recall_from_topk(s2t, top2.cpu(), doc["text_pos"], ks)
        else:
            r = calibrate_full(head, img, txt, stats)
            s2 = base + r
            m_i2t, n_i2t = recall_from_scores(s2, doc["fig_pos"], ks)
            m_t2i, n_t2i = recall_from_scores(s2.t(), doc["text_pos"], ks)

    return {
        "doc": doc["doc"],
        "i2t": m_i2t,
        "t2i": m_t2i,
        "n_i2t": n_i2t,
        "n_t2i": n_t2i,
    }


def mean_metrics(rows):
    if not rows:
        return {}
    out = {}
    for direction in ("i2t", "t2i"):
        keys = rows[0][direction].keys()
        out[direction] = {
            k: sum(r[direction][k] for r in rows) / len(rows) for k in keys
        }
    out["n_docs"] = len(rows)
    out["n_i2t"] = sum(r.get("n_i2t", 0) for r in rows)
    out["n_t2i"] = sum(r.get("n_t2i", 0) for r in rows)
    return out


def _merge_identical(fig_pos, fig_paths, texts, doc, models_root):
    meta_path = os.path.join(
        models_root, "cm_sim", manufacturer(doc), doc, "metadata.pkl"
    )
    if not os.path.exists(meta_path):
        return
    meta = load_pickle(meta_path)
    name2idx = {os.path.basename(p): i for i, p in enumerate(fig_paths)}
    merged = [set(x) for x in fig_pos]
    for fi, path in enumerate(fig_paths):
        mi = (meta.get("img_name2ind") or {}).get(os.path.basename(path))
        if mi is None:
            continue
        page, sub = meta["ind2sub_images"][mi]
        for id_idx in meta["images"][page][sub].get("identical", []) or []:
            p2, s2 = meta["ind2sub_images"][id_idx]
            id_name = os.path.basename(meta["images"][p2][s2]["img_path"])
            j = name2idx.get(id_name)
            if j is None:
                continue
            merged[fi].update(merged[j])
    for fi in range(len(fig_pos)):
        fig_pos[fi] = sorted(merged[fi])


def build_doc_records(data, car_dir, models_root, target_docs, merge_identical=True):
    names = doc_names(data)
    by_doc = defaultdict(list)
    for entry in data.values():
        doc = names.get(entry.get("doc_ind"))
        if doc in target_docs:
            by_doc[doc].append(entry)

    records = []
    for doc in sorted(by_doc):
        texts = []
        fig_paths = []
        fig_pos = []
        text_bbox = []
        text_page = []
        fig_bbox = []
        fig_page = []
        fig_page_size = []
        for page_idx, entry in enumerate(by_doc[doc]):
            page_size = None
            for f in entry.get("figures") or []:
                if f.get("page_size"):
                    page_size = f["page_size"]
                    break
            base = len(texts)
            for t in entry.get("texts") or []:
                texts.append(t.get("text", ""))
                text_bbox.append(t.get("bbox"))
                text_page.append(page_idx)
            for fig in entry.get("figures") or []:
                pos = sorted(set(int(i) for i in (fig.get("sides_text_map") or {}).values()))
                pos = [base + i for i in pos if 0 <= base + i < len(texts)]
                if not pos:
                    continue
                path = resolve_image(car_dir, fig["img_path"])
                fig_paths.append(path)
                fig_pos.append(pos)
                fig_bbox.append(fig.get("bbox"))
                fig_page.append(page_idx)
                fig_page_size.append(fig.get("page_size") or page_size)
        if not fig_paths or not texts:
            continue

        if merge_identical:
            _merge_identical(fig_pos, fig_paths, texts, doc, models_root)

        text_pos = [[] for _ in texts]
        for fi, pos in enumerate(fig_pos):
            for ti in pos:
                text_pos[ti].append(fi)
        for ti in range(len(text_pos)):
            text_pos[ti] = sorted(set(text_pos[ti]))

        records.append(
            {
                "doc": doc,
                "texts": texts,
                "fig_paths": fig_paths,
                "fig_pos": fig_pos,
                "text_pos": text_pos,
                "text_bbox": text_bbox,
                "text_page": text_page,
                "fig_bbox": fig_bbox,
                "fig_page": fig_page,
                "fig_page_size": fig_page_size,
            }
        )
    return records


def add_code_root(code_root):
    src = os.path.join(code_root, "src")
    if os.path.isdir(src) and src not in sys.path:
        sys.path.insert(0, src)


def _val_transform(n_px=224):
    from torchvision.transforms import Compose, Resize, CenterCrop, ToTensor, Normalize
    from torchvision.transforms.functional import InterpolationMode

    normalize = Normalize(
        (0.48145466, 0.4578275, 0.40821073),
        (0.26862954, 0.26130258, 0.27577711),
    )
    return Compose(
        [
            Resize(n_px, interpolation=InterpolationMode.BICUBIC),
            CenterCrop(n_px),
            ToTensor(),
            normalize,
        ]
    )


def _bytes_to_unicode():
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(2 ** 8):
        if b not in bs:
            bs.append(b)
            cs.append(2 ** 8 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


def _get_pairs(word):
    pairs = set()
    prev = word[0]
    for ch in word[1:]:
        pairs.add((prev, ch))
        prev = ch
    return pairs


class _FallbackTokenizer:
    def __init__(self, bpe_path):
        import gzip
        import html

        self._html = html
        self.byte_encoder = _bytes_to_unicode()
        with gzip.open(bpe_path, "rb") as f:
            merges = f.read().decode("utf-8").split("\n")
        merges = merges[1 : 49152 - 256 - 2 + 1]
        merges = [tuple(m.split()) for m in merges]
        vocab = list(self.byte_encoder.values())
        vocab = vocab + [v + "</w>" for v in vocab]
        for m in merges:
            vocab.append("".join(m))
        special = ["<start_of_text>", "<end_of_text>"]
        vocab.extend(special)
        self.encoder = dict(zip(vocab, range(len(vocab))))
        self.bpe_ranks = dict(zip(merges, range(len(merges))))
        self.cache = {t: t for t in special}
        special_re = "|".join(special)
        try:
            import regex as re2

            self.pat = re2.compile(
                special_re
                + r"""|'s|'t|'re|'ve|'m|'ll|'d|[\p{L}]+|[\p{N}]|[^\s\p{L}\p{N}]+""",
                re2.IGNORECASE,
            )
            self._findall = re2.findall
        except ImportError:
            import re as re2

            self.pat = re2.compile(
                special_re
                + r"""|'s|'t|'re|'ve|'m|'ll|'d|[A-Za-z]+|[0-9]|[^\sA-Za-z0-9]+""",
                re2.IGNORECASE,
            )
            self._findall = re2.findall

    def _clean(self, text):
        try:
            import ftfy

            text = ftfy.fix_text(text)
        except ImportError:
            pass
        return self._html.unescape(self._html.unescape(text)).strip()

    def _bpe(self, token):
        if token in self.cache:
            return self.cache[token]
        word = tuple(token[:-1]) + (token[-1] + "</w>",)
        pairs = _get_pairs(word)
        if not pairs:
            return token + "</w>"
        while True:
            bigram = min(pairs, key=lambda p: self.bpe_ranks.get(p, float("inf")))
            if bigram not in self.bpe_ranks:
                break
            first, second = bigram
            new_word = []
            i = 0
            while i < len(word):
                try:
                    j = word.index(first, i)
                    new_word.extend(word[i:j])
                    i = j
                except ValueError:
                    new_word.extend(word[i:])
                    break
                if word[i] == first and i < len(word) - 1 and word[i + 1] == second:
                    new_word.append(first + second)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = tuple(new_word)
            if len(word) == 1:
                break
            pairs = _get_pairs(word)
        word = " ".join(word)
        self.cache[token] = word
        return word

    def encode(self, text):
        text = " ".join(self._clean(text).split()).lower()
        tokens = []
        for token in self._findall(self.pat, text):
            token = "".join(self.byte_encoder[b] for b in token.encode("utf-8"))
            tokens.extend(self.encoder[t] for t in self._bpe(token).split(" "))
        return tokens


def _clip_tokenize_fn(code_root):
    add_code_root(code_root)
    bpe_path = os.path.join(code_root, "src", "clip", "bpe_simple_vocab_16e6.txt.gz")
    try:
        from clip.tokenizer import SimpleTokenizer

        tokenizer = SimpleTokenizer()
    except ModuleNotFoundError as e:
        print(f"[warn] clip tokenizer deps missing ({e}); using fallback tokenizer")
        tokenizer = _FallbackTokenizer(bpe_path)

    def tokenize(texts, context_length=77):
        if isinstance(texts, str):
            texts = [texts]
        sot = tokenizer.encoder["<start_of_text>"]
        eot = tokenizer.encoder["<end_of_text>"]
        all_tokens = [[sot] + tokenizer.encode(t) + [eot] for t in texts]
        out = torch.zeros(len(all_tokens), context_length, dtype=torch.long)
        for i, tokens in enumerate(all_tokens):
            if len(tokens) > context_length:
                tokens = tokens[:context_length]
            out[i, : len(tokens)] = torch.tensor(tokens)
        return out

    return tokenize


def load_clip_model(code_root, checkpoint, device):
    add_code_root(code_root)
    from clip.model import build_model

    ckpt = torch_load(checkpoint)
    sd = ckpt.get("state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
    sd = {k.replace("module.", "", 1): v for k, v in sd.items()}
    model = build_model(sd)
    model.float().to(device).eval()
    preprocess = _val_transform(224)
    tokenize = _clip_tokenize_fn(code_root)
    return model, preprocess, tokenize


def encode_images(model, preprocess, paths, device, batch_size=128, num_workers=8):
    from torch.utils.data import DataLoader, Dataset

    class _ImageDataset(Dataset):
        def __init__(self, items, transform):
            self.items = items
            self.transform = transform

        def __len__(self):
            return len(self.items)

        def __getitem__(self, i):
            return self.transform(Image.open(self.items[i]).convert("RGB"))

    if not paths:
        return torch.empty(0)
    loader = DataLoader(
        _ImageDataset(paths, preprocess),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
    )
    out = []
    for x in loader:
        x = x.to(device, non_blocking=True)
        with torch.no_grad():
            f = model.encode_image(x)
        out.append(F.normalize(f.float(), dim=-1).cpu())
    return torch.cat(out, dim=0) if out else torch.empty(0)


def encode_texts(model, tokenize, texts, device, batch_size=256):
    out = []
    for i in range(0, len(texts), batch_size):
        tokens = tokenize(texts[i : i + batch_size]).to(device)
        with torch.no_grad():
            f = model.encode_text(tokens)
        out.append(F.normalize(f.float(), dim=-1).cpu())
    return torch.cat(out, dim=0) if out else torch.empty(0)


def save_json(path, obj):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)

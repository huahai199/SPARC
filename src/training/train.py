import os
import time
import torch
import torch.nn as nn
from torch.cuda.amp import autocast
import torch.distributed as dist
from torch.nn.functional import cross_entropy
import logging


def is_master(args):
    return (not args.distributed) or args.rank == 0


def get_loss(model, images, texts, loss_img, loss_txt, args):
    image_features, text_features, logit_scale = model(images, texts)
    logit_scale = logit_scale.mean()
    tb_loss = {'images': {}}
    if args.distributed and args.aggregate:
        world_size = dist.get_world_size()
        rank = dist.get_rank()
        # We gather tensors from all gpus to get more negatives to contrast with.
        gathered_image_features = [
            torch.zeros_like(image_features, device=image_features.device) for _ in range(world_size)
        ]
        gathered_text_features = [
            torch.zeros_like(text_features, device=image_features.device) for _ in range(world_size)
        ]
        dist.all_gather(gathered_image_features, image_features)
        dist.all_gather(gathered_text_features, text_features)

        all_image_features = torch.cat(
            [image_features]
            + gathered_image_features[:rank]
            + gathered_image_features[rank + 1 :]
        )
        all_text_features = torch.cat(
            [text_features]
            + gathered_text_features[:rank]
            + gathered_text_features[rank + 1 :]
        )

        # this is needed to send gradients back everywhere.
        logits_per_image = logit_scale * all_image_features @ all_text_features.t()
        logits_per_text = logits_per_image.t()
    else:
        logits_per_image = logit_scale * image_features @ text_features.t()
        logits_per_text = logit_scale * text_features @ image_features.t()
    tb_loss['images']['i2t_dist'] = torch.nn.functional.softmax(logits_per_image, dim=1)
    tb_loss['images']['t2i_dist'] = torch.nn.functional.softmax(logits_per_image.t(), dim=1)
    ground_truth = torch.arange(len(logits_per_image)).long()
    if args.gpu is not None:
        ground_truth = ground_truth.cuda(args.gpu, non_blocking=True)
    total_loss = (loss_img(logits_per_image, ground_truth) + loss_txt(logits_per_text, ground_truth)) / 2
    return total_loss, tb_loss


def get_loss_multi_label(model, images, texts, loss_img, loss_txt, args):
    image_features, text_features, logit_scale = model(images, texts)
    logit_scale = logit_scale.mean()
    tb_loss = {'images': {}}
    if args.distributed and args.aggregate:
        world_size = dist.get_world_size()
        rank = dist.get_rank()
        # We gather tensors from all gpus to get more negatives to contrast with.
        gathered_image_features = [
            torch.zeros_like(image_features, device=image_features.device) for _ in range(world_size)
        ]
        gathered_text_features = [
            torch.zeros_like(text_features, device=image_features.device) for _ in range(world_size)
        ]
        dist.all_gather(gathered_image_features, image_features)
        dist.all_gather(gathered_text_features, text_features)

        all_image_features = torch.cat(
            [image_features]
            + gathered_image_features[:rank]
            + gathered_image_features[rank + 1:]
        )
        all_text_features = torch.cat(
            [text_features]
            + gathered_text_features[:rank]
            + gathered_text_features[rank + 1 :]
        )

        # this is needed to send gradients back everywhere.
        logits_per_image = logit_scale * all_image_features @ all_text_features.t()
        logits_per_text = logits_per_image.t()
    else:
        logits_per_image = logit_scale * image_features @ text_features.t()
        logits_per_text = logit_scale * text_features @ image_features.t()


    total_loss = None
    tb_loss['images']['i2t_dist'] = torch.nn.functional.softmax(logits_per_image, dim=1)
    tb_loss['images']['t2i_dist'] = torch.nn.functional.softmax(logits_per_image.t(), dim=1)
    if args.all_page_texts:
        mil_num = args.text_batch_size
    else:
        mil_num = 5
    if args.mil_max != 0:
        images_num = logits_per_image.shape[0]  # N
        eye = torch.eye(images_num, dtype=torch.bool).unsqueeze(-1).repeat(1, 1, mil_num)
        # move the mil_num different texts per image to their own dimension
        i_t_5 = logits_per_image.reshape((images_num, images_num, mil_num))  # N x N x K
        pos, pos_idx = i_t_5[eye].reshape(images_num, mil_num).max(dim=1)
        neg_mat = i_t_5[~eye].reshape(images_num, (images_num-1)*mil_num)
        full_mat = torch.cat((pos.unsqueeze(-1), neg_mat), dim=1)
        gt_image_text = torch.zeros(images_num, dtype=int)
        if args.gpu is not None:
            gt_image_text = gt_image_text.cuda(args.gpu, non_blocking=True)
        img_text_loss = loss_img(full_mat, gt_image_text)
        # image to text
        txt_logits = i_t_5[:, torch.arange(images_num), pos_idx].t()
        ground_truth_text_image = torch.arange(logits_per_text.shape[1]).long()
        if args.gpu is not None:
            ground_truth_text_image = ground_truth_text_image.cuda(args.gpu, non_blocking=True)
        total_loss = args.mil_max * (img_text_loss +
                                       loss_txt(txt_logits, ground_truth_text_image)) / 2
    if args.mil_nce_loss != 0.:
        x = logits_per_image
        images_num = logits_per_image.shape[0]
        x = x.view(images_num, images_num, -1)
        nominator = x * torch.eye(x.shape[0])[:, :, None].cuda()
        nominator = nominator.sum(dim=1)
        nominator = torch.logsumexp(nominator, dim=1)
        denominator = torch.cat((x, x.permute(1, 0, 2)), dim=1).view(x.shape[0], -1)
        denominator = torch.logsumexp(denominator, dim=1)
        attn = getattr(getattr(model, "module", model), "attn_mil", None)
        if attn is not None and getattr(args, "attn_mil", False):
            if args.distributed and args.aggregate:
                feat_img, feat_txt = all_image_features, all_text_features
            else:
                feat_img, feat_txt = image_features, text_features
            k = x.shape[2]
            d = feat_img.shape[1]
            img_bag = feat_img.unsqueeze(1).expand(images_num, k, d)
            txt_bag = feat_txt.view(images_num, k, d)
            w = torch.softmax(attn(img_bag, txt_bag), dim=1)
            idx = torch.arange(images_num, device=x.device)
            pos = x[idx, idx, :]
            numer = torch.logsumexp(pos + torch.log(w.clamp(min=1e-8)), dim=1)
            total_loss = torch.mean(denominator - numer)
        else:
            total_loss = torch.mean(denominator - nominator)
        if getattr(args, "t2i_weight", 0) > 0:
            k = x.shape[2]
            xt = x.permute(0, 2, 1).reshape(images_num * k, images_num)
            pos_img = torch.arange(images_num, device=xt.device).repeat_interleave(k)
            posv = xt[torch.arange(images_num * k, device=xt.device), pos_img]
            loss_t2i = -(posv - torch.logsumexp(xt, dim=1)).mean()
            total_loss = total_loss + args.t2i_weight * loss_t2i
        if getattr(args, "bi_attn", False):
            tau = args.bi_tau
            idx = torch.arange(images_num, device=x.device)
            bag = x[idx, idx, :]
            w_i = torch.softmax(bag.detach() / tau, dim=1)
            bi_i = -(w_i * torch.log_softmax(bag / tau, dim=1)).sum(1).mean()
            xt = x.permute(1, 2, 0)
            w_t = torch.softmax(xt.detach() / tau, dim=2)
            bi_t = -(w_t * torch.log_softmax(xt / tau, dim=2)).sum(2).mean()
            total_loss = total_loss + args.bi_weight * 0.5 * (bi_i + bi_t)
        if getattr(args, "bia", False):
            k = x.shape[2]
            n = images_num
            q = torch.nn.functional.normalize(text_features, dim=-1)
            bag = torch.nn.functional.normalize(text_features.view(n, k, -1), dim=-1)
            src = torch.arange(n, device=x.device).repeat_interleave(k)
            bia_loss = 0.0
            nchunk = 0
            for s0 in range(0, q.shape[0], args.bia_chunk):
                qc = q[s0:s0 + args.bia_chunk]
                sim = torch.einsum("md,nkd->mnk", qc, bag)
                w = torch.softmax(sim / args.bia_tau, dim=2)
                b = (w * sim).sum(2)
                logp = torch.log_softmax(b / args.bia_temp, dim=1)
                rows = torch.arange(qc.shape[0], device=x.device)
                bia_loss = bia_loss - logp[rows, src[s0:s0 + qc.shape[0]]].mean()
                nchunk += 1
            total_loss = total_loss + args.bia_weight * bia_loss / max(1, nchunk)
        if getattr(args, "rev_assoc", False):
            n = images_num
            kk = x.shape[2]
            _, inv = torch.unique(texts, dim=0, return_inverse=True)
            src = torch.arange(n, device=x.device).repeat_interleave(kk)
            g = int(inv.max()) + 1
            mask = torch.zeros(g, n, dtype=torch.bool, device=x.device)
            mask[inv, src] = True
            xt = x.permute(1, 2, 0).reshape(n * kk, n)
            sim = (xt / args.rev_temp).float()
            pos = mask[inv]
            w = torch.softmax(sim.masked_fill(~pos, -1e4), dim=1)
            numer = torch.logsumexp(sim + torch.log(w.clamp(min=1e-8)), dim=1)
            denom = torch.logsumexp(sim, dim=1)
            rev_loss = -(numer - denom).mean()
            total_loss = total_loss + args.rev_weight * rev_loss
        visual = getattr(getattr(model, "module", model), "visual", None)
        aux_mod = None
        if visual is not None:
            aux_mod = getattr(visual, "line_gate", None) or getattr(visual, "msrf", None)
        lw = getattr(args, "line_weight", 0)
        if aux_mod is not None and lw > 0 and aux_mod.last_aux is not None:
            ramp = 1.0
            if getattr(args, "line_ramp", 0) > 0:
                ramp = min(1.0, (getattr(args, "current_epoch", 0) + 1) / args.line_ramp)
            total_loss = total_loss + lw * ramp * aux_mod.last_aux
        if getattr(args, "ot_weight", 0) > 0:
            _net = getattr(model, "module", model)
            _vis = getattr(_net.visual, "_last_local", None)
            _tok = getattr(_net, "_last_tokens", None)
            if _vis is not None and _tok is not None and hasattr(_net, "ot_v"):
                _b = _vis.shape[0]
                _K = text_features.shape[0] // _b
                _V = torch.nn.functional.adaptive_avg_pool2d(_vis.float(), 7).flatten(2).transpose(1, 2)
                _V = torch.nn.functional.normalize(_net.ot_v(_V), dim=-1)          # [B,49,d]
                _T = torch.nn.functional.normalize(_net.ot_t(_tok.float()[:, :32, :]), dim=-1)  # [N*K,32,d]
                _idx = torch.arange(_b, device=_vis.device)
                _pos_img = _idx.repeat_interleave(_K)                              # [N*K]
                if args.ot_negs > 0:
                    _neg = torch.randint(0, _b, (_b * _K, args.ot_negs), device=_vis.device)
                    _pairs = torch.cat([_pos_img[:, None], _neg], dim=1)           # [N*K,1+M]
                else:
                    _pairs = _pos_img[:, None]
                _Pn = _pairs.shape[1]
                _Vp = _V[_pairs.reshape(-1)].reshape(_pairs.shape[0], _Pn, _V.shape[1], _V.shape[2])
                _Tp = _T.repeat_interleave(_Pn, dim=0).reshape(_pairs.shape[0], _Pn, _T.shape[1], _T.shape[2])
                _C = 1.0 - torch.matmul(_Vp, _Tp.transpose(-1, -2))
                _logP = -_C / args.ot_eps
                for _ in range(args.ot_iters):
                    _logP = _logP - torch.logsumexp(_logP, dim=-1, keepdim=True)
                    _logP = _logP - torch.logsumexp(_logP, dim=-2, keepdim=True)
                _P = torch.exp(_logP)
                _s = -(_P * _C).sum(dim=(-1, -2))                                  # [N*K,1+M]
                _ls = torch.log_softmax(_s / max(args.ot_eps, 1e-6), dim=1)[:, 0]
                _otloss = -_ls.mean()
                total_loss = total_loss + args.ot_weight * _otloss
                tb_loss["images"]["ot"] = _otloss.detach()
        if getattr(args, "t2i_min_weight", 0) > 0:
            _n = images_num
            _k = text_features.shape[0] // _n
            _xt = logits_per_image.view(_n, _n, _k).permute(1, 2, 0)
            _logp = _xt - torch.logsumexp(_xt, dim=-1, keepdim=True)
            _idx = torch.arange(_n, device=_logp.device)
            _ce = -_logp[_idx, :, _idx]
            _t2i_min = _ce.min(dim=1).values.mean()
            total_loss = total_loss + args.t2i_min_weight * _t2i_min
            tb_loss["images"]["t2i_min"] = _t2i_min.detach()
        if getattr(args, "repel_weight", 0) > 0:
            _n = images_num
            _k = text_features.shape[0] // _n
            if _k > 1:
                _tf = torch.nn.functional.normalize(text_features.view(_n, _k, -1), dim=-1)
                _sim = _tf @ _tf.transpose(1, 2)
                _eye = torch.eye(_k, device=_sim.device, dtype=_sim.dtype)
                _off = (_sim * (1 - _eye)).sum(dim=(1, 2)) / (_k * (_k - 1))
                _repel = _off.mean()
                total_loss = total_loss + args.repel_weight * _repel
                tb_loss["images"]["repel"] = _repel.detach()
        return total_loss, tb_loss
    if args.soft_max_mil != 0.:
        try:
            softmax_scale = model.softmax_scale.exp().mean()
        except:
            softmax_scale = model.module.softmax_scale.exp().mean()
        images_num = logits_per_image.shape[0]  # N
        eye = torch.eye(images_num, dtype=torch.bool).unsqueeze(-1).repeat(1, 1, mil_num)
        # move the mil_num different texts per image to their own dimension
        i_t_5 = logits_per_image.reshape((images_num, images_num, mil_num))  # N x N x K
        all_pos = i_t_5[eye].reshape(images_num, mil_num)
        _, pos_idx = all_pos.max(dim=1)
        pos = (torch.nn.functional.softmax(softmax_scale*all_pos.detach(),dim=1)* all_pos).sum(dim=1)
        neg_mat = i_t_5[~eye].reshape(images_num, (images_num - 1) * mil_num)
        full_mat = torch.cat((pos.unsqueeze(-1), neg_mat), dim=1)
        gt_image_text = torch.zeros(images_num, dtype=int)
        if args.gpu is not None:
            gt_image_text = gt_image_text.cuda(args.gpu, non_blocking=True)
        img_text_loss = loss_img(full_mat, gt_image_text)

        # image to text
        txt_logits = i_t_5[:, torch.arange(images_num), pos_idx].t()
        ground_truth_text_image = torch.arange(logits_per_text.shape[1]).long()
        if args.gpu is not None:
            ground_truth_text_image = ground_truth_text_image.cuda(args.gpu, non_blocking=True)
        total_loss = args.soft_max_mil * (img_text_loss +
                                       loss_txt(txt_logits, ground_truth_text_image)) / 2
        return total_loss, tb_loss
    return total_loss, tb_loss


def train(model, data, epoch, optimizer, scaler, scheduler, args, tb_writer=None, loss_func=get_loss):
    os.environ["WDS_EPOCH"] = str(epoch)
    model.train()
    if getattr(args, "freeze_bn", False):
        _net = getattr(model, "module", model)
        for _n, _m in _net.named_modules():
            if isinstance(_m, torch.nn.modules.batchnorm._BatchNorm) and "line_conv" not in _n:
                _m.eval()
    dataloader, sampler = data['train'].dataloader,  data['train'].sampler
    loss_img = nn.CrossEntropyLoss()
    loss_txt = nn.CrossEntropyLoss()
    if args.gpu is not None:
        loss_img = loss_img.cuda(args.gpu)
        loss_txt = loss_txt.cuda(args.gpu)
    if args.distributed and sampler is not None:
        if isinstance(sampler, list):
            [sam_i.set_epoch(epoch) for sam_i in sampler]
        else:
            sampler.set_epoch(epoch)
    num_batches_per_epoch = dataloader.num_batches
    end = time.time()
    args.current_epoch = epoch
    for i, batch in enumerate(dataloader):
        step = num_batches_per_epoch * epoch + i
        scheduler(step)
        optimizer.zero_grad()
        images, texts = batch
        if args.gpu is not None:
            images = images.cuda(args.gpu, non_blocking=True)
            texts = texts.cuda(args.gpu, non_blocking=True)
        data_time = time.time() - end
        m = model.module if args.distributed or args.dp else model
        # with automatic mixed precision.
        if args.precision == "amp":
            with autocast():
                total_loss, tb_loss = loss_func(model, images, texts, loss_img, loss_txt, args)
                scaler.scale(total_loss).backward()
                scaler.step(optimizer)
            scaler.update()
        else:
            total_loss, tb_loss = loss_func(model, images, texts, loss_img, loss_txt, args)
            total_loss.backward()
            optimizer.step()
        # Note: we clamp to 4.6052 = ln(100), as in the original paper.
        m.logit_scale.data = torch.clamp(m.logit_scale.data, 0, 4.6052)
        batch_time = time.time() - end
        if is_master(args) and (i % 100) == 0:
            num_samples = i * len(images) * args.world_size
            samples_per_epoch = dataloader.num_samples
            percent_complete = 100.0 * i / num_batches_per_epoch
            logging.info(
                f"Train Epoch: {epoch} [{num_samples}/{samples_per_epoch} ({percent_complete:.0f}%)]\t"
                f"Loss: {total_loss.item():.6f}\tData (t) {data_time:.3f}\tBatch (t) {batch_time:.3f}"
                f"\tLR: {optimizer.param_groups[0]['lr']:5f}\tlogit_scale {m.logit_scale.data:.3f}"
            )
            # save train loss / etc.
            timestep = epoch * num_batches_per_epoch + i
            log_data = {
                "loss": total_loss.item(),
                "data_time": data_time,
                "batch_time": batch_time,
                "scale":  m.logit_scale.data.item(),
                "lr": optimizer.param_groups[0]["lr"]
            }
            log_imgs = tb_loss['images']
            for name, val in log_data.items():
                name = "train/" + name
                if tb_writer is not None:
                    tb_writer.add_scalar(name, val, timestep)
            for name, val in log_imgs.items():
                name = "train/" + name
                if tb_writer is not None:
                    tb_writer.add_image(name, val.unsqueeze(0), timestep)
        end = time.time()

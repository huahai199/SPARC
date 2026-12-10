import os
import logging
from time import gmtime, strftime, time
from pathlib import Path
import json
import torch
from torch import optim
import torch.distributed as dist
import torch.backends.cudnn as cudnn
from torch.utils.tensorboard import SummaryWriter
from torch.cuda.amp import GradScaler
from clip.clip import _transform, load
from clip.model import convert_weights, CLIP
from clip.model_LORA import convert_weights_LORA, CLIP_LORA
from training.train import train, get_loss, get_loss_multi_label
from training.data import get_data
from training.params import parse_args
from training.logger import setup_primary_logging, setup_worker_logging
from training.scheduler import cosine_lr
from mm_retrieval.inf_itm import image_text_ret
from training.test_defs import get_features_feta, calc_nn_feta
from training.utils import check_existing_results
import loralib as lora
import numpy as np
import random



# Used by https://github.com/openai/CLIP/issues/83 but not below.
# Keeping it incase needed.
def convert_models_to_fp32(model):
    for p in model.parameters():
        p.data = p.data.float()
        if p.grad:
            p.grad.data = p.grad.data.float()


def is_master(args):
    return (not args.distributed) or dist.get_rank() == 0 or args.dp


def main_worker(gpu, ngpus_per_node, log_queue, args):
    args.gpu = gpu
    args.rank = int(os.environ.get('RANK', 0))
    setup_worker_logging(args.rank, log_queue, args.log_level)
    if args.distributed:
        dist.init_process_group(backend='nccl')
    # Log and save params.
    if is_master(args):
        if args.debug:
            import pydevd_pycharm
            pydevd_pycharm.settrace(args.debug_ip, port=args.debug_port, stdoutToServer=True, stderrToServer=True,
                                    suspend=False)
            print(f'Debugger set to {args.debug_ip}:{args.debug_port}')
            logging.info(f'Debugger set to {args.debug_ip}:{args.debug_port}')
            args.workers = 0
        logging.info("Params:")
        params_file = os.path.join(args.logs, args.name, "params.txt")
        with open(params_file, "w") as f:
            for name in sorted(vars(args)):
                val = getattr(args, name)
                logging.info(f"  {name}: {val}")
                f.write(f"{name}: {val}\n")
    if args.dp:
        args.batch_size *= args.world_size
    if args.lora_r != 0:
        CLIP_class = CLIP_LORA
        convert_weights_func = convert_weights_LORA
    else:
        CLIP_class = CLIP
        convert_weights_func = convert_weights
    if args.gpu is not None:
        logging.info(f"Use GPU: {args.gpu} for training")
        torch.cuda.set_device(args.gpu)

    # Do not use skip_reset unless you want to use on of the CLIP model
    if args.openai_pretrained:
        print("Using openai pretrained model")
        logging.info("Using openai pretrained model")
        model, preprocess_train, preprocess_val = load(args.model, jit=False, is_train=True, args=args)
        # model, preprocess_train, preprocess_val = load(args.model, "cuda", jit=True, is_train=True)
    else:
        model_config_file = Path(__file__).parent / f"model_configs/{args.model.replace('/', '-')}.json"
        print('Loading model from', model_config_file)
        logging.info('Loading model from', model_config_file)
        assert os.path.exists(model_config_file)
        with open(model_config_file, 'r') as f:
            model_info = json.load(f)
        model = CLIP_class(**model_info, args=args)
        convert_weights_func(model)
        preprocess_train = _transform(model.visual.input_resolution, is_train=True)
        preprocess_val = _transform(model.visual.input_resolution, is_train=False)

    # See https://discuss.pytorch.org/t/valueerror-attemting-to-unscale-fp16-gradients/81372
    if args.precision == "amp" or args.precision == "fp32" or args.gpu is None:
        convert_models_to_fp32(model)

    if not torch.cuda.is_available():
        model.float()
        logging.warning("using CPU, this will be slow")
    else:
        model.cuda(args.gpu)
        if args.precision == "fp16":
            convert_weights_func(model)
        if args.distributed and args.use_bn_sync:
            model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
        if getattr(args, "line_weight", 0) > 0:
            from clip.line_gate import LineGate
            model.visual.line_gate = LineGate().to(model.visual.conv1.weight.device)
        if getattr(args, "msrf", False):
            from clip.msrf import MSRF
            model.visual.msrf = MSRF().to(model.visual.conv1.weight.device)
        if getattr(args, "attn_mil", False):
            from clip.attn_mil import AttnMIL
            model.attn_mil = AttnMIL(dim=model.visual.attnpool.c_proj.out_features).to(
                model.visual.conv1.weight.device)
        if args.distributed:
            model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[args.gpu], find_unused_parameters=True)
        if args.dp:
            model = torch.nn.DataParallel(model, device_ids=args.multigpu)
        if args.precision == "fp16":
            convert_weights_func(model)


    if getattr(args, "line_conv", ""):
        from clip.attn_blocks import ATTN_KINDS, AttnResidualBlock
        _vnet = getattr(model, "module", model).visual
        _dim = (getattr(_vnet.layer3[-1].conv3, "conv", _vnet.layer3[-1].conv3)).weight.shape[0]
        _dev = _vnet.conv1.weight.device
        if "+" in args.line_conv:
            from clip.attn_blocks import TwoBranchBlock
            _k1, _k2 = args.line_conv.split("+")
            _vnet.line_conv = TwoBranchBlock(
                dim=_dim, mid=args.line_conv_mid, kind_a=_k1, kind_b=_k2
            ).to(_dev)
        elif args.line_conv in ATTN_KINDS:
            _vnet.line_conv = AttnResidualBlock(
                dim=_dim, mid=args.line_conv_mid, kind=args.line_conv,
                gated=getattr(args, "gate", False)
            ).to(_dev)
        else:
            from clip.line_conv import LineConvBlock
            _vnet.line_conv = LineConvBlock(
                dim=_dim, mid=args.line_conv_mid, variant=args.line_conv,
                gated=getattr(args, "gate", False)
            ).to(_dev)
    if getattr(args, "text_mod", ""):
        from clip.text_modules import build_text_module
        _raw = getattr(model, "module", model)
        _raw.text_module = build_text_module(
            args.text_mod,
            dim=_raw.text_projection.shape[0],
            mid=args.text_mod_mid,
            slots=args.text_mod_slots,
            heads=args.text_mod_heads,
            k=args.text_mod_k,
        ).to(_raw.visual.conv1.weight.device)
        for _n, _p in _raw.named_parameters():
            _p.requires_grad = ("text_module" in _n) or ("ot_" in _n) or (("line_conv" in _n) and not getattr(args, "line_conv_frozen", False))
        _tr = sum(p.numel() for p in _raw.parameters() if p.requires_grad)
        print(f"text_mod {args.text_mod}: {_tr/1e6:.3f}M trainable params")
        if getattr(args, "gate", False):
            import torch.nn as _nn
            _w = _raw.text_projection.shape[0]
            _gt = _nn.Sequential(_nn.Linear(2 * _w, 128), _nn.GELU(), _nn.Linear(128, 1))
            _nn.init.normal_(_gt[2].weight, std=1e-3)
            _nn.init.constant_(_gt[2].bias, 4.0)
            _raw.text_gate = _gt.to(_raw.visual.conv1.weight.device)
            for _n2, _p2 in _raw.named_parameters():
                if "text_gate" in _n2:
                    _p2.requires_grad = True
            print("text_gate attached")
    if getattr(args, "rel_head", False):
        from clip.rel_head import RelHead
        _raw = getattr(model, "module", model)
        _raw.rel_head = RelHead(
            dim=_raw.text_projection.shape[0],
            out_dim=_raw.text_projection.shape[1],
            hidden=args.rel_hidden,
            heads=args.rel_heads,
            layer=args.rel_layer,
            gated=getattr(args, "gate", False),
        ).to(_raw.visual.conv1.weight.device)
        for _n, _p in _raw.named_parameters():
            _p.requires_grad = "rel_head" in _n
        print(f"rel_head: {sum(p.numel() for p in _raw.rel_head.parameters())/1e6:.3f}M trainable")
    if getattr(args, "ot_weight", 0) > 0:
        import torch.nn as _nn
        _raw = getattr(model, "module", model)
        _dev = _raw.visual.conv1.weight.device
        _raw.ot_v = _nn.Linear(1024, args.ot_dim).to(_dev)
        _raw.ot_t = _nn.Linear(_raw.text_projection.shape[0], args.ot_dim).to(_dev)
        print(f"ot head: {sum(p.numel() for p in _raw.ot_v.parameters())+sum(p.numel() for p in _raw.ot_t.parameters()):,d} params")
    if getattr(args, "init_ckpt", ""):
        _raw = getattr(model, "module", model)
        _ckpt = torch.load(args.init_ckpt, map_location="cpu")
        _sd = _ckpt.get("state_dict", _ckpt)
        _sd = {(k[len("module."):] if k.startswith("module.") else k): v for k, v in _sd.items()}
        _miss, _unexp = _raw.load_state_dict(_sd, strict=False)
        _miss = [k for k in _miss if "lora" not in k and "line_conv" not in k and "text_module" not in k and "ot_" not in k and "rel_head" not in k and "text_gate" not in k]
        if _unexp:
            raise RuntimeError(f"init_ckpt unexpected keys: {_unexp[:5]}")
        if _miss:
            raise RuntimeError(f"init_ckpt missing keys: {_miss[:5]}")
        print(f"initialized from {args.init_ckpt}")
    if getattr(args, "line_conv", ""):
        _net = getattr(model, "module", model)
        for _n, _p in _net.named_parameters():
            _p.requires_grad = (("line_conv" in _n) and not getattr(args, "line_conv_frozen", False)) or ("text_module" in _n) or ("ot_" in _n) or ("rel_head" in _n) or ("text_gate" in _n)
        print(f"line_conv only: {sum(p.numel() for p in _net.parameters() if p.requires_grad)/1e6:.3f}M trainable")
    data = get_data(args, (preprocess_train, preprocess_val))

    exclude = lambda n: "bn" in n or "ln" in n or "bias" in n or 'logit_scale' in n
    include = lambda n: not exclude(n)
    if args.lora_r != 0:
        lora.mark_only_lora_as_trainable(model)
        for _lm_n, _lm_p in getattr(model, "module", model).named_parameters():
            if (("line_conv" in _lm_n) and not getattr(args, "line_conv_frozen", False)) \
               or any(_s in _lm_n for _s in ("text_module", "text_gate", "rel_head", "ot_")):
                _lm_p.requires_grad = True
    named_parameters = list(model.named_parameters())
    gain_or_bias_params = [p for n, p in named_parameters if exclude(n) and p.requires_grad]
    rest_params = [p for n, p in named_parameters if include(n) and p.requires_grad]
    if args.train_data is None:
        optimizer = None
        scheduler = None
    else:
        if args.lora_r == 0:
            optimizer_params = [
                {"params": gain_or_bias_params, "weight_decay": 0.},
                {"params": rest_params, "weight_decay": args.wd}
            ]
        else:
            optimizer_params = [
                {"params": rest_params, "weight_decay": args.wd}
            ]
        optimizer = optim.AdamW(optimizer_params, lr=args.lr, betas=(args.beta1, args.beta2), eps=args.eps)
        if getattr(args, "text_lr", 0) > 0:
            _tg = [p for n, p in named_parameters if "text_module" in n and p.requires_grad]
            if _tg:
                _ids = set(id(p) for p in _tg)
                for _g in optimizer.param_groups:
                    _g["params"] = [p for p in _g["params"] if id(p) not in _ids]
                    _g.setdefault("lr_scale", 1.0)
                optimizer.add_param_group({"params": _tg, "weight_decay": 0.0,
                                           "lr_scale": args.text_lr / args.lr})
                print(f"text_lr: {len(_tg)} tensors at lr={args.text_lr:g}")
        total_steps = data["train"].dataloader.num_batches * args.epochs
        scheduler = cosine_lr(optimizer, args.lr, args.warmup, total_steps)
    scaler = GradScaler() if args.precision == "amp" else None
    # optionally resume from a checkpoint
    start_epoch = 0
    if args.resume is not None:
        if args.resume == 'auto':
            if os.path.exists(os.path.join(args.checkpoint_path, f"epoch_latest.pt")):
                args.resume = os.path.join(args.checkpoint_path, f"epoch_latest.pt")

        if os.path.isfile(args.resume):
            if args.gpu is None:
                checkpoint = torch.load(args.resume)
            else:
                # Map model to be loaded to specified single gpu.
                loc = "cuda:{}".format(args.gpu)
                checkpoint = torch.load(args.resume, map_location=loc)
            start_epoch = checkpoint["epoch"]
            sd = checkpoint["state_dict"]
            if not args.distributed and next(iter(sd.items()))[0].startswith('module'):
                sd = {k[len('module.'):]: v for k, v in sd.items()}
            missing_keys, unexpected_keys = model.load_state_dict(sd, strict=False)
            if unexpected_keys:
                raise RuntimeError(f'Encountered unexpected_keys: {unexpected_keys}')
            missing_keys_x_lora = [key for key in missing_keys if 'lora' not in key and 'msrf' not in key and 'line_gate' not in key and 'attn_mil' not in key]
            if missing_keys_x_lora:
                raise RuntimeError(f'Encountered missing_keys not related to LORA: {missing_keys_x_lora}')
            if optimizer is not None:
                optimizer.load_state_dict(checkpoint["optimizer"])
            logging.info(
                f"=> loaded checkpoint '{args.resume}' (epoch {checkpoint['epoch']})"
            )
        elif args.resume == 'auto':
            logging.info("=> no checkpoint found at '{}'".format(args.checkpoint_path))
        else:
            logging.info("=> no checkpoint found at '{}'".format(args.resume))

    cudnn.benchmark = True
    cudnn.deterministic = False

    # determine if this worker should save logs and checkpoints.
    # only do so if it is the 0th worker.
    args.save_logs = (args.logs is not None and args.logs != '' and args.logs.lower() != 'none') and (
        (not args.distributed) or args.rank == 0
    )
    writer = None
    if args.save_logs and args.tensorboard:
        writer = SummaryWriter(args.tensorboard_path)

    if args.lora_r == 0:
        net = getattr(model, "module", model)
        if args.freeze_net == 'text':
            for param in net.transformer.parameters():
                param.requires_grad = False
            print("Text transformer is frozen")
            logging.info("Text transformer is frozen")
        elif args.freeze_net == 'visual':
            for param in net.visual.parameters():
                param.requires_grad = False
            print("visual network is frozen")
            logging.info("visual network is frozen")
        elif args.freeze_net == 'all':
            for param in net.transformer.parameters():
                param.requires_grad = False
            for param in net.visual.parameters():
                param.requires_grad = False
            print("Entire network except text embedding and projection are frozen")
            logging.info("Entire network except text embedding and projection are frozen")
    else:
        lora.mark_only_lora_as_trainable(model)
        for _lm_n, _lm_p in getattr(model, "module", model).named_parameters():
            if (("line_conv" in _lm_n) and not getattr(args, "line_conv_frozen", False)) \
               or any(_s in _lm_n for _s in ("text_module", "text_gate", "rel_head", "ot_")):
                _lm_p.requires_grad = True
    calc_nn_func = calc_nn_feta
    if args.choose_one_baseline:
        get_loss_func = get_loss
    else:
        get_loss_func = get_loss_multi_label

    if args.train_data is None:
        get_features_func = get_features_feta
        acc_dict_path = os.path.join(os.path.dirname(args.val_data), f'{args.name}')
        image_text_ret(model=model, eval_dataloader=data['val'].dataloader, get_features=get_features_func,
                       calc_nn_func=calc_nn_func, val_preprocess=preprocess_val, output_path=acc_dict_path,
                       tb_writer=writer, is_master=is_master(args), args=args)
        return
    start_time = time()
    for epoch in range(start_epoch, args.epochs):
        if args.rank == 0:
            logging.info(f'Start epoch {epoch}')
        train(model, data, epoch, optimizer, scaler, scheduler, args, writer, loss_func=get_loss_func)
        if args.val_data is not None:
            get_features_func = get_features_feta
            acc_dict_path = os.path.join(os.path.dirname(args.val_data), f'{args.name}_{epoch}')
            if is_master(args):
                image_text_ret(model=model, eval_dataloader=data['val'].dataloader, get_features=get_features_func,
                               calc_nn_func=calc_nn_func, val_preprocess=preprocess_val, output_path=acc_dict_path,
                               tb_writer=writer, is_master=is_master(args), epoch=epoch, args=args)
        # Saving checkpoints.
        if is_master(args):
            torch.save({"epoch": epoch + 1, "name": args.name, "state_dict": get_state_dict(model, args.lora_r),
                        "optimizer": optimizer.state_dict()}, os.path.join(args.checkpoint_path, f"epoch_latest.pt"))
            if (epoch + 1) == args.epochs or (args.save_frequency > 0 and ((epoch + 1) % args.save_frequency) == 0):
                torch.save({"epoch": epoch + 1, "name": args.name, "state_dict": get_state_dict(model, args.lora_r),
                            "optimizer": optimizer.state_dict()},
                           os.path.join(args.checkpoint_path, f"epoch_{epoch + 1}.pt"))
        end_time = time()
        print(f'Epoch {epoch} total time: {(end_time - start_time)/60}')
        logging.info(f'Epoch {epoch} total time: {(end_time - start_time)/60}')
        if (args.data_mode == "ikea" and epoch == 5) or \
                (args.data_mode == "cm" and args.exp_mode == "zero" and epoch == getattr(args, "stop_epoch", 2)):
            # Early stopping IKEA training as most of the gain is already available after 5 epochs
            # Early stopping car manuals zero shot training as most of the gain is already available after 2 epochs
            break
    return 0


def get_state_dict(model_ext, lora_r):
    if lora_r == 0:
        return model_ext.state_dict()
    else:
        _sd = lora.lora_state_dict(model_ext)
        _raw = getattr(model_ext, "module", model_ext)
        for _k, _v in _raw.state_dict().items():
            if any(_s in _k for _s in ("line_conv", "text_module", "text_gate", "rel_head", "ot_")):
                _sd[_k] = _v
        return _sd


def main(args):
    if os.environ.get("LOCAL_RANK") is not None:
        args.local_rank = int(os.environ["LOCAL_RANK"])
    args.gpu = args.local_rank if args.local_rank is not None else args.gpu
    # get the name of the experiments
    if args.name is None:
        args.name = strftime(
            f"lr={args.lr}_"
            f"wd={args.wd}_"
            f"agg={args.aggregate}_"
            f"model={args.model}_"
            f"batchsize={args.batch_size}_workers={args.workers}_date=%Y-%m-%d-%H-%M-%S",
            gmtime(),
        )

    if args.copy_codebase:
        import sys
        import subprocess
        from shutil import copytree, ignore_patterns
        new_code_path = os.path.join(args.logs, args.name, "code")
        if os.path.exists(new_code_path):
            print(f"Error. Experiment already exists at {new_code_path}. Use --name to specify a new experiment.")
            logging.info(f"Error. Experiment already exists at {new_code_path}. Use --name to specify a new experiment.")
            return -1
        print(f"Copying codebase to {new_code_path}")
        logging.info(f"Copying codebase to {new_code_path}")
        current_code_path = os.path.realpath(__file__)
        for _ in range(3):
            current_code_path = os.path.dirname(current_code_path)
        copytree(current_code_path, new_code_path, ignore=ignore_patterns('log', 'logs', 'wandb'))
        print("Done copying code.")
        logging.info("Done copying code.")
        os.environ["PYTHONPATH"] = f"{os.environ['PYTHONPATH']}:{os.path.join(new_code_path, 'src')}"
        main_file = os.path.join(new_code_path, "src", "training", "main.py")
        argv = sys.argv
        argv.remove('--copy-codebase')
        argv.extend(['--name', args.name])
        command = [sys.executable] + argv
        print("Executing command:", " ".join(command))
        logging.info("Executing command:", " ".join(command))
        subprocess.check_call(command)
        return 1

    args.log_path = os.path.join(args.logs, args.name, "out.log")
    if check_existing_results(args.log_path, args.epochs) and args.train_data:
        print('Full run results already available, cancelling run')
        logging.info('Full run results already available, cancelling run')
        return 1
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    assert args.precision in ['amp', 'fp16', 'fp32']
    args.ngpus_per_node = torch.cuda.device_count()

    args.tensorboard = 'tensorboard' in args.report_to or 'all' in args.report_to

    args.tensorboard_path = os.path.join(args.logs, args.name, "tensorboard") if args.tensorboard else ''
    args.checkpoint_path = os.path.join(args.logs, args.name, "checkpoints")
    for dirname in [args.tensorboard_path, args.checkpoint_path]:
        if dirname:
            os.makedirs(dirname, exist_ok=True)
    # Set logger
    args.log_level = logging.DEBUG if args.debug else logging.INFO
    log_queue = setup_primary_logging(args.log_path, args.log_level)
    main_worker(args.gpu, None, log_queue, args)
    return 0


if __name__ == "__main__":
    args = parse_args()
    main(args)

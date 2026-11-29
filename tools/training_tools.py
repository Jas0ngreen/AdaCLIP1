import torch.backends.cudnn as cudnn
from torch.utils.tensorboard import SummaryWriter
import os
import random
import torch
import numpy as np


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def setup_paths(args):
    save_root = args.save_path

    if isinstance(args.training_data, (list, tuple)):
        training_data_name = '-'.join(str(name) for name in args.training_data)
    else:
        training_data_name = str(args.training_data)

    model_root = os.path.join(save_root, 'models')
    log_root = os.path.join(save_root, 'logs')
    csv_root = os.path.join(save_root, 'csvs')
    image_root = os.path.join(save_root, 'images')
    tensorboard_root = os.path.join(save_root, 'tensorboard')

    os.makedirs(model_root, exist_ok=True)
    os.makedirs(log_root, exist_ok=True)
    os.makedirs(csv_root, exist_ok=True)
    os.makedirs(image_root, exist_ok=True)
    os.makedirs(tensorboard_root, exist_ok=True)

    if args.use_hsf:
        model_name = f'{args.exp_indx}s-pretrained-{training_data_name}-{args.model}-' \
                     f'{args.prompting_type}-{args.prompting_branch}-' \
                     f'D{args.prompting_depth}-L{args.prompting_length}-HSF-K{args.k_clusters}'
    else:
        model_name = f'{args.exp_indx}s-pretrained-{training_data_name}-{args.model}-' \
                     f'{args.prompting_type}-{args.prompting_branch}-' \
                     f'D{args.prompting_depth}-L{args.prompting_length}-WO-HSF'

    model_name += (
        f'-F{args.fusion_mode}'
        f'-W{args.static_warmup_epochs}'
        f'-S{args.seed}'
    )

    if args.fusion_mode == 'residual_layer_gate':
        model_name += f'-M{args.prompt_ema_momentum:g}'

    if args.fusion_mode in ('layer_gate', 'residual_layer_gate', 'shared_gate'):
        model_name += f'-GLR{args.gate_learning_rate:g}'

    if args.fusion_mode == 'shared_gate':
        model_name += (
            f'-GE{args.gate_epochs}'
            f'-GT{args.gate_utility_temperature:g}'
            f'-GW{args.gate_task_weight:g}'
        )

    peercal_mode = getattr(args, 'peercal_mode', 'none')
    if peercal_mode and peercal_mode != 'none':
        excl_r = getattr(args, 'peer_excl_radius', 2)
        hnm_w = getattr(args, 'hnm_weight', 0.5)
        model_name += f'-PC_{peercal_mode}-R{excl_r}-HNM{hnm_w:g}'

    val_split_mode = getattr(args, 'val_split_mode', 'target')
    eval_tag = 'srcval' if val_split_mode == 'source_holdout' else str(args.testing_data)

    # prepare model path
    ckp_path = os.path.join(model_root, model_name)

    # prepare tensorboard dir
    tensorboard_dir = os.path.join(tensorboard_root, f'{model_name}-{eval_tag}')
    if os.path.exists(tensorboard_dir):
        import shutil
        shutil.rmtree(tensorboard_dir)
    tensorboard_logger = SummaryWriter(log_dir=tensorboard_dir)

    # prepare csv path
    csv_path = os.path.join(csv_root, f'{model_name}-{eval_tag}.csv')

    # prepare image path
    image_dir = os.path.join(image_root, f'{model_name}-{eval_tag}')
    os.makedirs(image_dir, exist_ok=True)

    # prepare log path
    log_path = os.path.join(log_root, f'{model_name}-{eval_tag}.txt')

    return model_name, image_dir, csv_path, log_path, ckp_path, tensorboard_logger

import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)
import os
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
from torch.utils.data import DataLoader
from tqdm import tqdm
import argparse
import json
import math
import os
import torch
from pathlib import Path

# Importing from local modules
from tools import write2csv, setup_paths, setup_seed, log_metrics, Logger
from dataset import get_data
from method import AdaCLIP_Trainer
from method.text_prototype import (
    DEFAULT_LOCAL_KERNEL_SIZE, DEFAULT_LOCAL_RESIDUAL_COUNT, LOCAL_KERNEL_SIZES,
    LOCAL_RESIDUAL_COUNTS, PROTOTYPE_MODES,
    prototype_baseline_signature, prototype_variant,
)

# TODO 最后代码完成删掉
#setup_seed(111)

def validate_gate_resume(args):
    """Validate before setup_paths can create/replace any run artifacts."""
    baseline = getattr(args, 'gate_from_baseline', '')
    if baseline and args.resume_gate_from:
        raise ValueError("--gate_from_baseline and --resume_gate_from are mutually exclusive")
    if not args.resume_gate_from and not baseline:
        return
    if args.fusion_mode != "shared_gate":
        raise ValueError("Gate-only initialization requires --fusion_mode shared_gate")
    if baseline and (args.prompting_type != 'SD' or args.batch_size != 1):
        raise ValueError("--gate_from_baseline requires SD prompts and batch_size=1")
    source = Path(baseline or args.resume_gate_from).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"Stage-one checkpoint not found: {source}")
    if not baseline and not source.name.endswith("_base.pth"):
        raise ValueError("--resume_gate_from must point to the stage-one *_base.pth, not *_final.pth")
    destination = Path(args.save_path).expanduser().resolve()
    if destination in source.parents:
        raise ValueError("Use a new --save_path outside the source checkpoint directory")
    if destination.exists() and (not destination.is_dir() or any(destination.iterdir())):
        raise ValueError("Gate restart requires a new or empty --save_path to preserve existing results")
    if baseline:
        args.gate_from_baseline = str(source)
    else:
        args.resume_gate_from = str(source)


def train_text_prototypes(model, args, run_dir, logger):
    signature = prototype_baseline_signature(args)
    model.load(args.ckt_path, require_complete=True)
    model.requires_grad_(False)
    frozen = [(parameter, parameter._version) for parameter in model.parameters()]
    adapter = model.attach_text_prototypes(
        args.prototype_mode,
        local_kernel_size=getattr(args, "prototype_local_kernel_size", DEFAULT_LOCAL_KERNEL_SIZE),
        local_residual_count=getattr(args, "prototype_local_residual_count", DEFAULT_LOCAL_RESIDUAL_COUNT),
    )
    optimizer = torch.optim.AdamW(adapter.parameters(), lr=args.learning_rate, weight_decay=0.0)
    count = sum(parameter.numel() for parameter in adapter.parameters())
    logger.info(f"Training {count} text prototype parameters on source data")

    _, source, source_root = get_data(
        dataset_type_list=args.training_data, transform=model.preprocess,
        target_transform=model.transform, training=True,
    )
    logger.info(f"Source data root: {source_root}")
    loader = DataLoader(source, batch_size=args.batch_size, shuffle=True)
    for epoch in tqdm(range(args.epoch), desc="text prototype training"):
        total, task, normal = model.train_text_prototype_epoch(
            tqdm(loader, desc=f"epoch {epoch + 1}", leave=False), optimizer, args.prototype_normal_weight,
        )
        if any(parameter._version != version or parameter.grad is not None for parameter, version in frozen):
            raise RuntimeError("A frozen AdaCLIP parameter was modified")
        if any(not torch.isfinite(parameter).all() for parameter in adapter.parameters()):
            raise RuntimeError("Non-finite text prototype weights")
        logger.info(f"Epoch {epoch + 1}/{args.epoch} loss={total:.6f} "
                    f"segmentation={task:.6f} normal_penalty={normal:.6f}, frozen parameters verified")

    checkpoint = run_dir / "text_prototype_final.pth"
    torch.save({
        "mode": adapter.mode, "local_kernel_size": adapter.local_kernel_size,
        "local_residual_count": adapter.local_residual_count,
        "baseline": signature, "state_dict": adapter.state_dict(),
    }, checkpoint)
    logger.info(f"Text prototype checkpoint: {checkpoint}")


def train(args):
    validate_gate_resume(args)
    from_baseline = bool(getattr(args, 'gate_from_baseline', ''))
    direct_pilot = getattr(args, 'direct_gate_pilot', False)
    if direct_pilot:
        if not from_baseline or args.gate_epochs != 1 or args.epoch != 0:
            raise ValueError("--direct_gate_pilot requires --gate_from_baseline, --epoch 0 and --gate_epochs 1")
        if args.gate_task_weight != 0:
            raise ValueError("Direct pilot uses pure task loss; leave --gate_task_weight 0 (legacy option ignored)")
        if (not args.training_data or len(set(args.training_data)) != len(args.training_data)
                or not set(args.training_data) <= {'mvtec', 'colondb'}):
            raise ValueError("Direct pilot only accepts distinct mvtec/colondb training sources")
        if args.pilot_train_per_group < 1 or args.pilot_val_per_group < 1:
            raise ValueError("Pilot per-group sample counts must be positive")
    if args.fusion_mode == "shared_gate":
        if (not (args.resume_gate_from or from_baseline) and args.epoch <= 0) or args.gate_epochs <= 0:
            raise ValueError("--epoch (unless restarting gates) and --gate_epochs must be positive")
        if args.gate_utility_temperature <= 0:
            raise ValueError("--gate_utility_temperature must be positive")
        if args.gate_task_weight < 0:
            raise ValueError("--gate_task_weight must be nonnegative")
    setup_seed(args.seed)
    prototype_mode = getattr(args, "prototype_mode", None)
    local_kernel_size = getattr(args, "prototype_local_kernel_size", DEFAULT_LOCAL_KERNEL_SIZE)
    local_residual_count = getattr(args, "prototype_local_residual_count", DEFAULT_LOCAL_RESIDUAL_COUNT)
    variant = prototype_variant(prototype_mode, local_kernel_size, local_residual_count)
    if prototype_mode:
        if args.fusion_mode != "add" or args.batch_size != 1 or args.static_warmup_epochs != 0:
            raise ValueError("Text prototype training requires add fusion, batch size 1 and no prompt warm-up")
        if args.epoch < 1 or not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
            raise ValueError("Text prototype training requires positive epochs and learning rate")
        if not math.isfinite(args.prototype_normal_weight) or args.prototype_normal_weight < 0:
            raise ValueError("--prototype_normal_weight must be finite and nonnegative")
        if not Path(args.ckt_path).is_file():
            raise FileNotFoundError("Supply the add baseline checkpoint via --ckt_path")

    # Configurations
    epochs = args.epoch
    learning_rate = args.learning_rate
    batch_size = args.batch_size
    image_size = args.image_size
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    save_fig = args.save_fig

    # Set up paths
    if prototype_mode:
        run_dir = Path(args.save_path) / f"text_prototype_{variant}_s{args.seed}"
        run_dir.mkdir(parents=True, exist_ok=False)
        log_path = str(run_dir / "train.txt")
        model_name = run_dir.name
    else:
        model_name, image_dir, csv_path, log_path, ckp_path, tensorboard_logger = setup_paths(args)
    # Logger
    logger = Logger(log_path)

    # Print basic information
    for key, value in sorted(vars(args).items()):
        logger.info(f'{key} = {value}')

    logger.info('Model name: {:}'.format(model_name))

    config_path = os.path.join('./model_configs', f'{args.model}.json')

    # Prepare model
    with open(config_path, 'r') as f:
        model_configs = json.load(f)

    # Set up the feature hierarchy
    n_layers = model_configs['vision_cfg']['layers']
    substage = n_layers // 4
    features_list = [substage, substage * 2, substage * 3, substage * 4]

    model = AdaCLIP_Trainer(
        backbone=args.model,
        feat_list=features_list,
        input_dim=model_configs['vision_cfg']['width'],
        output_dim=model_configs['embed_dim'],
        learning_rate=learning_rate,
        device=device,
        image_size=image_size,
        prompting_depth=args.prompting_depth,
        prompting_length=args.prompting_length,
        prompting_branch=args.prompting_branch,
        prompting_type=args.prompting_type,
        use_hsf=args.use_hsf,
        k_clusters=args.k_clusters,
        fusion_mode=args.fusion_mode,
        gate_learning_rate=args.gate_learning_rate,
    ).to(device)

    if prototype_mode:
        train_text_prototypes(model, args, run_dir, logger)
        return

    if from_baseline:
        count = model.load_baseline_for_shared_gate(args.gate_from_baseline)
        logger.info(f'Baseline import PASS: {count} detector tensors copied exactly; gate initialized at 0.5.')
        logger.info('Skipping dual-path training; source-only gate training, no target dataset loading/evaluation.')
    elif args.resume_gate_from:
        model.load(args.resume_gate_from, require_complete=True)
        logger.info(f'Restarting gate training from: {args.resume_gate_from}')
        logger.info('Skipping dual-path training; optimizer and RNG restart fresh (not exact continuation).')

    if direct_pilot:
        from tools.direct_gate_pilot import run_direct_gate_pilot
        try:
            run_direct_gate_pilot(model, args, logger, ckp_path, get_data)
        finally:
            tensorboard_logger.close()
        return

    train_data_cls_names, train_data, train_data_root = get_data(
        dataset_type_list=args.training_data,
        transform=model.preprocess,
        target_transform=model.transform,
        training=True)

    train_dataloader = torch.utils.data.DataLoader(train_data, batch_size=batch_size, shuffle=True)
    if not from_baseline:
        test_data_cls_names, test_data, test_data_root = get_data(
            dataset_type_list=args.testing_data,
            transform=model.preprocess,
            target_transform=model.transform,
            training=False)
        logger.info('Data Root: training, {:}; testing, {:}'.format(train_data_root, test_data_root))
        test_dataloader = torch.utils.data.DataLoader(test_data, batch_size=batch_size, shuffle=False)
    else:
        logger.info(f'Data Root: training, {train_data_root}; --testing_data ignored.')

    if args.fusion_mode == "shared_gate":
        # Train both reference paths on the auxiliary data. The gate is bypassed.
        if not (args.resume_gate_from or from_baseline):
            for epoch in tqdm(range(epochs), desc="dual-path training"):
                loss = model.train_epoch(train_dataloader, stage="dual")
                logger.info(f'dual epoch [{epoch + 1}/{epochs}], loss:{loss:.4f}')
                tensorboard_logger.add_scalar('dual/loss', loss, epoch)
        # In restart mode this saves a copy of the loaded starting weights in
        # the new run directory so base/final comparison remains self-contained.
        model.save(ckp_path + '_base.pth')

        model.prepare_shared_gate_training()
        logger.info('Gate objective: endpoints=0,1; batch-preserving loss; paired RNG; '
                    'cloned targets. Epoch statistics use training images/augmentations and pre-update gates.')
        for epoch in tqdm(range(args.gate_epochs), desc="shared-gate training"):
            loss = model.train_epoch(
                train_dataloader,
                stage="gate",
                utility_temperature=args.gate_utility_temperature,
                task_weight=args.gate_task_weight,
            )
            frozen_count = model.assert_shared_gate_frozen()
            logger.info(
                f'Freeze check PASS: {frozen_count} non-gate checkpoint tensors unchanged; '
                'only shared gate parameters are in the optimizer.'
            )
            logger.info(
                f'gate epoch [{epoch + 1}/{args.gate_epochs}], loss:{loss:.4f}'
            )
            tensorboard_logger.add_scalar('gate/loss', loss, epoch)
            logger.info('Gate training statistics: ' + json.dumps(model.last_gate_training_statistics, allow_nan=False))
            for name, values in model.last_gate_training_statistics.items():
                for metric, value in values.items():
                    tensorboard_logger.add_scalar(f'gate_train/{name}/{metric}', value, epoch)

        # The target dataset is evaluated only after training; it never selects a checkpoint.
        final_path = ckp_path + '_final.pth'
        model.save(final_path)
        logger.info(f'Final shared-gate checkpoint: {final_path}')
        if from_baseline:
            logger.info('Baseline gate-only training: DONE; no target evaluation performed.')
            tensorboard_logger.close()
            return
        metric_dict = model.evaluation(
            test_dataloader,
            test_data_cls_names,
            save_fig,
            image_dir,
            collect_gate_stats=args.log_gate_stats,
        )
        log_metrics(metric_dict, logger, tensorboard_logger, epochs + args.gate_epochs)
        for key, values in metric_dict.items():
            write2csv(values, test_data_cls_names, key, csv_path)
        if args.log_gate_stats:
            for branch, layers in model.last_gate_statistics.items():
                for layer, statistics in enumerate(layers):
                    logger.info(f'Gate branch={branch} layer={layer} {statistics}')
        tensorboard_logger.close()
        return

    # Typically, we use MVTec or VisA as the validation set. The best model from this validation
    # process is then used for zero-shot anomaly detection on novel categories.
    best_f1 = -1e1

    for epoch in tqdm(range(epochs)):
        loss = model.train_epoch(train_dataloader)

        epoch_ckp_path = f'{ckp_path}_epoch_{epoch + 1}.pth'
        model.save(epoch_ckp_path)

        # Logs
        if (epoch + 1) % args.print_freq == 0:
            logger.info('epoch [{}/{}], loss:{:.4f}'.format(epoch + 1, epochs, loss))
            tensorboard_logger.add_scalar('loss', loss, epoch)

        # Validation
        if (epoch + 1) % args.valid_freq == 0 or (epoch == epochs - 1):
            if epoch == epochs - 1:
                save_fig_flag = save_fig
            else:
                save_fig_flag = False

            logger.info('=============================Testing ====================================')
            metric_dict = model.evaluation(
                test_dataloader,
                test_data_cls_names,
                save_fig_flag,
                image_dir,
                collect_gate_stats=args.log_gate_stats,
            )

            log_metrics(
                metric_dict,
                logger,
                tensorboard_logger,
                epoch
            )

            if args.log_gate_stats:
                gate_statistics = getattr(
                    model,
                    'last_gate_statistics',
                    {},
                )

                if not gate_statistics:
                    logger.info(
                        'Gate statistics are unavailable for the current configuration.'
                    )

                for branch, layer_statistics in gate_statistics.items():
                    for layer, statistics in enumerate(layer_statistics):
                        inactive_label = (
                            ' [inactive]'
                            if branch == 'text' and layer == 0
                            else ''
                        )

                        logger.info(
                            f'Gate branch={branch} '
                            f'layer={layer}{inactive_label} '
                            f'mean={statistics["mean"]:.6f} '
                            f'std={statistics["std"]:.6f} '
                            f'min={statistics["min"]:.6f} '
                            f'max={statistics["max"]:.6f} '
                            f'p01={statistics["p01"]:.6f} '
                            f'p99={statistics["p99"]:.6f} '
                            f'near0={statistics["near0"]:.4f} '
                            f'near2={statistics["near2"]:.4f}'
                        )

                        for statistic_name, statistic_value in statistics.items():
                            tensorboard_logger.add_scalar(
                                f'gate/{branch}/layer_{layer}/{statistic_name}',
                                statistic_value,
                                epoch,
                            )

            f1_px = metric_dict['Average']['f1_px']

            # Save best
            if f1_px > best_f1:
                for k in metric_dict.keys():
                    write2csv(metric_dict[k], test_data_cls_names, k, csv_path)

                ckp_path_best = ckp_path + '_best.pth'
                model.save(ckp_path_best)
                best_f1 = f1_px



def str2bool(v):
    return v.lower() in ("yes", "true", "t", "1")

if __name__ == '__main__':
    parser = argparse.ArgumentParser("AdaCLIP", add_help=True)

    # Paths and configurations
    parser.add_argument("--training_data", type=str, default=["mvtec", "colondb"], nargs='+',
                        help="Datasets for training (default: ['mvtec', 'colondb'])")
    parser.add_argument("--testing_data", type=str, default="visa", help="Dataset for testing (default: 'visa')")

    parser.add_argument("--save_path", type=str, default='./workspaces',
                        help="Directory to save results (default: './workspaces')")

    parser.add_argument("--model", type=str, default="ViT-L-14-336",
                        choices=["ViT-B-16", "ViT-B-32", "ViT-L-14", "ViT-L-14-336"],
                        help="The CLIP model to be used (default: 'ViT-L-14-336')")

    parser.add_argument("--save_fig", type=str2bool, default=False,
                        help="Save figures for visualizations (default: False)")
    parser.add_argument("--ckt_path", type=str, default='', help="Path to the pre-trained model (default: '')")
    parser.add_argument("--prototype_mode", choices=PROTOTYPE_MODES,
                        help="Train just a text prototype adapter from the add baseline in --ckt_path")
    parser.add_argument("--prototype_local_kernel_size", type=int, choices=LOCAL_KERNEL_SIZES,
                        default=DEFAULT_LOCAL_KERNEL_SIZE,
                        help="Neighborhood size in patches for local prototype routing (default: 3)")
    parser.add_argument("--prototype_local_residual_count", type=int, choices=LOCAL_RESIDUAL_COUNTS,
                        default=DEFAULT_LOCAL_RESIDUAL_COUNT,
                        help="Number of learnable residual directions in local mode (default: 3)")
    parser.add_argument("--prototype_normal_weight", type=float, default=0.0,
                        help="Weight of the source normal-pixel one-sided penalty")

    # Hyper-parameters
    parser.add_argument("--exp_indx", type=int, default=0, help="Index of the experiment (default: 0)")
    parser.add_argument("--epoch", type=int, default=5, help="Number of epochs (default: 5)")
    parser.add_argument("--learning_rate", type=float, default=0.01, help="Learning rate (default: 0.01)")
    parser.add_argument("--batch_size", type=int, default=1, help="Batch size (default: 1)")

    parser.add_argument("--image_size", type=int, default=518, help="Size of the input images (default: 518)")
    parser.add_argument("--print_freq", type=int, default=1, help="Frequency of print statements (default: 1)")
    parser.add_argument("--valid_freq", type=int, default=1, help="Frequency of validation (default: 1)")

    # Prompting parameters
    parser.add_argument("--prompting_depth", type=int, default=4, help="Depth of prompting (default: 4)")
    parser.add_argument("--prompting_length", type=int, default=5, help="Length of prompting (default: 5)")
    parser.add_argument("--prompting_type", type=str, default='SD', choices=['', 'S', 'D', 'SD'],
                        help="Type of prompting. 'S' for Static, 'D' for Dynamic, 'SD' for both (default: 'SD')")
    parser.add_argument("--prompting_branch", type=str, default='VL', choices=['', 'V', 'L', 'VL'],
                        help="Branch of prompting. 'V' for Visual, 'L' for Language, 'VL' for both (default: 'VL')")

    parser.add_argument("--use_hsf", type=str2bool, default=True,
                        help="Use HSF for aggregation. If False, original class embedding is used (default: True)")
    parser.add_argument("--k_clusters", type=int, default=20, help="Number of clusters (default: 20)")

    # 确保baseline可以复现
    parser.add_argument(
        "--seed",
        type=int,
        default=111,
        help="Random seed"
    )

    # 加入融合参数模式
    parser.add_argument(
        "--fusion_mode",
        type=str,
        default="add",
        choices=["add", "layer_gate", "residual_layer_gate", "shared_gate"],
        help="Static and dynamic prompt fusion method"
    )

    parser.add_argument(
        "--gate_learning_rate",
        type=float,
        default=0.001,
        help="Learning rate for layer-wise Gate modules"
    )

    parser.add_argument(
        "--direct_gate_pilot", action="store_true",
        help="One-epoch pure task-loss gate pilot with disjoint source train/validation subsets; no target data",
    )
    parser.add_argument("--pilot_train_per_group", type=int, default=8)
    parser.add_argument("--pilot_val_per_group", type=int, default=2)
    parser.add_argument("--pilot_split_seed", type=int, default=111)
    parser.add_argument(
        "--gate_from_baseline", type=str, default="",
        help="Import an add baseline and train only gates on source data; new save_path, no target evaluation",
    )
    parser.add_argument(
        "--resume_gate_from", type=str, default="",
        help="Restart only shared-gate training from a stage-one *_base.pth; use a new --save_path",
    )
    parser.add_argument(
        "--gate_epochs", type=int, default=3,
        help="Gate-only epochs after dual-path training (shared_gate only)",
    )
    parser.add_argument(
        "--gate_utility_temperature", type=float, default=1.0,
        help="Temperature for static-vs-dynamic loss targets (shared_gate only)",
    )
    parser.add_argument(
        "--gate_task_weight", type=float, default=0.0,
        help="Optional gated detection-loss weight in gate-only training",
    )

    parser.add_argument(
        "--log_gate_stats",
        type=str2bool,
        default=False,
        help="Log per-layer Gate statistics after each validation (default: False)"
    )

    parser.add_argument(
        "--static_warmup_epochs",
        type=int,
        default=0,
        help="Number of epochs for static prompt warm-up"
    )

    # mu^D = 0.99* mu^D + 0.01*Mean(P^D(x))
    parser.add_argument(
        "--prompt_ema_momentum",
        type=float,
        default=0.99,
        help="EMA momentum for dynamic prompt centering"
    )

    args = parser.parse_args()

    if args.batch_size != 1:
        raise NotImplementedError(
            "Currently, only batch size of 1 is supported due to unresolved bugs. Please set --batch_size to 1.")

    train(args)

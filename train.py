# Standard Library
import datetime
import json
import os
import random
import time
import warnings

# Third Party Library
import hydra
import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torch.nn.parallel
from omegaconf import DictConfig, OmegaConf

# First Party Library
import utils
from datasets import build_test_dataset, build_train_dataset
from early_stopping import EarlyStopping
from helper import test_one_epoch, train_one_epoch
from masking_generator import choose_mask_type
from model import get_model
from optim_factory import create_optimizer
from utils import NativeScalerWithGradNormCount as NativeScaler
from utils import set_seed

warnings.simplefilter("ignore")


@hydra.main(version_base=None, config_path="configs", config_name="config")
def main(cfg: DictConfig):
    device = torch.device(cfg.dataset.device)
    batch_size = cfg.training.batch_size
    epochs = cfg.training.epochs
    num_frames = cfg.dataset.num_frames
    input_size = cfg.model.input_size
    tublet_size = cfg.model.tublet_size
    obs_frames = cfg.forecast.obs_frames
    obs_mask_type = cfg.training.obs_mask.mask_type
    pred_mask_type = cfg.training.pred_mask.mask_type
    warmup_epochs = cfg.optimizer.warmup_epochs
    use_wandb = cfg.training.use_wandb
    after_pretraining = cfg.training.after_pretraining.apply
    pretraining_epochs = cfg.training.after_pretraining.epochs
    after_pretraining_obs_mask_type = cfg.training.after_pretraining.obs_mask.mask_type
    after_pretraining_pred_mask_type = (
        cfg.training.after_pretraining.pred_mask.mask_type
    )
    params_tuning = cfg.params_tuning.apply
    params_tuning_epochs = cfg.params_tuning.epochs
    obs_mask_warmup_epochs = cfg.training.obs_mask.warmup_epochs
    obs_mask_curriculum_learning = cfg.training.obs_mask.curriculum_learning
    if obs_mask_curriculum_learning:
        obs_mask_schedule = np.linspace(
            cfg.training.obs_mask.min_lambda,
            cfg.training.obs_mask.max_lambda,
            obs_mask_warmup_epochs,
        )

    assert obs_mask_type in [
        "none",
        "linear",
        "cubic",
        "square",
        "square_root",
        "sine",
        "exp",
        "exp_fix",
        "tube",
        "random",
    ]

    assert pred_mask_type in [
        "forecastfuture",
        "forecast_inv",
        "forecast_interpolate",
        "forecast_inv_interpolate",
        "three_forecast_inv_interpolate",
    ]

    # fix the seed for reproducibility
    seed = cfg.training.seed
    set_seed(seed)

    cudnn.benchmark = True

    model = get_model(cfg)
    patch_size = model.encoder.patch_embed.patch_size
    print("Patch size = %s" % str(patch_size))

    # get train dataset
    dataset_train = build_train_dataset(cfg)
    num_training_steps_per_epoch = len(dataset_train) // batch_size

    # get test dataset
    dataset_test = build_test_dataset(cfg)

    print(f"The dataset is {cfg.dataset.datasets}")
    print(f"The number of train tajectories is {len(dataset_train)}.")
    print(f"The number of test tajectories is {len(dataset_test)}.")

    config_dict = OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True)

    if use_wandb:
        import wandb

        wandb.init(
            config=config_dict,
            project=cfg.training.project,
        )
        project_name = wandb.run.project if wandb.run and wandb.run.project else cfg.training.project
        env_run_name = os.environ.get("DIRECTCROWD_RUN_NAME")
        env_output_dir = os.environ.get("DIRECTCROWD_OUTPUT_DIR")
        run_name = env_run_name or (wandb.run.name if wandb.run and wandb.run.name else f"run-{int(time.time())}")

        # Fall back to a default when output_dir is None
        base_output_dir = cfg.logger.output_dir if cfg.logger.output_dir is not None else "results"
        output_dir = env_output_dir or os.path.join(base_output_dir, project_name, run_name)
        os.makedirs(output_dir, exist_ok=True)

        wandb.watch(model, log="all")
    else:
        wandb = None
        # Create output_dir for logs even without wandb
        base_output_dir = cfg.logger.output_dir if cfg.logger.output_dir is not None else "results"
        project_name = cfg.training.project
        env_run_name = os.environ.get("DIRECTCROWD_RUN_NAME")
        env_output_dir = os.environ.get("DIRECTCROWD_OUTPUT_DIR")
        run_name = env_run_name or f"run-{int(time.time())}"
        output_dir = env_output_dir or os.path.join(base_output_dir, project_name, run_name)
        os.makedirs(output_dir, exist_ok=True)

    try:
        OmegaConf.save(config=cfg, f=os.path.join(output_dir, "config.yaml"))
        print(f"Saved run config: {os.path.join(output_dir, 'config.yaml')}")
    except Exception as e:
        print(f"Warning: failed to save run config to {output_dir}: {e}")
    best_val_checkpoint_path = None
    earlystopping = EarlyStopping(
        patience=cfg.training.early_stopping.patience,
        verbose=True,
        path=best_val_checkpoint_path,
    )

    data_loader_train = torch.utils.data.DataLoader(
        dataset_train,
        batch_size=batch_size,
        num_workers=cfg.training.num_workers,
        pin_memory=cfg.training.pin_mem,
        drop_last=True,
        worker_init_fn=utils.seed_worker,
        shuffle=cfg.dataset.shuffle,
    )

    data_loader_test = torch.utils.data.DataLoader(
        dataset_test,
        batch_size=batch_size,
        num_workers=cfg.training.num_workers,
        pin_memory=cfg.training.pin_mem,
        drop_last=True,
        worker_init_fn=utils.seed_worker,
    )

    model.to(device)
    n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print("Model = %s" % str(model))
    print("number of params: {} M".format(n_parameters / 1e6))

    model_without_ddp = model

    lr = cfg.optimizer.lr * batch_size / 256
    min_lr = cfg.optimizer.min_lr * batch_size / 256
    print("LR = %.8f" % lr)
    print("Batch size = %d" % batch_size)
    print("Number of training steps = %d" % num_training_steps_per_epoch)
    print(
        "Number of training examples per epoch = %d"
        % (batch_size * num_training_steps_per_epoch)
    )

    model = torch.nn.DataParallel(model).to(device)
    start_epoch = 0
    checkpoint = None
    # Detect fine-tuning: a checkpoint path from a different project implies fine-tuning
    is_finetuning = False
    if cfg.model.checkpoint:
        checkpoint_path = cfg.model.checkpoint
        checkpoint_path_lower = checkpoint_path.lower()
        project_lower = cfg.training.project.lower()
        # Case-insensitive check for fine-tuning from SDD weights to another dataset
        if "sdd" in checkpoint_path_lower and "sdd" not in project_lower:
            is_finetuning = True
            print(
                f"Fine-tuning detected: from SDD pretrained weights to "
                f"{cfg.training.project.split('_')[-1]} dataset"
            )

        checkpoint = torch.load(
            checkpoint_path,
            map_location=device,
            weights_only=False,  # allow checkpoints containing numpy and other objects
        )

        # Load model weights
        model_state = checkpoint["model"]
        if is_finetuning:
            # Older cross-dataset runs may carry different condition/shift module params.
            # Filter only these optional bridge params; the backbone still loads by name/shape.
            ignored_prefixes = ("module.shift.", "shift.")
            ignored_keys = [
                key for key in model_state.keys()
                if key.startswith(ignored_prefixes)
            ]
            if ignored_keys:
                print(
                    "Fine-tuning: ignoring mismatched condition/shift params in checkpoint: "
                    + ", ".join(ignored_keys)
                )
            model_state = {
                key: value for key, value in model_state.items()
                if not key.startswith(ignored_prefixes)
            }
            incompatible = model.load_state_dict(model_state, strict=False)
            if incompatible.missing_keys:
                print(f"Fine-tuning missing keys: {incompatible.missing_keys}")
            if incompatible.unexpected_keys:
                print(f"Fine-tuning unexpected keys: {incompatible.unexpected_keys}")
        else:
            model.load_state_dict(model_state)
        print(f"Loaded checkpoint: {checkpoint_path}")

        if is_finetuning:
            # Fine-tuning: load weights only, restart from epoch 0
            print("Fine-tuning: loading weights only, starting from epoch 0")
            start_epoch = 0
        else:
            # Resume: load the full state
            if "epoch" in checkpoint:
                start_epoch = checkpoint["epoch"] + 1
                print(f"Resuming from epoch {start_epoch}")
                if start_epoch >= epochs:
                    raise ValueError(
                        f"Checkpoint start epoch ({start_epoch}) is not less than configured epochs ({epochs}). "
                        "To keep training, increase training.epochs; "
                        "for cross-dataset fine-tuning, check the checkpoint matches project/dataset."
                    )
            if "optimizer" in checkpoint:
                print("Checkpoint contains optimizer state; will load after creating the optimizer")
            if "loss_scaler" in checkpoint:
                print("Checkpoint contains loss_scaler state")

    optimizer = create_optimizer(cfg, model)

    # Load optimizer state only when not fine-tuning
    if checkpoint and "optimizer" in checkpoint and not is_finetuning:
        try:
            optimizer.load_state_dict(checkpoint["optimizer"])
            print("Loaded optimizer state")
        except Exception as e:
            print(f"Warning: failed to load optimizer state: {e}")


    # Enable BF16 mixed precision
    print("Using BF16 mixed-precision training")
    # enabled=False disables scaling (BF16 needs no loss scale)
    loss_scaler = NativeScaler(enabled=False)

    # Restore loss_scaler state
    if checkpoint and "loss_scaler" in checkpoint and not is_finetuning:
        try:
            loss_scaler.load_state_dict(checkpoint["loss_scaler"])
            print("Loaded loss_scaler state")
        except Exception as e:
            print(f"Warning: failed to load loss_scaler state: {e}")

    print("Use step level LR & WD scheduler!")
    # Build the schedule over the full training run, indexed by global step,
    # so the LR curve matches the step count whether training fresh or resuming.
    lr_schedule_values = utils.cosine_scheduler(
        lr,
        min_lr,
        epochs,
        num_training_steps_per_epoch,
        warmup_epochs=warmup_epochs,
        warmup_steps=cfg.optimizer.warmup_steps,
    )
    weight_decay_end = cfg.optimizer.weight_decay
    wd_schedule_values = utils.cosine_scheduler(
        cfg.optimizer.weight_decay,
        weight_decay_end,
        epochs,
        num_training_steps_per_epoch,
    )
    print(
        "Max WD = %.7f, Min WD = %.7f"
        % (max(wd_schedule_values), min(wd_schedule_values))
    )

    if cfg.training.test_per:
        test_per = cfg.training.test_per
    else:
        test_per = epochs // 20

    print(f"Start training for {epochs} epochs (from epoch {start_epoch})")
    start_time = time.time()
    eval_stats = {}
    for epoch in range(start_epoch, epochs):
        data_loader_train.dataset.mask_type = choose_mask_type(
            obs_mask_type, pred_mask_type, epoch
        )
        if after_pretraining and pretraining_epochs and epoch > pretraining_epochs:
            data_loader_train.dataset.mask_type = choose_mask_type(
                after_pretraining_obs_mask_type, after_pretraining_pred_mask_type, epoch
            )
        if obs_mask_curriculum_learning and epoch < obs_mask_warmup_epochs:
            data_loader_train.dataset.obs_labmbda = random.uniform(
                cfg.training.obs_mask.min_lambda, obs_mask_schedule[epoch]
            )
        else:
            data_loader_train.dataset.obs_labmbda = random.uniform(
                cfg.training.obs_mask.min_lambda, cfg.training.obs_mask.max_lambda
            )
        if obs_mask_type == "exp":
            data_loader_train.dataset.obs_labmbda = random.uniform(
                cfg.training.obs_mask.min_lambda, cfg.training.obs_mask.max_lambda
            )
        elif obs_mask_type == "exp_fix":
            data_loader_train.dataset.obs_labmbda = cfg.training.obs_mask.max_lambda

        train_stats = train_one_epoch(
            model,
            data_loader_train,
            optimizer,
            device,
            epoch,
            loss_scaler,
            cfg.optimizer.clip_grad,
            start_steps=epoch * num_training_steps_per_epoch,
            lr_schedule_values=lr_schedule_values,
            wd_schedule_values=wd_schedule_values,
            patch_size=patch_size[0],
            tublet_size=tublet_size,
            den_factor=cfg.model.den_factor,
            max_density_threshold=cfg.model.diffusion.max_density_threshold,
            cfg=cfg,
            wandb=wandb,
        )

        if epoch % test_per == 0:
            test_model = model
            test_stats, eval_stats, min_updated = test_one_epoch(
                test_model,
                data_loader_test,
                device,
                epoch,
                patch_size=patch_size[0],
                tublet_size=tublet_size,
                batch_size=batch_size,
                num_frames=num_frames,
                input_size=input_size,
                obs_frames=obs_frames,
                wandb=wandb,
                eval_stats=eval_stats,
                den_factor=cfg.model.den_factor,
                ensemble_size=cfg.training.ensemble_size,  # ensemble samples from config
                ensemble_fusion_mode=getattr(cfg.training, "ensemble_fusion_mode", "weighted"),
                consensus_temperature=getattr(cfg.training, "consensus_temperature", 0.7),
            )

            if min_updated:
                checkpoint_path = os.path.join(output_dir, "checkpoint-best.pth")
                # Save model weights
                model_state_to_save = model.state_dict()
                to_save = {
                    "model": model_state_to_save,
                    "optimizer": optimizer.state_dict(),
                    "epoch": epoch,
                    "args": cfg,
                }
                # Save loss_scaler state only when using AMP
                if loss_scaler is not None:
                    to_save["loss_scaler"] = loss_scaler.state_dict()
                torch.save(to_save, checkpoint_path)
                print(f"Saved best checkpoint: {checkpoint_path} (epoch {epoch})")

            # Write test results to a separate test_log.txt
            if output_dir:
                test_log_path = os.path.join(output_dir, "test_log.txt")
                try:
                    test_log_stats = {
                        "epoch": epoch,
                        **{f"test_{k}": v for k, v in test_stats.items()},
                        **eval_stats,  # includes adjs_min, fdjs_min, etc.
                    }
                    with open(
                        test_log_path,
                        mode="a",
                        encoding="utf-8",
                    ) as f:
                        f.write(json.dumps(test_log_stats) + "\n")
                except Exception as e:
                    print(f"Warning: failed to write test log {test_log_path}: {e}")

            log_stats = {
                **{f"train_{k}": v for k, v in train_stats.items()},
                **{f"test_{k}": v for k, v in test_stats.items()},
                **eval_stats,  # includes adjs_min, fdjs_min, etc.
                "epoch": epoch,
                "n_parameters": n_parameters,
            }
            earlystopping(eval_stats["adjs_min"], model)
            if earlystopping.early_stop:
                print("Early stopping")
                break
        else:
            log_stats = {
                **{f"train_{k}": v for k, v in train_stats.items()},
                "epoch": epoch,
                "n_parameters": n_parameters,
            }

        # Print the encoder temporal-adapter conv weights at the end of each epoch.
        # Handle the DataParallel wrapper.
        model_module = model.module if hasattr(model, 'module') else model

        # Print the encoder conv.weight (endpoints only)
        if hasattr(model_module.encoder.blocks[0], 'temporal_adapter'):
            conv_weight = model_module.encoder.blocks[0].temporal_adapter.conv.weight
            weight_shape = conv_weight.shape
            print(f"Encoder Conv Weight Shape: {weight_shape}")

            # For 1D conv, weight shape is [out_channels, in_channels, kernel_size];
            # print the first and last channel weights
            if len(weight_shape) >= 3:
                first_channel = conv_weight[0, 0, :].detach().cpu().numpy()
                last_channel = conv_weight[-1, 0, :].detach().cpu().numpy()
                print(f"  First channel weights: {first_channel}")
                print(f"  Last channel weights:  {last_channel}")
            else:
                # Otherwise print the whole (typically small) weight tensor
                print(f"  Weights: {conv_weight.detach().cpu().numpy()}")

        if output_dir:
            log_file_path = os.path.join(output_dir, "log.txt")
            try:
                with open(log_file_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(log_stats) + "\n")
            except Exception as e:
                print(f"Warning: failed to write log file {log_file_path}: {e}")
        else:
            print("Warning: output_dir is None, cannot write log file")


        if params_tuning and epoch == params_tuning_epochs:
            break

    total_time = time.time() - start_time
    total_time_str = str(datetime.timedelta(seconds=int(total_time)))
    print("Training time {}".format(total_time_str))
    if use_wandb:
        wandb.finish()


if __name__ == "__main__":
    main()

import math
import sys
from typing import Iterable

import torch
import torch.nn as nn
from einops import rearrange

import utils
from metrics import compute_eval_metrics, generate_predicted_videos
from utils import AverageMeter


def train_one_epoch(
    model: torch.nn.Module,
    data_loader: Iterable,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epoch: int,
    loss_scaler,
    max_norm: float = 0,
    patch_size: int = 16,
    lr_scheduler=None,
    start_steps=None,
    lr_schedule_values=None,
    wd_schedule_values=None,
    tublet_size=2,
    den_factor: int = 100,
    max_density_threshold: float = 12.0,
    cfg=None,
    wandb=None,
):
    model.train()
    metric_logger = utils.MetricLogger(delimiter="  ")
    metric_logger.add_meter("lr", utils.SmoothedValue(window_size=1, fmt="{value:.6f}"))
    metric_logger.add_meter(
        "min_lr", utils.SmoothedValue(window_size=1, fmt="{value:.6f}")
    )
    header = "Epoch: [{}]".format(epoch)
    print_freq = 10

    # MSE loss handles sharp peaks better
    loss_func = nn.MSELoss()

    # Count loss coefficient
    lambda_count = getattr(cfg.model.diffusion, 'lambda_count', 0.004)

    loss_avg = AverageMeter()
    mask_type = data_loader.dataset.mask_type
    for step, batch in enumerate(
        metric_logger.log_every(data_loader, print_freq, header)
    ):
        # assign learning rate & weight decay for each step
        it = start_steps + step  # global training iteration
        if lr_schedule_values is not None or wd_schedule_values is not None:
            for i, param_group in enumerate(optimizer.param_groups):
                if lr_schedule_values is not None:
                    # Guard against IndexError when the step exceeds the LR schedule length
                    if it < len(lr_schedule_values):
                        param_group["lr"] = lr_schedule_values[it] * param_group["lr_scale"]
                    else:
                        param_group["lr"] = lr_schedule_values[-1] * param_group["lr_scale"]
                if wd_schedule_values is not None and param_group["weight_decay"] > 0:
                    param_group["weight_decay"] = wd_schedule_values[it]

        videos, bool_masked_pos = batch
        videos = videos.to(device, non_blocking=True)
        bool_masked_pos = (
            bool_masked_pos.to(device, non_blocking=True).flatten(1).to(torch.bool)
        )

        with torch.no_grad():
            # Prepare full-frame GT (not just masked positions)
            videos_patch = rearrange(
                videos,
                "b c (t p0) (h p1) (w p2) -> b (t h w) (p0 p1 p2 c)",
                p0=tublet_size,
                p1=patch_size,
                p2=patch_size,
            )

            labels = videos_patch  # full frame used as GT

        def compute_loss_logic(pred_v, target_v, pred_x0, target_x0, weight_factor):
            # 1. Main loss (V-loss)
            loss_main = loss_func(input=pred_v, target=target_v)

            # 2. Counting loss (dynamically weighted)
            if lambda_count > 0.0:
                scale_factor = max_density_threshold

                # Denormalize (compute counts from x0)
                pred_real = torch.clamp((pred_x0 + 1.0) * scale_factor, min=0.0)
                target_real = torch.clamp((target_x0 + 1.0) * scale_factor, min=0.0)

                patch_sum_pred = torch.sum(pred_real, dim=-1)
                patch_sum_gt = torch.sum(target_real, dim=-1)

                df = float(den_factor)
                loss_cnt = torch.nn.functional.l1_loss(patch_sum_pred / df, patch_sum_gt / df)

                # Apply the dynamic weight so count loss keeps pace with the V-loss scale
                loss_weighted_cnt = loss_cnt * weight_factor

                return loss_main + lambda_count * loss_weighted_cnt
            else:
                return loss_main


        # Path A: mixed precision
        if loss_scaler is not None:
            with torch.cuda.amp.autocast(dtype=torch.bfloat16):
                pred_v, target_v, pred_x0, target_x0, weight_factor = model(videos, bool_masked_pos, gt_density=labels * den_factor)

                loss = compute_loss_logic(pred_v, target_v, pred_x0, target_x0, weight_factor)

                loss_value = loss.item()

            # Skip the batch if the loss becomes non-finite
            if not math.isfinite(loss_value):
                print(f"Warning: Epoch {epoch} Step {step} Loss is {loss_value}. Skipping...")
                optimizer.zero_grad()
                torch.cuda.empty_cache()
                continue

            optimizer.zero_grad()
            # this attribute is added by timm on one optimizer (adahessian)
            is_second_order = (
                hasattr(optimizer, "is_second_order") and optimizer.is_second_order
            )
            grad_norm = loss_scaler(
                loss,
                optimizer,
                clip_grad=max_norm,
                parameters=model.parameters(),
                create_graph=is_second_order,
            )
            # Fall back to 1.0 when no scale is present (BF16 mode)
            loss_scale_value = loss_scaler.state_dict().get("scale", 1.0)

        # Path B: FP32
        else:
            pred_v, target_v, pred_x0, target_x0, weight_factor = model(videos, bool_masked_pos, gt_density=labels * den_factor)

            # Ensure float32 (also cast inside the model)
            pred_v = pred_v.float()
            target_v = target_v.float()

            loss = compute_loss_logic(pred_v, target_v, pred_x0, target_x0, weight_factor)

            loss_value = loss.item()

            # Skip the batch if the loss becomes non-finite
            if not math.isfinite(loss_value):
                print(f"Warning: Epoch {epoch} Step {step} Loss is {loss_value}. Skipping...")
                optimizer.zero_grad()
                torch.cuda.empty_cache()
                continue

            # Backward pass
            optimizer.zero_grad()
            loss.backward()

            # Compute (and optionally clip) the gradient norm
            if max_norm > 0:
                # clip_grad_norm_ returns the pre-clip gradient norm
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
            else:
                # Without clipping, compute the norm manually for the check below
                grad_norm = torch.norm(
                    torch.stack([torch.norm(p.grad.detach()) for p in model.parameters() if p.grad is not None])
                ) if any(p.grad is not None for p in model.parameters()) else torch.tensor(0.0)

            # Circuit breaker: must run before optimizer.step()
            grad_norm_val = grad_norm.item() if isinstance(grad_norm, torch.Tensor) else grad_norm

            if not math.isfinite(grad_norm_val) or grad_norm_val > 1000.0:  # large threshold, mainly guards NaN/Inf
                print(f"[FP32] abnormal grad norm (val={grad_norm_val}), skipping step")
                optimizer.zero_grad()  # drop the bad gradients
            else:
                optimizer.step()

            # No loss scaling in FP32
            loss_scale_value = 1.0



        torch.cuda.synchronize()

        metric_logger.update(loss=loss_value)
        metric_logger.update(loss_scale=loss_scale_value)
        min_lr = 10.0
        max_lr = 0.0
        for group in optimizer.param_groups:
            min_lr = min(min_lr, group["lr"])
            max_lr = max(max_lr, group["lr"])

        metric_logger.update(lr=max_lr)
        metric_logger.update(min_lr=min_lr)
        weight_decay_value = None
        for group in optimizer.param_groups:
            if group["weight_decay"] > 0:
                weight_decay_value = group["weight_decay"]
        metric_logger.update(weight_decay=weight_decay_value)
        metric_logger.update(grad_norm=grad_norm)

        if lr_scheduler is not None:
            lr_scheduler.step_update(start_steps + step)

        # For epoch loss
        loss_avg.update(loss.item(), len(videos))

    if wandb is not None:
        wandb.log(
            {
                "train/loss": loss_avg.avg,
                f"train/{mask_type}": loss_avg.avg,
            },
            step=epoch,
        )

    print("Averaged stats:", metric_logger)
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}

def test_one_epoch(
    model: torch.nn.Module,
    data_loader: Iterable,
    device: torch.device,
    epoch: int,
    patch_size: int = 16,
    tublet_size: int = 2,
    batch_size: int = 512,
    num_frames: int = 20,
    input_size: int = 80,
    obs_frames: int = 8,
    den_factor: int = 100,
    wandb=None,
    eval_stats={},
    ensemble_size: int = 8,  # number of ensemble samples at test time (config.training.ensemble_size)
    ensemble_fusion_mode: str = "weighted",  # "weighted" or "average"
    consensus_temperature: float = 0.7,
):
    model.eval()
    metric_logger = utils.MetricLogger(delimiter="  ")
    header = "Epoch: [{}]".format(epoch)
    print_freq = 10

    loss_func = nn.MSELoss()

    loss_avg = AverageMeter()
    adkl_avg = AverageMeter()
    adrkl_avg = AverageMeter()
    adjs_avg = AverageMeter()
    fdkl_avg = AverageMeter()
    fdrkl_avg = AverageMeter()
    fdjs_avg = AverageMeter()
    # MAE and MSE meters (MSE is later square-rooted into RMSE)
    mae_avg = AverageMeter()
    mse_avg = AverageMeter()
    batch_idx = 0
    for _, batch in enumerate(metric_logger.log_every(data_loader, print_freq, header)):
        videos, bool_masked_pos = batch
        videos = videos.to(device, non_blocking=True)
        bool_masked_pos = (
            bool_masked_pos.to(device, non_blocking=True).flatten(1).to(torch.bool)
        )

        with torch.no_grad():
            # Prepare full-frame GT (for metric computation)
            videos_patch = rearrange(
                videos,
                "b c (t p0) (h p1) (w p2) -> b (t h w) (p0 p1 p2 c)",
                p0=tublet_size,
                p1=patch_size,
                p2=patch_size,
            )


            # Use fp32 at test time
            with torch.cuda.amp.autocast(enabled=False):
                current_ensemble = max(1, int(ensemble_size))
                fusion_mode = str(ensemble_fusion_mode).strip().lower()
                if fusion_mode in ("avg", "mean"):
                    fusion_mode = "average"
                elif fusion_mode in ("consensus", "consensus_weighted", "weighted_consensus"):
                    fusion_mode = "weighted"
                elif fusion_mode not in ("weighted", "average"):
                    print(f"[Ensemble] Unknown fusion mode: {ensemble_fusion_mode}, fallback to weighted")
                    fusion_mode = "weighted"

                if fusion_mode == "average":
                    print(
                        f"  [Ensemble] Generating {current_ensemble} samples, simple averaging..."
                    )
                    accumulated_pred = None
                    for _ in range(current_ensemble):
                        current_pred = model(videos, bool_masked_pos, gt_density=None)
                        if accumulated_pred is None:
                            accumulated_pred = current_pred
                        else:
                            accumulated_pred += current_pred
                        del current_pred
                    outputs = accumulated_pred / float(current_ensemble)
                    del accumulated_pred
                else:
                    tau = float(consensus_temperature)
                    if tau <= 0:
                        tau = 0.7
                    print(
                        f"  [Ensemble] Generating {current_ensemble} samples, consensus soft-weighting (tau={tau:.2f})..."
                    )

                    # Used only for inter-sample consensus scoring (no GT future info)
                    sample_features = []
                    # Choose storage location based on ensemble size
                    store_on_gpu = current_ensemble <= 24
                    sample_preds = []
                    batch_size_now = videos.shape[0]

                    for sample_idx in range(current_ensemble):
                        # Each model call resamples noise, so samples differ
                        current_pred = model(videos, bool_masked_pos, gt_density=None)

                        # patch output -> video; extract future distribution for consensus weighting
                        current_pred_video = rearrange(
                            current_pred,
                            "b (t h w) (p0 p1 p2 c) -> b c (t p0) (h p1) (w p2)",
                            p0=tublet_size,
                            p1=patch_size,
                            p2=patch_size,
                            h=input_size // patch_size,
                            w=input_size // patch_size,
                            t=num_frames // tublet_size,
                        )
                        pred_future = (current_pred_video[:, :, obs_frames:] / den_factor).clamp_min(0.0)
                        pred_future_map = pred_future.sum(dim=2)  # [B, 1, H, W]
                        pred_future_prob = pred_future_map.reshape(pred_future_map.shape[0], -1) + 1e-10
                        pred_future_prob = pred_future_prob / pred_future_prob.sum(dim=1, keepdim=True).clamp_min(1e-10)

                        sample_features.append(pred_future_prob)
                        if store_on_gpu:
                            sample_preds.append(current_pred.detach().to(dtype=torch.float16))
                        else:
                            sample_preds.append(current_pred.detach().to(device="cpu", dtype=torch.float16))

                        del (
                            current_pred_video,
                            pred_future,
                            pred_future_map,
                            pred_future_prob,
                            current_pred,
                        )

                    # [B, E, F]: score by inter-sample L2 consistency, then softmax soft-weight
                    feature_stack = torch.stack(sample_features, dim=1)
                    if current_ensemble > 1:
                        dot = torch.bmm(feature_stack, feature_stack.transpose(1, 2))
                        norm2 = (feature_stack * feature_stack).sum(dim=2, keepdim=True)
                        pairwise_dist = (norm2 + norm2.transpose(1, 2) - 2.0 * dot).clamp_min(0.0)
                        consensus_score = pairwise_dist.sum(dim=2) / (current_ensemble - 1)
                        score_mean = consensus_score.mean(dim=1, keepdim=True)
                        score_std = consensus_score.std(dim=1, keepdim=True, unbiased=False).clamp_min(1e-6)
                        normalized_score = (consensus_score - score_mean) / score_std
                        sample_weights = torch.softmax(
                            -normalized_score / tau,
                            dim=1,
                        ).to(dtype=torch.float32)
                    else:
                        sample_weights = torch.ones(
                            (batch_size_now, current_ensemble),
                            device=feature_stack.device,
                            dtype=torch.float32,
                        )

                    outputs = None
                    for sample_idx in range(current_ensemble):
                        pred_store = sample_preds[sample_idx]
                        if store_on_gpu:
                            pred_tensor = pred_store.to(dtype=torch.float32)
                        else:
                            pred_tensor = pred_store.to(device=feature_stack.device, dtype=torch.float32)
                        sample_weight = sample_weights[:, sample_idx].view(-1, 1, 1)
                        if outputs is None:
                            outputs = pred_tensor * sample_weight
                        else:
                            outputs += pred_tensor * sample_weight
                        del pred_tensor, sample_weight

                    del (
                        sample_features,
                        sample_preds,
                        feature_stack,
                        sample_weights,
                    )

                # Test loss: outputs are in [0, 100] while videos_patch is in [0, 1],
                # so scale the GT to [0, 100] to make the loss meaningful
                gt_real = videos_patch * den_factor
                loss = loss_func(input=outputs, target=gt_real)

            # Post-processing: patch -> video.
            # outputs already cover the full frame, so a simple reshape suffices
            B, N, C = outputs.shape
            # Inverse rearrange
            predicted_videos = rearrange(
                outputs,
                "b (t h w) (p0 p1 p2 c) -> b c (t p0) (h p1) (w p2)",
                p0=tublet_size,
                p1=patch_size,
                p2=patch_size,
                h=input_size // patch_size,
                w=input_size // patch_size,
                t=num_frames // tublet_size
            )

            videos = videos.float()
            predicted_videos = predicted_videos.float()

            adkl, adrkl, adjs, fdkl, fdrkl, fdjs = compute_eval_metrics(
                videos, predicted_videos / den_factor, obs_frames
            )

            # MAE and MSE over future frames only (after obs_frames).
            # videos: [0, 1] normalized density
            # predicted_videos: scaled density (divide by den_factor to restore)

            # 1. Sum over spatial dims (H, W) to get per-frame counts -> [B, T_future]
            gt_counts = videos[:, 0, obs_frames:].sum(dim=(-1, -2))
            pred_counts = (predicted_videos[:, 0, obs_frames:] / den_factor).sum(dim=(-1, -2))

            # 2. Frame-level errors for the current batch
            abs_err = torch.abs(pred_counts - gt_counts).mean()
            sq_err = ((pred_counts - gt_counts) ** 2).mean()

            # Free intermediate tensors
            del predicted_videos, outputs, videos_patch

        loss_value = loss.item()

        if not math.isfinite(loss_value):
            print("Loss is {}, stopping training".format(loss_value))
            sys.exit(1)

        torch.cuda.synchronize()

        metric_logger.update(test_loss=loss_value)
        # For epoch loss
        loss_avg.update(loss.item(), len(videos))
        adkl_avg.update(adkl.item(), len(videos))
        adrkl_avg.update(adrkl.item(), len(videos))
        adjs_avg.update(adjs.item(), len(videos))
        fdkl_avg.update(fdkl.item(), len(videos))
        fdrkl_avg.update(fdrkl.item(), len(videos))
        fdjs_avg.update(fdjs.item(), len(videos))
        
        # Update global meters
        mae_avg.update(abs_err.item(), len(videos))
        mse_avg.update(sq_err.item(), len(videos))

        # Free all tensors
        del videos, bool_masked_pos, loss, adkl, adrkl, adjs, fdkl, fdrkl, fdjs, abs_err, sq_err, gt_counts, pred_counts

        batch_idx += 1

    min_updated = False
    
    # Update if this is the first eval or ADJS improved (ADJS is the primary metric)
    if epoch == 0 or "adjs_min" not in eval_stats or eval_stats["adjs_min"] > adjs_avg.avg:
        eval_stats["test_loss_min"] = loss_avg.avg
        eval_stats["adkl_min"] = adkl_avg.avg
        eval_stats["arkl_min"] = adrkl_avg.avg
        eval_stats["adjs_min"] = adjs_avg.avg
        eval_stats["fdkl_min"] = fdkl_avg.avg
        eval_stats["fdrkl_min"] = fdrkl_avg.avg
        eval_stats["fdjs_min"] = fdjs_avg.avg
        
        eval_stats["mae_best"] = mae_avg.avg
        eval_stats["rmse_best"] = math.sqrt(mse_avg.avg)
        min_updated = True

    if wandb is not None:
        wandb.log(
            {
                "test/loss": loss_avg.avg,
                "test/adkl": adkl_avg.avg,
                "test/adrkl": adrkl_avg.avg,
                "test/adjs": adjs_avg.avg,
                "test/mae": mae_avg.avg,
                "test/rmse": math.sqrt(mse_avg.avg),  # global RMSE
            },
            step=epoch,
        )
        for key, val in eval_stats.items():
            wandb.log(
                {
                    f"test_min/{key}": val,
                },
                step=epoch,
            )

    print("Averaged stats:", metric_logger)
    return (
        {k: meter.global_avg for k, meter in metric_logger.meters.items()},
        eval_stats,
        min_updated,
    )

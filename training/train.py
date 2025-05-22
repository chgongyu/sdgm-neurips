import os
import torch
import numpy as np
from torch.utils.data import DataLoader
from torch.optim import Adam
from ml_collections import config_dict
import multiprocessing

from datasets.flexible_dataset import FlexibleDataset
from models.g_models import ContinuousG, DiscreteG
from models.score_model import SDGM
from utils.logger import setup_logger
import logging
from utils.metrics import compute_generative_metrics
from training.loss import sdgm_loss_fn, npmle_loss_fn
from datasets.flexible_dataset import create_sliced_eval_dataset


def get_dataset(cfg: config_dict.ConfigDict, data_root_dir: str = None):
    """
    Loads or generates a dataset based on the provided ml_collections.ConfigDict.
    """
    dataset_cfg = cfg.dataset
    effective_root_dir = dataset_cfg.get('root_dir')
    if effective_root_dir is None and data_root_dir is not None:
        effective_root_dir = data_root_dir
    elif effective_root_dir is None:
        effective_root_dir = os.getcwd()

    dataset_specific_python_dict = dataset_cfg.to_dict()
    print(f"FlexibleDataset init config: {dataset_specific_python_dict}")
    dataset = FlexibleDataset(config=dataset_specific_python_dict, root_dir=effective_root_dir)

    if dataset.mode == 'load' and dataset.data_dim != dataset_cfg.data_dim:
         print(f"Warning: Loaded dataset dim ({dataset.data_dim}) != config dataset.data_dim ({dataset_cfg.data_dim}). Using loaded dim for loading.")
    return dataset


def build_model(cfg: config_dict.ConfigDict, device):
    """Build SDGM model from ConfigDict."""
    m_cfg = cfg.model
    support_type = m_cfg.support_type.lower()
    model_data_dim = m_cfg.data_dim
    n_samples_model = m_cfg.n_samples
    M_model = m_cfg.M

    print(f"Building model for target dimension: {model_data_dim}, support: {support_type}")

    if support_type == 'continuous':
        f_cfg = m_cfg.flow
        G = ContinuousG(
            data_dim=model_data_dim,
            M=M_model,
            num_blocks=f_cfg.num_blocks,
            hidden_features=f_cfg.hidden_features,
            num_bins=f_cfg.num_bins
        )
    elif support_type == 'discrete':
        d_cfg = m_cfg.discrete
        support = None
        logits = None

        if d_cfg.get('support_path'):
            try:
                data = torch.from_numpy(np.load(d_cfg.support_path)).float()
                support = data[torch.randperm(data.size(0))][:n_samples_model, :model_data_dim]
            except:
                support = None
        if d_cfg.get('logits_path'):
            raise NotImplementedError("Loading discrete logits from path not typical for this setup.")

        G = DiscreteG(
            data_dim=model_data_dim,
            n_samples=n_samples_model,
            M=M_model,
            support=support,
            logits=logits
        )
    else:
        raise ValueError(f"Unknown support_type: {support_type}")

    model = SDGM(G, data_dim=model_data_dim, n_samples=n_samples_model)
    return model.to(device)


def get_loss_fn(cfg: config_dict.ConfigDict):
    loss_choice = cfg.training.get('loss', 'sdgm')
    if loss_choice == 'sdgm':
        print("Using SDGM loss function.")
        return sdgm_loss_fn
    elif loss_choice == 'npmle':
        print("Using NPMLE loss function.")
        return npmle_loss_fn
    else:
        raise ValueError(f"Unknown training.loss specified: {loss_choice}")


def build_optimizer(cfg: config_dict.ConfigDict, model):
    optim_cfg = cfg.optim
    lr = optim_cfg.lr
    beta1 = optim_cfg.beta1
    eps = optim_cfg.eps
    weight_decay = optim_cfg.weight_decay

    trainable_params = filter(lambda p: p.requires_grad, model.parameters())

    return Adam(trainable_params, lr=lr, betas=(beta1, 0.999), eps=eps,
                weight_decay=weight_decay)


def optimize_fn(optimizer, params, step, cfg: config_dict.ConfigDict):
    """Optimizes with warmup and gradient clipping."""
    optim_cfg = cfg.optim
    lr = optim_cfg.lr
    warmup_steps = optim_cfg.get('warmup_steps', 0)
    grad_clip = optim_cfg.get('grad_clip', -1.0)

    if warmup_steps > 0 and step < warmup_steps:
        lr_scale = min(1.0, (step + 1) / warmup_steps)
        for g in optimizer.param_groups:
            g['lr'] = lr * lr_scale
    elif step == warmup_steps and warmup_steps > 0:
         for g in optimizer.param_groups:
             g['lr'] = lr

    if grad_clip >= 0:
        trainable_params = [p for group in optimizer.param_groups for p in group['params'] if p.grad is not None]
        if trainable_params:
             torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=grad_clip)

    optimizer.step()

def train(cfg: config_dict.ConfigDict):
    train_cfg = cfg.training
    batch_size = train_cfg.batch_size
    eps_loss = train_cfg.eps
    T_loss = train_cfg.T
    target_model_dim = cfg.model.data_dim

    device = torch.device(cfg.device)
    log_file_path = cfg.get('log_file', os.path.join(cfg.outputs_dir, 'train.log') if cfg.get('outputs_dir') else 'train.log')
    logger = setup_logger('train', log_file=log_file_path, level=logging.DEBUG)

    logger.info(f"Target model dimension (current_d): {target_model_dim}")
    logger.info(f"Full configuration:\n{cfg}")

    try:
        dataset_load_cfg = cfg.copy_and_resolve_references()
        if dataset_load_cfg.dataset.mode == 'load':
             logger.info(f"Loading dataset with config data_dim: {dataset_load_cfg.dataset.data_dim}")
        dataset = get_dataset(cfg)
        logger.info(f"Dataset loaded. Name: {dataset.name}, Length: {len(dataset)}, Loaded Dim: {dataset.data_dim}")

    except Exception as e:
        logger.error(f"Error loading dataset: {e}", exc_info=True)
        raise

    max_workers = cfg.get('num_dataloader_workers', min(4, multiprocessing.cpu_count()))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=max_workers,
                        pin_memory=True if device.type == 'cuda' else False)

    model = build_model(cfg, device)
    loss_fn = get_loss_fn(cfg)
    optimizer = build_optimizer(cfg, model)

    global_step = 0
    total_training_steps = train_cfg.get('total_training_steps', 25000)
    checkpoint_freq_steps = train_cfg.get('checkpoint_freq_steps', 5000)
    eval_freq_steps = train_cfg.get('eval_freq_steps', 0)
    log_freq_steps = train_cfg.get('log_freq_steps', 100)
    warmup_steps = cfg.optim.get('warmup_steps', 0)

    logger.info(f"Starting training for {total_training_steps} total steps.")
    logger.info(f"Warmup for {warmup_steps} steps.")
    if checkpoint_freq_steps > 0: logger.info(f"Checkpoints every {checkpoint_freq_steps} steps.")
    if eval_freq_steps > 0: logger.info(f"Periodic evaluation every {eval_freq_steps} steps.")
    if log_freq_steps > 0: logger.info(f"Logging loss every {log_freq_steps} steps.")

    model.train()
    epoch_counter = 0

    metrics_file_path = None
    if eval_freq_steps > 0 and cfg.outputs_dir:
        metrics_file_path = os.path.join(cfg.outputs_dir, 'periodic_metrics.csv')
        with open(metrics_file_path, 'w') as f:
            f.write('global_step,avg_loss_eval_epoch,avg_log_likelihood,fisher_divergence,w2_squared\n')

    while global_step < total_training_steps:
        epoch_counter += 1

        for batch_idx, batch_dict in enumerate(loader):
            if global_step >= total_training_steps:
                break

            model.train()

            x_full = batch_dict['data']
            cov_full = batch_dict['covariance']
            x_in = x_full[:, :target_model_dim].to(device)
            cov_in = cov_full[:, :target_model_dim].to(device)

            if x_in.shape[0] == 0:
                logger.warning("Skipping empty batch.")
                continue

            if x_in.shape[1] != target_model_dim or cov_in.shape[1] != target_model_dim:
                 logger.error(f"Dimension mismatch after slicing! Expected {target_model_dim}, got x:{x_in.shape}, cov:{cov_in.shape}. Stopping.")
                 raise ValueError("Dimension mismatch after slicing.")

            optimizer.zero_grad()
            try:
                loss = loss_fn(
                    model, x_in, cov=cov_in,
                    eps=eps_loss,
                    T=T_loss,
                    objective=train_cfg.objective
                )
            except Exception as e:
                logger.error(f"Error during loss computation at step {global_step}, batch {batch_idx}: {e}", exc_info=True)
                raise

            if torch.isnan(loss) or torch.isinf(loss):
                logger.error(f"Loss is NaN/Inf at global_step {global_step}! Stopping training.")
                if cfg.checkpoint_dir:
                    os.makedirs(cfg.checkpoint_dir, exist_ok=True)
                    torch.save({'global_step': global_step, 'config': cfg.to_dict()},
                               os.path.join(cfg.checkpoint_dir, f"CRASH_step_{global_step}.pth"))
                raise RuntimeError(f"Loss is NaN/Inf at global_step {global_step}")

            loss.backward()
            optimize_fn(optimizer, model.parameters(), global_step, cfg)

            if log_freq_steps > 0 and (global_step + 1) % log_freq_steps == 0:
                current_lr = optimizer.param_groups[0]['lr']
                logger.info(
                    f"Step {global_step + 1}/{total_training_steps} - Batch Loss: {loss.item():.6f} - LR: {current_lr:.2e}")

            if eval_freq_steps > 0 and (global_step + 1) % eval_freq_steps == 0:
                logger.info(f"Running periodic evaluation at step {global_step + 1}...")
                model.eval()
                try:
                    eval_data = create_sliced_eval_dataset(dataset, target_model_dim)
                    metrics_results = compute_generative_metrics(
                        eval_dataset=eval_data,
                        G_model_learned=model.G,
                        cfg=cfg,
                        device=device
                    )
                    log_parts = [f"Step {global_step + 1} Eval:"]
                    if 'avg_log_likelihood' in metrics_results and not np.isnan(
                            metrics_results['avg_log_likelihood']):
                        log_parts.append(f"AvgLL: {metrics_results['avg_log_likelihood']:.4f}")
                    if 'w2_squared' in metrics_results and not np.isnan(
                            metrics_results['w2_squared']):
                        log_parts.append(f"w2_squared: {metrics_results['w2_squared']:.4f}")
                    if 'fisher_divergence' in metrics_results and not np.isnan(
                            metrics_results['fisher_divergence']):
                        log_parts.append(f"fisher_divergence: {metrics_results['fisher_divergence']:.4f}")
                    logger.info(", ".join(log_parts))
                    if metrics_file_path:
                        with open(metrics_file_path, 'a') as f:
                            f.write(f"{global_step + 1},{loss.item():.6f},"
                                    f"{metrics_results.get('avg_log_likelihood', float('nan')):.6f},"
                                    f"{metrics_results.get('fisher_divergence', float('nan')):.6e},"
                                    f"{metrics_results.get('w2_squared', float('nan')):.6e}\n")
                except Exception as e_eval:
                    logger.error(f"Error during periodic evaluation at step {global_step + 1}: {e_eval}",
                                 exc_info=True)
                model.train()

            is_last_step = (global_step + 1) == total_training_steps
            is_periodic_checkpoint_step = (checkpoint_freq_steps > 0 and \
                                           (global_step + 1) % checkpoint_freq_steps == 0)

            if cfg.checkpoint_dir and (is_periodic_checkpoint_step or is_last_step):
                 os.makedirs(cfg.checkpoint_dir, exist_ok=True)
                 checkpoint_data_to_save = {
                    'global_step': global_step + 1,
                    'epoch_pass_counter': epoch_counter,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'current_loss': loss.item(),
                    'config': cfg.to_dict()
                 }
                 ckpt_path = os.path.join(cfg.checkpoint_dir, f"step_{global_step + 1}.pth")
                 torch.save(checkpoint_data_to_save, ckpt_path)
                 logger.info(f"Saved checkpoint to {ckpt_path}")

                 if train_cfg.get('save_latest_checkpoint', True):
                     latest_ckpt_path = os.path.join(cfg.checkpoint_dir, "latest.pth")
                     torch.save(checkpoint_data_to_save, latest_ckpt_path)

            global_step += 1

        logger.info(f"Data pass {epoch_counter} complete.")

    logger.info(f"Training finished. Total global steps: {global_step}.")
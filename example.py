import os
import yaml
import torch
import numpy as np
import matplotlib.pyplot as plt
import shutil
import logging
from ml_collections import config_dict

from configs.config_utils import get_default_configs, update_config_from_dict
from training.train import train as actual_train_function
from training.train import build_model, get_dataset
from sampling.ode_sampler import denoise_via_probability_flow_ode
from datasets.flexible_dataset import FlexibleDataset

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger("minimal_example")


def run_minimal_example(config_path):
    """
    Runs a minimal example: train, denoise, and visualize.
    """
    if not os.path.exists(config_path):
        logger.error(f"Configuration file not found: {config_path}")
        return

    cfg = get_default_configs()
    with open(config_path, 'r', encoding='utf-8') as f:
        yaml_config_data = yaml.safe_load(f)

    with cfg.unlocked():
        update_config_from_dict(cfg, yaml_config_data)

    temp_base_dir = "temp_minimal_example_output"
    temp_checkpoint_dir = os.path.join(temp_base_dir, "checkpoints")
    temp_outputs_dir = os.path.join(temp_base_dir, "outputs")

    if os.path.exists(temp_base_dir):
        shutil.rmtree(temp_base_dir)
    os.makedirs(temp_checkpoint_dir, exist_ok=True)
    os.makedirs(temp_outputs_dir, exist_ok=True)

    with cfg.unlocked():
        cfg.checkpoint_dir = temp_checkpoint_dir
        cfg.outputs_dir = temp_outputs_dir
        cfg.dataset.mode = 'generate'
        cfg.dataset.n_samples = cfg.dataset.get('n_samples', 512)
        cfg.training.total_training_steps = cfg.training.get('total_training_steps', 100)
        cfg.training.checkpoint_freq_steps = cfg.training.get('checkpoint_freq_steps', 100)
        cfg.training.log_freq_steps = cfg.training.get('log_freq_steps', 20)
        cfg.training.batch_size = cfg.training.get('batch_size', 64)
        cfg.optim.warmup_steps = cfg.optim.get('warmup_steps', 10)

    device = torch.device(cfg.device if torch.cuda.is_available() and cfg.device == 'cuda' else 'cpu')
    with cfg.unlocked():
        cfg.device = str(device)
    logger.info(f"Using device: {device}")

    logger.info("Starting training phase...")
    try:
        actual_train_function(cfg.copy_and_resolve_references())
        logger.info("Training completed.")
    except Exception as e:
        logger.error(f"Error during training: {e}", exc_info=True)
        return

    logger.info("Starting denoising phase...")
    checkpoint_path = os.path.join(temp_checkpoint_dir, "latest.pth")

    if not os.path.exists(checkpoint_path):
        logger.error(f"Checkpoint not found at {checkpoint_path}. Cannot proceed with denoising.")
        return

    logger.info(f"Loading checkpoint: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device)

    if 'config' in checkpoint and checkpoint['config'] is not None:
        cfg_from_ckpt_dict = checkpoint['config']
        temp_cfg_for_model = get_default_configs()
        with temp_cfg_for_model.unlocked():
            update_config_from_dict(temp_cfg_for_model, cfg_from_ckpt_dict)
        cfg_for_model_build = temp_cfg_for_model.copy_and_resolve_references()
        with cfg_for_model_build.unlocked():
            cfg_for_model_build.device = str(device)
    else:
        logger.warning("Config not found in checkpoint. Using the initial config for model building.")
        cfg_for_model_build = cfg.copy_and_resolve_references()

    score_model = build_model(cfg_for_model_build, device)
    try:
        score_model.load_state_dict(checkpoint.get('model_state_dict'))
        logger.info("Model state loaded successfully.")
    except Exception as e:
        logger.error(f"Error loading model state_dict: {e}", exc_info=True)
        return
    score_model.eval()

    logger.info("Generating new data for denoising demonstration...")
    denoising_dataset_config = cfg.dataset.to_dict()
    denoising_dataset_config['n_samples'] = 256

    denoising_dataset = FlexibleDataset(config=denoising_dataset_config, root_dir=".")

    x_noisy_denoise = denoising_dataset.data.to(device)
    covariances_denoise = denoising_dataset.variances.to(device)
    x_clean_denoise = denoising_dataset.clean_data.to(device) if denoising_dataset.has_clean_data else None

    logger.info(f"Denoising {x_noisy_denoise.shape[0]} samples...")
    x_denoised = denoise_via_probability_flow_ode(
        score_model,
        x_noisy_denoise,
        covariances_denoise,
        cfg.copy_and_resolve_references(),
        device_override=device,
        save_denoised=False
    )
    logger.info("Denoising completed.")

    logger.info("Generating visualization...")
    dim0, dim1 = 0, 1

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharex=True, sharey=True)

    axes[0].scatter(x_noisy_denoise[:, dim0].cpu().numpy(), x_noisy_denoise[:, dim1].cpu().numpy(),
                    alpha=0.6, s=10, label='Noisy Data')
    if x_clean_denoise is not None:
        axes[0].scatter(x_clean_denoise[:, dim0].cpu().numpy(), x_clean_denoise[:, dim1].cpu().numpy(),
                        alpha=0.3, s=10, label='Clean Data (Reference)', c='gray', marker='x')
    axes[0].set_title(f"Noisy Data (First {x_noisy_denoise.shape[0]} samples)")
    axes[0].set_xlabel(f"Dimension {dim0}")
    axes[0].set_ylabel(f"Dimension {dim1}")
    axes[0].grid(True)
    axes[0].legend()
    axes[0].set_aspect('equal', adjustable='box')

    axes[1].scatter(x_denoised[:, dim0].cpu().numpy(), x_denoised[:, dim1].cpu().numpy(),
                    alpha=0.6, s=10, color='red', label='Denoised Data')
    if x_clean_denoise is not None:
        axes[1].scatter(x_clean_denoise[:, dim0].cpu().numpy(), x_clean_denoise[:, dim1].cpu().numpy(),
                        alpha=0.3, s=10, label='Clean Data (Reference)', c='gray', marker='x')
    axes[1].set_title(f"Denoised Data (First {x_denoised.shape[0]} samples)")
    axes[1].set_xlabel(f"Dimension {dim0}")
    axes[1].grid(True)
    axes[1].legend()
    axes[1].set_aspect('equal', adjustable='box')

    plot_filename = "minimal_example_visualization.png"
    plot_save_path = os.path.join(temp_outputs_dir, plot_filename)
    plt.suptitle("Minimal SDGM Example: Train, Denoise, Visualize")
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(plot_save_path)
    logger.info(f"Visualization saved to: {plot_save_path}")

    logger.info(f"Minimal example script finished. Outputs are in: {temp_base_dir}")


if __name__ == '__main__':
    example_config_content = """
dataset:
  type: 'flexible'
  name: 'example_minimal'
  data_dim: 2
  n_samples: 2048
  generation_method: 'noisy_circle'
  radius: 1.0
  noise_generation_type: 'homoscedastic'
  noise_std_dev_generate: 0.1
  mode: 'generate'

model:
  support_type: 'continuous'
  data_dim: 2
  n_samples: 512
  M: 5.0

  flow:
    num_blocks: 3
    hidden_features: 64
    num_bins: 8

training:
  loss: 'sdgm'
  batch_size: 512
  total_training_steps: 400
  checkpoint_freq_steps: 400
  eval_freq_steps: 50
  log_freq_steps: 50
  save_latest_checkpoint: True
  eps: !!float 1e-3
  T: 1.5
  objective: 'is'

optim:
  lr: !!float 2e-4
  beta1: 0.9
  eps: !!float 1e-8
  warmup_steps: 20
  grad_clip: 1.0
  weight_decay: !!float 1e-5

evaluation:
  eval_batch_size: 256
  num_support: 512
  num_true_g_points: 512
  max_eval_batches: 0
  log_likelihood_enabled: True
  fisher_divergence_enabled: False
  w2_enabled: False

sampling:
  t_integration_start: !!float 0.999
  t_integration_end: !!float 0.001
  ode_method: 'dopri5'
  atol: !!float 5e-4
  rtol: !!float 5e-4
  score_eval_precision: 'float32'
  g_samples: 512

device: 'cuda'
"""
    current_script_dir = os.path.dirname(os.path.abspath(__file__))
    config_file_for_example = os.path.join(current_script_dir, "config_example_minimal_script.yaml")
    with open(config_file_for_example, 'w') as f:
        f.write(example_config_content)
    run_minimal_example(config_path=config_file_for_example)
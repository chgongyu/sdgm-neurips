import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import ot # Python Optimal Transport library
import numpy as np
import logging
from typing import Union, Dict, Any, Tuple

from ml_collections import config_dict
from models.g_models import DiscreteG, ContinuousG

logger = logging.getLogger(__name__)


@torch.no_grad()
def _get_g_description_for_metrics(
        g_source: Union[nn.Module, torch.Tensor],
        num_eval_samples: int,
        device: torch.device
) -> Dict[str, torch.Tensor]:
    """
    Adapts a generative source (G-model) or data tensor
    into a finite discrete mixture representation: {'samples': [M,D], 'weights': [1,M]}.
    """
    desc = {'samples': torch.empty((0, 1), device=device, dtype=torch.float32),
            'weights': torch.empty((1, 0), device=device, dtype=torch.float32)}

    data_dim_fallback = 1
    if hasattr(g_source, 'data_dim'):
        data_dim_fallback = g_source.data_dim
    elif isinstance(g_source, torch.Tensor) and g_source.ndim > 1 and g_source.shape[0] > 0:
        data_dim_fallback = g_source.shape[1]

    if num_eval_samples <= 0:
        logger.warn(f"_get_g_description_for_metrics: num_eval_samples ({num_eval_samples}) must be > 0.")
        desc['samples'] = torch.empty((0, data_dim_fallback), device=device, dtype=torch.float32)
        return desc

    if isinstance(g_source, (DiscreteG, ContinuousG)):
        try:
            samples_raw, weights_raw = g_source.sample(num_eval_samples)
            desc['samples'] = samples_raw.to(device=device, dtype=torch.float32)
            weights = weights_raw.to(device=device, dtype=torch.float32)

            if weights.ndim == 1:
                weights = weights.unsqueeze(0)
            if weights.shape[0] != 1 and weights.numel() > 0:
                logger.warn(
                    f"Weights from G-model {type(g_source).__name__} not shape [1, M], got {weights.shape}. Reshaping.")
                weights = weights.reshape(1, -1)
            desc['weights'] = weights

            if desc['samples'].shape[0] == 0:
                logger.warn(f"_get_g_description_for_metrics: G-model {type(g_source).__name__} returned 0 samples.")
            elif not torch.isclose(torch.sum(desc['weights']), torch.tensor(1.0, device=device, dtype=torch.float32),
                                   atol=1e-4):
                logger.warn(
                    f"_get_g_description_for_metrics: {type(g_source).__name__} weights sum to {torch.sum(desc['weights']).item()}. Re-normalizing.")
                desc['weights'] = desc['weights'] / torch.sum(desc['weights']).clamp(min=1e-10)

        except Exception as e:
            logger.error(f"Error sampling from G-model {type(g_source).__name__}: {e}", exc_info=True)
            desc['samples'] = torch.empty((0, data_dim_fallback), device=device, dtype=torch.float32)
            desc['weights'] = torch.empty((1, 0), device=device, dtype=torch.float32)

    elif isinstance(g_source, torch.Tensor):
        data_tensor = g_source.to(device=device, dtype=torch.float32)
        N_available, D_available = data_tensor.shape
        if D_available > 0: data_dim_fallback = D_available

        if N_available == 0:
            logger.warn("_get_g_description_for_metrics: Provided tensor source has 0 samples.")
            desc['samples'] = torch.empty((0, data_dim_fallback), device=device, dtype=torch.float32)
        else:
            M_to_sample = min(N_available, num_eval_samples)
            indices = torch.randperm(N_available, device=device)[:M_to_sample]
            desc['samples'] = data_tensor[indices]
            desc['weights'] = torch.full((1, M_to_sample), 1.0 / M_to_sample, device=device, dtype=torch.float32)
    else:
        raise ValueError(f"Unsupported g_source type for _get_g_description_for_metrics: {type(g_source)}")

    if desc['samples'].numel() == 0:
        desc['samples'] = torch.empty((0, data_dim_fallback), device=device, dtype=torch.float32)
        desc['weights'] = torch.empty((1, 0), device=device, dtype=torch.float32)
    elif desc['weights'].shape[1] != desc['samples'].shape[0] or desc['weights'].shape[0] != 1 or desc[
        'samples'].ndim != 2:
        logger.error(
            f"Shape mismatch in _get_g_description! Samples: {desc['samples'].shape}, Weights: {desc['weights'].shape}")
        desc['samples'] = torch.empty((0, data_dim_fallback), device=device, dtype=torch.float32)
        desc['weights'] = torch.empty((1, 0), device=device, dtype=torch.float32)

    return desc


@torch.no_grad()
def _compute_loglik_and_score(
        g_samples: torch.Tensor,
        g_weights: torch.Tensor,
        x_eval: torch.Tensor,
        obs_variances: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Computes log-likelihoods and score vectors for x_eval points under a Gaussian mixture
    defined by (g_samples, g_weights) with observation noise obs_variances.
    """
    N, D = x_eval.shape
    M = g_samples.shape[0]

    log_p_fallback = torch.full((N,), float('nan'), device=x_eval.device, dtype=torch.float32)
    score_fallback = torch.full((N, D), float('nan'), device=x_eval.device, dtype=torch.float32)

    if M == 0:
        logger.warn("_compute_loglik_and_score: No G samples (M=0). Returning NaNs.")
        return log_p_fallback, score_fallback
    if x_eval.shape[0] == 0:
        return torch.empty((0,), device=x_eval.device, dtype=torch.float32), \
            torch.empty((0, D), device=x_eval.device, dtype=torch.float32)

    x = x_eval.unsqueeze(1)
    mu = g_samples.unsqueeze(0)
    var = obs_variances.unsqueeze(1).clamp(min=1e-10)

    log_phi = -0.5 * (((x - mu) ** 2 / var).sum(dim=-1) + (torch.log(2 * torch.pi * var)).sum(dim=-1))

    log_w = torch.log(g_weights.clamp(min=1e-40))

    terms_for_lse = log_w + log_phi
    max_terms = torch.max(terms_for_lse, dim=1, keepdim=True)[0]
    log_p = max_terms.squeeze(1) + torch.log(
        torch.sum(torch.exp(terms_for_lse - max_terms), dim=1).clamp(min=1e-40))

    log_gamma = log_w + log_phi - log_p.unsqueeze(1)
    gamma = torch.exp(log_gamma)

    score_terms = gamma.unsqueeze(2) * (-(x - mu) / var)
    score = score_terms.sum(dim=1)

    return log_p, score


@torch.no_grad()
def compute_generative_metrics(
        eval_dataset: torch.utils.data.Dataset,
        G_model_learned: nn.Module,
        cfg: config_dict.ConfigDict,
        device: Union[str, torch.device]
) -> Dict[str, float]:
    """
    Computes enabled generative metrics (LogLikelihood, Fisher Divergence, W2)
    for the learned G model against the evaluation dataset.
    """
    device = torch.device(device)
    results = {
        'avg_log_likelihood': float('nan'),
        'fisher_divergence': float('nan'),
        'w2_squared': float('nan')
    }
    eval_cfg = cfg.evaluation
    num_eval_samples_for_g = eval_cfg.num_support
    eval_batch_size = eval_cfg.get('eval_batch_size', cfg.training.batch_size)

    G_model_learned.to(device).eval()

    g_desc_learned = _get_g_description_for_metrics(G_model_learned, num_eval_samples_for_g, device)
    if g_desc_learned['samples'].shape[0] == 0:
        logger.warn("Metrics: Learned G model description is empty. Some metrics will be NaN.")

    g_desc_true = None
    has_definitive_true_g = False

    if hasattr(eval_dataset, 'get_true_g_description'):
        logger.info("Attempting to get definitive true G description from dataset method...")
        try:
            num_true_g_points = cfg.evaluation.get('num_true_g_points', 2000)
            true_g_dict = eval_dataset.get_true_g_description(num_points_if_continuous=num_true_g_points)

            if true_g_dict and true_g_dict['samples'].shape[0] > 0:
                g_desc_true = {
                    'samples': true_g_dict['samples'].to(device=device, dtype=torch.float32),
                    'weights': true_g_dict['weights'].to(device=device, dtype=torch.float32)
                }
                if g_desc_true['weights'].ndim == 1:
                    g_desc_true['weights'] = g_desc_true['weights'].unsqueeze(0)
                if g_desc_true['weights'].shape[0] != 1:
                    logger.warning(f"True G weights shape {g_desc_true['weights'].shape} invalid, reshaping.")
                    g_desc_true['weights'] = g_desc_true['weights'].reshape(1, -1)

                if not torch.isclose(torch.sum(g_desc_true['weights']),
                                     torch.tensor(1.0, device=device, dtype=torch.float32), atol=1e-4):
                    logger.warning(
                        f"Definitive True G weights sum to {torch.sum(g_desc_true['weights']).item()}. Re-normalizing.")
                    g_desc_true['weights'] = g_desc_true['weights'] / torch.sum(g_desc_true['weights']).clamp(min=1e-10)
                has_definitive_true_g = True
                logger.info(
                    f"Using definitive true G description (samples: {g_desc_true['samples'].shape[0]}) from dataset method for metrics.")
            else:
                logger.info("Dataset's get_true_g_description method returned None or empty samples.")
        except Exception as e_true_g:
            logger.warning(
                f"Could not get definitive true G description: {e_true_g}. Falling back if clean data exists.")

    has_clean_data_attr = (hasattr(eval_dataset, 'has_clean_data') and eval_dataset.has_clean_data and
                           hasattr(eval_dataset, 'clean_data') and eval_dataset.clean_data is not None and
                           eval_dataset.clean_data.shape[0] > 0)

    if not has_definitive_true_g and has_clean_data_attr:
        if eval_cfg.get('fisher_divergence_enabled', False) or eval_cfg.get('w2_enabled', False):
            logger.info("Falling back to using 'eval_dataset.clean_data' for true G description.")
            g_desc_true = _get_g_description_for_metrics(
                eval_dataset.clean_data,
                num_eval_samples_for_g,
                device
            )
            if g_desc_true is None or g_desc_true['samples'].shape[0] == 0:
                logger.warning("Metrics: True G description (from clean data fallback) is empty.")
                g_desc_true = None
        else:
            logger.info("Definitive True G not available, and clean data not needed/used for enabled metrics.")

    if (eval_cfg.get('fisher_divergence_enabled', False) or eval_cfg.get('w2_enabled', False)):
        if g_desc_true is None:
            logger.warning(
                "Metrics: True G description could not be obtained. FD/W2 will be NaN.")
        elif g_desc_true['samples'].shape[0] == 0:
            logger.warning("Metrics: True G description obtained but contains no samples. FD/W2 will be NaN.")
            g_desc_true = None

    if eval_cfg.get('w2_enabled', False):
        if g_desc_true and g_desc_learned['samples'].shape[0] > 0 and g_desc_true['samples'].shape[0] > 0:
            samples_model_for_w2 = g_desc_learned['samples']
            weights_model_for_w2 = g_desc_learned['weights'].squeeze(0)
            samples_data_for_w2 = g_desc_true['samples']
            weights_data_for_w2 = g_desc_true['weights'].squeeze(0)

            cost_matrix = torch.cdist(samples_data_for_w2, samples_model_for_w2).pow(2)
            max_cost = cost_matrix.max()

            if max_cost.item() < 1e-9:
                results['w2_squared'] = 0.0
            else:
                scale_factor = max_cost
                cost_matrix_scaled = cost_matrix / scale_factor
                w_data_np = weights_data_for_w2.cpu().numpy()
                w_model_np = weights_model_for_w2.cpu().numpy()
                cost_matrix_scaled_np = cost_matrix_scaled.cpu().numpy()
                w_data_np /= np.sum(w_data_np).clip(min=1e-10)
                w_model_np /= np.sum(w_model_np).clip(min=1e-10)
                try:
                    w2_params = eval_cfg.get('w2_params', {})
                    if w2_params.get('use_sinkhorn', True):
                        w2_sq_scaled = ot.sinkhorn2(w_data_np, w_model_np, cost_matrix_scaled_np,
                                                    reg=w2_params.get('sinkhorn_reg', 0.01),
                                                    method=w2_params.get('sinkhorn_method', 'sinkhorn_log'),
                                                    numItermax=w2_params.get('sinkhorn_max_iter', 1000),
                                                    stopThr=w2_params.get('sinkhorn_stop_thr', 1e-9),
                                                    warn=True)
                        if isinstance(w2_sq_scaled, tuple): w2_sq_scaled = w2_sq_scaled[0]
                        results['w2_squared'] = w2_sq_scaled * scale_factor.item()
                    else:
                        results['w2_squared'] = ot.emd2(w_data_np, w_model_np, cost_matrix.cpu().numpy())
                except Exception as e:
                    logger.error(f"Error computing W2: {e}", exc_info=True)
        else:
            logger.info("Metrics: W2 calculation skipped (no clean data or G descriptions empty).")
            results['w2_squared'] = float('nan')

    total_ll, total_fd, num_samples_processed = 0.0, 0.0, 0
    if (eval_cfg.get('log_likelihood_enabled', False) or \
        (eval_cfg.get('fisher_divergence_enabled', False) and g_desc_true and g_desc_true['samples'].shape[0] > 0)) \
            and g_desc_learned['samples'].shape[0] > 0:

        eval_loader = DataLoader(eval_dataset, batch_size=eval_batch_size, shuffle=False, num_workers=0)
        for batch_idx, batch_dict in enumerate(eval_loader):
            x_eval_batch = batch_dict['data'].to(device)
            obs_variances_batch = batch_dict['covariance'].to(device)
            current_batch_size = x_eval_batch.shape[0]
            if current_batch_size == 0: continue

            log_p_model_batch, score_model_batch = torch.tensor(float('nan')), None
            if eval_cfg.get('log_likelihood_enabled', False) or \
                    (eval_cfg.get('fisher_divergence_enabled', False) and g_desc_true):
                log_p_model_batch, score_model_batch = _compute_loglik_and_score(
                    g_samples=g_desc_learned['samples'],
                    g_weights=g_desc_learned['weights'],
                    x_eval=x_eval_batch,
                    obs_variances=obs_variances_batch
                )

            if eval_cfg.get('log_likelihood_enabled', False):
                if not (torch.isnan(log_p_model_batch).any() or torch.isinf(log_p_model_batch).any()):
                    total_ll += torch.sum(log_p_model_batch).item()
                else:
                    logger.warn(f"LL batch {batch_idx} produced NaN/Inf.")

            if eval_cfg.get('fisher_divergence_enabled', False) and g_desc_true and g_desc_true['samples'].shape[0] > 0:
                _, score_true_batch = _compute_loglik_and_score(
                    g_samples=g_desc_true['samples'],
                    g_weights=g_desc_true['weights'],
                    x_eval=x_eval_batch,
                    obs_variances=obs_variances_batch
                )

                if score_model_batch is not None and score_true_batch is not None and \
                        not (torch.isnan(score_model_batch).any() or torch.isinf(score_model_batch).any() or \
                             torch.isnan(score_true_batch).any() or torch.isinf(score_true_batch).any()):
                    diff_scores = score_model_batch - score_true_batch
                    fd_batch_val = torch.sum(diff_scores ** 2, dim=1)
                    total_fd += torch.sum(fd_batch_val).item()
                else:
                    logger.warn(f"FD batch {batch_idx} scores NaN/Inf or not computed.")

            num_samples_processed += current_batch_size
            max_batches = eval_cfg.get('max_eval_batches')
            if max_batches and max_batches > 0 and (batch_idx + 1 >= max_batches):
                logger.info(f"Metrics: Reached max_eval_batches ({max_batches}) for LL/FD.")
                break

        if eval_cfg.get('log_likelihood_enabled', False):
            if num_samples_processed > 0:
                results['avg_log_likelihood'] = total_ll / num_samples_processed
            else:
                logger.warn("Metrics: LL not computed (no samples processed).")

        if eval_cfg.get('fisher_divergence_enabled', False):
            if num_samples_processed > 0 and g_desc_true and g_desc_true['samples'].shape[0] > 0:
                results['fisher_divergence'] = total_fd / num_samples_processed
            else:
                logger.warn("Metrics: FD not computed (conditions not met).")

    return results
import torch
import numpy as np
import os
import time
from typing import Optional, Union, Dict, Any

from torchdiffeq import odeint
from sde_lib.sde import diffusion_coeff
from models.score_model import SDGM
from ml_collections import ConfigDict

import logging

logger = logging.getLogger(__name__)


class ODEFuncWrapper(torch.nn.Module):
    """Helper class to count Number of Function Evaluations (NFE) for an ODE function."""

    def __init__(self, odefun_instance, verbose: Union[bool, int] = False):
        super().__init__()
        self.odefun_instance = odefun_instance
        self.nfe = 0
        self.verbose = verbose
        if self.verbose > 1:
            self.call_log = []

    def forward(self, t: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        self.nfe += 1
        if self.verbose > 1 and hasattr(self, 'call_log'):
            self.call_log.append({'t': t.item(), 'y_norm_mean': torch.norm(y, dim=-1).mean().item()})
        return self.odefun_instance(t, y)

    def get_nfe(self):
        return self.nfe

    def get_log(self):
        return getattr(self, 'call_log', [])


def denoise_via_probability_flow_ode(
        score_model: SDGM,
        x0: torch.Tensor,
        cov: torch.Tensor,
        cfg: ConfigDict,
        t_integration_start: Optional[float] = None,
        t_integration_end: Optional[float] = None,
        g_samples_override: Optional[int] = None,
        ode_method_override: Optional[str] = None,
        atol_override: Optional[float] = None,
        rtol_override: Optional[float] = None,
        score_eval_precision_override: Optional[str] = None,
        device_override: Optional[Union[str, torch.device]] = None,
        save_denoised: Optional[bool] = None,
        save_filename_template_override: Optional[str] = None,
        outputs_dir_override: Optional[str] = None
) -> torch.Tensor:
    """
    Denoises x0 by solving the probability-flow ODE dx/dt = -g(t)^2 * Cov * s(x,t)
    using torchdiffeq.odeint. Integrates t from t_integration_start down to t_integration_end.
    """
    s_cfg = cfg.sampling

    _device = torch.device(device_override if device_override is not None else cfg.device)

    _t_start = t_integration_start if t_integration_start is not None else s_cfg.t_integration_start
    _t_end = t_integration_end if t_integration_end is not None else s_cfg.t_integration_end
    _g_samples = g_samples_override if g_samples_override is not None else s_cfg.get('g_samples', score_model.n_samples)
    _ode_method = ode_method_override if ode_method_override is not None else s_cfg.ode_method
    _atol = atol_override if atol_override is not None else s_cfg.atol
    _rtol = rtol_override if rtol_override is not None else s_cfg.rtol
    _score_eval_prec = score_eval_precision_override if score_eval_precision_override is not None else s_cfg.score_eval_precision
    _verbose_ode = s_cfg.get('verbose_ode', False)

    _save_samples = save_denoised if save_denoised is not None else s_cfg.get('save_denoised_samples', False)
    _filename_template = save_filename_template_override if save_filename_template_override is not None \
        else s_cfg.get('denoised_samples_filename_template', "denoised_samples_{timestamp}.pt")
    _outputs_dir = outputs_dir_override if outputs_dir_override is not None else cfg.outputs_dir

    if _score_eval_prec not in ['float32', 'float16', 'bfloat16']:
        raise ValueError(f"Unsupported score_eval_precision: {_score_eval_prec}")

    eval_dtype = torch.float32
    if _score_eval_prec == 'float16':
        eval_dtype = torch.float16
    elif _score_eval_prec == 'bfloat16':
        eval_dtype = torch.bfloat16

    B, D = x0.shape
    x0 = x0.to(device=_device, dtype=torch.float32)

    _cov = cov.to(_device)
    if _cov.ndim == 0:
        cov_expanded = _cov.expand(B, D)
    elif _cov.ndim == 1 and _cov.shape[0] == D:
        cov_expanded = _cov.unsqueeze(0).expand(B, D)
    elif _cov.ndim == 2 and _cov.shape == (B, D):
        cov_expanded = _cov
    else:
        raise ValueError(f"Invalid cov shape {_cov.shape} for x0 shape {x0.shape}")

    ts_span = torch.tensor([_t_start, _t_end], device=_device, dtype=x0.dtype)

    original_score_model_training_state = score_model.training
    score_model.eval()

    def odefun(t_val: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        clamped_t_val = torch.clamp(t_val, min=ts_span.min(), max=ts_span.max())
        tt = clamped_t_val.expand(B).to(_device)
        g_t_sq = diffusion_coeff(tt).pow(2)
        y_eval = y.to(eval_dtype) if x0.dtype != eval_dtype else y
        current_score = torch.zeros_like(y)
        with torch.set_grad_enabled(False):
            if _score_eval_prec != 'float32' and _device.type == 'cuda':
                with torch.amp.autocast(device_type=_device.type, enabled=True, dtype=eval_dtype):
                    current_score = score_model(y_eval, tt, n_samples=_g_samples, cov=cov_expanded.to(y_eval.dtype))
                current_score = current_score.to(x0.dtype)
            else:
                current_score = score_model(y_eval, tt, n_samples=_g_samples, cov=cov_expanded.to(y_eval.dtype))
                if current_score.dtype != x0.dtype:
                    current_score = current_score.to(x0.dtype)

        dy_val = -g_t_sq.view(B, 1) * current_score * cov_expanded.to(x0.dtype)

        if torch.isnan(dy_val).any() or torch.isinf(dy_val).any():
            logger.error(f"!!! dy_val contains NaN/Inf at t={t_val.item()} (clamped_t={clamped_t_val.item()}) !!!")
            logger.error(
                f"    g_t_sq min/max: {g_t_sq.min().item() if g_t_sq.numel() > 0 else 'N/A'}, {g_t_sq.max().item() if g_t_sq.numel() > 0 else 'N/A'}")
            logger.error(
                f"    score min/max: {current_score.min().item() if current_score.numel() > 0 and not torch.isnan(current_score).all() else 'N/A'}, {current_score.max().item() if current_score.numel() > 0 and not torch.isnan(current_score).all() else 'N/A'}")
            logger.error(f"    score has NaN: {torch.isnan(current_score).any().item()}")
            raise ValueError("NaN/Inf in ODE dynamics during denoising.")
        return dy_val

    ode_func_to_call = odefun
    if _verbose_ode:
        logger.info(f"Denoising via ODE: t from {_t_start:.4f} to {_t_end:.4f}")
        logger.info(f"Solver: {_ode_method}, atol={_atol:.1e}, rtol={_rtol:.1e}")
        logger.info(f"Score eval precision: {_score_eval_prec}, G-samples (score): {_g_samples}")
        ode_wrapper = ODEFuncWrapper(odefun, verbose=_verbose_ode)
        ode_func_to_call = ode_wrapper

    solution_y = odeint(
        ode_func_to_call,
        x0,
        ts_span,
        method=_ode_method,
        atol=_atol,
        rtol=_rtol
    )

    if _verbose_ode and isinstance(ode_func_to_call, ODEFuncWrapper):
        logger.info(f"ODE solver finished. Total NFEs: {ode_func_to_call.get_nfe()}")
        if _verbose_ode > 1 and ode_func_to_call.get_log():
            logger.info(f"ODE Call Log (first 5 entries): {ode_func_to_call.get_log()[:5]}")

    if original_score_model_training_state:
        score_model.train()

    denoised_x = solution_y[-1]

    if _save_samples:
        timestamp = time.strftime("%Y%m%d-%H%M%S")
        try:
            filename = _filename_template.format(
                timestamp=timestamp,
                t_start=_t_start,
                t_end=_t_end,
                method=_ode_method,
                precision=_score_eval_prec,
                atol=_atol,
                rtol=_rtol
            )
        except KeyError as e:
            logger.warning(f"Filename template key error: {e}. Using basic filename.")
            filename = f"denoised_samples_{timestamp}.pt"

        _save_path = os.path.join(_outputs_dir, filename)
        try:
            os.makedirs(os.path.dirname(_save_path), exist_ok=True)
            torch.save(denoised_x.cpu(), _save_path)
            logger.info(f"Denoised samples saved to {_save_path}")
        except Exception as e:
            logger.error(f"Error saving denoised samples to {_save_path}: {e}", exc_info=True)

    return denoised_x
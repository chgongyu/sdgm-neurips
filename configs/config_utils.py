from ml_collections import config_dict
import logging

logger = logging.getLogger(__name__)


def get_default_configs():
    """Returns the default configuration for training using ml_collections."""
    config = config_dict.ConfigDict()

    # DATA
    config.dataset = config_dict.ConfigDict()
    config.dataset.type = config_dict.FieldReference('flexible', field_type=str)
    config.dataset.name = config_dict.FieldReference('synthetic_noisy_circle', field_type=str)
    config.dataset.root_dir = config_dict.FieldReference(None, field_type=str)
    config.dataset.mode = config_dict.FieldReference('generate', field_type=str)
    config.dataset.data_dim = config_dict.FieldReference(2, field_type=int)
    config.dataset.n_samples = config_dict.FieldReference(1024, field_type=int)
    config.dataset.generation_seed = config_dict.FieldReference(None, field_type=int)

    config.dataset.generation_method = config_dict.FieldReference('noisy_circle', field_type=str)
    config.dataset.radius = config_dict.FieldReference(1.0, field_type=float)
    config.dataset.noise_generation_type = config_dict.FieldReference('homoscedastic', field_type=str)
    config.dataset.noise_std_dev_generate = config_dict.FieldReference(0.1, field_type=float)
    config.dataset.noise_std_dev_min_generate = config_dict.FieldReference(0.05, field_type=float)
    config.dataset.noise_std_dev_max_generate = config_dict.FieldReference(0.2, field_type=float)

    config.dataset.data_path = config_dict.FieldReference('', field_type=str)
    config.dataset.clean_data_path = config_dict.FieldReference(None, field_type=str)
    config.dataset.covariance_handling_load = config_dict.FieldReference('identity_unit_variance', field_type=str)
    config.dataset.fixed_std_dev_load = config_dict.FieldReference(0.1, field_type=float)
    config.dataset.covariance_std_dev_path = config_dict.FieldReference('', field_type=str)

    # MODEL
    config.model = config_dict.ConfigDict()
    config.model.support_type = config_dict.FieldReference('continuous', field_type=str)
    config.model.data_dim = config_dict.FieldReference(2, field_type=int)
    config.model.n_samples = config_dict.FieldReference(1000, field_type=int)
    config.model.M = config_dict.FieldReference(3.0, field_type=float)
    config.model.sigma = config_dict.FieldReference(0.1, field_type=float)

    config.model.flow = config_dict.ConfigDict()
    config.model.flow.num_blocks = config_dict.FieldReference(5, field_type=int)
    config.model.flow.hidden_features = config_dict.FieldReference(128, field_type=int)
    config.model.flow.num_bins = config_dict.FieldReference(8, field_type=int)

    config.model.discrete = config_dict.ConfigDict()
    config.model.discrete.support_path = config_dict.FieldReference(None, field_type=str)
    config.model.discrete.logits_path = config_dict.FieldReference(None, field_type=str)

    # TRAINING
    config.training = config_dict.ConfigDict()
    config.training.loss = config_dict.FieldReference("sdgm", field_type=str)
    config.training.total_training_steps = config_dict.FieldReference(25000, field_type=int)
    config.training.batch_size = config_dict.FieldReference(128, field_type=int)

    config.training.eps = config_dict.FieldReference(1e-3, field_type=float)
    config.training.T = config_dict.FieldReference(1.5, field_type=float)
    config.training.objective = config_dict.FieldReference('is', field_type=str)

    config.training.checkpoint_freq_steps = config_dict.FieldReference(5000, field_type=int)
    config.training.save_latest_checkpoint = config_dict.FieldReference(True, field_type=bool)
    config.training.save_best_checkpoint = config_dict.FieldReference(False, field_type=bool)

    config.training.eval_freq_steps = config_dict.FieldReference(0, field_type=int)
    config.training.log_freq_steps = config_dict.FieldReference(100, field_type=int)

    # OPTIMIZER
    config.optim = config_dict.ConfigDict()
    config.optim.lr = config_dict.FieldReference(2e-4, field_type=float)
    config.optim.beta1 = config_dict.FieldReference(0.9, field_type=float)
    config.optim.eps = config_dict.FieldReference(1e-8, field_type=float)
    config.optim.warmup_steps = config_dict.FieldReference(1000, field_type=int)
    config.optim.grad_clip = config_dict.FieldReference(1.0, field_type=float)
    config.optim.weight_decay = config_dict.FieldReference(0.0, field_type=float)

    # EVALUATION
    config.evaluation = config_dict.ConfigDict()
    config.evaluation.eval_batch_size = config_dict.FieldReference(256, field_type=int)
    config.evaluation.num_support = config_dict.FieldReference(2000, field_type=int)
    config.evaluation.num_true_g_points = config_dict.FieldReference(5000, field_type=int)
    config.evaluation.max_eval_batches = config_dict.FieldReference(0, field_type=int)

    config.evaluation.log_likelihood_enabled = config_dict.FieldReference(True, field_type=bool)
    config.evaluation.fisher_divergence_enabled = config_dict.FieldReference(True, field_type=bool)
    config.evaluation.w2_enabled = config_dict.FieldReference(True, field_type=bool)
    config.evaluation.w2_params = config_dict.ConfigDict()
    config.evaluation.w2_params.use_sinkhorn = config_dict.FieldReference(True, field_type=bool)
    config.evaluation.w2_params.sinkhorn_reg = config_dict.FieldReference(0.01, field_type=float)
    config.evaluation.w2_params.sinkhorn_max_iter = config_dict.FieldReference(1000, field_type=int)
    config.evaluation.w2_params.sinkhorn_stop_thr = config_dict.FieldReference(1e-9, field_type=float)
    config.evaluation.w2_params.sinkhorn_method = config_dict.FieldReference('sinkhorn_log', field_type=str)

    # SAMPLING
    config.sampling = config_dict.ConfigDict()
    config.sampling.t_integration_start = config_dict.FieldReference(1.0 - 1e-3, field_type=float)
    config.sampling.t_integration_end = config_dict.FieldReference(1e-3, field_type=float)
    config.sampling.ode_method = config_dict.FieldReference('dopri5', field_type=str)
    config.sampling.atol = config_dict.FieldReference(1e-5, field_type=float)
    config.sampling.rtol = config_dict.FieldReference(1e-5, field_type=float)
    config.sampling.score_eval_precision = config_dict.FieldReference('float32', field_type=str)
    config.sampling.g_samples = config_dict.FieldReference(1000, field_type=int)
    config.sampling.save_denoised_samples = config_dict.FieldReference(False, field_type=bool)
    config.sampling.denoised_samples_filename_template = config_dict.FieldReference(
        "denoised_t-{t_start:.3f}_to_{t_end:.3f}_{method}.pt", field_type=str)
    config.sampling.verbose_ode = config_dict.FieldReference(False, field_type=bool)

    # GENERAL / MISC
    config.device = config_dict.FieldReference('cuda', field_type=str)
    config.checkpoint_dir = config_dict.FieldReference('checkpoints', field_type=str)
    config.outputs_dir = config_dict.FieldReference('outputs', field_type=str)
    config.log_file = config_dict.FieldReference(None, field_type=str)
    config.num_dataloader_workers = config_dict.FieldReference(4, field_type=int)

    return config


def update_config_from_dict(config_node: config_dict.ConfigDict,
                            update_dict: dict,
                            key_path: str = ""):
    for key, value_from_update in update_dict.items():
        full_key_path = f"{key_path}.{key}" if key_path else key

        if key not in config_node and isinstance(config_node, config_dict.ConfigDict):
            if isinstance(value_from_update, dict):
                config_node[key] = config_dict.ConfigDict()
                update_config_from_dict(config_node[key], value_from_update, full_key_path)
            else:
                config_node[key] = value_from_update
            continue

        current_value_in_config = config_node.get_ref(key).get()

        if isinstance(value_from_update, dict) and isinstance(current_value_in_config, config_dict.ConfigDict):
            update_config_from_dict(current_value_in_config, value_from_update, full_key_path)
        else:
            try:
                config_node[key] = value_from_update
            except (TypeError, ValueError) as e_assign:
                logger.error(
                    f"Error assigning value to config key '{full_key_path}': "
                    f"Value from update_dict: '{value_from_update}' (type: {type(value_from_update).__name__}). "
                    f"Problem during assignment: {e_assign}", exc_info=True
                )
    return config_node
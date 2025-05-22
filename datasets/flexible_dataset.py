import logging
from typing import Dict

import torch
from torch.utils.data import Dataset
import pandas as pd
import numpy as np
import os


class FlexibleDataset(Dataset):
    def __init__(self, config, root_dir='.'):
        """
        Initializes a flexible dataset for Gaussian noise models.
        Can generate synthetic data or load data from files.
        Covariances are diagonal; this class provides the diagonal elements (variances).

        Args:
            config (dict): Configuration dictionary for the dataset.
            root_dir (str): Root directory for resolving relative paths.
        """
        self.config = config
        self.name = config.get('name', 'unnamed_dataset')
        self.mode = config['mode']
        self.root_dir = root_dir
        self.data_dim = config.get('data_dim', 2)
        if self.data_dim < 2 and self.mode == 'generate':
            print(f"Warning: data_dim {self.data_dim} < 2 for generation. Setting to 2.")
            self.data_dim = 2
        self.generation_method = config.get('generation_method', None)

        self.data_np = None
        self.clean_data_np = None
        self.variances_np = None
        self.has_clean_data = False

        if self.mode == 'generate':
            self._generate_data()
        elif self.mode == 'load':
            self._load_data()
        else:
            raise ValueError(f"Unsupported dataset mode: {self.mode}")

        if self.data_np is None:
            raise ValueError("Data not loaded or generated successfully.")
        if self.variances_np is None:
            raise ValueError("Variances not initialized successfully.")

        self.data = torch.from_numpy(self.data_np.astype(np.float32))
        self.variances = torch.from_numpy(self.variances_np.astype(np.float32))
        if self.clean_data_np is not None:
            self.clean_data = torch.from_numpy(self.clean_data_np.astype(np.float32))

    def _resolve_path(self, path):
        if path is None:
            return None
        if os.path.isabs(path):
            return path
        resolved_path = os.path.join(self.root_dir, path)
        if not os.path.exists(resolved_path):
            alternative_path = os.path.join(os.getcwd(), path)
            if os.path.exists(alternative_path):
                return alternative_path
        return resolved_path

    def _load_numpy_array(self, file_path, is_optional=False):
        resolved_path = self._resolve_path(file_path)
        if resolved_path is None:
            if is_optional: return None
            raise ValueError(f"Path is None for a required file.")

        if not os.path.exists(resolved_path):
            if is_optional: return None
            raise FileNotFoundError(f"File not found: {resolved_path}")

        if resolved_path.endswith('.csv'):
            return pd.read_csv(resolved_path, header=None).values
        elif resolved_path.endswith('.npy'):
            return np.load(resolved_path)
        else:
            raise ValueError(f"Unsupported file type: {resolved_path}. Please use .csv or .npy.")

    def _generate_noise_and_variances(self, n_samples):
        """Generates Gaussian noise and per-sample diagonal variances (NxD)."""
        noise_gen_type = self.config['noise_generation_type']
        std_devs_nd = np.zeros((n_samples, self.data_dim))

        if noise_gen_type == 'homoscedastic':
            std_dev = self.config.get('noise_std_dev_generate', 0.1)
            if not isinstance(std_dev, (float, int)):
                raise ValueError(f"'noise_std_dev_generate' must be a float, got {std_dev}")
            std_devs_nd[:] = std_dev
        elif noise_gen_type == 'heteroscedastic':
            std_min = self.config.get('noise_std_dev_min_generate', 0.05)
            std_max = self.config.get('noise_std_dev_max_generate', 0.2)
            if not (isinstance(std_min, (float, int)) and isinstance(std_max, (float, int))):
                raise ValueError("'noise_std_dev_min_generate' and '_max_generate' must be floats.")
            if std_min > std_max:
                raise ValueError(f"std_min ({std_min}) > std_max ({std_max}).")
            std_devs_nd = np.random.uniform(std_min, std_max, size=(n_samples, self.data_dim))
        else:
            raise ValueError(f"Unsupported 'noise_generation_type': {noise_gen_type}")

        noise = np.random.normal(0, 1, size=(n_samples, self.data_dim)) * std_devs_nd
        variances_nd = std_devs_nd ** 2
        variances_nd = np.maximum(variances_nd, 1e-10)

        return noise, variances_nd

    def _generate_data(self):
        print(f"Generating dataset: {self.name} with method: {self.config['generation_method']}")
        n_samples = self.config['n_samples']
        radius = self.config.get('radius', 1.0)

        clean_data_2d = np.zeros((n_samples, 2))
        method = self.config['generation_method']

        if method == 'noisy_circle':
            angles = np.random.uniform(0, 2 * np.pi, n_samples)
            clean_data_2d[:, 0] = radius * np.cos(angles)
            clean_data_2d[:, 1] = radius * np.sin(angles)
        elif method == 'letter_A':
            points = [np.array([-radius * 4 / 6, -radius]),
                      np.array([0, radius]),
                      np.array([radius * 4 / 6, -radius]),
                      np.array([-radius * 2 / 6, 0]),
                      np.array([radius * 2 / 6, 0])]
            actual_segments = [(points[0], points[3]),
                               (points[3], points[1]),
                               (points[1], points[4]),
                               (points[4], points[2]),
                               (points[3], points[4])]

            n_per_segment = [n_samples // 5, n_samples // 5,
                             n_samples // 5, n_samples // 5,
                             n_samples - 4 * (n_samples // 5)]
            current_idx = 0
            for i, (start_node, end_node) in enumerate(actual_segments):
                num_pts_seg = n_per_segment[i]
                if num_pts_seg == 0: continue
                ts = np.random.uniform(0, 1, size=(num_pts_seg, 1))
                segment_points = start_node + ts * (end_node - start_node)
                clean_data_2d[current_idx: current_idx + num_pts_seg, :] = segment_points
                current_idx += num_pts_seg
            if current_idx < n_samples:
                num_remaining = n_samples - current_idx
                ts = np.random.uniform(0, 1, size=(num_remaining, 1))
                segment_points = actual_segments[0][0] + ts * (actual_segments[0][1] - actual_segments[0][0])
                clean_data_2d[current_idx:n_samples, :] = segment_points
            np.random.shuffle(clean_data_2d)

        elif method == 'three_points':
            atoms = np.array([
                [0, 1],
                [1., 0],
                [0, 0]
            ]) * radius
            choices = np.random.choice(3, n_samples)
            clean_data_2d = atoms[choices, :]
        else:
            raise ValueError(f"Unsupported generation_method: {method}")

        if self.data_dim > 2:
            self.clean_data_np = np.zeros((n_samples, self.data_dim), dtype=np.float32)
            self.clean_data_np[:, :2] = clean_data_2d
        else:
            self.clean_data_np = clean_data_2d.astype(np.float32)
        self.has_clean_data = True

        noise, self.variances_np = self._generate_noise_and_variances(n_samples)
        self.data_np = self.clean_data_np + noise

    def _load_data(self):
        print(f"Loading dataset: {self.name}")
        data_path = self.config.get('data_path')
        if data_path is None:
            raise ValueError("'data_path' is required for 'load' mode.")

        self.data_np = self._load_numpy_array(data_path)
        n_samples, loaded_data_dim = self.data_np.shape

        if self.data_dim != loaded_data_dim:
            print(
                f"Warning: Config data_dim ({self.data_dim}) != loaded data_dim ({loaded_data_dim}). Using loaded: {loaded_data_dim}.")
            self.data_dim = loaded_data_dim

        clean_data_path = self.config.get('clean_data_path')
        self.clean_data_np = self._load_numpy_array(clean_data_path, is_optional=True)
        if self.clean_data_np is not None:
            if self.clean_data_np.shape[0] != n_samples or self.clean_data_np.shape[1] != self.data_dim:
                raise ValueError(
                    f"Shape mismatch for clean_data. Expected ({n_samples}, {self.data_dim}), got {self.clean_data_np.shape}")
            self.has_clean_data = True
        else:
            self.has_clean_data = False
            print(f"No clean data loaded for dataset: {self.name}")

        cov_handling_load = self.config.get('covariance_handling_load', 'identity_unit_variance')
        std_devs_nd = np.zeros((n_samples, self.data_dim))

        if cov_handling_load == 'identity_unit_variance':
            std_devs_nd[:] = 1.0
        elif cov_handling_load == 'fixed_homoscedastic_std_dev':
            std_dev_val = self.config.get('fixed_std_dev_load', 0.1)
            if not isinstance(std_dev_val, (float, int)):
                raise ValueError("'fixed_std_dev_load' must be a float.")
            std_devs_nd[:] = std_dev_val
        elif cov_handling_load == 'heteroscedastic_std_dev_from_file':
            std_dev_path = self.config.get('covariance_std_dev_path')
            if std_dev_path is None:
                raise ValueError("'covariance_std_dev_path' required for 'heteroscedastic_std_dev_from_file'.")
            loaded_std_devs = self._load_numpy_array(std_dev_path)
            if loaded_std_devs.shape != (n_samples, self.data_dim):
                raise ValueError(
                    f"Shape mismatch for std_dev file {std_dev_path}. Expected ({n_samples}, {self.data_dim}), got {loaded_std_devs.shape}")
            std_devs_nd = loaded_std_devs
        else:
            raise ValueError(f"Unsupported 'covariance_handling_load': {cov_handling_load}")

        self.variances_np = np.maximum(std_devs_nd ** 2, 1e-10)

    def __len__(self):
        return self.data.shape[0]

    def __getitem__(self, idx):
        item = {
            'data': self.data[idx],
            'covariance': self.variances[idx],
            'index': idx
        }
        if self.has_clean_data and self.clean_data is not None:
            item['clean_data'] = self.clean_data[idx]
        return item

    def save_to_file(self, base_path_without_ext, save_format='npy'):
        """Saves the dataset to files. Noisy data, clean data (if exists),
           and the NxD array of STANDARD DEVIATIONS are saved.
        """
        resolved_base_path = self._resolve_path(base_path_without_ext)
        os.makedirs(os.path.dirname(resolved_base_path), exist_ok=True)

        data_path = f"{resolved_base_path}_noisy.{save_format}"
        std_devs_nd = np.sqrt(self.variances_np)
        cov_stddevs_path = f"{resolved_base_path}_cov_stddevs.{save_format}"

        if save_format == 'npy':
            np.save(data_path, self.data_np)
            np.save(cov_stddevs_path, std_devs_nd)
            if self.has_clean_data and self.clean_data_np is not None:
                clean_path = f"{resolved_base_path}_clean.{save_format}"
                np.save(clean_path, self.clean_data_np)
        elif save_format == 'csv':
            pd.DataFrame(self.data_np).to_csv(data_path, index=False, header=False)
            pd.DataFrame(std_devs_nd).to_csv(cov_stddevs_path, index=False, header=False)
            if self.has_clean_data and self.clean_data_np is not None:
                clean_path = f"{resolved_base_path}_clean.{save_format}"
                pd.DataFrame(self.clean_data_np).to_csv(clean_path, index=False, header=False)
        else:
            raise ValueError(f"Unsupported save_format: {save_format}")

        print(f"Saved dataset '{self.name}' with base '{resolved_base_path}' in format '{save_format}'")

    def get_true_g_description(self, num_points_if_continuous: int = 2000) -> Dict[str, torch.Tensor]:
        """
        Returns a deterministic, high-quality representation of the true underlying
        generative distribution G_true for synthetic datasets.
        """
        method = self.generation_method

        if method is None:
            logging.info(f"Dataset '{self.name}' has no 'generation_method' defined. "
                        "Cannot provide a definitive true G description.")
            return None

        data_dim = self.data_dim
        radius = self.config.get('radius', 1.0)

        true_g_samples_np = None
        true_g_weights_np = None

        if method == 'noisy_circle':
            angles = np.linspace(0, 2 * np.pi, num_points_if_continuous, endpoint=False)
            points_2d = np.zeros((num_points_if_continuous, 2))
            points_2d[:, 0] = radius * np.cos(angles)
            points_2d[:, 1] = radius * np.sin(angles)

            if data_dim > 2:
                true_g_samples_np = np.zeros((num_points_if_continuous, data_dim), dtype=np.float32)
                true_g_samples_np[:, :2] = points_2d
            else:
                true_g_samples_np = points_2d.astype(np.float32)
            true_g_weights_np = np.full((1, num_points_if_continuous),
                                        1.0 / num_points_if_continuous, dtype=np.float32)

        elif method == 'three_points':
            atoms = np.array([
                [0, 1],
                [1., 0],
                [0, 0]
            ]) * radius

            if data_dim > 2:
                true_g_samples_np = np.zeros((3, data_dim), dtype=np.float32)
                true_g_samples_np[:, :2] = atoms
            else:
                true_g_samples_np = atoms.astype(np.float32)
            true_g_weights_np = np.full((1, 3), 1.0 / 3.0, dtype=np.float32)

        elif method == 'letter_A':
            points = [np.array([-radius * 4 / 6, -radius]),
                      np.array([0, radius]),
                      np.array([radius * 4 / 6, -radius]),
                      np.array([-radius * 2 / 6, 0]),
                      np.array([radius * 2 / 6, 0])]
            segments = [(points[0], points[3]),
                               (points[3], points[1]),
                               (points[1], points[4]),
                               (points[4], points[2]),
                               (points[3], points[4])]

            points_per_segment_base = num_points_if_continuous // len(segments)
            all_segment_points = []

            for i, (start_node, end_node) in enumerate(segments):
                num_pts_seg = points_per_segment_base
                if i == len(segments) - 1:
                    num_pts_seg = num_points_if_continuous - (points_per_segment_base * (len(segments) - 1))

                if num_pts_seg <= 1:
                    if num_pts_seg == 1:
                        ts = np.array([0.5])
                    else:
                        continue
                else:
                    ts = np.linspace(0, 1, num_pts_seg, endpoint=True).reshape(-1, 1)

                segment_points = start_node + ts * (end_node - start_node)
                all_segment_points.append(segment_points)
            points_2d = np.concatenate(all_segment_points, axis=0)

            if data_dim > 2:
                true_g_samples_np = np.zeros((points_2d.shape[0], data_dim), dtype=np.float32)
                true_g_samples_np[:, :2] = points_2d
            else:
                true_g_samples_np = points_2d.astype(np.float32)

            num_actual_points = true_g_samples_np.shape[0]
            true_g_weights_np = np.full((1, num_actual_points),
                                        1.0 / num_actual_points, dtype=np.float32)
        else:
            logging.warning(f"True G description not implemented for generation_method: {method}")
            return None

        if true_g_samples_np is None:
            return None

        return {
            'samples': torch.from_numpy(true_g_samples_np),
            'weights': torch.from_numpy(true_g_weights_np)
        }


def create_sliced_eval_dataset(full_eval_dataset: FlexibleDataset, target_dim: int, target_n: int=None
                               ) -> FlexibleDataset:
    """
    Creates a new FlexibleDataset instance by slicing the first `target_dim`
    dimensions from the full_eval_dataset's data.
    """
    if target_dim > full_eval_dataset.data_dim:
        raise ValueError(f"Target dimension {target_dim} > full eval dataset dimension {full_eval_dataset.data_dim}")

    sliced_config_dict = full_eval_dataset.config.copy()
    sliced_config_dict['name'] = f"{full_eval_dataset.name}_sliced_d{target_dim}"
    sliced_config_dict['data_dim'] = target_dim

    class SlicedDataset(torch.utils.data.Dataset):
        def __init__(self, original_dataset, slice_dim):
            self.original_dataset = original_dataset
            self.slice_dim = slice_dim
            self.data_dim = slice_dim
            self.generation_method = original_dataset.generation_method
            self.radius = original_dataset.config.get('radius', 1.0)
            self.config = original_dataset.config.copy()
            self.config['data_dim'] = slice_dim

            slice_n = original_dataset.data.shape[0]
            if target_n is not None:
                slice_n = min(target_n, slice_n)
            self.data = original_dataset.data[:slice_n, :slice_dim].contiguous()
            self.variances = original_dataset.variances[:slice_n, :slice_dim].contiguous()
            if original_dataset.has_clean_data and original_dataset.clean_data is not None:
                self.clean_data = original_dataset.clean_data[:slice_n, :slice_dim].contiguous()
                self.has_clean_data = True
            else:
                self.clean_data = None
                self.has_clean_data = False

        def __len__(self):
            return len(self.original_dataset)

        def __getitem__(self, idx):
            item = self.original_dataset[idx]
            sliced_item = {
                'data': item['data'][:self.slice_dim],
                'covariance': item['covariance'][:self.slice_dim],
                'index': item['index']
            }
            if 'clean_data' in item:
                sliced_item['clean_data'] = item['clean_data'][:self.slice_dim]
            return sliced_item

        def get_true_g_description(self, num_points_if_continuous: int = 2000):
            true_g_desc_full = self.original_dataset.get_true_g_description(num_points_if_continuous)
            if true_g_desc_full:
                true_g_desc_full['samples'] = true_g_desc_full['samples'][:, :self.slice_dim].contiguous()
            return true_g_desc_full

    return SlicedDataset(full_eval_dataset, target_dim)

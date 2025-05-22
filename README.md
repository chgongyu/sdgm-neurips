# Score-Based Diffusion Modeling for Nonparametric Empirical Bayes in Heteroscedastic Gaussian Mixtures

## Overview
This repository contains the official Pytorch implementation for the paper 
"Score-Based Diffusion Modeling for Nonparametric Empirical Bayes in Heteroscedastic Gaussian Mixtures". 
We propose a generalized score-based diffusion framework for learning multivariate Gaussian mixture models with homoscedastic or heteroscedastic noise. 
The primary goal is to nonparametrically estimate the latent location distribution and denoise observations.

Our approach reinterprets each observation as a temporal slice of a distinct stochastic diffusion process, 
even under heteroscedastic noise. This allows for a principled characterization of additive noise and supports a multi-step denoising procedure based on reverse-time SDE dynamics. 
We introduce a score-based objective that explicitly models the latent distribution $G^*$ and accommodates observation-specific noise covariances.

## Setup

1.  **Prerequisites:**
    * Python (>=3.8 recommended)
    * PyTorch

2.  **Clone the repository:**
    ```bash
    git clone <repository-url>
    cd <repository-name>
    ```

3.  **Create a virtual environment (recommended):**
    ```bash
    python -m venv venv
    source venv/bin/activate  # On Windows: venv\Scripts\activate
    ```

4.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

## Running the Minimal Example

A minimal example script `example.py` is provided to demonstrate training and denoising on a synthetic dataset.

1.  **Configuration:** The example generate a `config_example_minimal_script.yaml` by default. You can modify the generated file or create a new one based on the schema in `configs/config_utils.py`.

2.  **Run the script:**
    ```bash
    python example.py
    ```
    If `config_example.yaml` is not in the same directory as `example.py`, you might need to adjust the path within the script or provide it as an argument if the script is modified to accept one.

3.  **Expected Output:**
    * Training logs will be printed to the console.
    * A checkpoint (`latest.pth` and a step-specific one) will be saved in `temp_minimal_example_output/checkpoints/`.
    * A plot (`minimal_example_visualization.png`) showing the noisy and denoised data will be saved in `temp_minimal_example_output/outputs/`.

## Key Components

### 1. Configuration (`configs/`)
* **`config_utils.py`**: Defines the default configuration structure using `ml_collections.ConfigDict`. This is the primary reference for all available parameters.
* **YAML files (e.g., `config_synthetic_circle.yaml`)**: Store parameters for the synthetic experiments, overriding the defaults. Key sections include `dataset`, `model`, `training`, `optim`, `evaluation`, and `sampling`.

### 2. Dataset Handling (`datasets/flexible_dataset.py`)
* `FlexibleDataset` class can either generate synthetic data or load data from files.
* **Synthetic data generation**: Supports methods like 'noisy_circle', 'letter_A', and 'three_points' with configurable noise (homoscedastic or heteroscedastic).
* **Data loading**: Can load noisy data, optional clean data, and per-sample covariance information from `.npy` or `.csv` files.

### 3. Models (`models/`)
* **`g_models.py`**:
    * `ContinuousG`: Implements the latent prior $G$ using normalizing flows (specifically, Neural Spline Flows).
    * `DiscreteG`: Implements $G$ as a mixture of learnable discrete support points and weights.
* **`score_model.py`**:
    * `SDGM`: The main model class. It wraps a G-model (either `ContinuousG` or `DiscreteG`) and computes the score $\nabla_x \log p_t(x)$.

### 4. Training (`training/`)
* **`train.py`**:
    * `train(cfg)`: The main entry point for training. It sets up the dataset, model, optimizer, and runs the training loop.
    * Handles data slicing if the loaded dataset dimension differs from the target model dimension.
    * Includes periodic logging, evaluation (if configured), and checkpointing.
* **`loss.py`**:
    * `sdgm_loss_fn`: Implements the denoising score matching objective (Equation 8 and 11 in the paper) with variants for different time sampling strategies ("sm", "weighted", "is").
    * `npmle_loss_fn`: A baseline negative log-likelihood loss for comparison.

### 5. Sampling / Denoising (`sampling/ode_sampler.py`)
* **`denoise_via_probability_flow_ode`**: Implements the multi-step denoising procedure by solving the probability flow ODE (Equation 6 and 7 in the paper) using `torchdiffeq`. This function takes a trained score model, noisy observations, and their covariances to produce denoised estimates.

### 6. Evaluation (`utils/metrics.py`)
* Provides functions to compute various generative modeling metrics:
    * Average Log-Likelihood of the observed data under the learned model.
    * Fisher Divergence between the score of the learned model and the score of the true data generating process (if available).
    * Squared Wasserstein-2 distance between the learned prior $\hat{G}$ and the true prior $G^*$ (if available).

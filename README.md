
# Zero-Inflated Poisson Mixture Models with Expectation Maximization

## Overview

This project implements a **Zero-Inflated Poisson Mixture Model** using **Expectation Maximization (EM)** for probabilistic clustering and prediction in multivariate count data.

The model addresses two common characteristics of count datasets: heterogeneous groups of observations and an excess of zero entries. Each mixture component combines feature-specific Poisson rates with probabilities of belonging to the Poisson-generating process, allowing zeros to arise from either a structural-zero component or the Poisson distribution itself.

The implementation uses **PyTorch** for vectorized computation and **Maximum A Posteriori (MAP)** parameter estimation under conjugate priors. The notebook includes mathematical derivations, EM optimization, clustering visualizations, random restarts, and a matrix-completion experiment on synthetic data.

## Key Features

- Probabilistic clustering of multivariate count observations.
- Explicit modeling of structural zeros and Poisson-generated zeros.
- Dirichlet, Beta, and Gamma priors for regularized parameter estimation.
- Mathematical derivation of full conditional distributions and EM updates.
- Vectorized E-step, M-step, and ELBO calculations in PyTorch.
- Log-space probability calculations using `torch.logaddexp` and `torch.logsumexp`.
- ELBO monitoring with a nondecreasing-objective assertion.
- Multiple random initializations to explore local optima.
- Cluster-affinity heatmaps based on soft assignments.
- Matrix-completion predictions compared with a mean-based baseline.

## Model Specification

Let $X \in \mathbb{N}_0^{N \times D}$ contain $N$ observations and $D$ count features. Each observation belongs to one of $K$ latent clusters.

The model assigns conjugate priors to its parameters:

```math
\boldsymbol{\pi}
\sim \mathrm{Dirichlet}(\boldsymbol{\alpha}_0)
```

```math
\omega_{kd}
\sim \mathrm{Beta}(a_0,b_0),
\qquad
\lambda_{kd}
\sim \mathrm{Gamma}(e_0,f_0)
```

The Gamma distribution uses the **shape-rate** parameterization.

For observation $i$ and feature $d$:

```math
z_i \sim \mathrm{Categorical}(\boldsymbol{\pi})
```

```math
b_{id} \mid z_i=k
\sim \mathrm{Bernoulli}(\omega_{kd})
```

```math
x_{id} \mid z_i=k,b_{id}
\sim
\begin{cases}
\delta_0, & b_{id}=0,\\
\mathrm{Poisson}(\lambda_{kd}), & b_{id}=1.
\end{cases}
```

Here:

- $\pi_k$ is the prior probability of cluster $k$.
- $\omega_{kd}$ is the probability of using the Poisson component.
- $1-\omega_{kd}$ is the structural-zero probability.
- $\lambda_{kd}$ is the Poisson rate.

A zero observation does not necessarily imply a structural zero: the Poisson component can also produce zeros.

After marginalizing $b_{id}$, the feature likelihood becomes:

```math
f_{kd}(x)
=
(1-\omega_{kd})\mathbf{1}(x=0)
+
\omega_{kd}\mathrm{Poisson}(x;\lambda_{kd})
```

Features are conditionally independent given the cluster assignment and model parameters.

## Mathematical Derivations

The notebook derives:

- The Dirichlet conditional distribution for mixture weights.
- Beta conditional distributions for Poisson-component probabilities.
- Gamma conditional distributions for Poisson rates.
- Bernoulli conditional distributions for observation-level indicators.
- Cluster-assignment distributions with indicators conditioned on or marginalized out.
- Closed-form E-step and M-step updates.
- An analytical Evidence Lower Bound (ELBO).

These derivations connect conjugate Bayesian modeling with MAP optimization.

## Inference and Optimization

### 1. E-Step

The E-step computes cluster responsibilities:

```math
r_{ik}
=
p(z_i=k \mid \boldsymbol{x}_i,\Theta)
=
\frac{
\pi_k\prod_{d=1}^{D}f_{kd}(x_{id})
}{
\sum_{\ell=1}^{K}
\pi_\ell\prod_{d=1}^{D}f_{\ell d}(x_{id})
}
```

It also computes the conditional probability that an entry came from the Poisson component:

```math
s_{ikd}
=
p(b_{id}=1 \mid z_i=k,x_{id},\Theta)
=
\frac{
\omega_{kd}\mathrm{Poisson}(x_{id};\lambda_{kd})
}{
f_{kd}(x_{id})
}
```

For positive counts, $s_{ikd}=1$. For zeros, the model distributes probability between the structural-zero and Poisson explanations.

The implementation evaluates these quantities in log-space to reduce numerical underflow.

### 2. M-Step

Define the expected sufficient statistics:

```math
N_k=\sum_i r_{ik},
\qquad
S_{kd}=\sum_i r_{ik}s_{ikd},
\qquad
T_{kd}=\sum_i r_{ik}s_{ikd}x_{id}
```

The MAP updates are:

```math
\pi_k
=
\frac{
N_k+\alpha_{0k}-1
}{
N+\sum_{\ell=1}^{K}\alpha_{0\ell}-K
}
```

```math
\omega_{kd}
=
\frac{
S_{kd}+a_0-1
}{
N_k+a_0+b_0-2
}
```

```math
\lambda_{kd}
=
\frac{
T_{kd}+e_0-1
}{
S_{kd}+f_0
}
```

These formulas assume the conditions required for interior posterior modes.

### 3. ELBO Monitoring

The optimization objective is:

```math
\mathcal{B}(q,\Theta)
=
\mathbb{E}_q[\log p(X,B,Z \mid \Theta)]
-
\mathbb{E}_q[\log q(B,Z)]
+
\log p(\Theta)
```

The notebook computes the expected observation likelihood, latent-variable probabilities, entropy contribution, and parameter log prior separately.

The EM driver asserts that the ELBO does not decrease and stops when its absolute improvement falls below a specified tolerance or the iteration limit is reached.

The procedure produces **point estimates of model parameters** and conditional latent-variable probabilities. It does not sample the full parameter posterior.

## Experiments

### 1. Synthetic Data Clustering

Although one assignment heading refers to "real" data, the notebook explicitly states that the dataset was generated from the model.

Training observations are ordered by their true clusters for visualization. The experiment compares:

- The raw observation-similarity matrix, $XX^\top$.
- A model-based affinity matrix constructed from cluster responsibilities.

The implemented affinity matrix is:

```math
A=RR^\top
```

For distinct observations, $A_{ij}$ gives their conditional probability of sharing a cluster at the fitted parameter values. The saved affinity heatmap displays visible block structure.

The single-run configuration uses:

| Setting | Value |
|---|---:|
| Maximum EM iterations | 100 |
| Absolute ELBO tolerance | $10^{-7}$ |
| Initialization seed | 617 |

### 2. Random Restarts

The notebook runs EM with **50 random initializations**, using at most 100 iterations per run and an absolute ELBO tolerance of $10^{-8}$.

It plots the ELBO trajectories and retains the parameters from the run with the highest final ELBO. The saved curves reach different objective values, illustrating sensitivity to initialization.

### 3. Matrix Completion

The final experiment predicts the first three missing features of new observations using the fitted mixture parameters.

The intended conditional-mean predictor is:

```math
\widehat{y}_{id}
=
\sum_{k=1}^{K}
p(z_i=k \mid \boldsymbol{y}_i^{\mathrm{obs}},\widehat{\Theta})
\widehat{\omega}_{kd}\widehat{\lambda}_{kd}
```

The notebook compares model predictions against a baseline that fills every missing entry with the overall mean of the observed test entries.

| Estimator | Saved RMSE |
|---|---:|
| Model-based estimator | 1.203 |
| Observed-test-mean baseline | 1.329 |

**Implementation caveat:** The current prediction cell prepends zero-filled columns and passes the full matrix to the E-step. Consequently, missing entries influence cluster assignments as if they were observed zeros. Correct prediction should compute responsibilities using only the observed columns and their corresponding parameter slices.

The values above are transcribed from saved notebook outputs. They have not been independently reproduced and should be reevaluated after correcting this step.

## Potential Applications

The following are possible extensions of the modeling approach; the notebook evaluates synthetic data only.

| Application | Potential Use |
|---|---|
| Customer Segmentation | Group customers by purchase counts while accounting for inactive categories. |
| Computational Biology | Explore heterogeneous count profiles when a structural-zero mechanism is scientifically appropriate. |
| Financial Econometrics | Cluster assets or participants using transaction or event counts with excess zeros. |
| Insurance Analytics | Identify groups with different claim frequencies and zero-count patterns. |
| Ecological Monitoring | Group sites by species counts while modeling additional sources of zero observations. |
| Count Data Imputation | Predict missing count features using cluster-specific expected values. |

Each application requires validation of the zero-inflation mechanism, conditional-independence assumptions, and predictive performance.

## Installation

The notebook records a **Python 3.11.7** kernel. It does not provide pinned dependency versions.

Install the required libraries and notebook interface:

```bash
python -m pip install torch matplotlib seaborn tqdm jupyter ipywidgets
```

The notebook also uses Python's standard-library `pickle` module.

Place the following supporting files in the notebook's working directory:

| File | Purpose |
|---|---|
| `data.pkl` | Training data, including `X_ND`. |
| `hyperparams.pkl` | Hyperparameters: `a0`, `b0`, `e0`, `f0`, and `alpha_K`. |
| `test_data.pkl` | Observed and missing test entries: `Y_MD_obs` and `Y_MD_miss`. |
| `hw3q0.jpeg` | Graphical-model illustration displayed near the beginning. |

These assets are referenced externally and are not embedded as reproducible input files in the notebook. The illustration cell can be skipped if its source image is unavailable.

Launch the notebook:

```bash
jupyter notebook "hw3 (3).ipynb"
```

Run the cells in order after making the supporting files available.

## Limitations and Future Work

- Correct the matrix-completion E-step so that missing entries contribute no likelihood terms.
- Reproduce the saved results from a clean notebook execution.
- Refresh responsibilities at the final parameter values before downstream analysis.
- Set affinity-matrix diagonal entries to one when interpreting the matrix as pairwise co-clustering probabilities; the current $RR^\top$ implementation gives diagonal entries $\sum_k r_{ik}^2$.
- Add model selection for the number of clusters, which is currently specified through `alpha_K`.
- Evaluate clustering against known synthetic labels and compare predictions with additional baselines.
- Assess sensitivity to priors and initialization.
- Improve numerical handling near parameter boundaries.
- Reduce memory use: latent expectations require $O(NKD)$ storage, and the full affinity matrix requires $O(N^2)$ storage.
- Explore negative-binomial components for additional within-cluster overdispersion.
- Extend parameter inference to quantify uncertainty beyond MAP estimates.

## Technologies

Python · PyTorch · Mixture Models · Zero-Inflated Count Models · Bayesian Modeling · Expectation Maximization · MAP Estimation · Probabilistic Clustering · Matrix Completion

## Acknowledgments

This project implements solutions to **Homework 3: Mixture Models and EM** from Aaron Schein's **STAT 34800: Modern Methods of Applied Statistics**, University of Chicago, Spring 2025.

The assignment provides the model specification, instructional material, initialization routine, EM driver, and selected helper functions.

Original course materials: [STAT 34800 — Spring 2025](https://github.com/aschein/stat_348_2025).

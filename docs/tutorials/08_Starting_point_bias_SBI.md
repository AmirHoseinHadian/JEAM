# Likelihood-free estimation with JEAM and BayesFlow | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/AmirHoseinHadian/JEAM/blob/main/docs/notebooks/08_Starting_point_bias_SBI.ipynb)
[View the notebook on GitHub](https://github.com/AmirHoseinHadian/JEAM/blob/main/docs/notebooks/08_Starting_point_bias_SBI.ipynb)

This tutorial demonstrates how to use BayesFlow besides JEAM to estimate the models for which analytical likelihood is not available. 

In this example, we estimate the **Projected Spherical Diffusion Model (PSDM)** in which the starting point is free, and it can be any interior point of the semicircular space. Therefore, we estimate the starting-point angle ($\theta_{z}$) and magnitude ($\|z\|$), in addition to other parameters, including the decision threshold ($a$), non-decision time ($t_0$), drift magnitude ($\|\mu\|$), and drift angle ($\theta_{\mu}$).

!["Projected Spherical Diffusion Model with starting point bias."](../imgs/PSDM_starting_bias.png "Projected Spherical Diffusion Model with starting point bias.")

For this purpose, we first **simulate trials using JEAM**. Then, **BayesFlow learns to estimate parameters from those simulations.** Once the network is trained, it can be used to estimate a new participant's posterior without fitting the network again.

We use [JEAM](https://github.com/AmirHoseinHadian/JEAM), [BayesFlow 2.1.1](https://bayesflow.org/v2.1.1/api/bayesflow.workflows.BasicWorkflow.html) and the JAX backend for Keras. Restart the kernel if you already imported Keras with another backend.


```python
import importlib.util
import subprocess
import sys

packages = ["bayesflow==2.1.1", "jax[cpu]==0.12.2", "numba"]
if importlib.util.find_spec("jeam") is None:
    packages.append("git+https://github.com/AmirHoseinHadian/JEAM.git@main")

_ = subprocess.check_call([sys.executable, "-m", "pip", "install", "--quiet", *packages])
```

## 1. Import required packages


```python
import os
os.environ["KERAS_BACKEND"] = "jax"
import bayesflow as bf # To learn the posterior estimates of the parameters
import keras
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.special import ndtr, ndtri 
from numba import njit
from jeam.Models import ProjectedSphericalDiffusionModel as PSDM # To simulate data from the model

print(f"BayesFlow {bf.__version__} | Keras backend = {keras.backend.backend()}")
```

    INFO:jax._src.xla_bridge:Unable to initialize backend 'tpu': INTERNAL: Failed to open libtpu.so: dlopen(libtpu.so, 0x0001): tried: 'libtpu.so' (no such file), '/System/Volumes/Preboot/Cryptexes/OSlibtpu.so' (no such file), '/Users/khamir/mambaforge/envs/bayesflow/bin/../lib/libtpu.so' (no such file), '/usr/lib/libtpu.so' (no such file, not in dyld cache), 'libtpu.so' (no such file)
    INFO:jax._src.xla_bridge:Unable to initialize backend 'proxy': The 'proxy' backend requires the address of an IFRT Proxy server. Set it via the JAX_BACKEND_TARGET environment variable or the jax_backend_target config option, e.g. JAX_BACKEND_TARGET=grpc://localhost:29000.
    INFO:bayesflow:Using backend 'jax'


    BayesFlow 2.1.1 | Keras backend = jax


## 2. Define the model and priors

To simulate data, we first need to define the model and priors over the model parameters. We assume a fixed threshold PSDM with unit diffusion coefficient ($\sigma=1$) and six independent uniform priors. To estimate the distance of the starting point from the origin, we estimate the normalized distance relative to the decision threshold. Thus, the relative starting magnitude ($r_z$) is the ratio of the distance from the origin to the decision threshold (i.e., $r_z = \frac{\|z\|}{a}$). In other words, the starting point is a fraction $r_z$ of the decision threshold $a$, so its distance from the center is $\|z\| = a \times r_z$. Setting $r_z<1$ keeps the starting point inside the boundary. 

Both the drift angle $\theta_\mu$ and the starting angle $\theta_z$ are measured in radians. Indeed, they can point in different directions.

**Note:** The ranges below are illustrative. Choose priors that cover the intended task before training. A network trained on these simulations can only estimate parameters within these bounds.


```python
model = PSDM(threshold_dynamic="fixed")
n_trials = 300

names = ["a", "t0", "norm_mu", "theta_mu", "r_z", "theta_z"]
low  = np.array([0.5, 0.1, 0.8, 0.15,         0.05, 0.0]) # lower bounds of the parameters' priors
high = np.array([5.0, 1.0, 5.0, np.pi - 0.15, 0.80, np.pi]) # upper bounds of the parameters' priors

pd.DataFrame({
    "Parameter": ["Threshold", "Non-decision time (s)", "Drift magnitude",
                  "Drift angle (rad)", "Relative starting magnitude", "Starting angle (rad)"],
    "Lower": low, "Upper": high,
}, index=names).round(3)
```

|          | Parameter                   |   Lower |   Upper |
|:---------|:----------------------------|--------:|--------:|
| a        | Threshold                   |    0.5  |   5     |
| t0       | Non-decision time (s)       |    0.1  |   1     |
| norm_mu  | Drift magnitude             |    0.8  |   5     |
| theta_mu | Drift angle (rad)           |    0.15 |   2.992 |
| r_z      | Relative starting magnitude |    0.05 |   0.8   |
| theta_z  | Starting angle (rad)        |    0    |   3.142 |

## 3. Writing simulator using JEAM

JEAM provides flexible simulators for evidence accumulation models of judgments. The function `simulate(params)` takes the model's parameters and then uses `model.simulate` to generate response time and response angle for the given number of trials. Also, the function `vector(length, angle)` converts the drift and starting point into Cartesian vectors. and response angle.


```python
def vector(length, angle):
    return length * np.array([np.cos(angle), np.sin(angle)])

def simulate(params):
    a, t0, v, theta_v, r_z, theta_z = params
    df = model.simulate(
        drift_vec=vector(v, theta_v), ndt=t0, threshold=a,
        starting_point=vector(a * r_z, theta_z), n_sample=n_trials, 
        dt=0.001, # set dt to a bigger value (e.g., 0.01) to speed up the simulation
    )
    return df[["rt", "response"]].to_numpy()

@njit
def seed_jeam(seed):
    np.random.seed(seed)

seed_jeam(2027) # set the seed for model simulation
```

## 4. Generate training, test, and validation datasets

To generate training, test, and validation datasets, first draw sample parameters from the prior distributions and then use the generated trials with the sampled parameters for each dataset. Training teaches the network the relationship between parameters and data (using only the training dataset). The validation dataset is used to select the best training epoch. Also, the test dataset remains separate until the recovery check.

**Note:** Usually, simulation is the *longest* step. Each row of the parameter matrix corresponds to one complete dataset of paired trials.


```python
rng = np.random.default_rng(2027)

def make_data(n):
    params = rng.uniform(low, high, size=(n, len(names)))
    trials = np.stack([simulate(p) for p in params])
    return params, trials

train_params, train_trials = make_data(6400)
val_params, val_trials = make_data(512)
test_params, test_trials = make_data(512)

print("Training parameters", train_params.shape)
print("Training trials", train_trials.shape)  # datasets, trials, RT and angle
```

    Training parameters (6400, 6)
    Training trials (6400, 300, 2)


## 5. Summarize the trials

To keep training practical on a CPU, we use 20 summaries per participant. The fastest RT and five quantiles of each variable describe the two distributions. We also sort the **paired trials** by RT and compute the mean and standard deviation of response angles in each of four equally sized groups. We also compute the mean of the cosine of the response angle.

These last nine features help distinguish starting bias from drift. For example, the quickest decisions may be closer to the starting direction than slower decisions. BayesFlow learns an approximate posterior conditional on these summaries. Some information in the full trial data may be lost.

**Note:** BayesFlow can also learn summary statistics using [summary networks](https://bayesflow.org/v2.1.1/api/bayesflow.networks.summary.html#module-bayesflow.networks.summary). However, it adds computational cost to the learning process and makes the training of the network slower.


```python
def summarize(trials):
    rt, response = trials[..., 0], trials[..., 1]
    q = [0.05, 0.25, 0.50, 0.75, 0.95]
    # Sort responses by their paired RT and split into four equal groups.
    ordered = np.take_along_axis(response, rt.argsort(axis=1), axis=1)
    groups = ordered.reshape(len(rt), 4, -1)
    return np.column_stack([
        rt.min(axis=1), np.quantile(rt, q, axis=1).T,
        np.quantile(response, q, axis=1).T, np.cos(response).mean(axis=1),
        groups.mean(axis=2), groups.std(axis=2),
    ]).astype("float32")
```

### Make datasets for the training procedure:

Attach the parameter values and trial summaries together to create the training and validation datasets.


```python
train = {'target': train_params, "stats": summarize(train_trials)}
validation = {'target': val_params, "stats": summarize(val_trials)} 
```

## 6. Train BayesFlow

`BasicWorkflow` uses a conditional normalizing flow network to learn the distribution of the six parameters (`target`) given the trial summaries (`stats`). We use `fit_offline` because JEAM already generated all the data. The training loss measures the flow's fit to simulated parameter values. It requires no decision-model likelihood. In this example, we used a `CouplingFlow` network to learn the posterior distribution of the parameters. This network consists of 6 invertible coupling blocks (`depth=6`), each containing two fully connected layers with 64 neurons in each layer. Also, to prevent overfitting, we set `dropout` to 5%. 

Training stops after six epochs without improvement in validation loss, or after 40 epochs. Keras restores the weights with the lowest validation loss.


```python
keras.utils.set_random_seed(2027)

workflow = bf.BasicWorkflow(
    inference_network=bf.networks.CouplingFlow(
        depth=6, subnet_kwargs={"widths": (64, 64), "dropout": 0.05}
    ),
    inference_variables=["target"],
    inference_conditions=["stats"],
    standardize="all",
)

history = workflow.fit_offline(
    train, validation_data=validation, epochs=150, batch_size=128, verbose=0,
    callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=6,
                                             restore_best_weights=True)],
)

print("Best validation epoch", np.argmin(history.history["val_loss"]) + 1)
```

    INFO:bayesflow:Fitting on dataset instance of OfflineDataset.
    INFO:bayesflow:Building on a test batch.
    INFO:bayesflow:Training completed in 19.47 seconds.


    Best validation epoch 111


### Training and validation loss:

Checking the training and validation loss helps to determine whether the network overfits the training data.


```python
epochs = np.arange(1, len(history.history["loss"]) + 1)
fig, ax = plt.subplots(figsize=(6, 2.8), layout="constrained")
ax.plot(epochs, history.history["loss"], color="#00766C", label="Training")
ax.plot(epochs, history.history["val_loss"], color="#C45B25", label="Validation")
ax.set(xlabel="Epoch", ylabel="Loss")
ax.spines[["right", "top"]].set_visible(False)
ax.legend(frameon=False)

plt.show()
```
    
![png](../imgs/_outputs/psdm_bias_loss.png)
    

## 7. Estimate an example participant

To employ the trained network for inferring the parameters of a participant in the experiment, it is now just enough to pass the observed data to the network and sample from the posteriors of the parameters. The `estimate` function does this job and returns the posterior samples of the parameters.

Supply RTs in seconds and response angles in radians on the semicircle. For a linear response scale with known limits, map the limits to 0 and $\pi$ before using this code. If the trial count, priors, or model change, regenerate the training data and retrain.


```python
def estimate(trials, n_draws=500):
    trials = np.asarray(trials, dtype=float)
    if trials.ndim != 3 or trials.shape[1:] != (n_trials, 2):
        raise ValueError(f"Expected (participants, {n_trials}, 2) with RT and angle.")
    if not np.isfinite(trials).all() or np.any(trials[..., 0] <= low[1]):
        raise ValueError("Check for missing values and RTs below the prior support.")
    if np.any((trials[..., 1] < 0) | (trials[..., 1] > np.pi)):
        raise ValueError("Response angles must lie between 0 and pi radians.")
    draws = workflow.sample(conditions={"stats": summarize(trials)},
                            num_samples=n_draws, seed=2028)["target"]
    return draws
```


```python
truth = np.array([1.6, 0.30, 2.5, np.pi / 3, 0.45, 2.0])
observed = simulate(truth) # Generate synthetic data from a sample parameter set

sample = estimate(observed[None], n_draws=2000)[0] # estimate the posteriors 
lower, upper = np.quantile(sample, [0.05, 0.95], axis=0) # summerize the posteriors
pd.DataFrame({"True": truth, "Posterior mean": sample.mean(axis=0),
              "5%": lower, "95%": upper}, index=names).round(3)
```

    INFO:bayesflow:Sampling completed in 1.83 seconds.


|          |   True |   Posterior mean |    5% |   95% |
|:---------|-------:|-----------------:|------:|------:|
| a        |  1.6   |            1.636 | 1.489 | 1.795 |
| t0       |  0.3   |            0.275 | 0.232 | 0.312 |
| norm_mu  |  2.5   |            2.931 | 2.379 | 3.484 |
| theta_mu |  1.047 |            1.026 | 0.891 | 1.151 |
| r_z      |  0.45  |            0.402 | 0.309 | 0.49  |
| theta_z  |  2     |            2.217 | 1.953 | 2.556 |

## 8. Check recovery on test dataset

We use the same trained network on 512 new parameter sets to check parameter recovery. Each dot in the next figure represents a sampled parameter set. Perfect recovery would place every point on the diagonal.

Mean absolute error (MAE) is in the parameter's own units. Coverage is the fraction of known values inside the corresponding 90% interval. A well-calibrated estimator should have coverage near 90% across datasets drawn from the prior. High correlation alone cannot establish calibration.


```python
samples = estimate(test_trials, n_draws=500)
predicted = samples.mean(axis=1)
lower, upper = np.quantile(samples, [0.05, 0.95], axis=1)
covered = (lower <= test_params) & (test_params <= upper)

recovery = pd.DataFrame({
    "Correlation": [np.corrcoef(x, y)[0, 1] for x, y in zip(test_params.T, predicted.T)],
    "MAE": np.abs(predicted - test_params).mean(axis=0),
    "90% coverage": covered.mean(axis=0),
}, index=names)
recovery.round(3)
```

    INFO:bayesflow:Sampling completed in 2.59 seconds.

|          |   Correlation |   MAE |   90% coverage |
|:---------|--------------:|------:|---------------:|
| a        |         0.989 | 0.135 |          0.941 |
| t0       |         0.974 | 0.039 |          0.951 |
| norm_mu  |         0.966 | 0.243 |          0.918 |
| theta_mu |         0.987 | 0.082 |          0.926 |
| r_z      |         0.953 | 0.049 |          0.928 |
| theta_z  |         0.945 | 0.173 |          0.941 |


```python
labels = ["Threshold", "Non-decision time (s)", "Drift magnitude",
          "Drift angle (rad)", "Relative starting magnitude", "Starting angle (rad)"]
fig, axes = plt.subplots(2, 3, figsize=(9, 5.9), layout="constrained")
for i, ax in enumerate(axes.flat):
    limits = [low[i], high[i]]
    ax.plot(limits, limits, "--", lw=1.3, color="#364963")
    ax.scatter(test_params[:, i], predicted[:, i], s=12, alpha=0.52,
               color="#00766C", edgecolors="none")
    ax.set(title=labels[i])
    ax.spines[["right", "top"]].set_visible(False)
fig.supxlabel("Generating value", fontsize=11)
fig.supylabel("Posterior mean", fontsize=11)

plt.show()


```


    
![png](../imgs/_outputs/psdm_bias_recovery.png)
    


### When is the starting angle hard to estimate?

Overall, when the starting point is very close to the origin (i.e., $\|z\|\approx 0$ or $r_z \approx 0$), changing the starting angle barely moves the starting point. Therefore, it is harder to estimate the starting angle when the starting magnitude is small. 
We can check whether the average angular error is larger when the relative starting magnitude is small. 


```python
angle_error = np.degrees(np.abs(predicted[:, 5] - test_params[:, 5]))
for label, mask in [("Near center", test_params[:, 4] < 0.30),
                    ("Near boundary", test_params[:, 4] >= 0.55)]:
    print(f"{label} (n = {mask.sum()}), mean absolute error = {angle_error[mask].mean():.1f}°")
```

    Near center (n = 182), mean absolute error = 19.1°
    Near boundary (n = 169), mean absolute error = 2.8°



---

## References

Radev, S. T., Mertens, U. K., Voss, A., Ardizzone, L., & Köthe, U. (2020). BayesFlow: Learning complex stochastic models with invertible neural networks. IEEE transactions on neural networks and learning systems, 33(4), 1452-1466. [https://doi.org/10.1109/TNNLS.2020.3042395](https://doi.org/10.1109/TNNLS.2020.3042395)

Radev, S. T., Schmitt, M., Schumacher, L., Elsemüller, L., Pratz, V., Schälte, Y., ... & Bürkner, P. C. (2023). BayesFlow: Amortized Bayesian Workflows With Neural Networks. Journal of Open Source Software, 8(89), 5702, [https://doi.org/10.21105/joss.05702](https://doi.org/10.21105/joss.05702)

Kühmichel, L., Huang, J. M., Pratz, V., Arruda, J., Olischläger, H., Habermann, D., ... & Radev, S. T. (2026). BayesFlow 2: Multi-Backend Amortized Bayesian Inference in Python. arXiv preprint arXiv:2602.07098. [https://doi.org/10.48550/arXiv.2602.07098](https://doi.org/10.48550/arXiv.2602.07098)


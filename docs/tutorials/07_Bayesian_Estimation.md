# (hierarchical) Bayesian estimation with JEAM and PyMC | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/AmirHoseinHadian/JEAM/blob/main/docs/notebooks/07_Bayesian_Estimation.ipynb)
[View the notebook on GitHub](https://github.com/AmirHoseinHadian/JEAM/blob/main/docs/notebooks/07_Bayesian_Estimation.ipynb)

This tutorial demonstrates how to use PyMC samplers to estimate parameters of continuous diffusion models using a Bayesian method. 

In this example, we use the **projected spherical diffusion model (PSDM)** and estimate its parameters in two settings:

- **A) Single subject-level:** In this part, we estimate four parameters of the PSDM for one participant using 400 trials.
- **B) Hierarchical-level:** In this part, we consider a group of ten participants and estimate the PSDM parameters for each participant using a hierarchical Bayesian estimation method. We simulate ten participants, each performing 250 trials. 

To run this example, you need [`PyMC 6.5.1`](https://www.pymc.io/) and [`ArviZ 1.4.0`](https://python.arviz.org/en/stable/) besides JEAM. If you update an imported package, restart the kernel before continuing.


```python
import importlib.util
import subprocess
import sys

requirements = ["pymc==6.5.1", "arviz==1.4.0", "matplotlib>=3.7"]
if importlib.util.find_spec("jeam") is None:
    requirements.append("git+https://github.com/AmirHoseinHadian/JEAM.git@main")

_ = subprocess.check_call([sys.executable, "-m", "pip", "install", "--quiet", *requirements])
```

## Part A) Bayesian estimation for a single participant

### A.1. Import required packages


```python
from functools import lru_cache

import arviz as az
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pymc as pm
import pytensor.tensor as pt
from numba import njit
from pytensor.compile.ops import wrap_py

from jeam.Models.Spherical import ProjectedSphericalDiffusionModel as PSDM

print(f"PyMC {pm.__version__} | ArviZ {az.__version__}")
```

    PyMC 6.5.1 | ArviZ 1.4.0


### A.2. Create a projected spherical diffusion model

We use a fixed-threshold PSDM and set the diffusion scale to $\sigma=1$ to identify the other parameters' scales. In total, we estimate a single threshold, non-decision time, drift magnitude, and a drift angle for the subject.


```python
model = PSDM(threshold_dynamic="fixed")

names = ["threshold", "ndt", "drift_magnitude", "drift_angle"]
labels = ["Decision threshold", "Non-decision time (s)", "Drift magnitude", "Drift angle (rad)"]
summary_options = dict(ci_prob=0.95, ci_kind="hdi", round_to=6)
```

### A.3. Simulate continuous-response decision data

We express the two drift components using magnitude $\|\mu\|$ and angle $\theta_\mu$:

$$
\boldsymbol{\mu}=\|\mu\| \times [\cos(\theta_\mu),\,\sin(\theta_\mu)],\qquad \|\mu\|>0,\quad 0<\theta_\mu<\pi.
$$

The same function converts parameters into a drift vector for both simulation and estimation.

Our simulated participant completes 400 trials and has a threshold of 1.5, a non-decision time of 0.25 s, a drift magnitude of 2.5 and a drift angle of $\pi/3$ radians ($60^\circ$).


```python
@njit
def drift_vector(magnitude, angle):
    return magnitude * np.array([np.cos(angle), np.sin(angle)])

@njit
def seed_simulator(seed):
    np.random.seed(seed)


def simulate_trials(threshold, ndt, drift_magnitude, drift_angle, n_sample):
    return model.simulate(
        drift_vec=drift_vector(drift_magnitude, drift_angle),
        ndt=ndt, threshold=threshold, n_sample=n_sample,
    )


# Simulation of response time and response angle for a single subject
truth = dict(threshold=1.5, ndt=0.25, drift_magnitude=2.5, drift_angle=np.pi / 3)
seed_simulator(2026)
sim_data = simulate_trials(**truth, n_sample=400)
sim_data.head()
```

|    |    rt |   response |
|---:|------:|-----------:|
|  0 | 0.47  |   1.25142  |
|  1 | 0.562 |   1.26154  |
|  2 | 0.481 |   0.977042 |
|  3 | 0.634 |   1.75262  |
|  4 | 0.521 |   0.842785 |


Each row is one trial. `rt` is the response time in seconds, and `response` is the angle in radians on the semicircle.

### A.4. Visualize the simulated data


```python
def observations(data):
    rt = data["rt"].to_numpy(dtype="float64")
    theta = data["response"].to_numpy(dtype="float64")
    return rt, theta


rt, theta = observations(sim_data)
axis_labels = ["Response time (s)", "Response angle (rad)"]

fig, axes = plt.subplots(1, 2, figsize=(9, 3.3), layout="constrained")
for ax, values, label in zip(axes, [rt, theta], axis_labels):
    ax.hist(values, bins=20, density=True, color="#197C80", edgecolor="white")
    ax.set(xlabel=label, ylabel="Density")
    ax.spines[["top", "right"]].set_visible(False)
axes[1].set_xlim(0, np.pi)

plt.show()
```

![png](../imgs/_outputs/bayes_sim_data.png)


### A.5. Define the joint log-likelihood

JEAM provides the log density per trial through `model.joint_lpdf`. PyMC needs the **sum** of log densities, with the original sign. Thus, we sum the log densities JEAM estimates and return the total. `log_likelihood` computes the sum for one participant. Its inputs are the RTs, the observed angles, and a vector of four parameters in the order given by `names`.

PyMC cannot directly work with the `log_likelihood` function. PyTensor’s `wrap_py` makes it available to PyMC by predefining the type of inputs and output of the `log_likelihood`. We use `subject_log_likelihood` later for the sampling process.  


```python
def log_likelihood(rt, theta, params):
    threshold, ndt, magnitude, angle = params
    drift = drift_vector(magnitude, angle)
    logp = model.joint_lpdf(rt, theta, drift, ndt, threshold)
    return np.asarray(logp.sum(), dtype="float64")

subject_log_likelihood  = wrap_py(
    itypes=[pt.dvector, pt.dvector, pt.dvector], otypes=[pt.dscalar]
)(log_likelihood)
```

### A.6. Estimate the parameters using PyMC

We put normal priors on four unconstrained variables. The softplus function $\log(1+e^x)$ makes the threshold, non-decision time, and drift magnitude positive. For the drift angle we use the sigmoidal function $\pi/(1+e^{-x})$, which maps the real line to $(0,\pi)$. We use these transformations in both parts of this example.

`pm.Data` holds the paired observations. `pm.Deterministic` records the transformed parameters, and `pm.Potential` adds JEAM’s joint log-likelihood to the model. We initialize non-decision time below the fastest RT so that the sampler starts at a feasible point.


```python
def transform(raw):
    positive = pm.math.softplus(raw[..., :3])
    angle = np.pi * pm.math.sigmoid(raw[..., 3:])
    return pt.concatenate([positive, angle], axis=-1)


with pm.Model() as bayes_model:
    rt_obs = pm.Data("rt_obs", rt)
    theta_obs = pm.Data("theta_obs", theta)

    # Unconstrained priors
    raw = pm.Normal(
        "raw", mu=[1, 0, 1, 0], sigma=[3, 1, 3, 3],
        initval=[1, np.log(np.expm1(0.8 * rt.min())), 1, 0],
    )

    # Transformation on samples
    params = transform(raw)
    for k, name in enumerate(names):
        pm.Deterministic(name, params[k])

    pm.Potential("joint_logp", subject_log_likelihood(rt_obs, theta_obs, params))
```

The wrapped likelihood does not provide gradients, so we use **[`DEMetropolisZ`](https://www.pymc.io/projects/docs/en/v5.5.0/api/generated/pymc.DEMetropolisZ.html)**. Each of the four chains discards 10,000 tuning iterations (warm-up samples) and retains 10,000 draws. We run the chains sequentially on one core.


```python
with bayes_model:
    idata = pm.sample(
        draws=5000, tune=5000, chains=4, cores=1,
        step=pm.DEMetropolisZ(),
        random_seed=2027, progressbar=False,
    )
```


### A.7. Inspect the recovered parameters and chains convergence

Compare the generating values with the posterior means and 95% highest density intervals (HDIs). Check that the chains overlap, that $\widehat R$ is lower than 1.01, and that the effective sample sizes are adequate before interpreting the estimates.


```python
summary = az.summary(idata, var_names=names, **summary_options)
summary.insert(0, "true", pd.Series(truth))
summary[["true", "mean", "sd", "hdi95_lb", "hdi95_ub", "ess_bulk", "ess_tail", "r_hat"]].round(3)
```

|                 |   true |   mean |    sd |   hdi95_lb |   hdi95_ub |   ess_bulk |   ess_tail |   r_hat |
|:----------------|-------:|-------:|------:|-----------:|-----------:|-----------:|-----------:|--------:|
| threshold       |  1.5   |  1.614 | 0.073 |      1.475 |      1.756 |    1370.73 |    2466.59 |   1.003 |
| ndt             |  0.25  |  0.24  | 0.016 |      0.207 |      0.271 |    1368.18 |    1489.88 |   1.004 |
| drift_magnitude |  2.5   |  2.593 | 0.13  |      2.334 |      2.836 |    1345.45 |    1885.11 |   1.003 |
| drift_angle     |  1.047 |  1.062 | 0.031 |      1.003 |      1.121 |    1520.44 |    2485.13 |   1.001 |


```python
angle = summary.loc["drift_angle"]
mean, lower, upper = np.degrees(angle[["mean", "hdi95_lb", "hdi95_ub"]])
print(f"Drift angle = {mean:.2f}° (95% HDI {lower:.2f}° to {upper:.2f}°)")
print(f"Simulated angle = {np.degrees(truth['drift_angle']):.2f}°")
```

    Drift angle = 60.85° (95% HDI 57.46° to 64.25°)
    Simulated angle = 60.00°


In addition to examining $\widehat R$, visually inspecting the trace plots allows us to further assess the convergence and mixing of the MCMC chains.


```python
plots = az.plot_trace_dist(
    idata, var_names=names,
    backend="matplotlib", figure_kwargs={"figsize": (10, 8)}
)

for name, label in zip(names, labels):
    density = plots.get_target(name, {"column": "dist"})
    trace = plots.get_target(name, {"column": "trace"})
    density.axvline(truth[name], color="#B04520", linestyle="--", linewidth=1.6)
    density.set_xlabel(label)
    trace.set_ylabel(label)

plt.tight_layout()

plt.show()
```


    
![png](../imgs/_outputs/chanins_bayes.png)
    


The left panels show the posterior distributions of the estimated parameters, with dashed vertical lines indicating their true generating values. The right panels display the sampling traces for each MCMC chain, allowing us to visually assess convergence and mixing across chains.

### A.8. Posterior prediction

We draw 50 samples from the posterior distributions of the parameters and, for each of these draws, simulate a new set of 400 trials for the same participant. We again use JEAM's `simulate` method for this posterior predictive check.

Each thin curve shows the cumulative distribution of one replicated dataset. The dark curve shows the data we fitted. A systematic gap would indicate a part of the distribution that the model has trouble reproducing.


```python
# Select the four parameters from the posterior group of the DataTree.
posterior = idata.posterior.dataset[names]
draws = posterior.to_dataframe()[names].sample(n=50, random_state=2026)
seed_simulator(2027)
replicates = [simulate_trials(**row, n_sample=len(rt)) for row in draws.to_dict("records")]

fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), layout="constrained")
fraction = np.arange(1, len(rt) + 1) / len(rt)
for ax, column, label in zip(axes, ["rt", "response"], axis_labels):
    for rep in replicates:
        ax.step(np.sort(rep[column]), fraction, where="post", color="#159C99", alpha=0.15)
    ax.step(np.sort(sim_data[column]), fraction, where="post", color="#172D49", lw=2, label="Observed")
    ax.plot([], [], color="#159C99", label="Posterior simulations")
    ax.set(xlabel=label, ylabel="Cumulative probability", ylim=(0, 1.02))
    ax.spines[["top", "right"]].set_visible(False)
axes[0].legend(frameon=False, loc="lower right")
axes[1].set_xlim(0, np.pi)

plt.show()
```

![png](../imgs/_outputs/ind_postpred_bayes.png)
    


The fitted model follows the main features of both distributions in this run. The observed curves generally fall within the spread of the replicated curves.

These curves compare the two marginal distributions. To check their association, compare RTs across response-angle bins.

## Part B. Hierarchical Bayesian estimation for multiple participants

To estimate multiple participants simultaneously, hierarchical Bayesian estimation can be used to utilize information from the rest of the group to estimate each participant.

In this part, we simulate data from 10 participants (each performing 250 trials) and then estimate the group and individual parameters. 


### B.1. Simulate participants from a shared population

We draw four independent latent parameters for each participant $i$. For parameter $k$, the population has mean $\mu_k$ and standard deviation $\sigma_k$ on the latent scale.

$$
z_{ik} \sim \mathcal{N}(\mu_k,\sigma_k^2).
$$

We apply `transform` to all participants and use `.eval()` to obtain numerical values for simulation.


```python
n_subjects, n_trials = 10, 250
rng = np.random.default_rng(2026)
seed_simulator(2026)

# group level mean and standard deviations
true_mu = np.array([1.25, -1.3, 2.4, -0.65])
true_sd = np.array([0.32, 0.35, 0.55, 0.50])

# unconstrained samples, each representing a single participant
raw_values = rng.normal(true_mu, true_sd, size=(n_subjects, len(names)))

# transformed parameters
participant_truth = pd.DataFrame(
    transform(raw_values).eval(), columns=names, index=range(1, n_subjects + 1)
)

# simulate data for all participants
group_data = pd.concat([
    simulate_trials(**row, n_sample=n_trials).assign(subject=sid)
    for sid, row in participant_truth.iterrows()
], ignore_index=True)

participant_truth.round(3)
```

|    |   threshold |   ndt |   drift_magnitude |   drift_angle |
|---:|------------:|------:|------------------:|--------------:|
|  1 |       1.31  | 0.26  |             1.586 |         1.608 |
|  2 |       1.664 | 0.22  |             2.331 |         1.187 |
|  3 |       1.436 | 0.225 |             2.855 |         1.266 |
|  4 |       1.486 | 0.235 |             2.568 |         0.872 |
|  5 |       1.403 | 0.285 |             2.421 |         0.653 |
|  6 |       1.385 | 0.295 |             2.37  |         1.026 |
|  7 |       1.665 | 0.416 |             2.134 |         1.59  |
|  8 |       1.21  | 0.254 |             1.916 |         1.591 |
|  9 |       1.715 | 0.341 |             2.051 |         1.331 |
| 10 |       1.375 | 0.209 |             2.745 |         1.405 |



```python
# summary of the simulated data

by_subject = group_data.groupby("subject", sort=False)
subjects = by_subject.size().index.to_numpy()
group_rt, group_theta = zip(*(observations(data) for _, data in by_subject))

by_subject.agg(
    trials=("rt", "size"), fastest_rt=("rt", "min"),
    median_rt=("rt", "median"), mean_angle=("response", "mean"),
).round(3)
```

|   subject |   trials |   fastest_rt |   median_rt |   mean_angle |
|----------:|---------:|-------------:|------------:|-------------:|
|         1 |      250 |        0.369 |       0.65  |        1.615 |
|         2 |      250 |        0.379 |       0.722 |        1.279 |
|         3 |      250 |        0.33  |       0.557 |        1.259 |
|         4 |      250 |        0.321 |       0.653 |        1.063 |
|         5 |      250 |        0.376 |       0.633 |        0.882 |
|         6 |      250 |        0.416 |       0.694 |        1.153 |
|         7 |      250 |        0.604 |       0.919 |        1.607 |
|         8 |      250 |        0.336 |       0.568 |        1.656 |
|         9 |      250 |        0.474 |       0.867 |        1.37  |
|        10 |      250 |        0.34  |       0.541 |        1.471 |

### B.2. Hierarchical log-likelihood

Each row of the parameter matrix belongs to one participant. We use `log_likelihood` from Part A to evaluate that row against the matching trials, then sum across participants.

The sampler often changes just one row at a time. The cache lets us reuse the other participants’ log-likelihoods and accelerates the estimation process.


```python
@lru_cache(maxsize=128)
def cached_logp(i, params):
    return log_likelihood(group_rt[i], group_theta[i], params)


@wrap_py(itypes=[pt.dmatrix], otypes=[pt.dscalar])
def group_log_likelihood(params):
    total = sum(cached_logp(i, tuple(row)) for i, row in enumerate(params))
    return np.asarray(total, dtype="float64")
```

### B.3. Estimating the hierarchical model

We put a normal prior on each population mean (`mu`) and a log-normal prior with median 0.4 on each population standard deviation (`sd`). Smaller values of `sd` imply stronger pooling.

- `group_mean` contains the transformed population means. 
- `individual` contains one row of transformed parameters per participant.

The likelihood uses only the observed trials and the proposed parameters. We reserve the generating values for assessing recovery.


```python
coords = {"subject": subjects, "parameter": names}
with pm.Model(coords=coords) as hierarchical:
    mu = pm.Normal("mu", mu=[1, -1.5, 2, 0], sigma=[0.7, 0.7, 1, 1], dims="parameter")
    sd = pm.LogNormal("sd", mu=np.log(0.4), sigma=0.6, dims="parameter")
    pm.Deterministic("group_mean", transform(mu), dims="parameter")

    person = [
        pm.Normal(f"raw_{sid}", mu=mu, sigma=sd, dims="parameter")
        for sid in subjects
    ]
    individual = pm.Deterministic(
        "individual", transform(pt.stack(person)), dims=("subject", "parameter")
    )
    pm.Potential("joint_logp", group_log_likelihood(individual))
```

#### Sample with DEMetropolisZ

To update the posterior distributions, we first update four group means together, then four group standard deviations, then the parameters of each participant. All these blocks belong to **one joint posterior**. 

We run four chains, each with 5,000 tuning iterations and 10,000 retained draws. As in Part A, the chains run sequentially. PyTensor may report that it calls the NumPy wrapper in object mode.


```python
with hierarchical:
    steps = [
        pm.DEMetropolisZ(vars=[block], S=np.ones(4), lamb=2.38 / np.sqrt(8), scaling=0.03) 
        for block in [mu, sd, *person]
    ]
    idata_hier = pm.sample(
        step=steps, chains=4, cores=1, tune=5000, draws=10000,
        random_seed=2027, progressbar=False,
    )
```

### B.4. Inspect the recovered parameters

First, check $\widehat R$ and the effective sample sizes across the full posterior. The table compares the generating population means and latent standard deviations with their posterior means and 95% highest density intervals (HDIs). With only ten participants, the population standard deviations can be uncertain even when individual estimates are precise.

In the table, the rows labeled `sd[...]` estimate how much participants differ in the given parameter. The column labeled `sd` gives posterior uncertainty about the estimate in each row.


```python
diagnostics = az.summary(idata_hier, **summary_options)
print(f"Max R-hat = {diagnostics.r_hat.max():.3f}")
print(f"Min bulk ESS = {diagnostics.ess_bulk.min():.0f} | Min tail ESS = {diagnostics.ess_tail.min():.0f}")

group_rows = [f"{var}[{name}]" for var in ["group_mean", "sd"] for name in names]
group = diagnostics.loc[group_rows].copy()
group.insert(0, "true", np.r_[transform(true_mu).eval(), true_sd])
group[["true", "mean", "sd", "hdi95_lb", "hdi95_ub", "ess_bulk", "r_hat"]].round(3)
```

    Max R-hat = 1.006
    Min bulk ESS = 1337 | Min tail ESS = 2166

|                             |   true |   mean |    sd |   hdi95_lb |   hdi95_ub |   ess_bulk |   r_hat |
|:----------------------------|-------:|-------:|------:|-----------:|-----------:|-----------:|--------:|
| group_mean[threshold]       |  1.502 |  1.477 | 0.064 |      1.343 |      1.599 |    1655.57 |   1.003 |
| group_mean[ndt]             |  0.241 |  0.267 | 0.024 |      0.221 |      0.318 |    2136.64 |   1.001 |
| group_mean[drift_magnitude] |  2.487 |  2.283 | 0.138 |      2.017 |      2.557 |    1774.9  |   1.002 |
| group_mean[drift_angle]     |  1.078 |  1.24  | 0.135 |      0.986 |      1.518 |    2243.3  |   1.001 |
| sd[threshold]               |  0.32  |  0.231 | 0.07  |      0.12  |      0.376 |    1336.96 |   1.004 |
| sd[ndt]                     |  0.35  |  0.316 | 0.085 |      0.179 |      0.488 |    1981.18 |   1.002 |
| sd[drift_magnitude]         |  0.55  |  0.431 | 0.122 |      0.229 |      0.679 |    1496.48 |   1.002 |
| sd[drift_angle]             |  0.5   |  0.56  | 0.141 |      0.321 |      0.839 |    1447.77 |   1.006 |


#### Participant estimates

Each row below shows one participant. The figure compares posterior means and 95% HDIs with the known generating values. The dashed line in each panel marks the posterior mean of the population median. Participants with less informative data generally show more pooling.


```python
post = idata_hier.posterior["individual"].transpose("chain", "draw", "subject", "parameter")
post.mean(("chain", "draw")).to_pandas().round(3)
```

|   subject |   threshold |   ndt |   drift_magnitude |   drift_angle |
|----------:|------------:|------:|------------------:|--------------:|
|         1 |       1.381 | 0.245 |             1.806 |         1.618 |
|         2 |       1.697 | 0.221 |             2.293 |         1.216 |
|         3 |       1.399 | 0.226 |             2.672 |         1.186 |
|         4 |       1.479 | 0.234 |             2.244 |         0.894 |
|         5 |       1.367 | 0.272 |             2.19  |         0.527 |
|         6 |       1.517 | 0.292 |             2.525 |         1.051 |
|         7 |       1.579 | 0.451 |             1.974 |         1.612 |
|         8 |       1.286 | 0.244 |             2.338 |         1.677 |
|         9 |       1.657 | 0.346 |             2.007 |         1.313 |
|        10 |       1.417 | 0.219 |             2.881 |         1.45  |


```python
fig, axes = plt.subplots(1, 4, figsize=(11, 4), sharey=True, layout="constrained")
y = np.arange(len(subjects))
for ax, name, label in zip(axes, names, ["Threshold", *labels[1:]]):
    rows = diagnostics.loc[[f"individual[{sid}, {name}]" for sid in subjects]]
    ax.axvline(group.loc[f"group_mean[{name}]", "mean"], color="0.4", ls="--", lw=1.1)
    ax.hlines(y, rows.hdi95_lb, rows.hdi95_ub, color="#83C4C1", lw=3)
    ax.scatter(rows["mean"], y, color="#00716D", label="Posterior mean", zorder=3)
    ax.scatter(participant_truth.loc[subjects, name], y, color="#BA4B21", marker="x", label="True value", zorder=4)
    ax.set(title=label, yticks=y, yticklabels=subjects)
    ax.spines[["top", "right"]].set_visible(False)
    ax.locator_params(axis="x", nbins=4)
axes[0].set_ylabel("Participant")
axes[0].invert_yaxis()
fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=2, frameon=False)

plt.show()
```
    
![png](../imgs/_outputs/hier_estimates.png)
    

### B.5. Check the fitted model against the observations

We select 50 joint posterior draws. For each draw, we use JEAM to simulate the original number of trials for every participant. Keeping all participants in the same draw preserves the dependence induced by the shared population parameters. We compare each participant’s median RT and mean response angle with the distribution of those statistics across replicated datasets. This checks predictions for the participants we fitted.


```python
seed_simulator(2027)
group_draws = post.stack(sample=("chain", "draw")).transpose("sample", "subject", "parameter")
chosen = np.random.default_rng(2027).choice(len(group_draws), 50, replace=False)
pred = np.empty((len(chosen), len(subjects), 2))
for k, draw in enumerate(group_draws.values[chosen]):
    for i, params_i in enumerate(draw):
        rep = simulate_trials(*params_i, n_sample=len(group_rt[i]))
        pred[k, i] = rep.rt.median(), rep.response.mean()

observed = np.array([(np.median(t), x.mean()) for t, x in zip(group_rt, group_theta)])
lo, mid, hi = np.quantile(pred, [0.05, 0.5, 0.95], axis=0)
fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), layout="constrained")
for j, ax in enumerate(axes):
    ax.vlines(subjects, lo[:, j], hi[:, j], color="#83C4C1", lw=4, zorder=1, label="90% predictive interval")
    ax.scatter(subjects, mid[:, j], s=42, zorder=2, color="#00716D", label="Predictive median")
    ax.scatter(subjects, observed[:, j], color="#BA4B21", marker="x", s=50, zorder=3, label="Observed")
    ax.set(xlabel="Participant", xticks=subjects, ylabel=["Median RT (s)", "Mean angle (rad)"][j])
    ax.spines[["top", "right"]].set_visible(False)
fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=3, frameon=False)

plt.show()
```
    
![png](../imgs/_outputs/hier_preds.png)
    

In the saved run, every participant’s observed median RT and mean angle fall within their respective 90% predictive intervals. This check covers two summaries. It leaves open how well the model predicts the tails of the RT distribution or the association between RT and response angle.

## Notes


For further reading, [PyMC’s example of a NumPy likelihood](https://www.pymc.io/projects/examples/en/latest/howto/blackbox_external_likelihood_numpy.html) explains how to connect an external likelihood to PyTensor.

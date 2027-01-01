# Custom Mapping Function: Drift Angle Modulation Using Utility Theory | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/AmirHoseinHadian/JEAM/blob/main/docs/notebooks/04_Custom_Mapping_Function.ipynb)
[View the notebook on GitHub](https://github.com/AmirHoseinHadian/JEAM/blob/main/docs/notebooks/04_Custom_Mapping_Function.ipynb)

This tutorial demonstrates how to define a **custom mapping function** that maps **trial-wise stimuli** to **trial-wise model parameters**.  
The example uses a pricing paradigm in which, on each trial, a participant evaluates a lottery that pays an outcome `x` with probability `p` (otherwise $0$) and reports a **willingness-to-pay (WTP)** on a bounded scale from $\$ 0$ to $\$ 20$.

To model this scenario, we use a **Projected Spherical Diffusion Model (PSDM)** and combine it with a simple **utility function** so that the **drift direction** (angle) varies by trial as a function of the subjective utility of the presented lottery.


```python
import importlib.util
import subprocess
import sys

if importlib.util.find_spec("jeam") is None:
    subprocess.check_call(
        [sys.executable, 
         "-m", 
         "pip", 
         "install", 
         "--quiet", 
         "git+https://github.com/AmirHoseinHadian/JEAM.git@main"]
    )
```

## 1. Import required packages


```python
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

from scipy.optimize import differential_evolution

from jeam.Models.Spherical import ProjectedSphericalDiffusionModel as PSDM
```

## 2. Create a projected spherical diffusion model

This model is useful for **bounded response scales**, which often are employed in the estimation or valuation tasks. 


```python
model = PSDM(threshold_dynamic='fixed')
```

## 3. Generate trial-wise lotteries

In each trial, a lottery with probability of winning $p \in [0.1, 0.9]$ and outcome $x \in [10, 20]$ is presented.


```python
n_sample = 500
probability = np.random.uniform(0.1, 0.9, n_sample)
outcome = np.random.uniform(10, 20, n_sample)
```

## 4. Define the custom mapping and simulate data

### Mapping probability and outcome to drift angle

We map utility to a drift angle $\theta_{\mu}$ over the response range:

$$
\theta_{\mu} = p \times \big(\frac{x}{\text{max response range}}\big)^{\alpha} \times \pi
= p \times \big(\frac{x}{20}\big)^{\alpha} \times \pi,
$$

where $\alpha$ is a utility power parameter. This mapping function is introduced by [Kvam & Busemeyer (2020)](https://doi.org/10.1037/rev0000215)


```python
fig, axes = plt.subplots(1, 3, figsize=(10, 4), sharey=True, layout="constrained")
fig.get_layout_engine().set(wspace=0.13)

x = np.linspace(0, 20, 1000)
styles = [
    (0.3, "#172D49", "-"),
    (0.5, "#159C99", "--"),
    (0.7, "#BA4B21", "-."),
]

for ax, alpha in zip(axes, [0.5, 1.0, 1.5]):
    for p, color, line in styles:
        theta_mu = p * (x / 20)**alpha * np.pi
        ax.plot(x, theta_mu, color=color, linestyle=line, lw=2, label=rf"$p = {p}$")

    ax.set_title(rf"Utility power $\alpha = {alpha:.1f}$", fontsize=11, pad=9)
    ax.set(xlabel=r"Outcome ($x$)", xticks=[0, 5, 10, 15, 20], xlim=(0, 20))
    ax.spines[["top", "right"]].set_visible(False)

axes[0].set(ylabel=r"Drift angle $\theta_\mu$ (rad)", ylim=(0, 2.3))
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False,
           fontsize=10, handlelength=3)

plt.show()
```


![png](../imgs/_outputs/drift_mapping_function.png)
    


### Drift vector (trial-wise)

Given a drift magnitude $\|\mu\|$, the trial-wise drift vectors are:

$$
\mu = \|\mu\| \times [\cos(\theta_{\mu}),\ \sin(\theta_{\mu})].
$$

### Simulate


```python
# Ground-truth parameters
threshold = 3.0
utility_power = 0.5
drift_magnitude = 2.0
ndt = 0.25
max_response_range = 20.0

# Custom mapping: probability and outcome -> drift angle
drift_angles = probability * (outcome / max_response_range)**utility_power * np.pi

# Trial-wise drift vectors
drift_vectors = drift_magnitude * np.c_[np.cos(drift_angles), 
                                        np.sin(drift_angles)]

# Simulate responses and RTs
sim_data = model.simulate(
    drift_vectors,
    ndt,
    threshold=threshold,
    n_sample=n_sample,
)

sim_data.head()
```

|    |    rt |   response |
|---:|------:|-----------:|
|  0 | 1.206 |   2.08265  |
|  1 | 2.938 |   1.76111  |
|  2 | 1.611 |   0.876574 |
|  3 | 1.018 |   1.89183  |
|  4 | 1.127 |   0.764662 |


The simulated dataset contains:
- `rt`: response times
- `response`: model responses on the model scale (radians). 

**Note:** For WTP on $[0, 20]$, you can convert via:  $\text{WTP} = \text{response}/\pi \times 20$.

## 5. Visualize simulated data


```python
fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")

# Convert the simulated response angle to willingness to pay on the original scale.
wtp = sim_data["response"] / np.pi * max_response_range
for ax, values, label in zip(
    axes, [sim_data["rt"], wtp], ["Response time (s)", "Willingness to pay"]
):
    ax.hist(values, bins="auto", density=True, color="#197C80",
            edgecolor="white", linewidth=0.9)
    ax.set(xlabel=label, ylabel="Density")
    ax.spines[["top", "right"]].set_visible(False)

axes[1].set(xlim=(0, max_response_range), xticks=np.linspace(0, max_response_range, 5))

plt.show()
```


    
![png](../imgs/_outputs/sim_data_mapping.png)
    


## 6. Define the likelihood function

To estimate parameters, we define a negative log-likelihood.  
Critically, the **custom mapping** (probabilities and outcomes → drift angles → drift vectors) is recomputed inside the likelihood function.


```python
def negative_log_likelihood(params, rt, theta, probability, outcome, model):
    threshold = params[0]
    ndt = params[1]
    drift_magnitude = params[2]
    utility_power = params[3]

    # Custom mapping: probability and outcome -> drift angle (bounded scale [0, 20])
    drift_angles = probability * (outcome / 20.0)**utility_power * np.pi

    # Trial-wise drift vectors
    drift_vectors = drift_magnitude * np.c_[np.cos(drift_angles), 
                                            np.sin(drift_angles)]

    # Joint log-likelihood over RT and response
    logpdf = model.joint_lpdf(rt, theta, drift_vectors, ndt, threshold)
    return -np.sum(logpdf)
```

## 7. Estimate parameters using differential evolution


```python
bounds = [
    (0.05, 5.0),  # threshold
    (0.0, 2.0),   # non-decision time
    (0.0, 5.0),   # drift magnitude
    (0.0, 1.0),   # utility power
]

param_names = ["threshold", "ndt", "drift_magnitude", "utility_power"]

result = differential_evolution(
    negative_log_likelihood,
    bounds=bounds,
    args=(
        sim_data["rt"].values,
        sim_data["response"].values,
        probability,
        outcome,
        model,
    ),
)
```

## 8. Inspect recovered parameters


```python
for name, value in zip(param_names, result.x):
    print(f"{name}: {value:.3f}")
```

    threshold: 2.878
    ndt: 0.319
    drift_magnitude: 1.972
    utility_power: 0.475


If the model is identifiable for this configuration and the optimizer converges well, the recovered parameters should be close to the simulation values used above.


## Notes

- Custom mapping functions enable flexible model specification for stimulus dependent modulation of the models parameters.
- You can replace the utility model with any other mapping function, e.g. prospect theory, reference dependence, or regression-style mappings.
- The same pattern extends naturally to other JEAM models and other parameters of the models.
- A parameter recovery study based on the task design and mapping function is required to ensure that the parameters are identifiable.

## Reference

- Kvam, P. D., & Busemeyer, J. R. (2020). A distributional and dynamic theory of pricing and preference. *Psychological Review*, 127(6), 1053–1078. [https://doi.org/10.1037/rev0000215](https://doi.org/10.1037/rev0000215)

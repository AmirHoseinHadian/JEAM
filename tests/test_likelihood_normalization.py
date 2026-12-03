"""Integrate JEAM's public joint densities over RT and the response space."""

import numpy as np
import pytest
from numpy.polynomial.legendre import leggauss

from jeam.Models import (
    CircularDiffusionModel,
    HyperSphericalDiffusionModel,
    ProjectedHyperSphericalDiffusionModel,
    ProjectedSphericalDiffusionModel,
    SphericalDiffusionModel,
)


def gauss_interval(lower, upper, order):
    nodes, weights = leggauss(order)
    half_width = (upper - lower) / 2
    return lower + half_width * (nodes + 1), half_width * weights


def response_grid(polar_powers, has_azimuth, order=10):
    """Each polar coordinate has measure sin(theta)**power dtheta on [0, pi]."""
    axes = []
    for power in polar_powers:
        angle, weights = gauss_interval(0, np.pi, order)
        axes.append((angle, weights * np.sin(angle)**power))
    if has_azimuth:
        # Periodic midpoint rule on the full circle, with no repeated endpoint.
        width = 2 * np.pi / order
        angle = -np.pi + width * (np.arange(order) + 0.5)
        axes.append((angle, np.full(order, width)))

    nodes, weights = zip(*axes)
    angles = np.stack(np.meshgrid(*nodes, indexing="ij"), axis=-1)
    angles = angles.reshape(-1, len(axes))
    weights = np.prod(np.meshgrid(*weights, indexing="ij"), axis=0).ravel()
    if len(axes) == 1:
        angles = angles[:, 0]
    return angles, weights


T_MAX = 20.0  # seconds of observed RT, including nondecision time


def response_time_grid(ndt, order=12):
    """Quadrature over [0, T_MAX], with shorter panels around nondecision time."""
    breaks = ndt + np.array([0, 0.05, 0.15, 0.2, 0.3, 0.6, 1, 2, 4, 8, 16])
    edges = np.r_[0.0, breaks[(breaks > 0) & (breaks < T_MAX)], T_MAX]
    panels = [gauss_interval(lo, hi, order) for lo, hi in zip(edges, edges[1:])]

    nodes, weights = zip(*panels)
    return np.concatenate(nodes), np.concatenate(weights)


# Integrate over stopping directions. The circle and projected semicircle
# have arc element dtheta. The sphere and projected hemisphere have area
# element sin(theta1) dtheta1 dtheta2. S^3 has the additional polar angle
# and area element sin(theta1)^2 sin(theta2) dtheta1 dtheta2 dtheta3.
@pytest.mark.parametrize(
    "model_class, drift, polar_powers, has_azimuth",
    [
        (CircularDiffusionModel, (0.7, 0.4), (), True),
        (SphericalDiffusionModel, (0.7, -0.3, 0.4), (1,), True),
        (HyperSphericalDiffusionModel, (0.7, -0.3, 0.4, 0.5), (2, 1), True),
        (ProjectedSphericalDiffusionModel, (0.7, 0.4), (0,), False),
        (ProjectedHyperSphericalDiffusionModel, (0.7, -0.3, 0.4), (1, 0), False),
    ],
    ids=["circular", "spherical", "hyperspherical", "projected-spherical",
         "projected-hyperspherical"],
)
@pytest.mark.parametrize(
    "dynamics, drift_scale, s_v, s_t",
    [
        pytest.param("fixed", 0, 0, 0, id="fixed-zero-drift"),
        pytest.param("fixed", 1, 0, 0, id="fixed-drift"),
        pytest.param("fixed", 1, 0.35, 0, id="fixed-variable-drift"),
        pytest.param("fixed", 1, 0, 0.15, id="fixed-variable-ndt"),
        pytest.param("linear", 1, 0, 0, id="collapsing"),
    ],
)
def test_joint_likelihood_integrates_to_one(
    model_class, drift, polar_powers, has_azimuth, dynamics, drift_scale, s_v, s_t
):
    threshold, ndt = 1.0, 0.25
    decay = 0.5 if dynamics == "linear" else 0.0
    times, time_weights = response_time_grid(ndt)
    angles, angle_weights = response_grid(polar_powers, has_azimuth)
    rt = np.repeat(times, len(angles))
    theta = np.concatenate([angles] * len(times))

    log_density = model_class(threshold_dynamic=dynamics).joint_lpdf(
        rt, theta, drift_vec=drift_scale * np.asarray(drift),
        ndt=ndt, threshold=threshold, decay=decay, s_v=s_v, s_t=s_t,
        approximation_step=0.0025,
    )
    density = np.exp(log_density).reshape(len(times), len(angles))
    assert np.all(np.isfinite(density))
    rt_density = density @ angle_weights
    mass = time_weights @ rt_density

    print(f"Integrated mass over RT [0, {T_MAX:g}] s = {mass:.8f}")
    assert mass == pytest.approx(1.0, abs=0.002, rel=0)

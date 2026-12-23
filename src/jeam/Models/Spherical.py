import numpy as np
import pandas as pd
from scipy.special import i0e, roots_legendre

from ..utility.helpers import trapz_1d
from ..utility.simulators import simulate_SDM_trial, simulate_custom_threshold_SDM_trial
from ..utility.simulators import simulate_PSDM_trial, simulate_custom_threshold_PSDM_trial
from ..utility.fpts import sdm_short_t_fpt_z, sdm_long_t_fpt_z, ie_fpt_linear, ie_fpt_exponential, ie_fpt_hyperbolic, ie_fpt_custom


class SphericalDiffusionModel:
    '''
    Spherical Diffusion Model
    '''
    def __init__(self, threshold_dynamic='fixed'):
        '''
        Parameters
        ----------
        threshold_dynamic : str, optional
            The type of threshold collapse ('fixed', 'linear', 'exponential', 'hyperbolic', or 'custom'), default is 'fixed'
        '''
        self.name = 'Spherical Diffusion Model'

        if threshold_dynamic in ['fixed', 'linear', 'exponential', 'hyperbolic', 'custom']:
            self.threshold_dynamic = threshold_dynamic
        else:
            raise ValueError("\'threshold_dynamic\' must be one of \'fixed\', \'linear\', \'exponential\', \'hyperbolic\', or \'custom\'. However, got \'{}\'".format(threshold_dynamic))

    def simulate(self, drift_vec, ndt, threshold=1, decay=0, threshold_function=None, starting_point=np.zeros(3), s_v=0, s_t=0, sigma=1, dt=0.001, n_sample=1):
        '''
        Simulate data from the Spherical Diffusion Model

        Parameters
        ----------
        drift_vec : array-like, shape (3,) or (n_samples, 3)
            Drift vector; a three-dimensional array
        ndt : float or array-like with the shape of (n_samples,)
            Non-decision time; a positive floating number
        threshold : float or array-like with the shape of (n_samples,)
            Decision threshold; a positive floating number (default is 1)
        decay : float or array-like with the shape of (n_samples,)
            Decay rate of the collapsing boundary (default is 0)
        threshold_function : callable, if threshold_dynamic is 'custom'
            A function that takes time t and returns the threshold at time t
        starting_point : array-like, shape (3,) or (n_samples, 3), optional
            The starting point for the evidence accumulation process. Default is [0, 0, 0].
        s_v : float, optional
            The standard deviation of drift variability (default is 0)
        s_t : float, optional
            The standard deviation of non-decision time variability (default is 0)
        sigma : float, optional
            The diffusion coefficient (default is 1)
        dt : float, optional
            Time step for the simulation (default is 0.001)
        n_sample : int, optional
            Number of samples to simulate (default is 1)

        Returns
        -------
        pd.DataFrame
            A DataFrame containing simulated response times and choice angles
        '''
        RT = np.empty((n_sample,))
        Choice = np.empty((n_sample, 2))

        if drift_vec.ndim == 1:
            drift_vec = drift_vec * np.ones((n_sample, 3))
        elif drift_vec.shape[0] != n_sample:
            raise ValueError("Number of rows in drift_vec must be equal to n_sample")
        
        if isinstance(ndt, (float, np.floating)) or isinstance(ndt, (int, np.integer)):
            ndt = np.full((n_sample,), ndt)
        elif len(ndt) != n_sample:
            raise ValueError("Length of ndt must be equal to n_sample")
        
        if isinstance(threshold, (float, np.floating)) or isinstance(threshold, (int, np.integer)):
            threshold = np.full((n_sample,), threshold)
        elif len(threshold) != n_sample:
            raise ValueError("Length of threshold must be equal to n_sample")
        
        if isinstance(decay, (float, np.floating)) or isinstance(decay, (int, np.integer)):
            decay = np.full((n_sample,), decay)
        elif len(decay) != n_sample:
            raise ValueError("Length of decay must be equal to n_sample")

        if starting_point.ndim == 1:
            starting_point = starting_point * np.ones((n_sample, 3))
        elif starting_point.shape[0] != n_sample:
            raise ValueError("Number of rows in starting_point must be equal to n_sample")
        
        if threshold_function is None and self.threshold_dynamic == 'custom':
            raise ValueError("threshold_function must be provided when threshold_dynamic is 'custom'")
        
        if threshold_function is not None and self.threshold_dynamic != 'custom':
            raise ValueError("threshold_function should be None when threshold_dynamic is not 'custom'")
        
        if s_v < 0:
            raise ValueError("s_v must be non-negative")
        if s_t < 0:
            raise ValueError("s_t must be non-negative")

        if self.threshold_dynamic != 'custom':
            for n in range(n_sample):
                RT[n], Choice[n, :] = simulate_SDM_trial(threshold[n], drift_vec[n, :].astype(np.float64), ndt[n], 
                                                         threshold_dynamic=self.threshold_dynamic, 
                                                         decay=decay[n], starting_point=starting_point[n, :], s_v=s_v, s_t=s_t, sigma=sigma, dt=dt)
        else:
            for n in range(n_sample):
                RT[n], Choice[n, :] = simulate_custom_threshold_SDM_trial(threshold_function,
                                                                          drift_vec[n, :].astype(np.float64), ndt[n], 
                                                                          starting_point=starting_point[n, :],
                                                                          s_v=s_v, s_t=s_t, sigma=sigma, dt=dt)
        
        return pd.DataFrame(np.c_[RT, Choice], columns=['rt', 'response1', 'response2'])

    def joint_lpdf(self, rt, theta, drift_vec, ndt, threshold, decay=0,
                   threshold_function=None, dt_threshold_function=None,
                   s_v=0, s_t=0, sigma=1, approximation_step=0.01):
        """Joint log density of RT and spherical direction for a centered start.

        Parameters
        ----------
        rt : array-like, shape (n,)
            Observed response times.
        theta : array-like, shape (n, 2)
            Polar angle alpha in [0, pi] and azimuth beta in [-pi, pi].
        drift_vec : array-like, shape (3,) or (n, 3)
            Cartesian mean drift. The polar axis is the first coordinate.
        ndt : float or array-like, shape (n,)
            Lower bound of the non-decision time.
        threshold, decay : float
            Initial radius and decay rate for built-in boundaries.
        threshold_function, dt_threshold_function : callable, optional
            Radius and its time derivative, required for a custom boundary.
        s_v : float
            Standard deviation of independent Gaussian drift variability in
            each of the three coordinates.
        s_t : float
            Width of the uniform non-decision time interval [ndt, ndt + s_t].
        sigma : float
            Diffusion coefficient per coordinate.
        approximation_step : float
            Grid spacing for moving-boundary first-passage densities.

        Returns
        -------
        ndarray, shape (n,)
            Log density with respect to drt sin(alpha) dalpha dbeta.
            As in CDM, the final density is floored at 1e-14 for fitting.
        """
        rt = np.asarray(rt, dtype=float)
        theta = np.asarray(theta, dtype=float)
        drift_vec = np.asarray(drift_vec, dtype=float)
        ndt = np.asarray(ndt, dtype=float)
        if rt.ndim != 1 or theta.shape != (rt.size, 2):
            raise ValueError("rt and theta must have shapes (n,) and (n, 2)")
        if ndt.ndim and ndt.shape != rt.shape:
            raise ValueError("ndt must be scalar or have shape (n,)")
        if drift_vec.shape == (3,):
            drift_vec = np.broadcast_to(drift_vec, (rt.size, 3))
        if drift_vec.shape != (rt.size, 3):
            raise ValueError("drift_vec must have shape (3,) or (n, 3)")
        if s_t < 0 or s_v < 0:
            raise ValueError("s_t and s_v must be non-negative")
        if sigma <= 0 or approximation_step <= 0:
            raise ValueError("sigma and approximation_step must be positive")

        dynamics = self.threshold_dynamic
        if dynamics == "custom":
            if not callable(threshold_function) or not callable(dt_threshold_function):
                raise ValueError("Custom boundaries require both radius and derivative")
        elif threshold <= 0:
            raise ValueError("threshold must be positive")
        elif decay == 0:
            dynamics = "fixed"

        # Intersect the possible decision times with the lifetime of the bound.
        elapsed = rt - ndt
        end = elapsed
        # The density is per unit surface area and is defined at the poles.
        # The azimuth is periodic, so equivalent angles give the same value.
        valid = (elapsed > 0) & (theta[:, 0] >= 0) & (theta[:, 0] <= np.pi)
        if dynamics == "linear" and decay > 0:
            end = np.minimum(elapsed, threshold / decay)
            if s_t == 0:
                valid &= elapsed < threshold / decay
        if s_t > 0:
            width = np.minimum(elapsed, s_t) - (elapsed - end)
            valid &= width > 0

        log_floor = np.log(1e-14)
        result = np.full(rt.shape, log_floor)
        if not np.any(valid):
            return result

        end = end[valid]
        sigma2 = sigma**2
        sv2 = s_v**2
        # Solve the squared-radius integral equation once for all trials and
        # NDT nodes. Its output is already a normalized time density.
        if dynamics != "fixed":
            options = dict(q=3 * sigma2, z=1e-6, sigma=2 * sigma2,
                           dt=approximation_step, T_max=end.max())
            if dynamics == "custom":
                def squared_radius(t):
                    return max(threshold_function(t), 0.0)**2

                def derivative(t):
                    return 2 * threshold_function(t) * dt_threshold_function(t)

                fpt_grid, grid = ie_fpt_custom(squared_radius, derivative, **options)
            else:
                solver = {"linear": ie_fpt_linear, "exponential": ie_fpt_exponential,
                          "hyperbolic": ie_fpt_hyperbolic}[dynamics]
                fpt_grid, grid = solver(threshold, decay, **options)

        # The SDM simulator uses the first axis as the polar axis. The
        # sin(alpha) Jacobian belongs to the integration measure.
        alpha, beta = theta[valid].T
        mu0, mu1, mu2 = drift_vec[valid].T
        mu_dot_direction = (mu0 * np.cos(alpha) + np.sin(alpha)
                            * (mu1 * np.cos(beta) + mu2 * np.sin(beta)))
        mu_squared = mu0**2 + mu1**2 + mu2**2
        log_area = np.log(4 * np.pi)

        def decision_lpdf(t):
            """Evaluate the spherical density before adding non-decision time."""
            if dynamics == "fixed":
                a = threshold
                scale = sigma2 / a**2
                scaled = t * scale
                # At short times use the 3-D image expansion to avoid
                # cancellation in the alternating Bessel series. For s <= 0.1,
                # the next image contributes less than 5e-17 in relative terms.
                early = scaled <= 0.1
                log_fpt = np.empty_like(t)
                s = scaled[early]
                log_fpt[early] = (np.log(scale) + 0.5 * np.log(2 / np.pi)
                                  + np.log1p(-s) - 2.5 * np.log(s) - 0.5 / s)
                if np.any(~early):
                    long = sdm_long_t_fpt_z(t[~early], a, sigma=sigma)
                    # Only the fixed-radius 3-D series needs this correction.
                    with np.errstate(divide="ignore"):
                        log_fpt[~early] = np.log(long / np.sqrt(np.pi / 2))
            else:
                if dynamics == "linear":
                    a = threshold - decay * t
                elif dynamics == "exponential":
                    a = threshold * np.exp(-decay * t)
                elif dynamics == "hyperbolic":
                    a = threshold / (1 + decay * t)
                else:
                    a = np.fromiter(map(threshold_function, t), float, count=t.size)
                fpt = np.where(a > 0, np.interp(t, grid, fpt_grid), 0.0)

                with np.errstate(divide="ignore"):
                    log_fpt = np.log(np.maximum(fpt, 0.0))

            # Integrate the Gaussian drift analytically. The same expression
            # holds at s_v = 0 and keeps the uniform direction factor 1/(4*pi).
            variance = sigma2 + sv2 * t
            exponent = (a * mu_dot_direction - 0.5 * t * mu_squared
                        + 0.5 * sv2 * a**2 / sigma2) / variance
            return (log_fpt - log_area + exponent
                    - 1.5 * np.log1p(sv2 * t / sigma2))

        if s_t == 0:
            log_density = decision_lpdf(end)
        else:
            # As in CDM, integrate over feasible offsets but keep the density
            # 1/s_t. Accumulate one node at a time to limit peak memory.
            width = width[valid]
            step = 0.02 * threshold**2 / sigma2 if dynamics == "fixed" else approximation_step
            order = max(24, int(np.ceil(2 * width.max() / step)))
            nodes, weights = roots_legendre(order)
            log_density = np.full(end.shape, -np.inf)
            for node, weight in zip(nodes, weights):
                t = end - width * ((node + 1) / 2)
                term = decision_lpdf(t) + np.log(weight / 2)
                log_density = np.logaddexp(log_density, term)
            log_density += np.log(width / s_t)

        result[valid] = np.maximum(log_density, log_floor)
        return result


class ProjectedSphericalDiffusionModel:
    '''
    Projected Spherical Diffusion Model
    '''
    def __init__(self, threshold_dynamic='fixed'):
        '''
        Parameters
        ----------
        threshold_dynamic : str, optional
            The type of threshold collapse ('fixed', 'linear', 'exponential', 'hyperbolic', or 'custom'), default is 'fixed'
        '''
        self.name = 'Projected Spherical Diffusion Model'
        
        if threshold_dynamic in ['fixed', 'linear', 'exponential', 'hyperbolic', 'custom']:
            self.threshold_dynamic = threshold_dynamic
        else:
            raise ValueError("\'threshold_dynamic\' must be one of \'fixed\', \'linear\', \'exponential\', \'hyperbolic\', or \'custom\'. However, got \'{}\'".format(threshold_dynamic))

    def simulate(self, drift_vec, ndt, threshold=1, decay=0, threshold_function=None, starting_point=np.zeros(2), s_v=0, s_t=0, sigma=1, dt=0.001, n_sample=1):
        '''
        Simulate response times and choices from the Projected Spherical Diffusion Model

        Parameters
        ----------
        drift_vec : array-like, shape (2,) or (n_samples, 2)
            The drift vector [drift_x, drift_y]. Note that drift_y must be non-negative, as it represents the projection onto the upper half-plane.
        ndt : float or array-like with the shape of (n_samples,)
            The non-decision time
        threshold : float or array-like with the shape of (n_samples,)
            The decision threshold (default is 1)
        decay : float or array-like with the shape of (n_samples,)
            The threshold decay rate (default is 0)
        threshold_function : callable, if threshold_dynamic is 'custom'
            A function that takes time t and returns the threshold at time t
        starting_point : array_like, shape (2,) or (n_samples, 2), optional
            The starting point for the evidence accumulation process. Default is [0, 0].
        s_v : float, optional
            The standard deviation of drift variability (default is 0)
        s_t : float, optional
            The standard deviation of non-decision time variability (default is 0)
        sigma : float, optional
            The diffusion coefficient (default is 1)
        dt : float, optional
            Time step for the simulation (default is 0.001)
        n_sample : int, optional
            Number of samples to simulate (default is 1)

        Returns
        -------
        pd.DataFrame
            A DataFrame containing simulated response times and choice angles
        '''    
        RT = np.empty((n_sample,))
        Choice = np.empty((n_sample,))

        if drift_vec.ndim == 1:
            drift_vec = drift_vec * np.ones((n_sample, 2))
        elif drift_vec.shape[0] != n_sample:
            raise ValueError("Number of rows in drift_vec must be equal to n_sample")
        
        if isinstance(ndt, (float, np.floating)) or isinstance(ndt, (int, np.integer)):
            ndt = np.full((n_sample,), ndt)
        elif len(ndt) != n_sample:
            raise ValueError("Length of ndt must be equal to n_sample")
        
        if isinstance(threshold, (float, np.floating)) or isinstance(threshold, (int, np.integer)):
            threshold = np.full((n_sample,), threshold)
        elif len(threshold) != n_sample:
            raise ValueError("Length of threshold must be equal to n_sample")
        
        if isinstance(decay, (float, np.floating)) or isinstance(decay, (int, np.integer)):
            decay = np.full((n_sample,), decay)
        elif len(decay) != n_sample:
            raise ValueError("Length of decay must be equal to n_sample")
        
        if threshold_function is None and self.threshold_dynamic == 'custom':
            raise ValueError("threshold_function must be provided when threshold_dynamic is 'custom'")
        
        if threshold_function is not None and self.threshold_dynamic != 'custom':
            raise ValueError("threshold_function should be None when threshold_dynamic is not 'custom'")

        if starting_point.ndim == 1:
            starting_point = starting_point * np.ones((n_sample, 2))
        elif starting_point.shape[0] != n_sample:
            raise ValueError("Number of rows in starting_point must be equal to n_sample")
        
        if s_v < 0:
            raise ValueError("s_v must be non-negative")
        if s_t < 0:
            raise ValueError("s_t must be non-negative")

        if self.threshold_dynamic != 'custom':
            for n in range(n_sample):
                RT[n], Choice[n] = simulate_PSDM_trial(threshold[n], drift_vec[n, :].astype(np.float64), ndt[n],
                                                       threshold_dynamic=self.threshold_dynamic,
                                                       decay=decay[n], starting_point=starting_point[n, :].astype(np.float64), 
                                                       s_v=s_v, s_t=s_t, sigma=sigma, dt=dt)
        else:
            for n in range(n_sample):
                RT[n], Choice[n] = simulate_custom_threshold_PSDM_trial(threshold_function,
                                                                        drift_vec[n, :].astype(np.float64), ndt[n], 
                                                                        starting_point=starting_point[n, :].astype(np.float64), s_v=s_v, s_t=s_t, sigma=sigma, dt=dt)

        return pd.DataFrame(np.c_[RT, Choice], columns=['rt', 'response'])
    
    def joint_lpdf(self, rt, theta, drift_vec, ndt, threshold, decay=0,
                   threshold_function=None, dt_threshold_function=None,
                   s_v=0, s_t=0, sigma=1, approximation_step=0.01):
        """Joint log density of RT and projected angle for a centered start.

        Parameters
        ----------
        rt : array-like, shape (n,)
            Observed response times.
        theta : array-like, shape (n,)
            Polar angle in [0, pi] on the projected semicircle.
        drift_vec : array-like, shape (2,) or (n, 2)
            Mean drift [mu_z, eta], with eta the transverse magnitude.
        ndt : float or array-like, shape (n,)
            Lower bound of the non-decision time.
        threshold, decay : float
            Initial radius and decay rate for built-in boundaries.
        threshold_function, dt_threshold_function : callable, optional
            Radius and its time derivative, required for a custom boundary.
        s_v : float
            Standard deviation of independent Gaussian drift variability in
            each of the three coordinates.
        s_t : float
            Width of the uniform non-decision time interval [ndt, ndt + s_t].
        sigma : float
            Diffusion coefficient per coordinate.
        approximation_step : float
            Grid spacing for moving-boundary first-passage densities.

        Returns
        -------
        ndarray, shape (n,)
            Log density with respect to drt dtheta. The projection already
            includes sin(theta), so integrate directly over the angle.
            As in CDM, the final density is floored at 1e-14 for fitting.
        """

        rt = np.asarray(rt, dtype=float)
        theta = np.asarray(theta, dtype=float)
        drift_vec = np.asarray(drift_vec, dtype=float)
        ndt = np.asarray(ndt, dtype=float)
        if rt.ndim != 1:
            raise ValueError("rt must have shape (n,)")
        
        if theta.shape != rt.shape:
            raise ValueError("theta must have shape (n,)")
        alpha = theta
        components = 2

        if ndt.ndim and ndt.shape != rt.shape:
            raise ValueError("ndt must be scalar or have shape (n,)")
        if drift_vec.shape == (components,):
            drift_vec = np.broadcast_to(drift_vec, (rt.size, components))
        if drift_vec.shape != (rt.size, components):
            raise ValueError(f"drift_vec must have shape ({components},) or (n, {components})")
        if s_t < 0 or s_v < 0:
            raise ValueError("s_t and s_v must be non-negative")
        if sigma <= 0 or approximation_step <= 0:
            raise ValueError("sigma and approximation_step must be positive")
    
        if self.threshold_dynamic == "custom":
            if not callable(threshold_function) or not callable(dt_threshold_function):
                raise ValueError("Custom boundaries require both radius and derivative")
        elif threshold <= 0:
            raise ValueError("threshold must be positive")
        # elif decay == 0:
        #     dynamics = "fixed"
    
        # Intersect the possible decision times with the lifetime of the bound.
        elapsed = rt - ndt
        end = elapsed
        # At the poles the projected angle density vanishes, while the
        # unprojected density per unit solid angle is still defined.
        valid = (elapsed > 0) & (alpha >= 0) & (alpha <= np.pi)
    
        valid &= (alpha > 0) & (alpha < np.pi)
        
        if self.threshold_dynamic == "linear" and decay > 0:
            end = np.minimum(elapsed, threshold / decay)
            if s_t == 0:
                valid &= elapsed < threshold / decay
        if s_t > 0:
            width = np.minimum(elapsed, s_t) - (elapsed - end)
            valid &= width > 0
    
        log_floor = np.log(1e-14)
        result = np.full(rt.shape, log_floor)
        if not np.any(valid):
            return result
    
        end = end[valid]
        sigma2 = sigma**2
        sv2 = s_v**2
        # Solve the squared-radius integral equation once for all trials and
        # NDT nodes. Its output is already a normalized time density.
        if self.threshold_dynamic != "fixed":
            options = dict(q=3 * sigma2, z=1e-6, sigma=2 * sigma2,
                            dt=approximation_step, T_max=end.max())
            if self.threshold_dynamic == "custom":
                def squared_radius(t):
                    return max(threshold_function(t), 0.0)**2
    
                def derivative(t):
                    return 2 * threshold_function(t) * dt_threshold_function(t)
    
                fpt_grid, grid = ie_fpt_custom(squared_radius, derivative, **options)
            else:
                solver = {"linear": ie_fpt_linear, "exponential": ie_fpt_exponential,
                            "hyperbolic": ie_fpt_hyperbolic}[self.threshold_dynamic]
                fpt_grid, grid = solver(threshold, decay, **options)
    
        alpha = alpha[valid]

        # Integrate out the azimuth. Its integral contributes 2*pi*I0,
        # leaving sin(alpha)/2 from the uniform surface density 1/(4*pi).
        mu_z, eta = drift_vec[valid].T
        mu_dot_direction = mu_z * np.cos(alpha)
        transverse = eta * np.sin(alpha)
        mu_squared = mu_z**2 + eta**2
        log_angular = np.log(0.5 * np.sin(alpha))
        
    
        def decision_lpdf(t):
            """Evaluate the spherical density before adding non-decision time."""
            if self.threshold_dynamic == "fixed":
                a = threshold
                scale = sigma2 / a**2
                scaled = t * scale
                # At short times use the 3-D image expansion to avoid
                # cancellation in the alternating Bessel series. For s <= 0.1,
                # the next image contributes less than 5e-17 in relative terms.
                early = scaled <= 0.1
                log_fpt = np.empty_like(t)
                s = scaled[early]
                log_fpt[early] = (np.log(scale) + 0.5 * np.log(2 / np.pi)
                                    + np.log1p(-s) - 2.5 * np.log(s) - 0.5 / s)
                if np.any(~early):
                    long = sdm_long_t_fpt_z(t[~early], a, sigma=sigma)
                    # Only the fixed-radius 3-D series needs this correction.
                    with np.errstate(divide="ignore"):
                        log_fpt[~early] = np.log(long / np.sqrt(np.pi / 2))
            else:
                if self.threshold_dynamic == "linear":
                    a = threshold - decay * t
                elif self.threshold_dynamic == "exponential":
                    a = threshold * np.exp(-decay * t)
                elif self.threshold_dynamic == "hyperbolic":
                    a = threshold / (1 + decay * t)
                else:
                    a = np.fromiter(map(threshold_function, t), float, count=t.size)
                fpt = np.where(a > 0, np.interp(t, grid, fpt_grid), 0.0)
    
                with np.errstate(divide="ignore"):
                    log_fpt = np.log(np.maximum(fpt, 0.0))
    
            # Integrate the Gaussian drift analytically. The same expression
            # holds at s_v = 0 without any division by s_v.
            variance = sigma2 + sv2 * t
            exponent = (a * mu_dot_direction - 0.5 * t * mu_squared
                        + 0.5 * sv2 * a**2 / sigma2) / variance
            logp = log_fpt + log_angular + exponent - 1.5 * np.log1p(sv2 * t / sigma2)

            # Evaluate I0 in log space, at each decision time before NDT averaging.
            argument = a * transverse / variance
            logp += np.log(i0e(argument)) + np.abs(argument)
            return logp
    
        if s_t == 0:
            log_density = decision_lpdf(end)
        else:
            # As in CDM, integrate over feasible offsets but keep the density
            # 1/s_t. Accumulate one node at a time to limit peak memory.
            width = width[valid]
            step = 0.02 * threshold**2 / sigma2 if self.threshold_dynamic == "fixed" else approximation_step
            order = max(24, int(np.ceil(2 * width.max() / step)))
            nodes, weights = roots_legendre(order)
            log_density = np.full(end.shape, -np.inf)
            for node, weight in zip(nodes, weights):
                t = end - width * ((node + 1) / 2)
                term = decision_lpdf(t) + np.log(weight / 2)
                log_density = np.logaddexp(log_density, term)
            log_density += np.log(width / s_t)
    
        result[valid] = np.maximum(log_density, log_floor)
        return result    
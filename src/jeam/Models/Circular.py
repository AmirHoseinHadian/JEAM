import numpy as np
import pandas as pd
from scipy.special import logsumexp, roots_legendre

from ..utility.simulators import simulate_CDM_trial, simulate_custom_threshold_CDM_trial
from ..utility.fpts import cdm_short_t_fpt_z, cdm_long_t_fpt_z, ie_fpt_linear, ie_fpt_exponential, ie_fpt_hyperbolic, ie_fpt_custom

class CircularDiffusionModel:
    '''
    Circular Diffusion Model
    '''

    def __init__(self, threshold_dynamic='fixed'):
        '''
        Parameters
        ----------
        threshold_dynamic : str, optional
            The type of threshold collapse ('fixed', 'linear', 'exponential', 'hyperbolic', or 'custom'), default is 'fixed'
        '''
        self.name = 'Circular Diffusion Model'

        if threshold_dynamic in ['fixed', 'linear', 'exponential', 'hyperbolic', 'custom']:
            self.threshold_dynamic = threshold_dynamic
        else:
            raise ValueError("\'threshold_dynamic\' must be one of \'fixed\', \'linear\', \'exponential\', \'hyperbolic\', or \'custom\'. However, got \'{}\'".format(threshold_dynamic))
        


    def simulate(self, drift_vec, ndt, threshold=1, decay=0, threshold_function=None, starting_point=np.zeros(2), s_v=0, s_t=0, sigma=1, dt=0.001, n_sample=1):
        '''
        Simulate data from the Circular Diffusion Model with collapsing boundaries

        Parameters
        ----------
        drift_vec : array-like, shape (2,) or (n_samples, 2)
            The drift vector [drift_x, drift_y]
        ndt : float or array-like with the shape of (n_samples,)
            The non-decision time
        threshold : float or array-like with the shape of (n_samples,)
            The initial decision threshold (default is 1)
        decay : float or array-like with the shape of (n_samples,)
            The decay rate of the threshold (default is 0)
        threshold_function : callable, if threshold_dynamic is 'custom'
            A function that takes time t and returns the threshold at time t
        starting_point : array-like, shape (2,) or (n_samples, 2)
            The starting point for the evidence accumulation process (default is [0, 0])
        s_v : float, optional
            The standard deviation of drift variability (default is 0)
        s_t : float, optional
            Width of the uniform non-decision time interval [ndt, ndt + s_t] (default is 0)
        sigma : float, optional
            The diffusion coefficient (default is 1)
        dt : float, optional
            The time step for simulation (default is 0.001)
        n_sample : int, optional
            The number of samples to simulate (default is 1)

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
                RT[n], Choice[n] = simulate_CDM_trial(threshold[n], drift_vec[n, :].astype(np.float64), ndt[n], 
                                                      threshold_dynamic=self.threshold_dynamic,
                                                      decay=decay[n], starting_point=starting_point[n, :], s_v=s_v, s_t=s_t, sigma=sigma, dt=dt)
        else:
            for n in range(n_sample):
                RT[n], Choice[n] = simulate_custom_threshold_CDM_trial(threshold_function,
                                                                       drift_vec[n, :].astype(np.float64), ndt[n],
                                                                       starting_point=starting_point[n, :], 
                                                                       s_v=s_v, s_t=s_t, sigma=sigma, dt=dt)
        
        return pd.DataFrame(np.c_[RT, Choice], columns=['rt', 'response'])


    def joint_lpdf(self, rt, theta, drift_vec, ndt, threshold, decay=0, threshold_function=None, dt_threshold_function=None, s_v=0, s_t=0, sigma=1, approximation_step=0.01):
        '''
        Compute the joint log-probability density function of response time and choice angle

        Parameters
        ----------
        rt : array-like
            Response times
        theta : array-like
            Choice angles in radians
        drift_vec : array-like, shape (2,) or (n_samples, 2)
            The drift vector [drift_x, drift_y]
        ndt : float or array-like, shape (n_samples,)
            The non-decision time
        threshold : float
            The initial decision threshold
        decay : float
            The decay rate of the threshold (default is 0)
        threshold_function : callable, if threshold_dynamic is 'custom'
            A function that takes time t and returns the threshold at time t
        dt_threshold_function : callable, if threshold_dynamic is 'custom'
            A function that takes time t and returns the derivative of the threshold at time t
        s_v : float, optional
            The standard deviation of drift variability (default is 0)
        s_t : float, optional
            Width of the uniform non-decision time interval [ndt, ndt + s_t] (default is 0)
        sigma : float, optional
            The diffusion coefficient (default is 1)
        approximation_step : float, optional
            The time step for numerical estimation of first-passage time densities (default is 0.01)

        Returns
        -------
        array-like
            The joint log-probability density evaluated at (rt, theta) with same shape as rt and theta
        '''

        rt = np.asarray(rt, dtype=float)
        theta = np.asarray(theta, dtype=float)
        drift_vec = np.asarray(drift_vec, dtype=float)
        if rt.ndim != 1 or theta.shape != rt.shape:
            raise ValueError("rt and theta must be matching 1-D arrays")
        if drift_vec.shape == (2,):
            drift_vec = np.broadcast_to(drift_vec, (rt.size, 2))
        if drift_vec.shape != (rt.size, 2):
            raise ValueError("drift_vec must have shape (2,) or (n_samples, 2)")
        if s_t < 0:
            raise ValueError("s_t must be non-negative")

        elapsed = rt - ndt
        last = elapsed.copy()
        if self.threshold_dynamic == "linear" and decay > 0:
            last = np.minimum(elapsed, threshold / decay)

        log_floor = np.log(1e-14)
        result = np.full(rt.shape, log_floor)
        if s_t == 0:
            valid = (elapsed > 0) & (elapsed == last)
        else:
            # Offset u in [0,s_t] must give a feasible decision time elapsed-u.
            # The lower offset is positive if the linear bound already closed.
            width = np.minimum(elapsed, s_t) - (elapsed - last)
            valid = width > 0
        if not np.any(valid):
            return result

        time = last[valid]
        angle = theta[valid]
        drift = drift_vec[valid]
        if s_t > 0:
            nodes, weights = roots_legendre(max(20, int(np.ceil(s_t / 0.02))))
            time = (time[:, None] - width[valid, None] * (nodes + 1) / 2).ravel()
            angle = np.repeat(angle, len(nodes))
            drift = np.repeat(drift, len(nodes), axis=0)

        log_density = self._decision_lpdf(
            time, angle, drift, threshold, decay, threshold_function,
            dt_threshold_function, s_v, sigma, approximation_step,
        )
        if s_t > 0:
            # Transform the integration interval but retain the uniform density 1/s_t.
            log_density = (logsumexp(log_density.reshape(-1, len(nodes)),
                                     axis=1, b=weights / 2)
                           + np.log(width[valid] / s_t))
        result[valid] = np.maximum(log_density, log_floor)
        return result

    def _decision_lpdf(self, tt, theta, drift_vec, threshold, decay, threshold_function,
                       dt_threshold_function, s_v, sigma, approximation_step):
        """Joint log density for positive decision times and response angles."""
        # first-passage time density of zero drift process
        if self.threshold_dynamic == 'fixed' or (self.threshold_dynamic == 'linear' and decay == 0):
            a = threshold
            s0 = 0.002
            s1 = 0.02
            s = tt/threshold**2
            w = np.minimum(np.maximum((s - s0) / (s1 - s0), 0), 1)
            fpt_lt = cdm_long_t_fpt_z(tt, threshold, sigma=sigma)
            fpt_st = sigma**2/threshold**2 * cdm_short_t_fpt_z(sigma**2 * tt/threshold**2, sigma**2 * 0.1**8/threshold**2)
            fpt_z =  (1 - w) * fpt_st + w * fpt_lt
        elif self.threshold_dynamic == 'linear':
            a = threshold - decay*tt
            T_max = min(tt.max(), threshold/decay)
            g_z, T = ie_fpt_linear(threshold, decay, 2*sigma**2, 0.000001, sigma=2*sigma**2, dt=approximation_step, T_max=T_max)
            fpt_z = np.interp(tt, T, g_z)
        elif self.threshold_dynamic == 'exponential':
            a = threshold * np.exp(-decay*tt)
            g_z, T = ie_fpt_exponential(threshold, decay, 2*sigma**2, 0.000001, sigma=2*sigma**2, dt=approximation_step, T_max=tt.max())
            fpt_z = np.interp(tt, T, g_z)
        elif self.threshold_dynamic == 'hyperbolic':
            a = threshold / (1 + decay*tt)
            g_z, T = ie_fpt_hyperbolic(threshold, decay, 2*sigma**2, 0.000001, sigma=2*sigma**2, dt=approximation_step, T_max=tt.max())
            fpt_z = np.interp(tt, T, g_z)
        elif self.threshold_dynamic == 'custom':
            threshold_function2 = lambda t: threshold_function(t)**2
            dt_threshold_function2 = lambda t: 2 * dt_threshold_function(t) * threshold_function(t)
            a = threshold_function(tt)
            g_z, T = ie_fpt_custom(threshold_function2, dt_threshold_function2, 2*sigma**2, 0.000001, sigma=2*sigma**2, dt=approximation_step, T_max=tt.max())
            fpt_z = np.interp(tt, T, g_z)

        fpt_z = np.maximum(fpt_z, 0.1**14)

        # Girsanov:
        if s_v == 0:
            # No drift variability
            mu_dot_x0 = drift_vec[:, 0] * np.cos(theta)
            mu_dot_x1 = drift_vec[:, 1] * np.sin(theta)

            term1 = a * (mu_dot_x0 + mu_dot_x1) / sigma**2
            term2 = 0.5 * (drift_vec[:, 0]**2 + drift_vec[:, 1]**2) * tt / sigma**2
            log_density = term1 - term2 + np.log(fpt_z) - np.log(2*np.pi)
        else:
            s_v2 = s_v**2
            x0 =  a * np.cos(theta)
            x1 =  a * np.sin(theta)
            fixed = 1/(np.sqrt(s_v2/sigma**2 * tt + 1))
            exponent0 = -0.5*drift_vec[:, 0]**2/s_v2 + 0.5*(x0 * s_v2/sigma**2 + drift_vec[:, 0])**2 / (s_v2 * (s_v2/sigma**2 * tt + 1))
            exponent1 = -0.5*drift_vec[:, 1]**2/s_v2 + 0.5*(x1 * s_v2/sigma**2 + drift_vec[:, 1])**2 / (s_v2 * (s_v2/sigma**2 * tt + 1))
            log_density = 2*np.log(fixed) + exponent0 + exponent1 + np.log(fpt_z) - np.log(2*np.pi)

        return log_density

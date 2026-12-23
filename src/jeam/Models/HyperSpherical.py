import numpy as np
import pandas as pd
from scipy.special import i0e, roots_legendre

from ..utility.helpers import trapz_1d
from ..utility.simulators import simulate_HSDM_trial, simulate_custom_threshold_HSDM_trial
from ..utility.simulators import simulate_PHSDM_trial, simulate_custom_threshold_PHSDM_trial
from ..utility.fpts import hsdm_short_t_fpt_z, hsdm_long_t_fpt_z, ie_fpt_linear, ie_fpt_exponential, ie_fpt_hyperbolic, ie_fpt_custom


class HyperSphericalDiffusionModel:
    '''
    Hyper-Spherical Diffusion Model
    '''
    def __init__(self, threshold_dynamic='fixed'):
        '''
        Parameters
        ----------
        threshold_dynamic : str, optional
            The type of threshold collapse ('fixed', 'linear', 'exponential', 'hyperbolic', or 'custom'), default is 'fixed'
        '''
        self.name = 'Hyper-Spherical Diffusion Model'
        
        if threshold_dynamic in ['fixed', 'linear', 'exponential', 'hyperbolic', 'custom']:
            self.threshold_dynamic = threshold_dynamic
        else:
            raise ValueError("\'threshold_dynamic\' must be one of \'fixed\', \'linear\', \'exponential\', \'hyperbolic\', or \'custom\'. However, got \'{}\'".format(threshold_dynamic))

    def simulate(self, drift_vec, ndt, threshold=1, decay=0, threshold_function=None, starting_point=np.zeros(4), s_v=0, s_t=0, sigma=1, dt=0.001, n_sample=1):
        '''
        Simulate data from the Hyper-Spherical Diffusion Model

        Parameters
        ----------
        drift_vec : array-like, shape (4,) or (n_samples, 4)
            The drift rates in each dimension
        ndt : float or array-like with the shape of (n_samples,)
            The non-decision time
        threshold : float or array-like with the shape of (n_samples,)
            The decision threshold (default is 1)
        decay : float or array-like with the shape of (n_samples,)
            The threshold decay rate (default is 0)
        threshold_function : callable, if threshold_dynamic is 'custom'
            A function that takes time t and returns the threshold at time t
        starting_point : array-like, shape (4,) or (n_samples, 4), optional
            The starting point for the evidence accumulation process. Default is [0, 0, 0, 0].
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
        Choice = np.empty((n_sample, 3))

        if drift_vec.ndim == 1:
            drift_vec = drift_vec * np.ones((n_sample, 4))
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
        
        if s_v < 0:
            raise ValueError("s_v must be non-negative")
        if s_t < 0:
            raise ValueError("s_t must be non-negative")

        if self.threshold_dynamic != 'custom':
            for n in range(n_sample):
                RT[n], Choice[n, :] = simulate_HSDM_trial(threshold[n], drift_vec[n, :].astype(np.float64), ndt[n],
                                                          threshold_dynamic=self.threshold_dynamic, 
                                                          decay=decay[n], starting_point=starting_point[n, :], s_v=s_v, s_t=s_t, sigma=sigma, dt=dt)
        else:
            for n in range(n_sample):
                RT[n], Choice[n, :] = simulate_custom_threshold_HSDM_trial(threshold_function,
                                                                           drift_vec[n, :].astype(np.float64), ndt[n], 
                                                                           starting_point=starting_point[n, :], 
                                                                           s_v=s_v, s_t=s_t, sigma=sigma, dt=dt)
        return pd.DataFrame(np.c_[RT, Choice], columns=['rt', 'response1', 'response2', 'response3'])

    def joint_lpdf(self, rt, theta, drift_vec, ndt, threshold, decay=0, threshold_function=None, dt_threshold_function=None, s_v=0, s_t=0, sigma=1, approximation_step=0.01):
        '''
        Compute the joint log-probability density function of response time and choice angles

        Parameters
        ----------
        rt : array-like, shape (n_samples,)
            The response times
        theta : array-like, shape (n_samples, 3)
            The choice angles in spherical coordinates (theta1, theta2, theta3)
        drift_vec : array-like, shape (4,) or (n_samples, 4)
            The drift rates in each dimension
        ndt : float or array-like, shape (n_samples,)
            The non-decision time
        threshold : float
            The decision threshold (default is 1)
        decay : float, optional
            The threshold decay rate (default is 0)
        threshold_function : callable, if threshold_dynamic is 'custom'
            A function that takes time t and returns the threshold at time t
        dt_threshold_function : callable, if threshold_dynamic is 'custom'
            A function that takes time t and returns the derivative of the threshold at time t
        s_v : float, optional
            The standard deviation of drift variability (default is 0)
        s_t : float, optional
            The standard deviation of non-decision time variability (default is 0)
        sigma : float, optional
            The diffusion coefficient (default is 1)
        approximation_step : float, optional
            The time step for numerical estimation of first-passage time densities (default is 0.01)

        Returns
        -------
        log_density : array-like, shape (n_samples,)
            The joint log-probability density of response time and choice angles
        '''

        if drift_vec.ndim == 1:
            drift_vec = drift_vec * np.ones((rt.shape[0], 4))

        if drift_vec.shape[1] != 4 or drift_vec.ndim != 2:
            raise ValueError("drift_vec must have shape (4,) or (n_samples, 4)")

        tt = np.maximum(rt - ndt, 0)

        # first-passage time density of zero drift process
        if self.threshold_dynamic == 'fixed':
            a = threshold
            s0 = 0.002
            s1 = 0.02
            if s_t == 0:
                s = tt/threshold**2
                w = np.minimum(np.maximum((s - s0) / (s1 - s0), 0), 1)
                fpt_lt = hsdm_long_t_fpt_z(tt, threshold, sigma=sigma)
                fpt_st = sigma**2/threshold**2 * hsdm_short_t_fpt_z(sigma**2 * tt/threshold**2, sigma**2 * 0.1**8/threshold**2)
            else:
                T = np.arange(0, tt.max()+0.05, 0.05)
                s = T/threshold**2
                w = np.minimum(np.maximum((s - s0) / (s1 - s0), 0), 1) 
                fpt_lt = hsdm_long_t_fpt_z(T, threshold, sigma=sigma)
                fpt_st = sigma**2/threshold**2 * hsdm_short_t_fpt_z(sigma**2 * T/threshold**2, sigma**2 * 0.1**8/threshold**2)
            fpt_z =  (1 - w) * fpt_st + w * fpt_lt
            fpt_z /= 2
        elif self.threshold_dynamic == 'linear':
            a = threshold - decay*tt
            T_max = min(rt.max(), threshold/decay)
            g_z, T = ie_fpt_linear(threshold, decay, 4*sigma**2, 0.000001, sigma=2*sigma**2, dt=approximation_step, T_max=T_max)
            fpt_z = np.interp(tt, T, g_z)
        elif self.threshold_dynamic == 'exponential':
            a = threshold * np.exp(-decay*tt)
            g_z, T = ie_fpt_exponential(threshold, decay, 4*sigma**2, 0.000001, sigma=2*sigma**2, dt=approximation_step, T_max=rt.max())
            fpt_z = np.interp(tt, T, g_z)
        elif self.threshold_dynamic == 'hyperbolic':
            a = threshold / (1 + decay*tt)
            g_z, T = ie_fpt_hyperbolic(threshold, decay, 4*sigma**2, 0.000001, sigma=2*sigma**2, dt=approximation_step, T_max=rt.max())
            fpt_z = np.interp(tt, T, g_z)
        elif self.threshold_dynamic == 'custom':
            threshold_function2 = lambda t: threshold_function(t)**2
            dt_threshold_function2 = lambda t: 2 * dt_threshold_function(t) * threshold_function(t)
            a = threshold_function(tt)
            g_z, T = ie_fpt_custom(threshold_function2, dt_threshold_function2, 4*sigma**2, 0.000001, sigma=2*sigma**2, dt=approximation_step, T_max=rt.max())
            fpt_z = np.interp(tt, T, g_z)

        fpt_z = np.maximum(fpt_z, 0.1**14)

        # Girsanov:
        if s_v == 0:
            # No drift variability
            mu_dot_x0 = drift_vec[:, 0]*np.cos(theta[:, 0])
            mu_dot_x1 = drift_vec[:, 1]*np.sin(theta[:, 0])*np.cos(theta[:, 1]) 
            mu_dot_x2 = drift_vec[:, 2]*np.sin(theta[:, 0])*np.sin(theta[:, 1])*np.cos(theta[:, 2])
            mu_dot_x3 = drift_vec[:, 3]*np.sin(theta[:, 0])*np.sin(theta[:, 1])*np.sin(theta[:, 2])
            if s_t == 0:
                # No non-decision time variability
                term1 = a * (mu_dot_x0 + mu_dot_x1 + mu_dot_x2 + mu_dot_x3) / sigma**2
                term2 = 0.5 * (drift_vec[:, 0]**2 + drift_vec[:, 1]**2 + drift_vec[:, 2]**2 + drift_vec[:, 3]**2) * tt / sigma**2
                log_density = term1 - term2 + np.log(fpt_z) - np.log(2*np.pi**2)
            else:
                # With non-decision time variability
                log_density = np.log(0.1**14) * np.ones(rt.shape[0])
                eps = np.linspace(0, s_t, max(2, int(s_t//0.02)))
                norm2_drift = drift_vec[:, 0]**2 + drift_vec[:, 1]**2 + drift_vec[:, 2]**2 + drift_vec[:, 3]**2
                mu_dot_x = (mu_dot_x0 + mu_dot_x1 + mu_dot_x2 + mu_dot_x3) / sigma**2

                for i in range(rt.shape[0]):
                    if tt[i] - s_t > 0:
                        if self.threshold_dynamic == 'fixed':
                            integrand = np.exp(- 0.5 * norm2_drift[i] * (tt[i] - eps)/sigma**2) * np.interp(tt[i]-eps, T, fpt_z)/s_t
                            density = np.exp(threshold * mu_dot_x[i]) * trapz_1d(integrand, eps) * (0.5/np.pi**2)
                        elif self.threshold_dynamic == 'linear':
                            integrand = np.exp((threshold - decay * (tt[i] - eps)) * mu_dot_x[i] - 0.5 * norm2_drift[i] * (tt[i] - eps)/sigma**2) * np.interp(tt[i]-eps, T, fpt_z)/s_t
                            density = trapz_1d(integrand, eps) * (0.5/np.pi**2)
                        elif self.threshold_dynamic == 'exponential':
                            integrand = np.exp(threshold*np.exp(-decay * (tt[i] - eps)) * mu_dot_x[i] - 0.5 * norm2_drift[i] * (tt[i] - eps)/sigma**2) * np.interp(tt[i]-eps, T, fpt_z)/s_t
                            density = trapz_1d(integrand, eps) * (0.5/np.pi**2)
                        elif self.threshold_dynamic == 'hyperbolic':
                            integrand = np.exp(threshold/(1  + decay * (tt[i] - eps)) * mu_dot_x[i] - 0.5 * norm2_drift[i] * (tt[i] - eps)/sigma**2) * np.interp(tt[i]-eps, T, fpt_z)/s_t
                            density = trapz_1d(integrand, eps) * (0.5/np.pi**2)
                        elif self.threshold_dynamic == 'custom':
                            integrand = np.exp(threshold_function(tt[i] - eps) * mu_dot_x[i] - 0.5 * norm2_drift[i] * (tt[i] - eps)/sigma**2) * np.interp(tt[i]-eps, T, fpt_z)/s_t
                            density = trapz_1d(integrand, eps) * (0.5/np.pi**2)
                        
                        if density > 0.1**14:
                            log_density[i] = np.log(density)
        else:
            # With drift variability
            if s_t == 0:
                s_v2 = s_v**2
                x0 =  a * np.cos(theta[:, 0])
                x1 =  a * np.sin(theta[:, 0])*np.cos(theta[:, 1])
                x2 =  a * np.sin(theta[:, 0])*np.sin(theta[:, 1])*np.cos(theta[:, 2])
                x3 =  a * np.sin(theta[:, 0])*np.sin(theta[:, 1])*np.sin(theta[:, 2])
                fixed = 1/(np.sqrt(s_v2/sigma**2 * tt + 1))
                exponent0 = -0.5*drift_vec[:, 0]**2/s_v2 + 0.5*(x0 * s_v2/sigma**2 + drift_vec[:, 0])**2 / (s_v2 * (s_v2/sigma**2 * tt + 1))
                exponent1 = -0.5*drift_vec[:, 1]**2/s_v2 + 0.5*(x1 * s_v2/sigma**2 + drift_vec[:, 1])**2 / (s_v2 * (s_v2/sigma**2 * tt + 1))
                exponent2 = -0.5*drift_vec[:, 2]**2/s_v2 + 0.5*(x2 * s_v2/sigma**2 + drift_vec[:, 2])**2 / (s_v2 * (s_v2/sigma**2 * tt + 1))
                exponent3 = -0.5*drift_vec[:, 3]**2/s_v2 + 0.5*(x3 * s_v2/sigma**2 + drift_vec[:, 3])**2 / (s_v2 * (s_v2/sigma**2 * tt + 1))

                # the joint density of choice and RT for the full process
                log_density = 4*np.log(fixed) + exponent0 + exponent1 + exponent2 + exponent3 + np.log(fpt_z) - np.log(2*np.pi**2)
            else:
                log_density = np.log(0.1**14) * np.ones(rt.shape[0])
                eps = np.linspace(0, s_t, max(2, int(s_t//0.02)))
                s_v2 = s_v**2
                for i in range(rt.shape[0]):
                    if tt[i] - s_t > 0:
                        if self.threshold_dynamic == 'fixed':
                            x0 =  threshold * np.cos(theta[i, 0])
                            x1 =  threshold * np.sin(theta[i, 0])*np.cos(theta[i, 1])
                            x2 =  threshold * np.sin(theta[i, 0])*np.sin(theta[i, 1])*np.cos(theta[i, 2])
                            x3 =  threshold * np.sin(theta[i, 0])*np.sin(theta[i, 1])*np.sin(theta[i, 2])
                        elif self.threshold_dynamic == 'linear':
                            x0 =  (threshold - decay * (tt[i]-eps)) * np.cos(theta[i, 0])
                            x1 =  (threshold - decay * (tt[i]-eps)) * np.sin(theta[i, 0])*np.cos(theta[i, 1])
                            x2 =  (threshold - decay * (tt[i]-eps)) * np.sin(theta[i, 0])*np.sin(theta[i, 1])*np.cos(theta[i, 2])
                            x3 =  (threshold - decay * (tt[i]-eps)) * np.sin(theta[i, 0])*np.sin(theta[i, 1])*np.sin(theta[i, 2])
                        elif self.threshold_dynamic == 'exponential':
                            x0 =  (threshold * np.exp(-decay * (tt[i]-eps))) * np.cos(theta[i, 0])
                            x1 =  (threshold * np.exp(-decay * (tt[i]-eps))) * np.sin(theta[i, 0])*np.cos(theta[i, 1])
                            x2 =  (threshold * np.exp(-decay * (tt[i]-eps))) * np.sin(theta[i, 0])*np.sin(theta[i, 1])*np.cos(theta[i, 2])
                            x3 =  (threshold * np.exp(-decay * (tt[i]-eps))) * np.sin(theta[i, 0])*np.sin(theta[i, 1])*np.sin(theta[i, 2])
                        elif self.threshold_dynamic == 'hyperbolic':
                            x0 =  (threshold / (1 + decay * (tt[i]-eps))) * np.cos(theta[i, 0])
                            x1 =  (threshold / (1 + decay * (tt[i]-eps))) * np.sin(theta[i, 0])*np.cos(theta[i, 1])
                            x2 =  (threshold / (1 + decay * (tt[i]-eps))) * np.sin(theta[i, 0])*np.sin(theta[i, 1])*np.cos(theta[i, 2])
                            x3 =  (threshold / (1 + decay * (tt[i]-eps))) * np.sin(theta[i, 0])*np.sin(theta[i, 1])*np.sin(theta[i, 2])
                        elif self.threshold_dynamic == 'custom':
                            x0 =  threshold_function(tt[i]-eps) * np.cos(theta[i, 0])
                            x1 =  threshold_function(tt[i]-eps) * np.sin(theta[i, 0])*np.cos(theta[i, 1])
                            x2 =  threshold_function(tt[i]-eps) * np.sin(theta[i, 0])*np.sin(theta[i, 1])*np.cos(theta[i, 2])
                            x3 =  threshold_function(tt[i]-eps) * np.sin(theta[i, 0])*np.sin(theta[i, 1])*np.sin(theta[i, 2])
                        fixed = 1/(np.sqrt(s_v2/sigma**2 * (tt[i] - eps) + 1))
                        exponent0 = -0.5*drift_vec[i, 0]**2/s_v2 + 0.5*(x0 * s_v2/sigma**2 + drift_vec[i, 0])**2 / (s_v2 * (s_v2/sigma**2 * (tt[i] - eps) + 1))
                        exponent1 = -0.5*drift_vec[i, 1]**2/s_v2 + 0.5*(x1 * s_v2/sigma**2 + drift_vec[i, 1])**2 / (s_v2 * (s_v2/sigma**2 * (tt[i] - eps) + 1))
                        exponent2 = -0.5*drift_vec[i, 2]**2/s_v2 + 0.5*(x2 * s_v2/sigma**2 + drift_vec[i, 2])**2 / (s_v2 * (s_v2/sigma**2 * (tt[i] - eps) + 1))
                        exponent3 = -0.5*drift_vec[i, 3]**2/s_v2 + 0.5*(x3 * s_v2/sigma**2 + drift_vec[i, 3])**2 / (s_v2 * (s_v2/sigma**2 * (tt[i] - eps) + 1))

                        integrand = fixed**4 * np.exp(exponent0 + exponent1 + exponent2 + exponent3) * np.interp(tt[i]-eps, T, fpt_z)/s_t
                        density = trapz_1d(integrand, eps) * (0.5/np.pi**2)
                        if density > 0.1**14:
                            log_density[i] = np.log(density)

        log_density[rt - ndt <= 0] = np.log(0.1**14)
        log_density = np.maximum(log_density, np.log(0.1**14))
            
        return log_density
    

class ProjectedHyperSphericalDiffusionModel:
    '''
    Projected Hyper-Spherical Diffusion Model
    '''
    def __init__(self, threshold_dynamic='fixed'):
        self.name = 'Projected Hyper-Spherical Diffusion Model'
        
        if threshold_dynamic in ['fixed', 'linear', 'exponential', 'hyperbolic', 'custom']:
            self.threshold_dynamic = threshold_dynamic
        else:
            raise ValueError("\'threshold_dynamic\' must be one of \'fixed\', \'linear\', \'exponential\', \'hyperbolic\', or \'custom\'. However, got \'{}\'".format(threshold_dynamic))

    def simulate(self, drift_vec, ndt, threshold=1, decay=0, threshold_function=None, starting_point=np.zeros(3), s_v=0, s_t=0, sigma=1, dt=0.001, n_sample=1):
        '''
        Simulate data from the Projected Hyper-Spherical Diffusion Model

        Parameters
        ----------
        drift_vec : array-like, shape (3,) or (n_samples, 3)
            The drift vector [drift_x, drift_y, drift_z]. Note that drift_z must be non-negative, as it represents the projection onto the upper hemisphere.
        ndt : float or array-like with the shape of (n_samples,)
            The non-decision time
        threshold : float or array-like with the shape of (n_samples,)
            The decision threshold (default is 1)
        decay : float or array-like with the shape of (n_samples,)
            The threshold decay rate (default is 0)
        threshold_function : callable, if threshold_dynamic is 'custom'
            A function that takes time t and returns the threshold at time t
        starting_point : array_like, shape (3,) or (n_samples, 3), optional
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
                RT[n], Choice[n, :] = simulate_PHSDM_trial(threshold[n], drift_vec[n, :].astype(np.float64), ndt[n],
                                                           threshold_dynamic=self.threshold_dynamic, 
                                                           decay=decay[n], starting_point=starting_point[n, :].astype(np.float64),
                                                           s_v=s_v, s_t=s_t, sigma=sigma, dt=dt)
        else:
            for n in range(n_sample):
                RT[n], Choice[n, :] = simulate_custom_threshold_PHSDM_trial(threshold_function,
                                                                            drift_vec[n, :].astype(np.float64), ndt[n],
                                                                            starting_point=starting_point[n, :].astype(np.float64), 
                                                                            s_v=s_v, s_t=s_t, sigma=sigma, dt=dt)
        return pd.DataFrame(np.c_[RT, Choice], columns=['rt', 'response1', 'response2'])


    def joint_lpdf(self, rt, theta, drift_vec, ndt, threshold, decay=0, threshold_function=None, dt_threshold_function=None, s_v=0, s_t=0, sigma=1, approximation_step=0.01):
        '''
        Compute the joint log-probability density function of response time and choice angles

        Parameters
        ----------
        rt : array-like, shape (n_samples,)
            The response times
        theta : array-like, shape (n_samples, 3)
            The choice angles in spherical coordinates (theta1, theta2, theta3)
        drift_vec : array-like, shape (4,) or (n_samples, 4)
            The drift rates in each dimension
        ndt : float or array-like, shape (n_samples,)
            The non-decision time
        threshold : float
            The decision threshold (default is 1)
        decay : float, optional
            The threshold decay rate (default is 0)
        threshold_function : callable, if threshold_dynamic is 'custom'
            A function that takes time t and returns the threshold at time t
        dt_threshold_function : callable, if threshold_dynamic is 'custom'
            A function that takes time t and returns the derivative of the threshold at time t
        s_v : float, optional
            The standard deviation of drift variability (default is 0)
        s_t : float, optional
            The standard deviation of non-decision time variability (default is 0)
        sigma : float, optional
            The diffusion coefficient (default is 1)
        approximation_step : float, optional
            The time step for numerical estimation of first-passage time densities (default is 0.01)

        Returns
        -------
        log_density : array-like, shape (n_samples,)
            The joint log-probability density of response time and choice angles
        '''

        if drift_vec.ndim == 1:
            drift_vec = drift_vec * np.ones((rt.shape[0], 4))

        if drift_vec.shape[1] != 4 or drift_vec.ndim != 2:
            raise ValueError("drift_vec must have shape (4,) or (n_samples, 4)")

        tt = np.maximum(rt - ndt, 0)

        # first-passage time density of zero drift process
        if self.threshold_dynamic == 'fixed':
            a = threshold
            s0 = 0.002
            s1 = 0.02
            if s_t == 0:
                s = tt/threshold**2
                w = np.minimum(np.maximum((s - s0) / (s1 - s0), 0), 1)
                fpt_lt = hsdm_long_t_fpt_z(tt, threshold, sigma=sigma)
                fpt_st = sigma**2/threshold**2 * hsdm_short_t_fpt_z(sigma**2 * tt/threshold**2, sigma**2 * 0.1**8/threshold**2)
            else:
                T = np.arange(0, tt.max()+0.05, 0.05)
                s = T/threshold**2
                w = np.minimum(np.maximum((s - s0) / (s1 - s0), 0), 1) 
                fpt_lt = hsdm_long_t_fpt_z(T, threshold, sigma=sigma)
                fpt_st = sigma**2/threshold**2 * hsdm_short_t_fpt_z(sigma**2 * T/threshold**2, sigma**2 * 0.1**8/threshold**2)
            fpt_z =  (1 - w) * fpt_st + w * fpt_lt
            fpt_z /= 2
        elif self.threshold_dynamic == 'linear':
            a = threshold - decay*tt
            T_max = min(rt.max(), threshold/decay)
            g_z, T = ie_fpt_linear(threshold, decay, 4*sigma**2, 0.000001, sigma=2*sigma**2, dt=approximation_step, T_max=T_max)
            fpt_z = np.interp(tt, T, g_z)
        elif self.threshold_dynamic == 'exponential':
            a = threshold * np.exp(-decay*tt)
            g_z, T = ie_fpt_exponential(threshold, decay, 4*sigma**2, 0.000001, sigma=2*sigma**2, dt=approximation_step, T_max=rt.max())
            fpt_z = np.interp(tt, T, g_z)
        elif self.threshold_dynamic == 'hyperbolic':
            a = threshold / (1 + decay*tt)
            g_z, T = ie_fpt_hyperbolic(threshold, decay, 4*sigma**2, 0.000001, sigma=2*sigma**2, dt=approximation_step, T_max=rt.max())
            fpt_z = np.interp(tt, T, g_z)
        elif self.threshold_dynamic == 'custom':
            threshold_function2 = lambda t: threshold_function(t)**2
            dt_threshold_function2 = lambda t: 2 * dt_threshold_function(t) * threshold_function(t)
            a = threshold_function(tt)
            g_z, T = ie_fpt_custom(threshold_function2, dt_threshold_function2, 4*sigma**2, 0.000001, sigma=2*sigma**2, dt=approximation_step, T_max=rt.max())
            fpt_z = np.interp(tt, T, g_z)

        fpt_z = np.maximum(fpt_z, 0.1**14)

        # Girsanov:
        if s_v == 0:
            # No drift variability
            mu_dot_x0 = drift_vec[:, 0]*np.cos(theta[:, 0])
            mu_dot_x1 = drift_vec[:, 1]*np.sin(theta[:, 0])*np.cos(theta[:, 1]) 
            mu_dot_x2 = drift_vec[:, 2]*np.sin(theta[:, 0])*np.sin(theta[:, 1])*np.cos(theta[:, 2])
            mu_dot_x3 = drift_vec[:, 3]*np.sin(theta[:, 0])*np.sin(theta[:, 1])*np.sin(theta[:, 2])
            if s_t == 0:
                # No non-decision time variability
                term1 = a * (mu_dot_x0 + mu_dot_x1 + mu_dot_x2 + mu_dot_x3) / sigma**2
                term2 = 0.5 * (drift_vec[:, 0]**2 + drift_vec[:, 1]**2 + drift_vec[:, 2]**2 + drift_vec[:, 3]**2) * tt / sigma**2
                log_density = term1 - term2 + np.log(fpt_z) - np.log(2*np.pi**2)
            else:
                # With non-decision time variability
                log_density = np.log(0.1**14) * np.ones(rt.shape[0])
                eps = np.linspace(0, s_t, max(2, int(s_t//0.02)))
                norm2_drift = drift_vec[:, 0]**2 + drift_vec[:, 1]**2 + drift_vec[:, 2]**2 + drift_vec[:, 3]**2
                mu_dot_x = (mu_dot_x0 + mu_dot_x1 + mu_dot_x2 + mu_dot_x3) / sigma**2

                for i in range(rt.shape[0]):
                    if tt[i] - s_t > 0:
                        if self.threshold_dynamic == 'fixed':
                            integrand = np.exp(- 0.5 * norm2_drift[i] * (tt[i] - eps)/sigma**2) * np.interp(tt[i]-eps, T, fpt_z)/s_t
                            density = np.exp(threshold * mu_dot_x[i]) * trapz_1d(integrand, eps) * (0.5/np.pi**2)
                        elif self.threshold_dynamic == 'linear':
                            integrand = np.exp((threshold - decay * (tt[i] - eps)) * mu_dot_x[i] - 0.5 * norm2_drift[i] * (tt[i] - eps)/sigma**2) * np.interp(tt[i]-eps, T, fpt_z)/s_t
                            density = trapz_1d(integrand, eps) * (0.5/np.pi**2)
                        elif self.threshold_dynamic == 'exponential':
                            integrand = np.exp(threshold*np.exp(-decay * (tt[i] - eps)) * mu_dot_x[i] - 0.5 * norm2_drift[i] * (tt[i] - eps)/sigma**2) * np.interp(tt[i]-eps, T, fpt_z)/s_t
                            density = trapz_1d(integrand, eps) * (0.5/np.pi**2)
                        elif self.threshold_dynamic == 'hyperbolic':
                            integrand = np.exp(threshold/(1  + decay * (tt[i] - eps)) * mu_dot_x[i] - 0.5 * norm2_drift[i] * (tt[i] - eps)/sigma**2) * np.interp(tt[i]-eps, T, fpt_z)/s_t
                            density = trapz_1d(integrand, eps) * (0.5/np.pi**2)
                        elif self.threshold_dynamic == 'custom':
                            integrand = np.exp(threshold_function(tt[i] - eps) * mu_dot_x[i] - 0.5 * norm2_drift[i] * (tt[i] - eps)/sigma**2) * np.interp(tt[i]-eps, T, fpt_z)/s_t
                            density = trapz_1d(integrand, eps) * (0.5/np.pi**2)
                        
                        if density > 0.1**14:
                            log_density[i] = np.log(density)
        else:
            # With drift variability
            if s_t == 0:
                s_v2 = s_v**2
                x0 =  a * np.cos(theta[:, 0])
                x1 =  a * np.sin(theta[:, 0])*np.cos(theta[:, 1])
                x2 =  a * np.sin(theta[:, 0])*np.sin(theta[:, 1])*np.cos(theta[:, 2])
                x3 =  a * np.sin(theta[:, 0])*np.sin(theta[:, 1])*np.sin(theta[:, 2])
                fixed = 1/(np.sqrt(s_v2/sigma**2 * tt + 1))
                exponent0 = -0.5*drift_vec[:, 0]**2/s_v2 + 0.5*(x0 * s_v2/sigma**2 + drift_vec[:, 0])**2 / (s_v2 * (s_v2/sigma**2 * tt + 1))
                exponent1 = -0.5*drift_vec[:, 1]**2/s_v2 + 0.5*(x1 * s_v2/sigma**2 + drift_vec[:, 1])**2 / (s_v2 * (s_v2/sigma**2 * tt + 1))
                exponent2 = -0.5*drift_vec[:, 2]**2/s_v2 + 0.5*(x2 * s_v2/sigma**2 + drift_vec[:, 2])**2 / (s_v2 * (s_v2/sigma**2 * tt + 1))
                exponent3 = -0.5*drift_vec[:, 3]**2/s_v2 + 0.5*(x3 * s_v2/sigma**2 + drift_vec[:, 3])**2 / (s_v2 * (s_v2/sigma**2 * tt + 1))

                # the joint density of choice and RT for the full process
                log_density = 4*np.log(fixed) + exponent0 + exponent1 + exponent2 + exponent3 + np.log(fpt_z) - np.log(2*np.pi**2)
            else:
                log_density = np.log(0.1**14) * np.ones(rt.shape[0])
                eps = np.linspace(0, s_t, max(2, int(s_t//0.02)))
                s_v2 = s_v**2
                for i in range(rt.shape[0]):
                    if tt[i] - s_t > 0:
                        if self.threshold_dynamic == 'fixed':
                            x0 =  threshold * np.cos(theta[i, 0])
                            x1 =  threshold * np.sin(theta[i, 0])*np.cos(theta[i, 1])
                            x2 =  threshold * np.sin(theta[i, 0])*np.sin(theta[i, 1])*np.cos(theta[i, 2])
                            x3 =  threshold * np.sin(theta[i, 0])*np.sin(theta[i, 1])*np.sin(theta[i, 2])
                        elif self.threshold_dynamic == 'linear':
                            x0 =  (threshold - decay * (tt[i]-eps)) * np.cos(theta[i, 0])
                            x1 =  (threshold - decay * (tt[i]-eps)) * np.sin(theta[i, 0])*np.cos(theta[i, 1])
                            x2 =  (threshold - decay * (tt[i]-eps)) * np.sin(theta[i, 0])*np.sin(theta[i, 1])*np.cos(theta[i, 2])
                            x3 =  (threshold - decay * (tt[i]-eps)) * np.sin(theta[i, 0])*np.sin(theta[i, 1])*np.sin(theta[i, 2])
                        elif self.threshold_dynamic == 'exponential':
                            x0 =  (threshold * np.exp(-decay * (tt[i]-eps))) * np.cos(theta[i, 0])
                            x1 =  (threshold * np.exp(-decay * (tt[i]-eps))) * np.sin(theta[i, 0])*np.cos(theta[i, 1])
                            x2 =  (threshold * np.exp(-decay * (tt[i]-eps))) * np.sin(theta[i, 0])*np.sin(theta[i, 1])*np.cos(theta[i, 2])
                            x3 =  (threshold * np.exp(-decay * (tt[i]-eps))) * np.sin(theta[i, 0])*np.sin(theta[i, 1])*np.sin(theta[i, 2])
                        elif self.threshold_dynamic == 'hyperbolic':
                            x0 =  (threshold / (1 + decay * (tt[i]-eps))) * np.cos(theta[i, 0])
                            x1 =  (threshold / (1 + decay * (tt[i]-eps))) * np.sin(theta[i, 0])*np.cos(theta[i, 1])
                            x2 =  (threshold / (1 + decay * (tt[i]-eps))) * np.sin(theta[i, 0])*np.sin(theta[i, 1])*np.cos(theta[i, 2])
                            x3 =  (threshold / (1 + decay * (tt[i]-eps))) * np.sin(theta[i, 0])*np.sin(theta[i, 1])*np.sin(theta[i, 2])
                        elif self.threshold_dynamic == 'custom':
                            x0 =  threshold_function(tt[i]-eps) * np.cos(theta[i, 0])
                            x1 =  threshold_function(tt[i]-eps) * np.sin(theta[i, 0])*np.cos(theta[i, 1])
                            x2 =  threshold_function(tt[i]-eps) * np.sin(theta[i, 0])*np.sin(theta[i, 1])*np.cos(theta[i, 2])
                            x3 =  threshold_function(tt[i]-eps) * np.sin(theta[i, 0])*np.sin(theta[i, 1])*np.sin(theta[i, 2])
                        fixed = 1/(np.sqrt(s_v2/sigma**2 * (tt[i] - eps) + 1))
                        exponent0 = -0.5*drift_vec[i, 0]**2/s_v2 + 0.5*(x0 * s_v2/sigma**2 + drift_vec[i, 0])**2 / (s_v2 * (s_v2/sigma**2 * (tt[i] - eps) + 1))
                        exponent1 = -0.5*drift_vec[i, 1]**2/s_v2 + 0.5*(x1 * s_v2/sigma**2 + drift_vec[i, 1])**2 / (s_v2 * (s_v2/sigma**2 * (tt[i] - eps) + 1))
                        exponent2 = -0.5*drift_vec[i, 2]**2/s_v2 + 0.5*(x2 * s_v2/sigma**2 + drift_vec[i, 2])**2 / (s_v2 * (s_v2/sigma**2 * (tt[i] - eps) + 1))
                        exponent3 = -0.5*drift_vec[i, 3]**2/s_v2 + 0.5*(x3 * s_v2/sigma**2 + drift_vec[i, 3])**2 / (s_v2 * (s_v2/sigma**2 * (tt[i] - eps) + 1))

                        integrand = fixed**4 * np.exp(exponent0 + exponent1 + exponent2 + exponent3) * np.interp(tt[i]-eps, T, fpt_z)/s_t
                        density = trapz_1d(integrand, eps) * (0.5/np.pi**2)
                        if density > 0.1**14:
                            log_density[i] = np.log(density)

        log_density[rt - ndt <= 0] = np.log(0.1**14)
        log_density = np.maximum(log_density, np.log(0.1**14))
            
        return log_density
    

class ProjectedHyperSphericalDiffusionModel:
    '''
    Projected Hyper-Spherical Diffusion Model
    '''
    def __init__(self, threshold_dynamic='fixed'):
        self.name = 'Projected Hyper-Spherical Diffusion Model'
        
        if threshold_dynamic in ['fixed', 'linear', 'exponential', 'hyperbolic', 'custom']:
            self.threshold_dynamic = threshold_dynamic
        else:
            raise ValueError("\'threshold_dynamic\' must be one of \'fixed\', \'linear\', \'exponential\', \'hyperbolic\', or \'custom\'. However, got \'{}\'".format(threshold_dynamic))

    def simulate(self, drift_vec, ndt, threshold=1, decay=0, threshold_function=None, starting_point=np.zeros(3), s_v=0, s_t=0, sigma=1, dt=0.001, n_sample=1):
        '''
        Simulate data from the Projected Hyper-Spherical Diffusion Model

        Parameters
        ----------
        drift_vec : array-like, shape (3,) or (n_samples, 3)
            The drift vector [drift_x, drift_y, drift_z]. Note that drift_z must be non-negative, as it represents the projection onto the upper hemisphere.
        ndt : float or array-like with the shape of (n_samples,)
            The non-decision time
        threshold : float or array-like with the shape of (n_samples,)
            The decision threshold (default is 1)
        decay : float or array-like with the shape of (n_samples,)
            The threshold decay rate (default is 0)
        threshold_function : callable, if threshold_dynamic is 'custom'
            A function that takes time t and returns the threshold at time t
        starting_point : array_like, shape (3,) or (n_samples, 3), optional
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
                RT[n], Choice[n, :] = simulate_PHSDM_trial(threshold[n], drift_vec[n, :].astype(np.float64), ndt[n],
                                                           threshold_dynamic=self.threshold_dynamic, 
                                                           decay=decay[n], starting_point=starting_point[n, :].astype(np.float64),
                                                           s_v=s_v, s_t=s_t, sigma=sigma, dt=dt)
        else:
            for n in range(n_sample):
                RT[n], Choice[n, :] = simulate_custom_threshold_PHSDM_trial(threshold_function,
                                                                            drift_vec[n, :].astype(np.float64), ndt[n],
                                                                            starting_point=starting_point[n, :].astype(np.float64), 
                                                                            s_v=s_v, s_t=s_t, sigma=sigma, dt=dt)
        return pd.DataFrame(np.c_[RT, Choice], columns=['rt', 'response1', 'response2'])

    def joint_lpdf(self, rt, theta, drift_vec, ndt, threshold, decay=0,
                   threshold_function=None, dt_threshold_function=None,
                   s_v=0, s_t=0, sigma=1, approximation_step=0.01):
        """Joint log density of RT and projected direction for a centered start.

        Parameters
        ----------
        rt : array-like, shape (n,)
            Observed response times.
        theta : array-like, shape (n, 2)
            Polar angles (alpha, beta) in [0, pi] of (w, z, hypot(x, y)).
        drift_vec : array-like, shape (3,) or (n, 3)
            Mean drift [mu_w, mu_z, eta], where eta is the magnitude in (x, y).
        ndt : float or array-like, shape (n,)
            Lower bound of the non-decision time.
        threshold, decay : float
            Initial radius and decay rate for built-in boundaries.
        threshold_function, dt_threshold_function : callable, optional
            Radius and its time derivative, required for a custom boundary.
        s_v : float
            Standard deviation of independent Gaussian drift variability in
            each of the four underlying coordinates.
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
        valid = (elapsed > 0) & np.all((theta > 0) & (theta < np.pi), axis=1)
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
            options = dict(q=4 * sigma2, z=1e-6, sigma=2 * sigma2,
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

        # Integrating out the unobserved azimuth on S^3 contributes
        # transverse/pi per unit hemisphere area and a modified Bessel I0.
        alpha, beta = theta[valid].T
        transverse = np.sin(alpha) * np.sin(beta)
        log_area = np.log(transverse / np.pi)
        mu_w, mu_z, eta = drift_vec[valid].T
        axial_dot = mu_w * np.cos(alpha) + mu_z * np.sin(alpha) * np.cos(beta)
        mu_squared = mu_w**2 + mu_z**2 + eta**2

        def decision_lpdf(t):
            """Evaluate the projected density before adding non-decision time."""
            if dynamics == "fixed":
                a = threshold
                scale = sigma2 / a**2
                scaled = t * scale
                weight = np.clip((scaled - 0.002) / 0.018, 0.0, 1.0)
                short = scale * hsdm_short_t_fpt_z(scaled, scale * 1e-8)
                long = hsdm_long_t_fpt_z(t, a, sigma=sigma)
                # Only the fixed-radius 4-D series needs the factor 1/2.
                fpt = 0.5 * ((1 - weight) * short + weight * long)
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

            # Average the drift tilt over the four Gaussian components.
            variance = sigma2 + sv2 * t
            exponent = (a * axial_dot - 0.5 * t * mu_squared
                        + 0.5 * sv2 * a**2 / sigma2) / variance
            argument = a * eta * transverse / variance
            log_bessel = np.log(i0e(argument)) + np.abs(argument)
            with np.errstate(divide="ignore"):
                return (np.log(np.maximum(fpt, 0.0)) + log_area + log_bessel
                        + exponent - 2 * np.log1p(sv2 * t / sigma2))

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
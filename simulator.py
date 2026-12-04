import numpy as np
from scipy.special import erf

from dataclasses import dataclass

@dataclass(slots=True)
class Theta:
    """ПАРАМЕТРЫ РЕКОНСТРУКЦИИ (динамические, меняются от события к событию)"""
    theta: float
    phi: float
    Xg: float
    Yg: float
    E: float
    xi_t: float
    A: float
    l1: float

    def update(self, **kwargs):
        """Точечное обновление отдельных параметров без пересоздания объекта"""
        for key, value in kwargs.items():
            setattr(self, key, value)

class Eta:
    """КАЛИБРОВОЧНЫЕ ПАРАМЕТРЫ"""
    def __init__(self, N, K, k, t_GTU, Y_fl, S_D, F, s_psf, z0, e_PD, e_el):
        self.N = N
        self.K = K
        self.k = k
        self.t_GTU = t_GTU
        self.Y_fl = Y_fl
        self.S_D = S_D
        self.F = F
        self.sigma_psf = s_psf
        self.z0 = z0
        self.e_PD = e_PD
        self.e_el = e_el

        self.c = 299792458
        self.rho0= 1.225
        self.RT_ug= 8400.0

        self.a = 1.7
        self.b = 0.76
        self.E1 = 1.45e9
        self.Ec = 81e6
        self.X0 = 37.15

class Distortion:
    def __init__(self, noise_level=0.01, nsb_pe=1.5, dark_current_pe=0.2, gain_mean=5.0, gain_sigma=0.5, pedestal=100.0, thermal_readout_sigma=3.0):
        self.noise_level = noise_level
        self.nsb_pe = nsb_pe
        self.dark_current_pe = dark_current_pe
        self.gain_mean = gain_mean
        self.gain_sigma = gain_sigma
        self.pedestal = pedestal
        self.thermal_readout_sigma = thermal_readout_sigma

class Detector:
    """Модель детектора"""
    def __init__(self, Eta_params: Eta, Intensity_model='T_atm'):
        self.Intensity_model = Intensity_model
        self.is_distorted = False

        self.__dict__.update(Eta_params.__dict__)

        self.Delta = np.sqrt(self.S_D) / self.N

    def update_Theta(self, Theta_params: Theta):
        self.Theta = Theta_params
        self.theta = Theta_params.theta
        self.phi = Theta_params.phi
        self.Xg = Theta_params.Xg
        self.Yg = Theta_params.Yg
        self.E = Theta_params.E
        self.xi_t = Theta_params.xi_t
        self.A = Theta_params.A
        self.l1 = Theta_params.l1

        self.tg = self.z0 / (self.c * np.cos(self.theta)) + self.xi_t
        self.X1 = self.rho0 * self.RT_ug / np.cos(self.theta) * np.exp(-self.l1 / self.RT_ug) / 10
       

    def T_atm_Intensity(self, t):
        """Кривая свечения"""

        h_atm = 10 ** 5
        # Глубина атмосферы [кг/м^2] от времени
        X = self.rho0 * self.RT_ug / np.cos(self.theta) * np.exp(-(self.z0 - self.c * t * np.cos(self.theta)) / (self.RT_ug))

        xi_max = self.a + self.b * np.log(self.E / self.Ec - np.log(self.A))

        xi = (X / 10 - self.X1) / self.X0
        xi_safe = np.maximum(xi, 1e-12)

        s = 2.0 * xi_safe / (xi_max + xi_safe)

        arg_exp = (xi - xi_max - 2 * xi * np.log(s))
        arg_exp = np.clip(arg_exp, -700, 700)

        S = self.E / self.E1 * np.exp(arg_exp)
        S = np.where((xi > 0) & (t < self.tg), S, 0.0)

        return S

    def Gauss_Intensity(self, t):
        """Гауссовская кривая свечения"""
        t0 = self.tg - 10e-6 
        sigma_t = 15e-6
        S = self.E * 1e-10 * np.exp(-((t - t0)**2) / (2 * sigma_t**2))
        return S

    def output_data(self, Theta_params: Theta | None = None):
            if Theta_params is not None:
                self.update_Theta(Theta_params)
            elif self.Theta is None:
                raise ValueError("Сначала передайте Theta через update_theta() или аргумент output_data().")
            
            t = np.linspace(self.tg - self.k * self.t_GTU, self.tg, self.K)
            t = t.reshape(self.K, 1, 1)
            tau = self.k / self.K * self.t_GTU
            
            delta_z = self.c * t * np.cos(self.theta)
            delta_z = np.maximum(delta_z, 1e-9)
            
            proj_len = self.z0 * np.tan(self.theta) - self.c * t * np.sin(self.theta)
            x_t = self.Xg + proj_len * np.cos(self.phi)
            y_t = self.Yg + proj_len * np.sin(self.phi)
            
            R2 = x_t**2 + y_t**2 + delta_z**2
            Omega_t = self.S_D * delta_z / (R2 ** 1.5)
    #        Omega_t = self.S_eff * cos(gamma) /R^2
    
            if self.Intensity_model == 'T_atm':
                I0_t = (Omega_t / (4 * np.pi)) * self.T_atm_Intensity(t) * self.Y_fl * self.c * tau * self.e_PD * self.e_el	
                
            elif self.Intensity_model == 'Gauss':
                I0_t = (Omega_t / (4 * np.pi)) * self.Gauss_Intensity(t) * self.Y_fl * self.c * tau * self.e_PD * self.e_el
            
            x_D_prime = self.F * x_t / delta_z
            y_D_prime = self.F * y_t / delta_z
            
            sqrt2_sigma = np.sqrt(2) * self.sigma_psf
    
            idx = np.arange(self.N) - self.N / 2
            i_x = idx[None, :]
            i_y = idx[:, None]
            
            x_left  = (self.Delta * i_x[None, :, :] - x_D_prime) / sqrt2_sigma
            x_right = (self.Delta * (i_x[None, :, :] + 1) - x_D_prime) / sqrt2_sigma
            erf_diff_x = erf(x_right) - erf(x_left)
            
            y_left  = (self.Delta * i_y[None, :, :] - y_D_prime) / sqrt2_sigma
            y_right = (self.Delta * (i_y[None, :, :] + 1) - y_D_prime) / sqrt2_sigma
            erf_diff_y = erf(y_right) - erf(y_left)
    
            T = (t + np.sqrt(R2) / self.c).ravel()
            T_G = self.tg + np.sqrt(self.Xg ** 2 + self.Yg ** 2 + self.z0 ** 2) / self.c
            T_start = T_G - self.k * self.t_GTU
    
            k_idx = np.floor((T - T_start) / self.t_GTU).astype(np.int64)
            valid = (k_idx >= 0) & (k_idx < self.k)
    
            int_f = 0.25 * erf_diff_x * erf_diff_y
            I_out = I0_t * int_f
    
            S = np.zeros((self.k, self.N, self.N), dtype=I_out.dtype)
            np.add.at(S, k_idx[valid], I_out[valid])
    
            return S
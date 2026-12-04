import os
import h5py

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

from simulator import *

def make_h5_file(
        n_events,
        name,
        filepath: str = '/data',
        K = 512,
        k = 128,
        N = 32,
        min_theta = 20,
        max_theta = 75
):
    os.makedirs(os.path.dirname(filepath), exist_ok=True)

    with h5py.File(name = name, mode = 'w') as f:
        # Создаем датасеты
        dset_x = f.create_dataset(name = "events", shape = (n_events, k, N, N), dtype = "float32", chunks = (1, k, N, N))
        dset_E = f.create_dataset(name = "E", shape = (n_events, ), dtype = "float64")
        dset_theta = f.create_dataset(name = "theta", shape = (n_events, ), dtype = "float32")
        dset_phi = f.create_dataset(name = "phi", shape = (n_events, ), dtype = "float32")

        # Генерируем параметры события из равномерного распределения
        logE = np.random.uniform(19, 21, n_events)
        E = 10 ** logE

        cos_theta = np.random.uniform(np.cos(np.radians(max_theta)), np.cos(np.radians(min_theta)), n_events)
        theta = np.arccos(cos_theta)

        phi = np.random.uniform(0, 2 * np.pi, n_events)

        Xg, Yg = np.random.uniform(-1, 1, (2, n_events)) * 10 ** 4

        xi_t = np.random.normal(2e-6, 0.5e-6, n_events)

        # Инициализируем детектор
        Eta_params = Eta(N=N, K=K, k=k, t_GTU=2e-6, Y_fl=4.5, S_D=5, F=10, s_psf=0.003, z0=4e5, e_PD=0.35, e_el=0.8)
        detector = Detector(Eta_params, Intensity_model='T_atm')

        # Генерируем датасет событий
        for event in range(n_events):
            Theta_params = Theta(theta=theta[event], phi=phi[event], Xg=Xg[event], Yg=Yg[event], E=E[event], xi_t=xi_t[event], A=1, l1=3e5)

            dset_x[event] = detector.output_data(Theta_params)
            dset_E[event] = E[event]
            dset_theta[event] = theta[event]
            dset_phi[event] = phi[event]

class ShowerDataset(Dataset):
    def __init__(
        self,
        h5_path: str,
        noise_fn=None,
        preload_to_ram: bool = False,
    ):
        self.h5_path = h5_path
        self.noise_fn = noise_fn
        self.preload_to_ram = preload_to_ram
        self.h5_file = None 

        with h5py.File(self.h5_path, "r") as f:
            self.length = f["events"].shape[0]
            if preload_to_ram:
                # Если датасет < 2 ГБ, держим его целиком в RAM для максимальной скорости
                self.events = f["events"][:]
                self.E = f["E"][:]
                self.theta = f["theta"][:]
                self.phi = f["phi"][:]

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        if self.preload_to_ram:
            events = self.events[idx].copy()
            E = self.E[idx]
            theta = self.theta[idx]
            phi = self.phi[idx]
        else:
            if self.h5_file is None:
                self.h5_file = h5py.File(self.h5_path, "r")
            events = self.h5_file["events"][idx]
            E = self.h5_file["E"][idx]
            theta = self.h5_file["theta"][idx]
            phi = self.h5_file["phi"][idx]

        # Шум "на лету" (только для train)
        if self.noise_fn is not None:
            events = self.noise_fn(events)

        # Логарифмическое сжатие интенсивности пикселе
        events = np.log1p(np.clip(events, 0.0, None)).astype(np.float32)

        # Целевые величины: log10(E) и единичный вектор направления (nx, ny, nz)
        logE = np.log10(E).astype(np.float32)
        sin_t = np.sin(theta)
        true_dir = np.array(
            [sin_t * np.cos(phi), sin_t * np.sin(phi), np.cos(theta)],
            dtype=np.float32,
        )

        return (
            torch.from_numpy(events),                # (K, 32, 32)
            torch.tensor(logE, dtype = torch.float32), # ()
            torch.tensor(true_dir, dtype = torch.float32),              # (3,)
        )

class FastShowerDataset(Dataset):
    def __init__(
        self,
        h5_path: str,
        noise_fn=None,
        e_mean=None,
        e_std=None
    ):
        self.h5_path = h5_path
        self.noise_fn = noise_fn
        self.h5_file = None 

        with h5py.File(self.h5_path, "r") as f:
            self.length = f["events"].shape[0]

            # Читаем в формате float16, чтобы не перегружать RAM
            events = np.asarray(f["events"][:], dtype = np.float32)
            if self.noise_fn is None:
                events = np.log1p(np.clip(events, 0.0, None)).astype(np.float32)
            else:
                events = np.clip(events, -65500.0, 65500.0)

            self.events = events.astype(np.float16)

            E = np.asarray(f["E"][:], dtype = np.float64)
            theta = np.asarray(f["theta"][:], dtype = np.float32)
            phi = np.asarray(f["phi"][:], dtype = np.float32)

        # Центрирование логарифма энергии
        logE = np.log10(E).astype(np.float64)
        self.e_mean = float(logE.mean()) if e_mean is None else float(e_mean)
        self.e_std = float(logE.std()) if e_std is None else float(e_std)

        self.logE_norm = ((logE - self.e_mean) / self.e_std).astype(np.float32)

        sin_t = np.sin(theta)
        self.true_dir = np.stack(
            [sin_t * np.cos(phi), sin_t * np.sin(phi), np.cos(theta)],
            axis=-1,
            dtype=np.float32
        )

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        logE_norm = self.logE_norm[idx]
        true_dir = self.true_dir[idx]
        event = self.events[idx].copy()

        if self.noise_fn is not None:
            event = self.noise_fn(event.astype(np.float32))
            event = np.log1p(np.clip(event, 0.0, None)).astype(np.float32)

        return (
            torch.from_numpy(event, ),                # (K, 32, 32)
            torch.tensor(logE_norm, dtype = torch.float32), # ()
            torch.tensor(true_dir, dtype = torch.float32),              # (3,)
        )
# %%
import random
from typing import Optional, Tuple, Union, List

import numpy as np
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optims
import torch.nn.functional as F

device = torch.device(
    "cuda" if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available()
    else "cpu"
)
print(device)

# %%
def set_global_seed(seed: int) -> None:
    """Set global seed for reproducibility.
    :param int seed: Seed to be set
    """
    random.seed(seed)
    np.random.seed(seed)
    
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

set_global_seed(42)

# %% [markdown]
# На вход будут подаваться тензоры $S[i, j, k]$, $i, j \in \overline{1, N}$ $-$ дискретизованные координаты на матрице детектора, $k \in \overline{1, K}$ $-$ дискретизованное время. $N^2, K$ $-$ количество каналов детектора и разбиений временного интервала моделирования соответсвенно. 
# 
# Архитектура нейронной сети будет состоять из сети эмбеддиинга и нейросети, предназначенной для непосредственной реконструкции параметров ШАЛ.
# 
# В качестве сети эмбеддинга рассматривается сеть с архитектурой $\text{CNN}$. Временные срезы $S[:, :, k]$ будут передаваться сети батчами, на которых она будет извлекать фичи и преобразовывать их к некоторым векторам: $S[:, :, k] \in \mathbb{R}^{N \times N} \mapsto v_k \in \mathbb{R}^D$, $D$ $-$ размерность итогового представления.
# 
# Выборка векторов $\{v_k\}_{k = 1}^K$ будет передаваться реконструирующей сети с архитектурой $\text{RNN}$, которая и будет восстанавливать параметры ШАЛ.

# %%

# %% [markdown]
# Функция потерь и функция перевода вектора направления в углы
# 

# %%
def shower_loss(pred_logE, pred_dir, true_logE, true_dir, lambda_e: float = 1.0):
    # Хордальная потеря на единичной сфере: ||n_hat - n_true||^2
    loss_dir = ((pred_dir - true_dir) ** 2).sum(dim=-1).mean()
    
    # Потеря по логарифму энергии (можно заменить на F.mse_loss)
    loss_e = F.smooth_l1_loss(pred_logE, true_logE, beta=0.2)
    
    total_loss = loss_dir + lambda_e * loss_e
    return total_loss, loss_dir.detach(), loss_e.detach()


def vec_to_angles(vec):
    """Обратный перевод единичного вектора (B, 3) в (theta, phi) в радианах."""
    nz = torch.clamp(vec[:, 2], -1.0, 1.0)
    theta = torch.acos(nz)
    phi = torch.atan2(vec[:, 1], vec[:, 0]) % (2.0 * torch.pi)
    return theta, phi

# %% [markdown]
# Цикл обучения сети

# %%
def train_epoch(
    network,
    train_loader,
    optimizer,
    lambda_e=1.0,
    max_grad_norm=1.0,
):
    """Одна эпоха обучения с подсчётом лоссов и физических метрик на трейне."""
    Loss = 0.0
    Direction_loss = 0.0
    E_loss = 0.0
    dir_err_sum = 0.0
    E_rel_err_sum = 0.0
    n_samples = 0

    network.train()
    for x, logE_true, direction_true in train_loader:
        x = x.to(device)
        logE_true = logE_true.to(device)
        direction_true = direction_true.to(device)
        batch_size = x.size(0)

        optimizer.zero_grad()

        logE_pred, direction_pred = network(x)
        loss, d_loss, e_loss = shower_loss(
            logE_pred, direction_pred, logE_true, direction_true, lambda_e
        )

        loss.backward()
        torch.nn.utils.clip_grad_norm_(network.parameters(), max_grad_norm)
        optimizer.step()

        Loss += loss.item() * batch_size
        Direction_loss += d_loss.item() * batch_size
        E_loss += e_loss.item() * batch_size
        n_samples += batch_size

        with torch.no_grad():
            cos_ang = (direction_pred * direction_true).sum(dim=-1).clamp(-1.0, 1.0)
            dir_err_sum += torch.rad2deg(torch.acos(cos_ang)).sum().item()

            E_pred = 10.0 ** logE_pred
            E_true = 10.0 ** logE_true
            E_rel_err_sum += (torch.abs(E_pred - E_true) / E_true).sum().item()

    return {
        "loss": Loss / n_samples,
        "loss_dir": Direction_loss / n_samples,
        "loss_e": E_loss / n_samples,
        "dir_err_deg": dir_err_sum / n_samples,
        "E_rel_err": E_rel_err_sum / n_samples,
    }


@torch.no_grad()
def val_epoch(
    network,
    val_loader,
    lambda_e=1.0,
):
    """Валидация с расчётом угловой ошибки (в градусах) и относительной ошибки энергии."""
    Loss = 0.0
    Direction_loss = 0.0
    E_loss = 0.0
    n_samples = 0

    dir_acc = []
    E_acc = []

    network.eval()
    for x, logE_true, direction_true in val_loader:
        x = x.to(device, dtype = torch.float32)
        logE_true = logE_true.to(device, dtype = torch.float32)
        direction_true = direction_true.to(device, dtype = torch.float32)
        batch_size = x.size(0)

        logE_pred, direction_pred = network(x)
        loss, d_loss, e_loss = shower_loss(
            logE_pred, direction_pred, logE_true, direction_true, lambda_e
        )

        Loss += loss.item() * batch_size
        Direction_loss += d_loss.item() * batch_size
        E_loss += e_loss.item() * batch_size
        n_samples += batch_size

        # Угловая ошибка между единичными векторами в градусах
        cos_ang = (direction_pred * direction_true).sum(dim=-1).clamp(-1.0, 1.0)
        ang_err_deg = torch.rad2deg(torch.acos(cos_ang))
        dir_acc.append(ang_err_deg.cpu())

        # Относительная ошибка по энергии
        E_pred = 10.0 ** logE_pred
        E_true = 10.0 ** logE_true
        rel_E_err = torch.abs(E_pred - E_true) / E_true
        E_acc.append(rel_E_err.cpu())

    all_dir_err = torch.cat(dir_acc)
    all_E_err = torch.cat(E_acc)

    metrics = {
        "loss": Loss / n_samples,
        "loss_dir": Direction_loss / n_samples,
        "loss_e": E_loss / n_samples,
        "dir_err_deg": all_dir_err.mean().item(),
        "dir_err_med_deg": torch.median(all_dir_err).item(),
        "E_rel_err": all_E_err.mean().item(),
    }

    print(
        f"Val | Loss: {metrics['loss']:.4f} "
        f"(dir: {metrics['loss_dir']:.4f}, E: {metrics['loss_e']:.4f}) | "
        f"Angle err: {metrics['dir_err_deg']:.2f}° (med: {metrics['dir_err_med_deg']:.2f}°) | "
        f"Rel E err: {100.0 * metrics['E_rel_err']:.1f}%"
    )

    return metrics

def plot_learning_curves(history: dict, save_path: str = None):
    """Строит кривые обучения для train и validation по словарю history."""
    epochs = range(1, len(history["train"]) + 1)

    train_loss = [m["loss"] for m in history["train"]]
    val_loss = [m["loss"] for m in history["val"]]

    train_dir_loss = [m["loss_dir"] for m in history["train"]]
    val_dir_loss = [m["loss_dir"] for m in history["val"]]

    train_e_loss = [m["loss_e"] for m in history["train"]]
    val_e_loss = [m["loss_e"] for m in history["val"]]

    train_ang = [m["dir_err_deg"] for m in history["train"]]
    val_ang = [m["dir_err_deg"] for m in history["val"]]
    val_ang_med = [m["dir_err_med_deg"] for m in history["val"]]

    train_e_err = [100.0 * m["E_rel_err"] for m in history["train"]]
    val_e_err = [100.0 * m["E_rel_err"] for m in history["val"]]

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    # 1. Общая функция потерь
    ax = axes[0, 0]
    ax.plot(epochs, train_loss, "o-", label="Train Loss")
    ax.plot(epochs, val_loss, "s-", label="Val Loss")
    ax.set_title("Общая функция потерь (Total Loss)")
    ax.set_xlabel("Эпоха")
    ax.set_ylabel("Loss")
    ax.grid(True, alpha=0.3)
    ax.legend()

    # 2. Компоненты потерь (направление и энергия)
    ax = axes[0, 1]
    ax.plot(epochs, train_dir_loss, "o--", label="Train Dir Loss")
    ax.plot(epochs, val_dir_loss, "s-", label="Val Dir Loss")
    ax.plot(epochs, train_e_loss, "^--", label="Train Energy Loss")
    ax.plot(epochs, val_e_loss, "d-", label="Val Energy Loss")
    ax.set_title("Компоненты потерь (Направление и Энергия)")
    ax.set_xlabel("Эпоха")
    ax.set_ylabel("Loss")
    ax.grid(True, alpha=0.3)
    ax.legend()

    # 3. Угловая ошибка в градусах
    ax = axes[1, 0]
    ax.plot(epochs, train_ang, "o--", label="Train Mean (°)")
    ax.plot(epochs, val_ang, "s-", label="Val Mean (°)")
    ax.plot(epochs, val_ang_med, "^:", label="Val Median (°)")
    ax.set_title("Угловая ошибка направления")
    ax.set_xlabel("Эпоха")
    ax.set_ylabel("Ошибка, градусы")
    ax.grid(True, alpha=0.3)
    ax.legend()

    # 4. Относительная ошибка по энергии
    ax = axes[1, 1]
    ax.plot(epochs, train_e_err, "o--", label="Train ΔE / E (%)")
    ax.plot(epochs, val_e_err, "s-", label="Val ΔE / E (%)")
    ax.set_title("Относительная ошибка энергии")
    ax.set_xlabel("Эпоха")
    ax.set_ylabel("Ошибка, %")
    ax.grid(True, alpha=0.3)
    ax.legend()

    plt.tight_layout()
    if save_path is not None:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def train_val(
    network,
    n_epochs,
    optimizer,
    train_loader,
    val_loader,
    lambda_e=1.0,
    plot=True,
    save_plot_path=None,
):
    """Полный цикл обучения и валидации с отрисовкой кривых обучения."""
    history = {"train": [], "val": []}

    print("Epoch 0:")
    val_epoch(network, val_loader, lambda_e)

    for epoch in range(1, n_epochs + 1):
        train_metrics = train_epoch(network, train_loader, optimizer, lambda_e)
        print(
            f"Epoch {epoch:02d} | Train Loss: {train_metrics['loss']:.4f}",
            end=" | ",
            flush=True,
        )
        val_metrics = val_epoch(network, val_loader, lambda_e)

        history["train"].append(train_metrics)
        history["val"].append(val_metrics)

    if plot:
        plot_learning_curves(history, save_path=save_plot_path)

    return history
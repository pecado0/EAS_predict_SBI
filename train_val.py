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
    e_std=1.0,
):
    """Одна эпоха обучения с подсчётом лоссов и физических метрик на трейне."""
    Loss = 0.0
    Direction_loss = 0.0
    E_loss = 0.0
    dir_err_sum = 0.0
    logE_err_sum = 0.0
    n_samples = 0

    network.train()
    for x, logE_true, direction_true in train_loader:
        x = x.to(device, dtype=torch.float32)
        logE_true = logE_true.to(device, dtype=torch.float32)
        direction_true = direction_true.to(device, dtype=torch.float32)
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

            # Абсолютная ошибка по логарифму энергии |Δ log10(E)|
            logE_err_sum += (torch.abs(logE_pred - logE_true) * e_std).sum().item()

    return {
        "loss": Loss / n_samples,
        "loss_dir": Direction_loss / n_samples,
        "loss_e": E_loss / n_samples,
        "dir_err_deg": dir_err_sum / n_samples,
        "logE_mae": logE_err_sum / n_samples,
    }



@torch.no_grad()
def val_epoch(
    network,
    val_loader,
    lambda_e=1.0,
    e_std=1.0,
):
    """Валидация с расчётом угловой ошибки (в градусах) и ошибки по log10(E)."""
    Loss = 0.0
    Direction_loss = 0.0
    E_loss = 0.0
    n_samples = 0

    dir_acc = []
    logE_acc = []

    network.eval()
    for x, logE_true, direction_true in val_loader:
        x = x.to(device, dtype=torch.float32)
        logE_true = logE_true.to(device, dtype=torch.float32)
        direction_true = direction_true.to(device, dtype=torch.float32)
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

        # Абсолютная ошибка по логарифму энергии |Δ log10(E)|
        logE_err = torch.abs(logE_pred - logE_true) * e_std
        logE_acc.append(logE_err.cpu())

    all_dir_err = torch.cat(dir_acc)
    all_logE_err = torch.cat(logE_acc)

    metrics = {
        "loss": Loss / n_samples,
        "loss_dir": Direction_loss / n_samples,
        "loss_e": E_loss / n_samples,
        "dir_err_deg": all_dir_err.mean().item(),
        "dir_err_med_deg": torch.median(all_dir_err).item(),
        "logE_mae": all_logE_err.mean().item(),
        "logE_med": torch.median(all_logE_err).item(),
    }

    print(
        f"Val | Loss: {metrics['loss']:.4f} "
        f"(dir: {metrics['loss_dir']:.4f}, E: {metrics['loss_e']:.4f}) | "
        f"Angle err: {metrics['dir_err_deg']:.2f}° (med: {metrics['dir_err_med_deg']:.2f}°) | "
        f"|Δlog10(E)|: {metrics['logE_mae']:.4f} (med: {metrics['logE_med']:.4f})"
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

    train_logE_err = [m["logE_mae"] for m in history["train"]]
    val_logE_err = [m["logE_mae"] for m in history["val"]]
    val_logE_med = [m["logE_med"] for m in history["val"]]


    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    # 1. Общая функция потерь
    ax = axes[0, 0]
    ax.plot(epochs, train_loss, "o-", label="Train Loss")
    ax.plot(epochs, val_loss, "s-", label="Val Loss")
    ax.set_title("Общая функция потерь (Total Loss)")
    ax.set_xlabel("Эпоха")
    ax.set_ylabel("Loss")
    ax.grid(True, alpha=0.3)
    ax.set(ylim = (0, 1))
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
    ax.set(ylim = (0, 1))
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
    ax.set(ylim = (0, 13))
    ax.legend()

    # 4. Ошибка по логарифму энергии |Δ log10(E)|
    ax = axes[1, 1]
    ax.plot(epochs, train_logE_err, "o--", label="Train MAE |Δlog10(E)|")
    ax.plot(epochs, val_logE_err, "s-", label="Val MAE |Δlog10(E)|")
    ax.plot(epochs, val_logE_med, "^:", label="Val Median |Δlog10(E)|")
    ax.set_title("Ошибка по логарифму энергии")
    ax.set_xlabel("Эпоха")
    ax.set_ylabel("|Δlog10(E)|")
    ax.grid(True, alpha=0.3)
    ax.set(ylim = (0, 1))
    ax.legend()

    plt.tight_layout()
    if save_path is not None:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


import os
import json


def train_val(
    network,
    n_epochs,
    optimizer,
    train_loader,
    val_loader,
    lambda_e=1.0,
    e_std=1.0,
    plot=True,
    save_plot_path=None,
    log_file: Optional[str] = None,
):
    """Полный цикл обучения и валидации с сохранением восстанавливаемого лога в txt."""
    history = {"train": [], "val": []}

    def write_record(record: dict):
        if log_file is not None:
            with open(log_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")

    if log_file is not None:
        log_dir = os.path.dirname(log_file)
        if log_dir:
            os.makedirs(log_dir, exist_ok=True)
        with open(log_file, "w", encoding="utf-8") as f:
            f.write(
                f"# epochs={n_epochs} | lambda_e={lambda_e} | e_std={e_std}\n"
            )

    print("Epoch 0:")
    val0 = val_epoch(network, val_loader, lambda_e, e_std=e_std)
    write_record({"epoch": 0, "val": val0})

    for epoch in range(1, n_epochs + 1):
        train_metrics = train_epoch(
            network, train_loader, optimizer, lambda_e, e_std=e_std
        )
        print(
            f"Epoch {epoch:02d} | Train Loss: {train_metrics['loss']:.4f}",
            end=" | ",
            flush=True,
        )
        val_metrics = val_epoch(network, val_loader, lambda_e, e_std=e_std)

        write_record({
            "epoch": epoch,
            "train": train_metrics,
            "val": val_metrics,
        })

        history["train"].append(train_metrics)
        history["val"].append(val_metrics)

    if plot:
        plot_learning_curves(history, save_path=save_plot_path)

    return history


def load_history_from_log(log_file: str) -> dict:
    """Восстанавливает словарь history из txt-лога для передачи в plot_learning_curves."""
    history = {"train": [], "val": []}

    with open(log_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            record = json.loads(line)
            if "train" in record and "val" in record:
                history["train"].append(record["train"])
                history["val"].append(record["val"])

    return history

def save_checkpoint(
    path: str,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    val_loss: float,
    dataset=None,
):
    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "val_loss": val_loss,
    }
    # Сохраняем статистики датасета, чтобы при дообучении или тесте масштабы совпадали
    if dataset is not None:
        checkpoint["e_mean"] = getattr(dataset, "e_mean", 0.0)
        checkpoint["e_std"] = getattr(dataset, "e_std", 1.0)
        checkpoint["noise_thr"] = getattr(dataset, "noise_thr", None)

    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save(checkpoint, path)

def load_checkpoint(
    path: str,
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    device: torch.device = device,
):
    # map_location гарантирует перенос всех тензоров на нужное устройство (включая mps)
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model.to(device)
    model.load_state_dict(checkpoint["model_state_dict"])

    if optimizer is not None and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    return checkpoint

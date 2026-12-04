import torch
import torch.nn as nn
import torch.optim as optims
import torch.nn.functional as F

class PatchCords(nn.Module):
    def __init__(self, H = 16, W = 16):
        super().__init__()

        pos_x = torch.linspace(-1.0, 1.0, W)
        pos_y = torch.linspace(-1.0, 1.0, H)
        grid_y, grid_x = torch.meshgrid(pos_y, pos_x, indexing="ij")
        self.register_buffer("grid_x", grid_x.reshape(1, 1, H * W))
        self.register_buffer("grid_y", grid_y.reshape(1, 1, H * W))

    def forward(self, features):
        BK, C, H, W = features.shape
        features_flatten = features.reshape(BK, C, H * W)
        weights = torch.softmax(features_flatten, dim = -1)

        x = (weights * self.grid_x).sum(dim = -1)
        y = (weights * self.grid_y).sum(dim = -1)
        peak_val = torch.amax(features_flatten, dim = -1)
        mean_val = torch.mean(features_flatten, dim = -1)

        return torch.cat([x, y, peak_val, mean_val], dim=-1)

class EmbaddingCNN(nn.Module):
    def __init__(self, in_channels = 1, N = 32):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels = in_channels, out_channels = 16, kernel_size = 3, padding = 1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace = True),
            nn.Conv2d(in_channels = 16, out_channels = 32, kernel_size = 3, padding = 1, stride = 2),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace = True),
            nn.Conv2d(in_channels = 32, out_channels = 64, kernel_size = 3, padding = 1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace = True)
        )
        #self.encoder_head = PatchCords(H = 16, W = 16)

        with torch.no_grad():
            dummy = torch.zeros(2, in_channels, N, N)
            self.cnn_out_shape = self.encoder(dummy).flatten(1).shape[-1]

    def forward(self, x):
        if x.ndim == 4:
            x = x.unsqueeze(2)

        B, K, C, H, W = x.shape
        x = x.reshape(B * K, C, H, W)

        emb = self.encoder(x)
        #emb = self.encoder_head(emb)
        emb = emb.reshape(B, K, -1)

        return emb

class Dense(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.out_dim = out_dim

        self.mlp = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.GELU()
        )

    def forward(self, x):
        x_out = self.mlp(x)

        return x_out


# %%
class EmbaddingRNN(nn.Module):
    def __init__(
        self,
        input_size: int,
        hidden_size: int = 64,
        num_layers: int = 1,
        bidirectional: bool = True,
    ):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=bidirectional,
        )

        self.out_dim = hidden_size * (2 if bidirectional else 1)
        """
        self.mha = nn.MultiheadAttention(
            embed_dim=self.out_dim,
            num_heads=1,
            batch_first=True
        )
        """
        # Нормируем вектор события по батчу B перед головой регрессии
        self.out_bn = nn.BatchNorm1d(self.out_dim)

    def forward(self, x):
        # x: (B, K, input_size)
        lstm_out, _ = self.lstm(x)  # -> (B, K, embed_dim)

        #attn_out, attn_weights = self.mha(query=lstm_out, key=lstm_out, value=lstm_out)
        #out = lstm_out + attn_out   # residual-связь без in-place модификации

        event_vec = lstm_out.mean(dim=1) # усреднение по временной оси K -> (B, embed_dim)
        return self.out_bn(event_vec)

# %% [markdown]
# Выход эмбеддинга разделяется на две ветки: одна предсказывает значение энергии, другая $-$ углов.

# %%
class RegressorHead(nn.Module):
    def __init__(self, emb_dim, hidden_dim):
        super().__init__()

        self.energy_head = nn.Sequential(
            nn.Linear(emb_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )

        self.dir_head = nn.Sequential(
            nn.Linear(emb_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 3)
        )

    def forward(self, x):
        logE = self.energy_head(x).squeeze(-1)
        direction_raw = self.dir_head(x)
        direction = F.normalize(direction_raw, p=2, dim=-1, eps=1e-8)

        return logE, direction

# %% [markdown]
# Сборка сети из промежуточных блоков

# %%
class Network(nn.Module):
    def __init__(self,
                 hidden_size = 64, 
                 num_layers = 1, 
                 num_heads = 2, 
                 bidirectional = False,
                 hidden_dim_head = 64,
                 out_dim_mlp = 16):
        super().__init__()

        self.CNN = EmbaddingCNN()
        #self.mlp = Dense(self.CNN.cnn_out_shape, 16)
        self.RNN = EmbaddingRNN( 
                 input_size = self.CNN.cnn_out_shape, 
                 hidden_size = hidden_size, 
                 num_layers = num_layers, 
                 bidirectional = bidirectional)

        self.embed_dim = hidden_size * (2 if bidirectional else 1)

        self.reg = RegressorHead(self.embed_dim, hidden_dim = hidden_dim_head)

    def forward(self, x):
        if x.ndim == 4:
            x = x.unsqueeze(2)

        emb = self.CNN(x)
        #lin = self.mlp(emb)
        event = self.RNN(emb)
        logE, direction = self.reg(event)

        return logE, direction

def shower_loss(pred_logE, pred_dir, true_logE, true_dir, lambda_e: float = 1.0):
    # Хордальная потеря на единичной сфере: ||n_hat - n_true||^2
    loss_dir = ((pred_dir - true_dir) ** 2).sum(dim=-1).mean()
    
    # Потеря по логарифму энергии (можно заменить на F.mse_loss)
    loss_e = F.smooth_l1_loss(pred_logE, true_logE, beta=0.2)
    
    total_loss = loss_dir + lambda_e * loss_e
    return total_loss, loss_dir.detach(), loss_e.detach()
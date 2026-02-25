import os

import torch
import torch.nn as nn

from utils.system_utils import searchForMaxIteration


class FourierTimeEmbed(nn.Module):
    def __init__(self, n_frequencies: int = 8):
        super().__init__()
        self.n_frequencies = n_frequencies
        self.frequencies = nn.Parameter(torch.randn(n_frequencies) * 2 * torch.pi)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        t = t.view(-1, 1)
        sin_features = torch.sin(self.frequencies * t)
        cos_features = torch.cos(self.frequencies * t)
        return torch.cat([sin_features, cos_features], dim=-1)


class VelocityNet(nn.Module):
    def __init__(
        self,
        plane_resolution: int = 32,
        feature_dim: int = 4,
        enable_index_embedding: bool = True,
        max_particles: int = 100000,
    ):
        super().__init__()
        self.time_embed = FourierTimeEmbed(n_frequencies=8)
        self.planes = nn.Parameter(torch.randn(6, plane_resolution, plane_resolution, feature_dim) * 0.01)
        self.resolution = plane_resolution
        self.feature_dim = feature_dim
        self.time_proj = nn.Linear(16, 1)

        self.enable_index_embedding = enable_index_embedding
        if enable_index_embedding:
            self.index_embed = nn.Embedding(max_particles, 16)
            input_dim = 3 + 6 * feature_dim + 16
        else:
            input_dim = 3 + 6 * feature_dim

        self.shared_net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
        )

        self.velocity_head = nn.Linear(64, 3)
        self.stress_head = nn.Linear(64, 6)
        with torch.no_grad():
            self.velocity_head.bias.zero_()

    def _fast_bilinear_interp(self, plane: torch.Tensor, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        plane_size = self.resolution
        x = (x.clamp(-1, 1) + 1) * (plane_size - 1) / 2
        y = (y.clamp(-1, 1) + 1) * (plane_size - 1) / 2

        x0 = torch.floor(x).long().clamp(0, plane_size - 2)
        y0 = torch.floor(y).long().clamp(0, plane_size - 2)
        x1 = (x0 + 1).clamp(0, plane_size - 1)
        y1 = (y0 + 1).clamp(0, plane_size - 1)

        wx = (x - x0.float()).view(-1, 1)
        wy = (y - y0.float()).view(-1, 1)

        v00 = plane[x0, y0]
        v01 = plane[x0, y1]
        v10 = plane[x1, y0]
        v11 = plane[x1, y1]

        v0 = v00 * (1 - wx) + v10 * wx
        v1 = v01 * (1 - wx) + v11 * wx
        v = v0 * (1 - wy) + v1 * wy

        return v

    def forward(self, x: torch.Tensor, idx: torch.Tensor | None = None):
        xyz, t = x[:, :3], x[:, 3:]
        t_feat = self.time_embed(t)
        t_normalized = torch.tanh(self.time_proj(t_feat)).squeeze(-1)

        x_coord, y_coord, z_coord = xyz[:, 0], xyz[:, 1], xyz[:, 2]

        features = [
            self._fast_bilinear_interp(self.planes[0], x_coord, y_coord),
            self._fast_bilinear_interp(self.planes[1], x_coord, z_coord),
            self._fast_bilinear_interp(self.planes[2], y_coord, z_coord),
            self._fast_bilinear_interp(self.planes[3], x_coord, t_normalized),
            self._fast_bilinear_interp(self.planes[4], y_coord, t_normalized),
            self._fast_bilinear_interp(self.planes[5], z_coord, t_normalized),
        ]

        plane_features = torch.cat(features, dim=1)
        combined_features = torch.cat([xyz, plane_features], dim=1)

        if self.enable_index_embedding and idx is not None:
            # Guard against CUDA device-side assert caused by out-of-range indices.
            # This can happen when the number of Gaussians exceeds max_particles (num_embeddings)
            # or when indices are not contiguous after densification.
            if idx.dtype != torch.long:
                idx = idx.long()
            num_embeddings = self.index_embed.num_embeddings
            if num_embeddings > 0:
                if os.environ.get("PIDG_DEBUG_VELIDX", "0") == "1":
                    with torch.no_grad():
                        idx_min = int(idx.min().item()) if idx.numel() > 0 else 0
                        idx_max = int(idx.max().item()) if idx.numel() > 0 else 0
                    if idx_min < 0 or idx_max >= num_embeddings:
                        print(f"[PIDG_DEBUG_VELIDX] idx range [{idx_min}, {idx_max}] exceeds num_embeddings={num_embeddings}; mapping into range")
                # Map indices into valid range to avoid crashing.
                idx = torch.remainder(idx, num_embeddings)
                idx = torch.clamp(idx, 0, num_embeddings - 1)
            index_features = self.index_embed(idx)
            combined_features = torch.cat([combined_features, index_features], dim=1)

        shared_features = self.shared_net(combined_features)
        velocity = self.velocity_head(shared_features)
        stress_params = self.stress_head(shared_features)
        return velocity, stress_params

    def save_weights(self, model_path: str, iteration: int, is_best: bool = False) -> None:
        if is_best:
            out_weights_path = os.path.join(model_path, "velocity/iteration_best")
            os.makedirs(out_weights_path, exist_ok=True)
            with open(os.path.join(out_weights_path, "iter.txt"), "w") as f:
                f.write("Best iter: {}".format(iteration))
        else:
            out_weights_path = os.path.join(model_path, "velocity/iteration_{}".format(iteration))
            os.makedirs(out_weights_path, exist_ok=True)

        torch.save(self.state_dict(), os.path.join(out_weights_path, "velocity_net.pth"))

    def load_weights(self, model_path: str, iteration: int = -1) -> None:
        if iteration == -1:
            best_path = os.path.join(model_path, "velocity/iteration_best/velocity_net.pth")
            if os.path.exists(best_path):
                weights_path = best_path
            else:
                loaded_iter = searchForMaxIteration(os.path.join(model_path, "velocity"))
                weights_path = os.path.join(model_path, "velocity/iteration_{}/velocity_net.pth".format(loaded_iter))
        else:
            weights_path = os.path.join(model_path, "velocity/iteration_{}/velocity_net.pth".format(iteration))

        print("Load weight:", weights_path)

        state_dict = None
        try:
            state_dict = torch.load(weights_path, map_location="cuda", weights_only=True)
        except TypeError:
            state_dict = torch.load(weights_path, map_location="cuda")
        except Exception:
            state_dict = torch.load(weights_path, map_location="cuda")

        self.load_state_dict(state_dict)
        self.cuda()


def _compute_acceleration(vel_stress_fn, coords: torch.Tensor) -> torch.Tensor:
    velocity, _ = vel_stress_fn(coords)
    dvdt_list = []
    for i in range(3):
        grad = torch.autograd.grad(
            outputs=velocity[:, i],
            inputs=coords,
            grad_outputs=torch.ones_like(velocity[:, i]),
            create_graph=True,
            retain_graph=True,
        )[0]
        dvdt_list.append(grad[:, 3])
    return torch.stack(dvdt_list, dim=1)


def _compute_stress_divergence(
    coords: torch.Tensor,
    velocity: torch.Tensor,
    sigma_params: torch.Tensor,
    force_sigma: torch.Tensor,
) -> torch.Tensor:
    grad_v = torch.stack(
        [
            torch.autograd.grad(
                velocity[:, i],
                coords,
                grad_outputs=torch.ones_like(velocity[:, i]),
                create_graph=True,
                retain_graph=True,
            )[0][:, :3]
            for i in range(3)
        ],
        dim=1,
    )

    strain_rate = 0.5 * (grad_v + grad_v.transpose(1, 2))

    sigma = torch.zeros(coords.size(0), 3, 3, device=coords.device, dtype=coords.dtype)
    sigma[:, 0, 0] = sigma_params[:, 0]
    sigma[:, 1, 1] = sigma_params[:, 1]
    sigma[:, 2, 2] = sigma_params[:, 2]
    sigma[:, 0, 1] = sigma[:, 1, 0] = sigma_params[:, 3]
    sigma[:, 0, 2] = sigma[:, 2, 0] = sigma_params[:, 4]
    sigma[:, 1, 2] = sigma[:, 2, 1] = sigma_params[:, 5]

    trace_eps = strain_rate[:, 0, 0] + strain_rate[:, 1, 1] + strain_rate[:, 2, 2]
    identity = torch.eye(3, device=coords.device, dtype=coords.dtype).unsqueeze(0).expand(coords.size(0), -1, -1)
    sigma = sigma + force_sigma * (strain_rate - (trace_eps.view(-1, 1, 1) / 3) * identity)

    div_sigma = torch.stack(
        [
            torch.autograd.grad(
                sigma[:, i, 0],
                coords,
                grad_outputs=torch.ones_like(sigma[:, i, 0]),
                create_graph=True,
                retain_graph=True,
            )[0][:, 0]
            + torch.autograd.grad(
                sigma[:, i, 1],
                coords,
                grad_outputs=torch.ones_like(sigma[:, i, 1]),
                create_graph=True,
                retain_graph=True,
            )[0][:, 1]
            + torch.autograd.grad(
                sigma[:, i, 2],
                coords,
                grad_outputs=torch.ones_like(sigma[:, i, 2]),
                create_graph=True,
                retain_graph=True,
            )[0][:, 2]
            for i in range(3)
        ],
        dim=1,
    )
    return div_sigma


def cauchy_momentum_constraint(
    coords: torch.Tensor,
    vel_stress_fn,
    force_sigma: torch.Tensor,
    dt: float,
    rho: float,
) -> torch.Tensor:
    velocity, sigma_params = vel_stress_fn(coords)

    dvdt = _compute_acceleration(vel_stress_fn, coords)

    grad_v = torch.stack(
        [
            torch.autograd.grad(
                outputs=velocity[:, i],
                inputs=coords,
                grad_outputs=torch.ones_like(velocity[:, i]),
                create_graph=True,
                retain_graph=True,
            )[0][:, :3]
            for i in range(3)
        ],
        dim=1,
    )

    div_sigma = _compute_stress_divergence(coords, velocity, sigma_params, force_sigma)
    convective = torch.einsum("bi,bij->bj", velocity, grad_v)

    residual = rho * (dvdt + convective) - div_sigma
    return torch.mean(residual ** 2)

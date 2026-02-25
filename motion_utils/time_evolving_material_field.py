import torch
from torch import nn
import os
from utils.system_utils import searchForMaxIteration


class VelocityNet(nn.Module):
    def __init__(self, in_dim: int = 4, hidden_dim: int = 64, out_dim: int = 9):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor, idx: torch.Tensor | None = None):
        out = self.net(x)
        velocity = out[..., :3]
        stress = out[..., 3:9]
        return velocity, stress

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


def cauchy_momentum_constraint(
    coords: torch.Tensor,
    vel_stress_fn,
    force_sigma: torch.Tensor,
    dt: float,
    rho: float,
) -> torch.Tensor:
    # Placeholder implementation: returns zero to allow training pipeline to run.
    # The full physics constraint implementation is not present in this codebase snapshot.
    return coords.new_zeros(())

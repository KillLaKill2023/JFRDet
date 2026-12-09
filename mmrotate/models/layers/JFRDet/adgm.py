import torch
import torch.nn as nn
import torch.nn.functional as F
from mmrotate.registry import MODELS


import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from mmrotate.registry import MODELS


@MODELS.register_module()
class AlignmentDynamicGate(nn.Module):


    def __init__(
        self,
        ema_beta=0.95,
        ref_warmup=200,
        theta=0.58,
        lambda_c=0.10,
        q_scale=6.0,
    ):
        super().__init__()
        self.ema_beta = ema_beta
        self.ref_warmup = ref_warmup
        self.theta = theta
        self.lambda_c = lambda_c
        self.q_scale = q_scale

        self.register_buffer("iter", torch.zeros(1))
        self.register_buffer("ema_loss", torch.ones(1) * 1e4)
        self.register_buffer("ref_loss", torch.zeros(1))
        self.register_buffer("ref_ready", torch.zeros(1))

    def update_quality(self, q_loss: torch.Tensor) -> torch.Tensor:

        q_loss_val = float(q_loss.detach())
        self.iter += 1

        if int(self.iter.item()) == 1:
            self.ema_loss.fill_(q_loss_val)
        else:
            self.ema_loss.mul_(self.ema_beta).add_(
                (1.0 - self.ema_beta) * q_loss_val
            )

        if int(self.iter.item()) <= self.ref_warmup:
            self.ref_loss.copy_(self.ema_loss)
            return torch.zeros((), device=q_loss.device)

        if int(self.ref_ready.item()) == 0:
            self.ref_loss.copy_(self.ema_loss)
            self.ref_ready.fill_(1.0)

        ref = self.ref_loss.clamp(min=1e-6)
        q = torch.exp(-self.ema_loss / ref).clamp(min=0.0, max=1.0)
        return q.squeeze(0)

    def remap_quality(self, q: torch.Tensor) -> torch.Tensor:

        theta = torch.tensor(self.theta, device=q.device, dtype=q.dtype)
        q_score = torch.tanh(self.q_scale * (q - theta))
        return q_score.clamp(min=-1.0, max=1.0)

    def compute_grad_cosine(
        self,
        grad_align_loss: torch.Tensor,
        l_det: torch.Tensor,
        shared_feats: torch.Tensor,
    ):

        feats = [shared_feats]

        grads_align = torch.autograd.grad(
            grad_align_loss,
            feats,
            retain_graph=True,
            create_graph=False,
            allow_unused=True,
        )
        grads_det = torch.autograd.grad(
            l_det,
            feats,
            retain_graph=True,
            create_graph=False,
            allow_unused=True,
        )

        cos_list = []
        valid_count = 0

        for ga, gd in zip(grads_align, grads_det):
            if ga is None or gd is None:
                continue

            valid_count += 1
            ga = ga.detach().reshape(1, -1)
            gd = gd.detach().reshape(1, -1)
            cos = F.cosine_similarity(ga, gd, dim=1)
            cos_list.append(cos)

        if len(cos_list) == 0:
            c = torch.zeros((), device=grad_align_loss.device)
        else:
            c = torch.stack(cos_list).mean().clamp(min=-1.0, max=1.0).squeeze(0)

        return c, valid_count

    def forward(
        self,
        q_loss: torch.Tensor,
        grad_align_loss: torch.Tensor = None,
        l_det: torch.Tensor = None,
        shared_feats: torch.Tensor = None,
    ):
        q = self.update_quality(q_loss)

        q_score = self.remap_quality(q)

        if (
            grad_align_loss is not None
            and l_det is not None
            and shared_feats is not None
        ):
            c, valid_count = self.compute_grad_cosine(
                grad_align_loss=grad_align_loss,
                l_det=l_det,
                shared_feats=shared_feats,
            )
        else:
            c = torch.zeros((), device=q_loss.device)
            valid_count = 0

        score = ((1.0 - self.lambda_c) * q_score + self.lambda_c * c).clamp(
            min=-1.0, max=1.0
        )

        det_weight = torch.exp(math.log(2.0) * score).detach()

        stats = {
            "Q": q.detach(),
            "Q_score": q_score.detach(),
            "C": c.detach(),
            "score": score.detach(),
            "valid_grad_carrier": torch.tensor(
                float(valid_count), device=q_loss.device
            ),
        }
        return det_weight, stats
import torch
import torch.nn as nn
from mmrotate.registry import MODELS


def get_gn_groups(channels: int, max_groups: int = 8) -> int:
    for g in [8, 4, 2, 1]:
        if g <= max_groups and channels % g == 0:
            return g
    return 1


def make_gn(channels: int) -> nn.GroupNorm:
    return nn.GroupNorm(get_gn_groups(channels), channels)


def zero_init_conv(conv: nn.Conv2d):
    nn.init.constant_(conv.weight, 0.)
    if conv.bias is not None:
        nn.init.constant_(conv.bias, 0.)


class IncrementBlock(nn.Module):

    def __init__(self, channels: int):
        super().__init__()
        self.pw1 = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.dw = nn.Conv2d(
            channels, channels, kernel_size=3, padding=1,
            groups=channels, bias=False
        )
        self.gn = make_gn(channels)
        self.act = nn.GELU()
        self.pw2 = nn.Conv2d(channels, channels, kernel_size=1, bias=True)

        zero_init_conv(self.pw2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.pw1(x)
        out = self.dw(out)
        out = self.gn(out)
        out = self.act(out)
        out = self.pw2(out)
        return out


class LocalGate(nn.Module):

    def __init__(self, channels: int, init_bias: float = -2.0):
        super().__init__()
        self.dw = nn.Conv2d(
            channels, channels, kernel_size=3, padding=1,
            groups=channels, bias=False
        )
        self.gn = make_gn(channels)
        self.act = nn.GELU()
        self.out = nn.Conv2d(channels, 1, kernel_size=1, bias=True)

        nn.init.constant_(self.out.weight, 0.)
        nn.init.constant_(self.out.bias, init_bias)

    def forward(self, diff: torch.Tensor) -> torch.Tensor:
        x = self.dw(diff)
        x = self.gn(x)
        x = self.act(x)
        x = self.out(x)
        return torch.sigmoid(x)


class CCRBlock(nn.Module):

    def __init__(self, channels: int):
        super().__init__()
        self.reduce = nn.Conv2d(2 * channels, channels, kernel_size=1, bias=False)
        self.dw = nn.Conv2d(
            channels, channels, kernel_size=3, padding=1,
            groups=channels, bias=False
        )
        self.gn = make_gn(channels)
        self.act = nn.GELU()
        self.out = nn.Conv2d(channels, channels, kernel_size=1, bias=True)

        zero_init_conv(self.out)

    def forward(self, c_com: torch.Tensor, c_dif: torch.Tensor) -> torch.Tensor:
        x = torch.cat([c_com, c_dif], dim=1)
        x = self.reduce(x)
        x = self.dw(x)
        x = self.gn(x)
        x = self.act(x)
        x = self.out(x)
        return x


@MODELS.register_module()
class IlluminationDirectFusion(nn.Module):

    def __init__(
        self,
        in_channels_list=(96, 192, 384, 768),
        level_gains=(1.0, 1.0, 1.0, 1.0),
        dark_threshold=0.15,
        valid_eps=1e-6,
        gate_init_bias=-2.0
    ):
        super().__init__()
        assert len(in_channels_list) == len(level_gains)

        self.level_gains = level_gains
        self.dark_threshold = float(dark_threshold)
        self.valid_eps = float(valid_eps)

        self.rgb_increments = nn.ModuleList([
            IncrementBlock(c) for c in in_channels_list
        ])
        self.ir_increments = nn.ModuleList([
            IncrementBlock(c) for c in in_channels_list
        ])
        self.local_gates = nn.ModuleList([
            LocalGate(c, init_bias=gate_init_bias) for c in in_channels_list
        ])
        self.ccr_blocks = nn.ModuleList([
            CCRBlock(c) for c in in_channels_list
        ])

    @staticmethod
    def _get_illumination(batch_data_samples, device):
        illum_list = [
            float(sample.metainfo['illum_weight'])
            for sample in batch_data_samples
        ]
        return torch.tensor(
            illum_list, dtype=torch.float32, device=device
        ).view(-1, 1, 1, 1)

    def _build_dark_gate(self, illum: torch.Tensor) -> torch.Tensor:

        tau = max(self.dark_threshold, 1e-6)
        g_dark = (tau - illum) / tau
        g_dark = torch.clamp(g_dark, min=0.0, max=1.0)
        return g_dark

    def _build_valid_mask(self, feat_ir_raw: torch.Tensor) -> torch.Tensor:

        valid = (feat_ir_raw.abs().mean(dim=1, keepdim=True) > self.valid_eps).float()
        return valid.detach()

    def forward(self, x_vi, x_ir, batch_data_samples):
        device = x_vi[0].device
        illum = self._get_illumination(batch_data_samples, device)   # [B,1,1,1]
        g_dark = self._build_dark_gate(illum)

        outs = []
        for i, (feat_vi_raw, feat_ir_raw) in enumerate(zip(x_vi, x_ir)):
            gain = self.level_gains[i]

            valid = self._build_valid_mask(feat_ir_raw)   # [B,1,H,W]

            delta_vi = self.rgb_increments[i](feat_vi_raw)
            delta_ir = self.ir_increments[i](feat_ir_raw)
            delta_ir = valid * delta_ir

            feat_vi_inc = feat_vi_raw + delta_vi
            feat_ir_inc = feat_ir_raw + delta_ir

            diff = torch.abs(feat_vi_inc - feat_ir_inc)

            m_local = self.local_gates[i](diff)   # [B,1,H,W]
            m_local = valid * m_local

            s = g_dark * m_local                  # [B,1,H,W]

            delta_base = (1.0 - s) * delta_vi + delta_ir

            c_com = valid * (feat_vi_inc * feat_ir_inc)
            c_dif = valid * diff

            delta_ref = self.ccr_blocks[i](c_com, c_dif)
            delta_ref = valid * delta_ref

            fused = feat_vi_raw + feat_ir_raw + delta_base + gain * delta_ref
            outs.append(fused)

        return tuple(outs)


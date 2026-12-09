from typing import Dict, List, Tuple, Union
from collections.abc import Sequence

import torch
from torch import Tensor
from mmengine.model import ModuleList
from mmdet.utils import ConfigType, OptConfigType, OptMultiConfig
from mmdet.structures import DetDataSample, OptSampleList, SampleList
from mmdet.models.detectors.base import BaseDetector
from mmdet.models.utils import unpack_gt_instances

from mmrotate.registry import MODELS


ForwardResults = Union[Dict[str, Tensor], List[DetDataSample], Tuple[Tensor], Tensor]


@MODELS.register_module()
class JFRDet_S2anet_Detector(BaseDetector):
    def __init__(
        self,
        backbone_vi: ConfigType,
        backbone_ir: ConfigType,
        neck: OptConfigType = None,
        matcher: OptConfigType = None,
        illum_fusion: OptConfigType = None,
        align_gate: OptConfigType = None,
        bbox_head_init: OptConfigType = None,
        bbox_head_refine: List[OptConfigType] = None,
        train_cfg: OptConfigType = None,
        test_cfg: OptConfigType = None,
        data_preprocessor: OptConfigType = None,
        init_cfg: OptMultiConfig = None,
    ) -> None:
        super().__init__(data_preprocessor=data_preprocessor, init_cfg=init_cfg)

        self.backbone_vi = MODELS.build(backbone_vi)
        self.backbone_ir = MODELS.build(backbone_ir)
        self.matcher = MODELS.build(matcher) if matcher is not None else None

        if neck is not None:
            self.neck = MODELS.build(neck)

        if train_cfg is not None:
            bbox_head_init.update(train_cfg=train_cfg["init"])
        bbox_head_init.update(test_cfg=test_cfg)
        self.bbox_head_init = MODELS.build(bbox_head_init)

        self.num_refine_stages = len(bbox_head_refine)
        self.bbox_head_refine = ModuleList()
        for i, refine_head in enumerate(bbox_head_refine):
            if train_cfg is not None:
                refine_head.update(train_cfg=train_cfg["refine"][i])
            refine_head.update(test_cfg=test_cfg)
            self.bbox_head_refine.append(MODELS.build(refine_head))

        self.train_cfg = train_cfg
        self.test_cfg = test_cfg

        self.illum_fusion = MODELS.build(illum_fusion) if illum_fusion is not None else None
        self.align_gate = MODELS.build(align_gate) if align_gate is not None else None


    @property
    def with_neck(self) -> bool:
        return hasattr(self, "neck") and self.neck is not None

    @staticmethod
    def _sum_loss_item(loss_item, device):
        if isinstance(loss_item, Sequence):
            total = torch.zeros((), device=device)
            for v in loss_item:
                total = total + v.sum()
            return total
        return loss_item.sum()

    def _sum_loss_dict(self, loss_dict: Dict[str, Tensor], device):
        total = torch.zeros((), device=device)
        for k, v in loss_dict.items():
            if "loss" in k:
                total = total + self._sum_loss_item(v, device)
        return total

    def _scale_loss_dict(
        self,
        loss_dict: Dict[str, Tensor],
        scale: torch.Tensor,
        suffix: str,
    ) -> Dict[str, Tensor]:
        out = {}
        for k, v in loss_dict.items():
            new_k = f"{k}_{suffix}"
            if "loss" in k:
                if isinstance(v, Sequence):
                    out[new_k] = [item * scale for item in v]
                else:
                    out[new_k] = v * scale
            else:
                out[new_k] = v
        return out

    def forward(
        self,
        inputs: Tensor,
        inputs2: Tensor,
        data_samples: OptSampleList = None,
        mode: str = "tensor",
    ) -> ForwardResults:
        if mode == "loss":
            return self.loss(inputs, inputs2, data_samples)
        elif mode == "predict":
            return self.predict(inputs, inputs2, data_samples)
        elif mode == "tensor":
            return self._forward(inputs, inputs2, data_samples)
        else:
            raise RuntimeError(
                f'Invalid mode "{mode}". Only supports loss, predict and tensor mode'
            )

    def loss(
        self,
        batch_inputs: Tensor,
        batch_inputs2: Tensor,
        batch_data_samples: SampleList,
    ) -> Union[dict, list]:
        losses = dict()

        x, gate_carrier = self.extract_feat(
            batch_inputs,
            batch_inputs2,
            batch_data_samples=batch_data_samples,
            return_gate_feats=True,
        )

        device = x[0].device

        matcher_losses = dict()
        l_align_total = torch.zeros((), device=device)
        l_align_affine = None

        if self.matcher is not None:
            matcher_losses = self.matcher.loss(batch_data_samples)
            losses.update(matcher_losses)

            l_align_total = self._sum_loss_dict(matcher_losses, device)
            l_align_affine = matcher_losses.get("loss_align_affine", None)
            if l_align_affine is None:
                l_align_affine = l_align_total

        outputs = unpack_gt_instances(batch_data_samples)
        (batch_gt_instances, batch_gt_instances_ignore, batch_img_metas) = outputs

        # init head
        init_outs = self.bbox_head_init(x)
        init_loss_inputs = init_outs + (
            batch_gt_instances,
            batch_img_metas,
            batch_gt_instances_ignore,
        )
        init_losses_raw = self.bbox_head_init.loss_by_feat(*init_loss_inputs)
        l_det_total = self._sum_loss_dict(init_losses_raw, device)

        # refine heads
        rois = self.bbox_head_init.filter_bboxes(*init_outs)
        refine_cache = []

        for i in range(self.num_refine_stages):
            stage_weight = self.train_cfg.stage_loss_weights[i]

            x_refine = self.bbox_head_refine[i].feature_refine(x, rois)
            refine_outs = self.bbox_head_refine[i](x_refine)

            refine_loss_inputs = refine_outs + (
                batch_gt_instances,
                batch_img_metas,
                batch_gt_instances_ignore,
            )
            refine_losses_raw = self.bbox_head_refine[i].loss_by_feat(
                *refine_loss_inputs,
                rois=rois,
            )

            refine_cache.append((i, stage_weight, refine_losses_raw))
            l_det_total = l_det_total + stage_weight * self._sum_loss_dict(
                refine_losses_raw, device
            )

            if i + 1 in range(self.num_refine_stages):
                rois = self.bbox_head_refine[i].refine_bboxes(
                    *refine_outs, rois=rois
                )

        alpha_det = torch.ones((), device=device)

        if (
            self.align_gate is not None
            and self.matcher is not None
            and gate_carrier is not None
            and l_align_affine is not None
        ):
            alpha_det, gate_stats = self.align_gate(
                q_loss=l_align_total,
                grad_align_loss=l_align_affine,
                l_det=l_det_total,
                shared_feats=gate_carrier,
            )

            losses["log_alpha_det"] = alpha_det
            losses["log_quality_Q"] = gate_stats["Q"]
            losses["log_quality_score"] = gate_stats["Q_score"]
            losses["log_grad_cos"] = gate_stats["C"]
            losses["log_gate_score"] = gate_stats["score"]
            losses["log_valid_grad_carrier"] = gate_stats["valid_grad_carrier"]


        losses.update(self._scale_loss_dict(init_losses_raw, alpha_det, "init"))

        for i, stage_weight, refine_losses_raw in refine_cache:
            losses.update(
                self._scale_loss_dict(
                    refine_losses_raw,
                    alpha_det * stage_weight,
                    f"refine_{i}",
                )
            )

        return losses

    def predict(
        self,
        batch_inputs: Tensor,
        batch_inputs2: Tensor,
        batch_data_samples: SampleList,
        rescale: bool = True,
    ) -> SampleList:
        x = self.extract_feat(
            batch_inputs,
            batch_inputs2,
            batch_data_samples=batch_data_samples,
            return_gate_feats=False,
        )

        outs = self.bbox_head_init(x)
        rois = self.bbox_head_init.filter_bboxes(*outs)

        for i in range(self.num_refine_stages):
            x_refine = self.bbox_head_refine[i].feature_refine(x, rois)
            outs = self.bbox_head_refine[i](x_refine)
            if i + 1 in range(self.num_refine_stages):
                rois = self.bbox_head_refine[i].refine_bboxes(*outs, rois)

        batch_img_metas = [data_samples.metainfo for data_samples in batch_data_samples]
        predictions = self.bbox_head_refine[-1].predict_by_feat(
            *outs,
            rois=rois,
            batch_img_metas=batch_img_metas,
            rescale=rescale,
        )

        batch_data_samples = self.add_pred_to_datasample(batch_data_samples, predictions)
        return batch_data_samples

    def _forward(
        self,
        batch_inputs: Tensor,
        batch_inputs2: Tensor,
        batch_data_samples: OptSampleList = None,
    ) -> Tuple[List[Tensor]]:
        x = self.extract_feat(
            batch_inputs,
            batch_inputs2,
            batch_data_samples=batch_data_samples,
            return_gate_feats=False,
        )

        outs = self.bbox_head_init(x)
        rois = self.bbox_head_init.filter_bboxes(*outs)

        for i in range(self.num_refine_stages):
            x_refine = self.bbox_head_refine[i].feature_refine(x, rois)
            outs = self.bbox_head_refine[i](x_refine)
            if i + 1 in range(self.num_refine_stages):
                rois = self.bbox_head_refine[i].refine_bboxes(*outs, rois)

        return outs

    def extract_feat(
            self,
            imgs_vi: torch.Tensor,
            imgs_ir: torch.Tensor,
            batch_data_samples=None,
            return_gate_feats=False,
    ):


        x_vi = self.backbone_vi(imgs_vi)
        x_ir = self.backbone_ir(imgs_ir)


        if self.matcher is not None:
            if self.training:
                x_vi, x_ir = self.matcher(
                    x_rgb=x_vi,
                    x_ir=x_ir,
                    batch_data_samples=batch_data_samples,
                )
            else:
                x_vi, x_ir = self.matcher(
                    x_rgb=x_vi,
                    x_ir=x_ir,
                )


        gate_carrier = None
        if self.matcher is not None and hasattr(self.matcher, "_cached_pred_T"):
            gate_carrier = self.matcher._cached_pred_T

        if self.illum_fusion is not None:
            x = self.illum_fusion(
                x_vi,
                x_ir,
                batch_data_samples=batch_data_samples,
            )
        else:
            x = tuple(x_vi[i] + x_ir[i] for i in range(len(x_vi)))

        if self.with_neck:
            x = self.neck(x)

        if return_gate_feats:
            return x, gate_carrier

        return x
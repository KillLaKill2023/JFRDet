import mmcv
import mmengine.fileio as fileio
import numpy as np
import torch
from mmcv.transforms import BaseTransform, LoadImageFromFile, to_tensor
from mmcv.transforms import LoadAnnotations as MMCV_LoadAnnotations
from mmdet.datasets.transforms import RandomFlip
from mmdet.datasets.transforms.formatting import PackDetInputs
from mmdet.structures import DetDataSample
from mmdet.structures.bbox import BaseBoxes, get_box_type
from mmdet.structures.bbox.box_type import autocast_box_type
from mmengine.structures import InstanceData

from mmrotate.registry import TRANSFORMS


@TRANSFORMS.register_module()
class LoadRGBTImageFromFile(LoadImageFromFile):
    def transform(self, results: dict) -> dict:
        filename = results["img_path"]
        filename2 = results["img_path2"]
        try:
            if self.file_client_args is not None:
                file_client = fileio.FileClient.infer_client(self.file_client_args, filename)
                file_client2 = fileio.FileClient.infer_client(self.file_client_args, filename2)
                img_bytes = file_client.get(filename)
                img_bytes2 = file_client2.get(filename2)
            else:
                img_bytes = fileio.get(filename, backend_args=self.backend_args)
                img_bytes2 = fileio.get(filename2, backend_args=self.backend_args)
            img = mmcv.imfrombytes(img_bytes, flag=self.color_type, backend=self.imdecode_backend)
            img2 = mmcv.imfrombytes(img_bytes2, flag=self.color_type, backend=self.imdecode_backend)
        except Exception as e:
            if self.ignore_empty:
                return None
            else:
                raise e

        if self.to_float32:
            img = img.astype(np.float32)
            img2 = img2.astype(np.float32)

        results["img"] = img  # ir
        results["img2"] = img2  # vi
        results["img_shape"] = img.shape[:2]
        results["ori_shape"] = img.shape[:2]
        results["scale_factor"] = (1, 1)
        return results


@TRANSFORMS.register_module()
class LoadRGBTAnnotations(MMCV_LoadAnnotations):
    def __init__(
        self,
        with_mask: bool = False,
        poly2mask: bool = True,
        box_type: str = "hbox",
        # use for semseg
        reduce_zero_label: bool = False,
        ignore_index: int = 255,
        **kwargs,
    ) -> None:
        super(LoadRGBTAnnotations, self).__init__(**kwargs)
        self.with_mask = with_mask
        self.poly2mask = poly2mask
        self.box_type = box_type
        self.reduce_zero_label = reduce_zero_label
        self.ignore_index = ignore_index

    def _load_bboxes(self, results: dict) -> None:
        gt_bboxes = []
        gt_bboxes2 = []
        gt_ignore_flags = []
        for instance in results.get("instances", []):
            gt_bboxes.append(instance["bbox"])
            gt_ignore_flags.append(instance["ignore_flag"])

        for instance2 in results.get("instances2", []):
            gt_bboxes2.append(instance2["bbox"])

        if self.box_type is None:
            results["gt_bboxes"] = np.array(gt_bboxes, dtype=np.float32).reshape((-1, 4))
            results["gt_bboxes2"] = np.array(gt_bboxes2, dtype=np.float32).reshape((-1, 4))
        else:
            _, box_type_cls = get_box_type(self.box_type)
            results["gt_bboxes"] = box_type_cls(gt_bboxes, dtype=torch.float32)
            results["gt_bboxes2"] = box_type_cls(gt_bboxes2, dtype=torch.float32)
        results["gt_ignore_flags"] = np.array(gt_ignore_flags, dtype=bool)

    def _load_labels(self, results: dict) -> None:
        gt_bboxes_labels = []
        gt_bboxes_labels2 = []
        for instance in results.get("instances", []):
            gt_bboxes_labels.append(instance["bbox_label"])
        for instance2 in results.get("instances2", []):
            gt_bboxes_labels2.append(instance2["bbox_label"])
        results["gt_bboxes_labels"] = np.array(gt_bboxes_labels, dtype=np.int64)
        results["gt_bboxes_labels2"] = np.array(gt_bboxes_labels2, dtype=np.int64)


@TRANSFORMS.register_module()
class RandomFlipRGBT(RandomFlip):
    @autocast_box_type()
    def _flip(self, results: dict) -> None:
        """Flip images, bounding boxes, and semantic segmentation map."""
        # flip image
        results["img"] = mmcv.imflip(results["img"], direction=results["flip_direction"])
        results["img2"] = mmcv.imflip(results["img2"], direction=results["flip_direction"])

        img_shape = results["img"].shape[:2]

        # flip bboxes
        if results.get("gt_bboxes", None) is not None:
            results["gt_bboxes"].flip_(img_shape, results["flip_direction"])
            # results["gt_bboxes"].regularize_boxes(self.angle_version)

        # flip bboxes
        if results.get("gt_bboxes2", None) is not None:
            results["gt_bboxes2"].flip_(img_shape, results["flip_direction"])

        # flip masks
        if results.get("gt_masks", None) is not None:
            results["gt_masks"] = results["gt_masks"].flip(results["flip_direction"])

        # flip segs
        if results.get("gt_seg_map", None) is not None:
            results["gt_seg_map"] = mmcv.imflip(results["gt_seg_map"], direction=results["flip_direction"])

        self._record_homography_matrix(results)


@TRANSFORMS.register_module()
class PackRGBTDetInputs(PackDetInputs):
    mapping_table = {
        "gt_bboxes": "bboxes",
        "gt_bboxes_labels": "labels",
        "gt_bboxes2": "bboxes",
        "gt_bboxes_labels2": "labels",
        "gt_masks": "masks",
    }

    def __init__(
        self,
        meta_keys=(
            "img_id",
            "img_path",
            "img_path2",
            "ori_shape",
            "img_shape",
            "scale_factor",
            "flip",
            "flip_direction",
        ),
    ):
        self.meta_keys = meta_keys

    def transform(self, results: dict) -> dict:
        packed_results = dict()
        if "img" in results:
            img = results["img"]
            if len(img.shape) < 3:
                img = np.expand_dims(img, -1)
            if not img.flags.c_contiguous:
                img = np.ascontiguousarray(img.transpose(2, 0, 1))
                img = to_tensor(img)
            else:
                img = to_tensor(img).permute(2, 0, 1).contiguous()

            packed_results["inputs"] = img

        if "img2" in results:
            img2 = results["img2"]
            if len(img2.shape) < 3:
                img2 = np.expand_dims(img2, -1)
            if not img2.flags.c_contiguous:
                img2 = np.ascontiguousarray(img2.transpose(2, 0, 1))
                img2 = to_tensor(img2)
            else:
                img2 = to_tensor(img2).permute(2, 0, 1).contiguous()

            packed_results["inputs2"] = img2

        if "gt_ignore_flags" in results:
            valid_idx = np.where(results["gt_ignore_flags"] == 0)[0]
            ignore_idx = np.where(results["gt_ignore_flags"] == 1)[0]

        data_sample = DetDataSample()
        instance_data = InstanceData()
        instance_data2 = InstanceData()
        ignore_instance_data = InstanceData()

        for key in self.mapping_table.keys():
            if key not in results:
                continue
            if key == "gt_masks" or isinstance(results[key], BaseBoxes):
                if "gt_ignore_flags" in results:
                    if key.endswith("2"):
                        instance_data2[self.mapping_table[key]] = results[key]
                    else:
                        instance_data[self.mapping_table[key]] = results[key][valid_idx]
                        ignore_instance_data[self.mapping_table[key]] = results[key][ignore_idx]
                else:
                    instance_data[self.mapping_table[key]] = results[key]
            else:
                if "gt_ignore_flags" in results:
                    if key.endswith("2"):
                        instance_data2[self.mapping_table[key]] = to_tensor(results[key])
                    else:
                        instance_data[self.mapping_table[key]] = to_tensor(results[key][valid_idx])
                        ignore_instance_data[self.mapping_table[key]] = to_tensor(results[key][ignore_idx])
                else:
                    instance_data[self.mapping_table[key]] = to_tensor(results[key])

        data_sample.gt_instances = instance_data
        data_sample.gt_instances2 = instance_data2
        data_sample.ignored_instances = ignore_instance_data

        if "proposals" in results:
            proposals = InstanceData(
                bboxes=to_tensor(results["proposals"]),
                scores=to_tensor(results["proposals_scores"]),
            )
            data_sample.proposals = proposals

        img_meta = {}
        for key in self.meta_keys:
            if key in results:
                assert key in results, f"`{key}` is not found in `results`, " f"the valid keys are {list(results)}."
                img_meta[key] = results[key]

        data_sample.set_metainfo(img_meta)
        packed_results["data_samples"] = data_sample

        return packed_results

    def __repr__(self) -> str:
        repr_str = self.__class__.__name__
        repr_str += f"(meta_keys={self.meta_keys})"
        return repr_str


@TRANSFORMS.register_module()
class UpdateMatrix(BaseTransform):


    def __init__(
        self,
        matrix_key='trans_matrix',
        out_matrix_key=None,
        direction='ir_to_rgb',
        scale_factor_key='before_resize_ratio',
        rgb_scale_factor_key=None,
        ir_scale_factor_key=None,
        flip_key='flip',
        flip_direction_key='flip_direction',
        img_shape_key='img_shape',
        img2_shape_key='img2_shape',
    ):
        self.matrix_key = matrix_key
        self.out_matrix_key = out_matrix_key or matrix_key

        assert direction in ['ir_to_rgb', 'rgb_to_ir'], \
            "direction 必须是 'ir_to_rgb' 或 'rgb_to_ir'"
        self.direction = direction

        self.scale_factor_key = scale_factor_key

        self.rgb_scale_factor_key = rgb_scale_factor_key
        self.ir_scale_factor_key = ir_scale_factor_key

        self.flip_key = flip_key
        self.flip_direction_key = flip_direction_key

        self.img_shape_key = img_shape_key
        self.img2_shape_key = img2_shape_key

    @staticmethod
    def _to_homo_matrix(M):

        M = np.array(M, dtype=np.float32)

        if M.shape == (2, 3):
            return np.vstack([M, [0.0, 0.0, 1.0]]).astype(np.float32), (2, 3)

        if M.shape == (3, 3):
            return M.copy().astype(np.float32), (3, 3)

        raise ValueError(f"Invalid matrix shape: {M.shape}")

    @staticmethod
    def _parse_scale_factor(scale_factor):

        if scale_factor is None:
            return 1.0, 1.0

        if isinstance(scale_factor, (int, float)):
            return float(scale_factor), float(scale_factor)

        if isinstance(scale_factor, np.ndarray):
            scale_factor = scale_factor.tolist()

        if isinstance(scale_factor, (tuple, list)):
            if len(scale_factor) == 2:
                return float(scale_factor[0]), float(scale_factor[1])
            if len(scale_factor) >= 4:

                return float(scale_factor[0]), float(scale_factor[1])

        raise ValueError(f"Invalid scale_factor: {scale_factor}")

    @staticmethod
    def _make_scale_matrix(scale_factor):
        sx, sy = UpdateMatrix._parse_scale_factor(scale_factor)
        return np.array([
            [sx, 0.0, 0.0],
            [0.0, sy, 0.0],
            [0.0, 0.0, 1.0]
        ], dtype=np.float32)

    @staticmethod
    def _make_flip_matrix(img_shape, flip_direction):

        h, w = img_shape[:2]

        if flip_direction == 'horizontal':
            return np.array([
                [-1.0, 0.0, float(w)],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0]
            ], dtype=np.float32)

        if flip_direction == 'vertical':
            return np.array([
                [1.0, 0.0, 0.0],
                [0.0, -1.0, float(h)],
                [0.0, 0.0, 1.0]
            ], dtype=np.float32)

        if flip_direction == 'diagonal':
            return np.array([
                [-1.0, 0.0, float(w)],
                [0.0, -1.0, float(h)],
                [0.0, 0.0, 1.0]
            ], dtype=np.float32)

        raise ValueError(f"Unsupported flip_direction: {flip_direction}")

    def _get_rgb_scale_matrix(self, results):
        if self.rgb_scale_factor_key is not None:
            scale_factor = results.get(self.rgb_scale_factor_key, None)
        else:
            scale_factor = results.get(self.scale_factor_key, None)

        return self._make_scale_matrix(scale_factor)

    def _get_ir_scale_matrix(self, results):
        if self.ir_scale_factor_key is not None:
            scale_factor = results.get(self.ir_scale_factor_key, None)
        else:
            scale_factor = results.get(self.scale_factor_key, None)

        return self._make_scale_matrix(scale_factor)

    def _get_rgb_flip_matrix(self, results):
        img_shape = results[self.img_shape_key]
        flip_direction = results.get(self.flip_direction_key, 'horizontal')
        return self._make_flip_matrix(img_shape, flip_direction)

    def _get_ir_flip_matrix(self, results):

        img2_shape = results.get(self.img2_shape_key, results[self.img_shape_key])
        flip_direction = results.get(self.flip_direction_key, 'horizontal')
        return self._make_flip_matrix(img2_shape, flip_direction)

    def transform(self, results: dict) -> dict:
        if self.matrix_key not in results:
            return results

        H_M, original_shape = self._to_homo_matrix(results[self.matrix_key])


        H_rgb_scale = self._get_rgb_scale_matrix(results)
        H_ir_scale = self._get_ir_scale_matrix(results)

        if self.direction == 'ir_to_rgb':
            # M: IR -> RGB
            # M_new = S_rgb @ M @ inv(S_ir)
            H_M = H_rgb_scale @ H_M @ np.linalg.inv(H_ir_scale)

        elif self.direction == 'rgb_to_ir':
            # M: RGB -> IR
            # M_new = S_ir @ M @ inv(S_rgb)
            H_M = H_ir_scale @ H_M @ np.linalg.inv(H_rgb_scale)

        if results.get(self.flip_key, False):
            H_rgb_flip = self._get_rgb_flip_matrix(results)
            H_ir_flip = self._get_ir_flip_matrix(results)

            if self.direction == 'ir_to_rgb':
                # M: IR -> RGB
                # M_new = F_rgb @ M @ inv(F_ir)
                H_M = H_rgb_flip @ H_M @ np.linalg.inv(H_ir_flip)

            elif self.direction == 'rgb_to_ir':
                # M: RGB -> IR
                # M_new = F_ir @ M @ inv(F_rgb)
                H_M = H_ir_flip @ H_M @ np.linalg.inv(H_rgb_flip)

        if original_shape == (2, 3):
            M_updated = H_M[:2, :]
        else:
            M_updated = H_M

        results[self.out_matrix_key] = M_updated.astype(np.float32)

        return results


@TRANSFORMS.register_module()
class GenerateIlluminationWeight(BaseTransform):

    def __init__(self, img_key='img', out_key='illum_weight'):
        self.img_key = img_key
        self.out_key = out_key

    def transform(self, results: dict) -> dict:

        img = results[self.img_key]

        illum_weight = float(img.mean() / 255.0)

        results[self.out_key] = illum_weight

        return results

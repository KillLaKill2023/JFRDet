# JFRDet

Official implementation of **Bridging Severe Cross-Modal Misalignment: End-to-End Visible-Infrared Object Detection via Explicit Feature-Domain Affine Registration**.

## Installation

Create a Conda environment and install PyTorch with CUDA 11.8.

```bash
conda create -n jfrdet python=3.10 -y
conda activate jfrdet
conda install pytorch==2.1.2 torchvision==0.16.2 pytorch-cuda=11.8 -c pytorch -c nvidia
```

Install the OpenMMLab dependencies.

```bash
pip install openmim numpy==1.26.4
mim install mmengine==0.10.5
mim install mmcv==2.1.0
mim install mmdet==3.3.0
```

Install `selective_scan==0.0.2` using the [VMamba installation guide](https://github.com/MzeroMiko/VMamba/blob/main/assets/get_started.md).

Finally, install JFRDet from the repository root.

```bash
pip install -r requirements.txt
pip install -e . --no-deps
```

## Dataset

**DVMA** is derived from transformed DroneVehicle image pairs. It excludes pairs with large offsets between infrared annotations projected into the RGB view and the corresponding RGB annotations. DVMA contains 17,092 training pairs, 1,383 validation pairs, and 8,509 test pairs. [DroneVehicle](https://github.com/VisDrone/DroneVehicle)

Place the separately distributed `DVMA` directory alongside `JFRDet`.

```text
parent/
├── JFRDet/
└── DVMA/
    ├── trainimg_transformed/
    ├── trainimgr_transformed/
    ├── trainlabel_transformed/
    ├── trainlabelr_transformed/
    ├── train_transform_params/
    └── ...
```

The validation and test directories use the same layout with `val` and `test` prefixes.

## Pretrained Backbone

Download the VMamba-T checkpoint and save it to `weights/vssm/vssm_tiny_0230_ckpt_epoch_262.pth`. [Download checkpoint](https://github.com/MzeroMiko/VMamba/releases/download/%23v2cls/vssm_tiny_0230_ckpt_epoch_262.pth)

## Training and Evaluation

Run the commands from the repository root. Set `CHECKPOINT` to your trained JFRDet checkpoint before evaluation.

**Single GPU**

```bash
CUDA_VISIBLE_DEVICES=0 python tools/train.py "$CONFIG"
CUDA_VISIBLE_DEVICES=0 python tools/test.py "$CONFIG" "$CHECKPOINT"
```

**Four GPUs**

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 bash tools/dist_train.sh "$CONFIG" 4
CUDA_VISIBLE_DEVICES=0,1,2,3 bash tools/dist_test.sh "$CONFIG" "$CHECKPOINT" 4
```

## Acknowledgements

We thank the authors of the following projects for making their code publicly available.

- [DMM](https://github.com/Another-0/DMM)
- [MMRotate](https://github.com/open-mmlab/mmrotate)
- [VMamba](https://github.com/MzeroMiko/VMamba)

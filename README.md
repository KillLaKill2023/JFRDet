# JFRDet

Official implementation of **Bridging Severe Cross-Modal Misalignment: End-to-End Visible-Infrared Object Detection via Explicit Feature-Domain Affine Registration**.

## Installation

Create a Linux environment with Python 3.10, CUDA 11.8, and PyTorch 2.1.2. The Python dependencies are listed in [requirements.txt](requirements.txt).

Run the following commands from the JFRDet repository root. [PyTorch installation](https://pytorch.org/get-started/previous-versions/) · [MMCV installation](https://mmcv.readthedocs.io/en/2.x/get_started/installation.html)

```bash
conda create -n jfrdet python=3.10 -y
conda activate jfrdet

python -m pip install torch==2.1.2 torchvision==0.16.2 \
    --index-url https://download.pytorch.org/whl/cu118

python -m pip install pip==24.0
python -m pip install openmim numpy==1.26.4 packaging wheel ninja
mim install mmcv==2.1.0

python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
```

Build the VMamba Selective Scan extension with the CUDA toolkit and `nvcc` available. [VMamba installation](https://github.com/MzeroMiko/VMamba/blob/main/assets/get_started.md)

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

The validation and test directories use the same layout with `val` and `test` prefixes. For each sample, both images, both annotation files, and the transformation JSON share the same filename stem. The training pipeline reads `resize_ratio` from the JSON to adjust the alignment matrix.

If DVMA is stored elsewhere, set `data_root` in the [dataset configuration](configs/_base_/datasets/DvTrans.py).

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

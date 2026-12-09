dataset_type = "mmrotate.DVTs_Dataset"

data_root = "../DVMA"

backend_args = None

train_pipeline = [
    dict(type="mmrotate.LoadRGBTImageFromFile", backend_args=backend_args),
    dict(type="mmrotate.LoadRGBTAnnotations", with_bbox=True, box_type="qbox"),

    dict(type="GenerateIlluminationWeight", img_key="img", out_key="illum_weight"),

    dict(type="ConvertBoxType", box_type_mapping=dict(gt_bboxes="rbox", gt_bboxes2="rbox")),

    dict(
        type="mmrotate.RandomFlipRGBT",
        prob=0.5,
        direction=["horizontal", "vertical", "diagonal"],
    ),
    dict(
        type="UpdateMatrix",
        matrix_key='trans_matrix',
        flip_key='flip',
        flip_direction_key='flip_direction'
    ),
    dict(type="mmdet.FilterAnnotations", min_gt_bbox_wh=(1e-2, 1e-2)),


    dict(
            type="mmrotate.PackRGBTDetInputs",
            meta_keys=("img_id", "img_path", "img_path2", "ori_shape",
                       "img_shape", "scale_factor", "trans_matrix", "illum_weight"),
        ),
]
val_pipeline = [
    dict(type="mmrotate.LoadRGBTImageFromFile", backend_args=backend_args),
    dict(type="mmrotate.LoadRGBTAnnotations", with_bbox=True, box_type="qbox"),

    dict(type="GenerateIlluminationWeight", img_key="img", out_key="illum_weight"),

    dict(type="ConvertBoxType", box_type_mapping=dict(gt_bboxes="rbox", gt_bboxes2="rbox")),

    dict(
        type="mmrotate.PackRGBTDetInputs",
        meta_keys=("img_id", "img_path", "img_path2", "ori_shape",
                   "img_shape", "scale_factor", "illum_weight"),
    ),
]
test_pipeline = [
    dict(type="mmrotate.LoadRGBTImageFromFile", backend_args=backend_args),

    dict(type="GenerateIlluminationWeight", img_key="img", out_key="illum_weight"),


    dict(
        type="mmrotate.PackRGBTDetInputs",
        meta_keys=("img_id", "img_path", "img_path2", "ori_shape",
                   "img_shape", "scale_factor", "illum_weight"),
    ),
]


train_dataloader = dict(
    batch_size=2,
    num_workers=2,
    persistent_workers=True,
    sampler=dict(type="DefaultSampler", shuffle=True),
    batch_sampler=None,
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        ann_file="trainlabel_transformed",
        aux_ann_file="trainlabelr_transformed",
        align_param_dir="train_transform_params",
        data_prefix=dict(
            img_path="trainimg_transformed",
            img_path2="trainimgr_transformed",
        ),
        img_suffix="jpg",
        filter_cfg=dict(filter_empty_gt=True),
        pipeline=train_pipeline,
    ),
)
val_dataloader = dict(
    batch_size=1,
    num_workers=2,
    persistent_workers=True,
    drop_last=False,
    sampler=dict(type="DefaultSampler", shuffle=False),
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        ann_file="vallabel_transformed",
        aux_ann_file="vallabelr_transformed",
        align_param_dir="val_transform_params",
        data_prefix=dict(
            img_path="valimg_transformed",
            img_path2="valimgr_transformed",
        ),
        img_suffix="jpg",
        test_mode=True,
        pipeline=val_pipeline,
    ),
)
test_dataloader = dict(
    batch_size=1,
    num_workers=2,
    persistent_workers=True,
    drop_last=False,
    sampler=dict(type="DefaultSampler", shuffle=False),
    dataset=dict(
        type=dataset_type,
        data_root=data_root,

        ann_file="testlabel_transformed",
        aux_ann_file="testlabelr_transformed",
        align_param_dir="test_transform_params",
        data_prefix=dict(
            img_path="testimg_transformed",
            img_path2="testimgr_transformed",
        ),
        img_suffix="jpg",
        test_mode=True,
        pipeline=val_pipeline,
    ),
)


val_evaluator = dict(type="DOTAMetric", metric="mAP")

test_evaluator = [dict(
    type='DOTAMetric',
    metric='mAP',
    iou_thrs=[0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]
),


]

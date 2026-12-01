# UDM-Net code release (scripts as run on Kaggle, 2x Tesla T4)
Environment: TensorFlow 2.20.0, PyTorch 2.10.0+cu128. Seed 42 unless a seed is in the file name (seeds 1, 2 for repeats).
- train_udm_net_*.py / train_segonly_*: UDM-Net variants and segmentation-only controls (Keras). Augmentation: h-flip, v-flip, random 90-degree rotation. Split: sources, test_size 0.2, random_state 42.
- eval_udm_net_*.py: full-image sliding-window evaluation (384 px tiles, stride 192), thresholds frozen on the official validation set.
- baselines_unetpp_deeplab_maskrcnn_yolo.py, train_retinanet.py, refdet_boxdata_kaggle.py, train_eval_boxdata_kaggle.py: baselines and box-only datasets.
- dino_seed42/1/2_kaggle.py: DINO (official IDEA-Research code, R50 4-scale, COCO-pretrained), batch 2, 12 epochs.
- efficiency_*.py, size_ap_kaggle.py, audit_datasets_kaggle.py: cost, size-stratified AP, dataset audit.
TODO before release: software commit hashes, checkpoints, split manifest, licences.

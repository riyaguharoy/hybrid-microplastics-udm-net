# UDM-Net: segmenting and detecting microplastics with a shared network

Code, split manifest and evaluation protocol for the paper on **UDM-Net**, a multi-task network that puts a U-Net++ segmentation branch and a DETR-style, query-based detection branch on one shared EfficientNetB3 encoder (with CBAM attention).

> Project page: `https://riyaguharoy.github.io/hybrid-microplastics-udm-net/` (includes a literature review and novelty comparison) · Paper: manuscript in preparation · Release commit: `COMMIT_HASH` · Checkpoints: `CHECKPOINT_URL`

## Question

Microplastic particles often fill only a tiny part of a high-resolution image. Can one shared representation support both pixel-level segmentation and object-level detection of such small, sparse particles without weakening either task?

## Main findings

- Patch-based training raises segmentation IoU from 0.043 (whole image) to about 0.41 (U-Net++).
- Seven detection baselines (YOLOv11n, YOLOv10n, RT-DETR-L, Faster R-CNN, RetinaNet, EfficientDet-D4, DINO) reach only 0.07 to 0.31 mAP@0.5 on the official test set. DINO is best (mean 0.310 over three seeds).
- UDM-Net reaches a mean segmentation IoU of 0.50 over three seeds, but its query-based detection head fails (mAP@0.5 below 0.01), even with an added encoder, reference points and auxiliary losses.
- Boxes taken from the connected components of its predicted mask reach 0.275 mAP@0.5. That is above the other six baselines and below DINO.
- Controls: the segmentation gain over 5-epoch baselines comes from the longer schedule (same network without detection loss: IoU 0.52), the mask-derived detections do not need the detection loss (0.269), CBAM gives no measurable benefit, and retraining Faster R-CNN on the same 4,857 patches adds only +0.017 mAP@0.5 (0.146 to 0.163).
- Result in short: a leakage-corrected baseline pipeline and a negative result for the joint design in its current form.

## Examples

Left: ground-truth boxes (green) on the microscope image. Right: UDM-Net prediction (red mask, yellow boxes from the mask's connected components). Whole-image tiles from the official test set, shown with each image's own scores.

**Typical results**

![Image 01441: fibres, F1 0.40, mask IoU 0.48](samples/sample_01441.png)

![Image 00820: fragments, F1 0.40, mask IoU 0.62](samples/sample_00820.png)

**A failure case.** The mask follows the fibre (IoU 0.35) but the boxes split one particle in two, so box F1 is 0.00.

![Image 00948: failure, F1 0.00, mask IoU 0.35](samples/failure_00948.png)

Images are from Microplastics-in-Sewage (Lee et al. 2024, CC BY-NC-SA), adapted with overlays under the same licence.

## Data

| Dataset | Use | Licence |
|---|---|---|
| Microplastics-in-Sewage (Lee et al. 2024) | main dataset | CC BY-NC-SA |
| Marine Plastic Debris Detection | additional box-only experiment | MIT |
| Kaggle Marine Debris | additional box-only experiment | CC BY 4.0 |

The datasets are **not** included here. Download them from their sources and respect their licences. `data/sewage_split_manifest.csv` lists the source-image split (with SHA-1 hashes), and `data/lee2024_bib_entry.bib` is the dataset citation.

Protocol:
- Split by **source image** before patch extraction (test size 0.2, `random_state` 42), which removes the patch leakage of a random-patch split. Training and validation patches: 4,857 and 1,220 (positive/negative ratio about 1:1).
- Official test set: 202 images, 4,574 particles, used once, after all thresholds were frozen on the official validation set.
- Full-image evaluation: 384 px tiles, stride 192, global NMS 0.5, 101-point AP, class-agnostic greedy matching.
- Detection targets for UDM-Net come from the tight box around each connected component of the patch masks, with a single particle class.

## Repository layout

```
index.html       project page (served by GitHub Pages from the repository root)
assets/          images used by the project page
samples/         example predictions shown in this README
code/            training, evaluation and analysis scripts (run as Kaggle notebooks)
data/            split manifest and dataset citation (no images)
README.md
LICENSE
```

| Script | What it does |
|---|---|
| `train_udm_net_kaggle.py`, `train_udm_net_ms_kaggle.py`, `train_udm_net_v2_kaggle.py` | UDM-Net variants (F4 head, multi-scale memory, v2 with encoder, reference points and auxiliary losses) |
| `train_udm_net_segonly_kaggle.py`, `train_udm_net_noattn_kaggle.py`, `train_udm_net_se_kaggle.py` | segmentation-only control, no-attention and SE ablation variants |
| `eval_udm_net_*.py` | full-image sliding-window evaluation of each model, plus `*_maskdet_*` for boxes from the predicted mask |
| `seeds/` | repeat runs (seeds 1 and 2) of the control and UDM-Net F4 |
| `baselines_unetpp_deeplab_maskrcnn_yolo.py` | U-Net++, DeepLabV3+, Mask R-CNN, YOLOv11n, YOLOv10n |
| `frcnn_matched_budget_kaggle.py` | Faster R-CNN retrained on the UDM-Net patches (matched-budget control) |
| `dino_seeds_kaggle.py`, `dino_seed{42,1,2}_kaggle.py`, `dino_seed*_batch4_kaggle.py` | DINO (official IDEA-Research code, R50 4-scale, COCO-pretrained) for three seeds |
| `refdet_boxdata_kaggle.py`, `train_eval_boxdata_kaggle.py` | reference detectors and UDM-Net on the two box-only datasets |
| `efficiency_*.py`, `dino_efficiency_kaggle.py` | parameters, FLOPs, latency and memory |
| `size_ap_kaggle.py`, `analysis_udm_net_v2_kaggle.py`, `audit_datasets_kaggle.py`, `count_pos_neg_kaggle.py` | size-stratified AP, analysis, dataset audit, patch counts |

The RT-DETR, Faster R-CNN, RetinaNet and EfficientDet-D4 baselines of the main table used standard Ultralytics, torchvision and effdet training. Their notebooks are not included in this release.

## How to reproduce

1. Create a Kaggle notebook with a GPU (Tesla T4) and Internet on.
2. Add the inputs named at the top of the script you run (the datasets, the patch dataset, and for DINO the COCO checkpoint `dino_r50_4scale_coco.pth`).
3. Paste or upload the script and run it top to bottom. Each script prints its result table.
4. Seed 42 unless a seed is in the file name or the `SEED` environment variable.

Environment used: TensorFlow 2.20.0 (UDM-Net), PyTorch 2.10 with CUDA 12.8 (baselines), 2 x Tesla T4 (one GPU used per run). GPU kernels are not deterministic, so the same seed can differ slightly between runs (DINO seed 42 gave 0.3196 and 0.3044 mAP@0.5 in two runs).

## Limitations

- Few repeated runs: three seeds for the control, UDM-Net F4 and DINO, single runs elsewhere.
- Unequal baseline training budgets. Only Faster R-CNN was retrained with a matched budget.
- Sample identifiers are not available, which is why the split is by source image. Patches from the same physical sample may still fall in different splits.
- Mask-derived boxes are not independent evidence for the detection head.
- The detection branch is DETR-style and DINO-inspired, not the full DINO architecture.

## Citation

```
@misc{udmnet2026,
  title  = {UDM-Net: a shared network for segmenting and detecting microplastics},
  author = {Guha Roy, Riya and Chatterjee, Ayan and Chakraborty, Priyanka},
  year   = {2026},
  note   = {Manuscript in preparation}
}
```

Please also cite the dataset: Lee et al. 2024 (see `data/lee2024_bib_entry.bib`).

## Licence

Code: MIT, see `LICENSE`. Datasets keep their own licences (see above).

## Contact

GitHub: [riyaguharoy](https://github.com/riyaguharoy)

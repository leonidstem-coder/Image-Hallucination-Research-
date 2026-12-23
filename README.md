# Stage 2 — Image Hallucination Experiment

## Objective

Evaluate anatomical, numerical and spatial image hallucinations using 10 paired COCO 2017 source images and altered versions (4 anatomical, 3 numerical, 3 spatial). Compare object counts, union-mask coverage and normalized horizontal object locations using Mask R-CNN.

The study has two distinct tracks: historical AI generation/editing experiments (SDXL and InstructPix2Pix), and a final deterministic, controlled synthetic editing process. The final controlled images are **not** generative AI outputs. The original assignment requires AI-generated/edited images; confirm with the lecturer whether the controlled track is an acceptable substitute. The AI candidates and their documented limitations are preserved independently.

## Main results (recorded CUDA run)

| Category | Pairs | Original coverage (%) | Edited coverage (%) | Change (percentage points) |
|---|---:|---:|---:|---:|
| Anatomical | 4 | 57.95 | 61.39 | +3.44 |
| Numerical | 3 | 42.93 | 62.44 | +19.50 |
| Spatial | 3 | 45.52 | 46.33 | +0.81 |
| Overall | 10 | 49.72 | 57.19 | +7.47 |

All three numerical examples had one additional target detection. A likely erroneous dining-table detection dominated the banana image's total coverage, so the numerical mean should not be interpreted as a severity or accuracy measure. Full-image changed pixels ranged from 0.126% to 6.721% (mean 2.04%). No pair reached the project's informal 10–15% target, which is not an explicit assignment threshold.

## Repository structure

- `Stage_2_Final_Submission_Report_Corrected.docx` — report, comparison figures, methods, findings, historical attempts and requirement check.
- `Stage_2_Reproduction.ipynb` — ordered Colab reproduction; intended for the separate partner ZIP or this ZIP.
- `PARTNER_REPRODUCTION.md` — instructions.
- `original_images_v2/` — the exact ten recovered original files.
- `selected_images.csv` — IDs, filenames and categories.
- `scripts/` — deterministic edit generator, segmentation and analysis, optional COCO annotation validation.
- `results/` — recorded final edited images, masks, original PNGs, comparisons, instance coordinates, CSV tables and charts.
- `reference/verification.csv` — original file and decoded RGB hashes, and measured change fractions.
- `audit/` — original historical notebook, prior review archives, recovered model candidates, prompts/settings and documented failures.
- `requirements.txt` — dependencies; use matched Torch/Torchvision builds.

## Reproduce

Recommended: use Google Colab, select a GPU, extract the notebook locally, upload it into Colab, then run its cells in order. The first cell requests the intact reproduction ZIP. No SDXL or InstructPix2Pix installation is required for the controlled track. The segmentation model may download its weights once.

Alternatively, from a clean local repository root with Python and compatible Torch/Torchvision:

```bash
python -m pip install -r requirements.txt
python scripts/controlled_hallucinations.py
python scripts/stage2_final_segmentation.py
```

The recorded run used Torch 2.14.1+cu130, Torchvision 0.29.1+cu130, Mask R-CNN ResNet50 FPN V2 COCO_V1, confidence threshold 0.5 and mask threshold 0.5. Different builds/device types may change detector results. Historical generator versions/checkpoint revisions were not all recorded. Compare a fresh run with the recorded results rather than replacing them.

## Interpretation and limitations

Object mask coverage is a descriptive measurement, not a hallucination score. A person mask cannot count limbs, mouths or eyes; a faucet is not a COCO detection class; missing detections do not prove an object is absent. Some spatial modifications also create an extra object. The sample is exploratory and not a population estimate. The complete COCO annotation-file recheck is an optional notebook step and was not independently rerun in packaging. The controlled source files and pixel hashes were independently checked; a partner GPU rerun remains pending.

## Publish to GitHub

Create an empty **private** repository on GitHub (recommended until image redistribution rights and course requirements are confirmed). In the extracted directory, run:

```bash
git init
git add .
git commit -m "Stage 2 image hallucination experiment"
git branch -M main
git remote add origin YOUR_REPOSITORY_URL
git push -u origin main
```

Replace the placeholder with the actual repository URL. Alternatively upload the extracted files/folders through GitHub's web interface, commit and copy the repository URL. This archive is GitHub-ready; no remote repository has been created or published by the packager. COCO source-image rights remain with their respective rights holders; do not assume every image may be publicly redistributed.

Before submission: confirm the controlled editing method with the lecturer, complete the partner rerun, and share the repository link with the lecturer as requested. Both partners are named in the corrected report.

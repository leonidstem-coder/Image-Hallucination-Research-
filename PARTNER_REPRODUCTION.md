# Partner reproduction — Stage 2

1. Extract this ZIP on your computer to access Stage_2_Reproduction.ipynb. Keep the original ZIP intact.
2. Open Google Colab, upload that notebook, select a GPU runtime if available.
3. Run each cell in order. The first cell asks for this same ZIP. The official COCO annotation verification cell is optional and downloads a large archive.
4. Confirm original hashes; inspect the generated comparison, then run segmentation. If no weights are cached, the existing Mask R-CNN COCO_V1 weights are downloaded.
5. Download stage2_final_results.zip. Compare your table to the reference in the last cell. Record any different counts or percentages rather than overwriting the saved baseline.

There is no need to install or load SDXL / InstructPix2Pix for the controlled run.
The complete generation and segmentation scripts, original source files, expected results and hash checks are included. This is not a guarantee of identical detector outputs across GPU/library versions. The baseline was run by the project user in CUDA; a fresh partner GPU run has not yet been performed.

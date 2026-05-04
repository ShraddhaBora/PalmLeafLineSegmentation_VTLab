# Palm Leaf Line Segmentation

A classical computer vision solution for segmenting text lines in palm leaf manuscript images — no deep learning, no GPU, no labelled training data required.

Built as part of the VTLab Research Assignment 2026 (Problem Statement 2).

---

## What it does

Given a raw scan of a palm leaf manuscript, it finds every line of text and draws a tight curvilinear polygon around it. It also detects binding holes and tears and routes the boundaries around them rather than through them.

The test images are TIFF scans of *Mandoora Senthooram* (Tamil Medical Palm-Leaf Manuscript 019), sourced from the [Digital Tamil Studies collection](https://tamil.digital.utsc.utoronto.ca/61220/utsc34327) at the University of Toronto Scarborough.

---

## Running it

```bash
pip install -r requirements.txt
python solve.py
```

Put your images in `sample_images/`. Outputs go to `output/` (created automatically):

- `<name>_segmented.jpg` — the result with coloured polygon boundaries
- `<name>_comparison.jpg` — 5-panel diagnostic showing each pipeline stage

---

## How it works

The pipeline runs in sequence, each stage handling one specific problem:

```
Raw image
  → Crop dark border
  → Binarise  (CLAHE → NLM denoise → Sauvola local threshold)
  → Flatten page bow  (spline warp field)
  → Correct camera tilt  (HPP variance search)
  → Detect binding holes and tears  (Hough + contour circularity)
  → Find line bands  (HPP + DBSCAN)
  → Trace curvilinear boundaries  (dual seam tracing via DP)
  → Render and save
```

**Binarisation:** Sauvola's method computes a separate threshold per pixel based on local mean and contrast, which handles the uneven surface colour of aged palm leaves far better than a single global threshold.

**Warp correction:** The leaf physically bows along its length. The pipeline estimates this bow from the ink distribution across 50 vertical strips and flattens it with a spline-based remap before measuring skew.

**Seam tracing:** Instead of drawing straight horizontal cuts between lines, dynamic programming finds the minimum-cost path through the whitespace between each pair of lines — so the boundaries follow the actual curve of the text. Binding holes are excluded from this search by burning a penalty halo around them into the cost map.

---

## Dependencies

| Library | Used for |
|---|---|
| OpenCV | I/O, CLAHE, NLM, Hough, morphology, remap |
| scikit-image | Sauvola thresholding |
| SciPy | Gaussian filter, spline fitting, DP sliding minimum |
| scikit-learn | DBSCAN clustering |
| NumPy | Array operations |

---

## References

1. Sauvola & Pietikäinen (2000). Adaptive document image binarization. *Pattern Recognition* 33(2).
2. Buades et al. (2005). A non-local algorithm for image denoising. *CVPR*.
3. Liang et al. (2008). Camera-based analysis of text and documents. *IJDAR* 7(2).
4. Saabni & El-Sana (2014). Language-independent text lines extraction using seam carving. *ICFHR*.
5. Gruning et al. (2019). A two-stage method for text line detection in historical documents. *IJDAR*.

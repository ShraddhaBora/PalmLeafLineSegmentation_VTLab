# PalmScript
### Palm Leaf Manuscript Line Segmentation
**VTLab Research Assignment 2026**

---

## What it does

Takes a raw palm leaf manuscript image and outputs tight, curvilinear polygon boundaries around each text line — no deep learning, no GPU required. Also automatically detects and labels structural features like binding holes and tears.

Handles:
- Uneven illumination (CLAHE + Sauvola binarisation)
- Physical page bow and curvature (column-wise warp correction)
- Camera tilt (HPP variance skew detection)
- Curvilinear text lines (dual seam tracing via dynamic programming)
- Binding holes and leaf tears (Hough + contour circularity detection)

---

## Setup

```bash
pip install -r requirements.txt
python solve.py
```

Reads all images from `sample_images/`. Writes results to `output/`:
- `<name>_segmented.jpg` — colour-annotated polygon output
- `<name>_comparison.jpg` — 5-panel diagnostic (original → binary → HPP → DBSCAN → seams)
- `<name>_binary.jpg` — Sauvola binarisation intermediate

---

## Pipeline

```
Raw image
  → Crop dark border (Otsu + largest contour)
  → Binarise (CLAHE → NLM denoise → Sauvola)
  → Flatten page bow (spline warp field)
  → Correct skew (two-pass HPP variance search)
  → Detect artifacts (Hough circles + contour circularity)
  → HPP segmentation + sub-split wide bands
  → DBSCAN component clustering
  → Merge HPP + DBSCAN bands
  → Dual seam tracing → closed curvilinear polygons
  → Render + save
```

---

## Project structure

```
palmscript/
├── solve.py            # solution — run this
├── sample_images/      # input images (.tif, .jpg, .png)
├── output/             # generated outputs (auto-created)
├── requirements.txt
├── README.md
├── REPORT.md           # approach and algorithm detail
└── DECISIONS.md        # parameter rationale and design choices
```

---

## Algorithm summary

**Sauvola binarisation** computes a local threshold per pixel window, handling the uneven illumination and background gradients typical of palm leaf surfaces.

**Warp correction** fits a spline to the ink centroid of each vertical strip and vertically displaces each column to flatten the physical bow of the leaf before skew is measured.

**Dual seam tracing** runs dynamic programming on an ink-density cost map to trace the actual whitespace curve between lines, producing polygons that hug the ink contours rather than bounding boxes.

**Artifact avoidance** burns a high-cost halo around detected binding holes into the cost map, so seams route around voids automatically.

---

## References

1. Sauvola & Pietikäinen (2000). Adaptive document image binarization. *Pattern Recognition* 33(2).
2. Liang et al. (2008). Camera-based analysis of text and documents. *IJDAR* 7(2).
3. Bulacu et al. (2007). Text-line detection in handwritten documents. *ICDAR*.
4. Gruning et al. (2019). A two-stage method for text line detection in historical documents. *IJDAR*.
5. Buades et al. (2005). A non-local algorithm for image denoising. *CVPR*.
6. Saabni & El-Sana (2014). Language-independent text lines extraction using seam carving. *ICFHR*.

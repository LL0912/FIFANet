# -*- coding: utf-8 -*-
"""Generate the Experimental Settings section (Word) matching
config/IRSTD-1K_conv_convfreq.py + datasets/IRST_public_dataset.py +
trainer_apis/ISTD_trainer_ours.py + utils/metric.py.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import gen_method_doc as G
from gen_method_doc import (add_heading, add_body, add_bullet, add_equation,
                            add_inline, set_run, BODY_FONT, BODY_SIZE)
from docx import Document
from docx.shared import Pt, Inches
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn

OUT_PATH = r"D:\05_Code\Mycode\IRSD_AICC\Experimental_Settings.docx"

G._eq_counter[0] = 0
_tbl_counter = [0]


def add_caption(doc, text, above=True):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(8 if above else 3)
    p.paragraph_format.space_after = Pt(3 if above else 8)
    set_run(p.add_run(text), size=Pt(9.5), bold=True)
    return p


def add_table(doc, header, rows, widths=None):
    _tbl_counter[0] += 1
    t = doc.add_table(rows=1, cols=len(header))
    t.style = 'Table Grid'
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    hdr = t.rows[0].cells
    for i, h in enumerate(header):
        hdr[i].text = ""
        run = hdr[i].paragraphs[0].add_run(h)
        set_run(run, size=Pt(9.5), bold=True)
    for r in rows:
        cells = t.add_row().cells
        for i, v in enumerate(r):
            cells[i].text = ""
            run = cells[i].paragraphs[0].add_run(v)
            set_run(run, size=Pt(9.5))
    if widths:
        for row in t.rows:
            for i, w in enumerate(widths):
                row.cells[i].width = Inches(w)
    return t


def build():
    doc = Document()
    style = doc.styles['Normal']
    style.font.name = BODY_FONT
    style.font.size = BODY_SIZE
    style.element.rPr.rFonts.set(qn('w:eastAsia'), BODY_FONT)
    for s in doc.sections:
        s.left_margin = s.right_margin = Inches(1.0)
        s.top_margin = s.bottom_margin = Inches(1.0)

    add_heading(doc, "Experimental Settings", level=0)

    # ================================================================== #
    add_heading(doc, "1. Dataset and Data Partition", level=1)

    add_heading(doc, "1.1 Dataset", level=2)
    add_body(doc,
        "All experiments are conducted on **IRSTD-1K**, a publicly available single-frame infrared "
        "small target detection benchmark consisting of 1,001 real infrared images of "
        "512 x 512 pixels with manually annotated pixel-level masks. The dataset covers a wide "
        "variety of backgrounds - sky, cloud, sea surface, mountain, urban and field scenes - and a "
        "wide range of target signal-to-clutter ratios, which makes it substantially more "
        "challenging than synthetically generated benchmarks. The dataset is distributed with an "
        "official partition into a trainval list and a test list; we adopt this partition without "
        "modification, so that the test images are never seen during either training or model "
        "selection.", first_indent=False)

    add_body(doc,
        "Ground-truth masks are read as single-channel images and re-binarised at load time by "
        "thresholding at 127, i.e. a pixel is assigned to the target class if and only if its "
        "annotation value is not smaller than 127. This step removes the intermediate grey values "
        "that are introduced by lossy storage or by anti-aliased annotation boundaries and "
        "guarantees a strictly binary supervision signal. Because infrared images are "
        "single-channel while the network expects a three-channel input, every image is replicated "
        "across three channels when it is loaded.")

    add_heading(doc, "1.2 Five-Fold Cross-Validation Protocol", level=2)

    add_body(doc,
        "Single-frame IRSTD benchmarks are small, and a result obtained from one arbitrary "
        "train/validation split therefore carries a large variance that can easily exceed the "
        "margin between competing methods. To obtain a statistically meaningful comparison we "
        "adopt a five-fold cross-validation protocol on the trainval list, while keeping the "
        "official test list fixed and completely outside the rotation. The procedure is as "
        "follows.", first_indent=False)

    add_body(doc,
        "**Step 1 - deterministic shuffling.** The trainval list is loaded and shuffled once with "
        "a fixed random seed (233). Because the seed is a constant of the configuration, the "
        "resulting permutation is identical across folds, across repeated runs, and across every "
        "method that is compared in this paper. The randomisation therefore removes the ordering "
        "bias of the original file list - in which visually similar frames from the same "
        "acquisition tend to be adjacent - without introducing any run-to-run variability.")

    add_body(doc, "**Step 2 - partition into five groups.** The shuffled list of ")
    p = doc.paragraphs[-1]
    add_inline(p, r"N")
    set_run(p.add_run(" samples is cut into five disjoint groups "))
    add_inline(p, r"\mathcal{S}_{0},\dots,\mathcal{S}_{4}")
    set_run(p.add_run(" of nearly equal size. Writing "))
    add_inline(p, r"N=5q+r")
    set_run(p.add_run(" with "))
    add_inline(p, r"0\le r<5")
    set_run(p.add_run(", the first "))
    add_inline(p, r"r")
    set_run(p.add_run(" groups receive "))
    add_inline(p, r"q+1")
    set_run(p.add_run(" samples and the remaining ones receive "))
    add_inline(p, r"q")
    set_run(p.add_run(", so that the group sizes differ by at most one sample:"))

    add_equation(doc,
        r"\bigcup_{g=0}^{4}\mathcal{S}_{g}=\mathcal{T}_{\mathrm{trainval}},\qquad "
        r"\mathcal{S}_{g}\cap\mathcal{S}_{g'}=\varnothing\;\;(g\neq g'),\qquad "
        r"\Big|\,|\mathcal{S}_{g}|-|\mathcal{S}_{g'}|\,\Big|\le 1 .")

    add_body(doc, "**Step 3 - rotation.** For fold ")
    p = doc.paragraphs[-1]
    add_inline(p, r"k\in\{0,1,2,3,4\}")
    set_run(p.add_run(
        ", four consecutive groups (modulo five) form the training set and the remaining group "
        "forms the validation set:"))

    add_equation(doc,
        r"\mathcal{T}^{(k)}_{\mathrm{train}}=\bigcup_{j=0}^{3}\mathcal{S}_{(k+j)\bmod 5},"
        r"\qquad "
        r"\mathcal{T}^{(k)}_{\mathrm{val}}=\mathcal{S}_{(k+4)\bmod 5},"
        r"\qquad "
        r"\mathcal{T}^{(k)}_{\mathrm{train}}\cap\mathcal{T}^{(k)}_{\mathrm{val}}=\varnothing .")

    add_body(doc,
        "This yields an 80% / 20% train-validation ratio in every fold. The rotation has two "
        "properties that we rely on: each group serves as the validation set exactly once, so the "
        "union of the five validation sets reproduces the entire trainval list and no sample is "
        "systematically excluded from evaluation; and each sample participates in training in "
        "exactly four of the five folds, so the five models are trained on overlapping but "
        "distinct data and their spread reflects the sensitivity of the method to the particular "
        "training subset.", first_indent=False)

    add_body(doc,
        "**Step 4 - fixed held-out test set.** The official test list is *not* involved in the "
        "rotation. In every fold, the same held-out test set is used, and it is disjoint from the "
        "trainval list by construction:")

    add_equation(doc,
        r"\mathcal{T}_{\mathrm{test}}\cap\mathcal{T}_{\mathrm{trainval}}=\varnothing,"
        r"\qquad \mathcal{T}^{(k)}_{\mathrm{test}}=\mathcal{T}_{\mathrm{test}}"
        r"\quad\text{for all }k .")

    add_body(doc,
        "Keeping the test set fixed separates the two roles that a cross-validation split is "
        "usually asked to play at the same time. The validation fold is used exclusively for "
        "*model selection*, i.e. for deciding which epoch to keep, and the test set is used "
        "exclusively for *performance reporting*. No test image ever influences the choice of a "
        "checkpoint, so the reported numbers are free of the selection bias that arises when the "
        "same split is used for early stopping and for reporting. At the same time, because the "
        "five folds are evaluated on an identical test set, the differences among the five test "
        "scores are attributable solely to the training subset and the stochasticity of "
        "optimisation, which turns the fold-to-fold spread into a direct and interpretable "
        "measure of the stability of the method.", first_indent=False)

    add_body(doc,
        "The whole cross-validation loop is executed within a single run: the five folds are "
        "trained sequentially, and at the beginning of each fold all recorders, the best-epoch "
        "pointer and the best validation score are reset, so that no state leaks from one fold "
        "into the next. Every compared method in this paper is trained with the identical "
        "partition function, the identical seed and the identical number of epochs, which makes "
        "the comparison protocol-identical.")

    # ================================================================== #
    add_heading(doc, "2. Data Preprocessing and Augmentation", level=1)

    add_body(doc,
        "Training and evaluation use deliberately different pipelines: the training pipeline is "
        "stochastic and is designed to enlarge the effective variability of a small dataset, "
        "whereas the evaluation pipeline is fully deterministic so that a score can be reproduced "
        "exactly.", first_indent=False)

    add_body(doc,
        "**Training pipeline.** Each training sample is processed by the following chain, applied "
        "jointly and consistently to the image and to its mask (bilinear interpolation for the "
        "image, nearest-neighbour for the mask so that the label set is preserved):")

    add_bullet(doc,
        "**Random horizontal flip** with probability 0.5. Infrared point targets have no intrinsic "
        "handedness, so mirroring is a label-preserving transformation that doubles the effective "
        "amount of background configurations.")
    add_bullet(doc,
        "**Random scale jittering.** The long edge of the image is resampled to a length drawn "
        "uniformly from [0.5 x 256, 2.0 x 256] = [128, 512] pixels with the aspect ratio "
        "preserved. This is the most important augmentation for this task: it rescales the "
        "apparent size of the targets over a factor of four and therefore forces the network to "
        "learn a filter bank that is not tuned to a single target scale, which is exactly what the "
        "multi-level frequency decomposition is intended to exploit.")
    add_bullet(doc,
        "**Zero padding and random cropping to 256 x 256.** If the resampled short edge falls "
        "below the crop size, the image is zero-padded on the right and bottom; a 256 x 256 window "
        "is then cropped at a uniformly random position. The crop both fixes the input resolution "
        "and translates the targets over the field of view, which prevents the network from "
        "exploiting any positional prior.")
    add_bullet(doc,
        "**Random Gaussian blur** with probability 0.5 and radius drawn uniformly from [0, 1] "
        "pixels. This simulates variations of the optical point-spread function, defocus and "
        "atmospheric turbulence, and it is a targeted regulariser here: it prevents the "
        "high-frequency branch from locking onto the sharpest possible response and forces it to "
        "remain sensitive to blurred, low-contrast targets.")
    add_bullet(doc,
        "**Tensorisation and normalisation.** The image is converted to a tensor in [0, 1] and "
        "standardised channel-wise with mean (0.485, 0.456, 0.406) and standard deviation "
        "(0.229, 0.224, 0.225). The mask is scaled to [0, 1] and thresholded so that only "
        "saturated annotation pixels are kept as foreground, which restores a strictly binary "
        "target after all geometric resampling.")

    add_body(doc,
        "No photometric jittering of brightness or contrast is applied, and no rotation other "
        "than the axis-aligned flip is used. Infrared intensity is a radiometric quantity, and "
        "target detectability is defined by the local contrast against the background; an "
        "arbitrary photometric perturbation would alter the very quantity the network has to "
        "measure. Copy-paste augmentation, although implemented in the data pipeline, is disabled "
        "in all reported experiments.", first_indent=False)

    add_body(doc,
        "**Validation and test pipeline.** Validation and test images bypass every stochastic "
        "operation. They are resized once to 256 x 256 (bilinear for the image, nearest for the "
        "mask) and standardised with the same statistics as in training. Consequently all reported "
        "metrics are computed at a 256 x 256 resolution. This is a property of the evaluation "
        "protocol rather than of any particular model, and since every compared method is "
        "evaluated through the identical pipeline, the comparison remains fair.")

    # ================================================================== #
    add_heading(doc, "3. Implementation and Training Details", level=1)

    add_body(doc,
        "The network is implemented in PyTorch and trained end to end from random initialisation; "
        "no pretrained backbone is used, so the reported results do not benefit from any external "
        "data. Each of the five folds is trained for 100 epochs with a batch size of 32 on a "
        "single NVIDIA GPU, with four data-loading workers and pinned host memory. Optimisation "
        "uses Adam with an initial learning rate of ", first_indent=False)
    p = doc.paragraphs[-1]
    add_inline(p, r"10^{-3}")
    set_run(p.add_run(
        " and the default moment coefficients, and the learning rate follows a step decay that "
        "multiplies it by 0.8 every 10 epochs,"))

    add_equation(doc,
        r"\eta_{e}=\eta_{0}\cdot\gamma_{\mathrm{lr}}^{\lfloor e/10\rfloor},\qquad "
        r"\eta_{0}=10^{-3},\quad \gamma_{\mathrm{lr}}=0.8,")

    add_body(doc, "so that the learning rate at the last epoch is ", first_indent=False)
    p = doc.paragraphs[-1]
    add_inline(p, r"\eta_{99}=10^{-3}\times 0.8^{9}\approx 1.34\times10^{-4}")
    set_run(p.add_run(
        ". The gentle decay factor is chosen deliberately: an aggressive schedule would freeze the "
        "kernel-prediction heads of the frequency-decomposition block before they have converged "
        "to a stable band split, whereas a decay of 0.8 keeps the effective step size within one "
        "order of magnitude over the whole run. The schedule is stepped once per epoch, after the "
        "optimiser has consumed the full training set. The training objective is the weighted sum "
        "of the binary cross-entropy and the focal Tversky loss described in the previous section, "
        "with both weights set to one."))

    add_caption(doc, "Table 1. Summary of the experimental configuration.")
    add_table(doc,
        ["Item", "Setting"],
        [
            ["Dataset", "IRSTD-1K (1,001 real infrared images, 512 x 512)"],
            ["Partition", "Official trainval / test lists; 5-fold CV on trainval, fixed test set"],
            ["Fold composition", "4 groups train (80%) / 1 group validation (20%), rotated"],
            ["Split seed", "233 (fixed, shared by all compared methods)"],
            ["Input resolution", "256 x 256 (random crop in training, resize in evaluation)"],
            ["Input channels", "3 (grayscale replicated)"],
            ["Train augmentation", "H-flip (p=0.5), scale jitter [0.5x, 2.0x], random crop, Gaussian blur (p=0.5)"],
            ["Normalisation", "mean (0.485, 0.456, 0.406), std (0.229, 0.224, 0.225)"],
            ["Optimiser", "Adam, initial lr 1e-3"],
            ["LR schedule", "StepLR, x0.8 every 10 epochs"],
            ["Epochs / fold", "100"],
            ["Batch size", "32"],
            ["Loss", "BCE-with-logits + focal Tversky (alpha=0.4, beta=0.6, gamma=1.33), weights 1:1"],
            ["Neck width", "compressed channels d = 128 at all four pyramid levels"],
            ["Decision threshold", "sigmoid output > 0.5"],
            ["Model selection", "best validation IoU over the 100 epochs of the fold"],
            ["Reported result", "mean over the 5 folds on the fixed test set"],
        ],
        widths=[1.7, 4.7])

    # ================================================================== #
    add_heading(doc, "4. Evaluation Metrics and Accuracy Assessment", level=1)

    add_heading(doc, "4.1 Metric Definition", level=2)

    add_body(doc,
        "Evaluation is performed at the pixel level on the target class. For every image the "
        "network produces a single-channel logit map, which is converted into a probability map by "
        "the sigmoid function and binarised with a fixed decision threshold of 0.5,",
        first_indent=False)

    add_equation(doc,
        r"\hat{s}_{j}=\mathbb{1}\!\left[\sigma\!\left(\hat{y}_{j}\right)>0.5\right]\in\{0,1\}.")

    add_body(doc,
        "The threshold is kept constant for every method, every fold and every image; it is never "
        "tuned on the evaluation data, since a per-method threshold search would confound the "
        "quality of the model with the quality of the calibration.", first_indent=False)

    add_body(doc, "Given the binary prediction ")
    p = doc.paragraphs[-1]
    add_inline(p, r"\hat{s}_{j}")
    set_run(p.add_run(" and the ground truth "))
    add_inline(p, r"y_{j}")
    set_run(p.add_run(
        ", the numbers of true positives, false positives and false negatives are accumulated over "
        "*all pixels of all images* of the evaluation set,"))

    add_equation(doc,
        r"\mathrm{TP}=\sum_{i\in\mathcal{T}}\sum_{j}\hat{s}_{ij}\,y_{ij},\qquad "
        r"\mathrm{FP}=\sum_{i\in\mathcal{T}}\sum_{j}\hat{s}_{ij}\left(1-y_{ij}\right),\qquad "
        r"\mathrm{FN}=\sum_{i\in\mathcal{T}}\sum_{j}\left(1-\hat{s}_{ij}\right)y_{ij},")

    add_body(doc, "and the four reported indices are derived from these three counts:",
             first_indent=False)

    add_equation(doc,
        r"\mathrm{IoU}=\frac{\mathrm{TP}}{\mathrm{TP}+\mathrm{FP}+\mathrm{FN}},\qquad "
        r"\mathrm{Precision}=\frac{\mathrm{TP}}{\mathrm{TP}+\mathrm{FP}},\qquad "
        r"\mathrm{Recall}=\frac{\mathrm{TP}}{\mathrm{TP}+\mathrm{FN}},")

    add_equation(doc,
        r"\mathrm{F1}=\frac{2\,\mathrm{Precision}\cdot\mathrm{Recall}}"
        r"{\mathrm{Precision}+\mathrm{Recall}} .")

    add_body(doc,
        "Three aspects of this definition deserve to be stated explicitly, because they determine "
        "how the numbers must be read.", first_indent=False)

    add_bullet(doc,
        "**Only the target class is scored.** True negatives are never counted. In a typical "
        "IRSTD-1K image the target occupies a few tens of pixels out of 65,536, so any metric that "
        "includes the background - overall accuracy in particular - would exceed 99.9% for a "
        "predictor that outputs an all-zero mask and would carry no information. The "
        "intersection-over-union of the foreground is the standard choice in this literature "
        "precisely because it is blind to the background majority.")
    add_bullet(doc,
        "**The counts are accumulated before the ratio is taken (micro-averaging).** The metric is "
        "evaluated once over the pooled confusion counts of the entire evaluation set rather than "
        "averaged over per-image scores. This avoids the well-known pathology of per-image IoU on "
        "this benchmark: an image that contains no annotated target yields an undefined or "
        "zero-valued IoU regardless of the prediction, and per-image averaging would let such "
        "images dominate the mean. Micro-averaging also weights each target pixel equally, which "
        "matches the intuition that a large missed target is a worse error than a small one.")
    add_bullet(doc,
        "**Precision and recall are reported alongside IoU.** The loss is deliberately biased "
        "towards recall, and IoU alone cannot reveal whether a gain comes from recovering more "
        "targets or from suppressing false alarms. Reporting the pair, together with their "
        "harmonic mean F1, makes the operating point of each method explicit and allows the "
        "trade-off to be compared directly.")

    add_heading(doc, "4.2 Model Selection and Result Aggregation", level=2)

    add_body(doc, "Within a fold ", first_indent=False)
    p = doc.paragraphs[-1]
    add_inline(p, r"k")
    set_run(p.add_run(
        ", the model is evaluated on the validation set at the end of every epoch. Whenever the "
        "validation IoU exceeds the best value observed so far in that fold, the checkpoint is "
        "written to disk and the corresponding epoch index is recorded, so that at the end of the "
        "fold the retained model is"))

    add_equation(doc,
        r"e^{\star}_{k}=\arg\max_{e\in\{0,\dots,99\}}"
        r"\ \mathrm{IoU}\!\left(\mathcal{T}^{(k)}_{\mathrm{val}};\ \boldsymbol{\theta}^{(k)}_{e}\right),"
        r"\qquad \boldsymbol{\theta}^{(k)\star}=\boldsymbol{\theta}^{(k)}_{e^{\star}_{k}} .")

    add_body(doc,
        "This best-on-validation rule replaces explicit early stopping: training always runs for "
        "the full 100 epochs, so every fold receives the same optimisation budget, while the "
        "checkpoint that is carried forward is the one that generalises best to unseen data of the "
        "same distribution. After the last epoch of the fold, the selected checkpoint is reloaded "
        "and evaluated once on the fixed held-out test set, producing the per-fold test scores",
        first_indent=False)

    add_equation(doc,
        r"\mathbf{m}^{(k)}=\Big(\mathrm{IoU}^{(k)},\ \mathrm{Precision}^{(k)},\ "
        r"\mathrm{Recall}^{(k)},\ \mathrm{F1}^{(k)}\Big)"
        r"=\mathcal{E}\!\left(\mathcal{T}_{\mathrm{test}};\ \boldsymbol{\theta}^{(k)\star}\right).")

    add_body(doc,
        "The final result reported in the comparison tables is the arithmetic mean of the per-fold "
        "test scores over the five folds,", first_indent=False)

    add_equation(doc,
        r"\bar{\mathbf{m}}=\frac{1}{5}\sum_{k=0}^{4}\mathbf{m}^{(k)},\qquad "
        r"s(\mathbf{m})=\sqrt{\frac{1}{5}\sum_{k=0}^{4}"
        r"\left(\mathbf{m}^{(k)}-\bar{\mathbf{m}}\right)^{2}},")

    add_body(doc, "where ", first_indent=False)
    p = doc.paragraphs[-1]
    add_inline(p, r"s(\mathbf{m})")
    set_run(p.add_run(
        " is the fold-to-fold standard deviation, which we report as an indicator of stability. "
        "In addition to the test scores, the framework records the validation metrics of all 100 "
        "epochs of every fold and averages them into a per-fold value; this epoch-averaged "
        "validation curve is insensitive to the lucky peak of a single epoch and is therefore used "
        "as a secondary diagnostic of convergence behaviour rather than as a headline number. All "
        "quantities - per-epoch validation metrics, per-fold epoch-averaged validation metrics, "
        "per-fold test metrics, their five-fold means, and the per-fold training-loss curves - are "
        "exported for inspection, and the configuration file itself is copied into the output "
        "directory at launch so that every reported number is traceable to the exact settings that "
        "produced it."))

    add_body(doc,
        "For reproducibility, the split seed is fixed in the configuration, and when a global "
        "random seed is supplied at launch it is propagated to the Python, NumPy and PyTorch "
        "generators and cuDNN is switched to deterministic mode. Every baseline reported in this "
        "paper is trained and evaluated with the same trainer, the same partition function, the "
        "same augmentation pipeline, the same number of epochs and the same metric implementation; "
        "only the model definition differs. Differences between methods can therefore be "
        "attributed to the architecture rather than to the training recipe.")

    doc.save(OUT_PATH)
    print("saved:", OUT_PATH, "| equations:", G._eq_counter[0], "| tables:", _tbl_counter[0])


if __name__ == "__main__":
    build()

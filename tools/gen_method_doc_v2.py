# -*- coding: utf-8 -*-
"""Method section v2 - rationale-driven rewrite.

Every module is introduced by its design idea (why it must be this way) before the
operations are given, and every operation is tied back to that idea.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import gen_method_doc as G
from gen_method_doc import (add_heading, add_body, add_bullet, add_equation,
                            add_inline, set_run, BODY_FONT, BODY_SIZE)
from docx import Document
from docx.shared import Pt, Inches
from docx.oxml.ns import qn

OUT_PATH = r"D:\05_Code\Mycode\IRSD_AICC\FIFANet_Method_Section_v2.docx"
G._eq_counter[0] = 0


def build():
    doc = Document()
    style = doc.styles['Normal']
    style.font.name = BODY_FONT
    style.font.size = BODY_SIZE
    style.element.rPr.rFonts.set(qn('w:eastAsia'), BODY_FONT)
    for s in doc.sections:
        s.left_margin = s.right_margin = Inches(1.0)
        s.top_margin = s.bottom_margin = Inches(1.0)

    add_heading(doc, "Method", level=0)

    # ================================================================== #
    # 1. OVERVIEW
    # ================================================================== #
    add_heading(doc, "1. Overview", level=1)

    add_heading(doc, "1.1 Why a Frequency View, and Why It Must Be Convolutional", level=2)

    add_body(doc,
        "Infrared small target detection is the problem of separating a spatially compact, "
        "low-contrast signal from a spatially extended, structurally correlated background. In the "
        "spatial domain the two are inseparable by appearance: a target spans a few pixels and "
        "carries no shape, texture or colour cue, so a descriptor discriminative enough to fire on "
        "a target will also fire on clutter edges, sensor noise and high-emissivity background "
        "fragments. What actually defines a target is not its own intensity but its *contrast "
        "against its immediate surround*, and contrast is a spectral notion: the background is "
        "carried by the slowly varying, low-frequency part of the signal, while the target - "
        "together with edges and noise - lives in the high-frequency part. Making this separation "
        "explicit inside the network, rather than leaving it implicit in a stack of generic "
        "convolutions, is therefore the natural starting point.", first_indent=False)

    add_body(doc,
        "The decisive question is *how* the separation should be realised, and this is where the "
        "characteristics of infrared imagery force the design. The classical instruments - the "
        "Fourier transform, the DCT, the discrete wavelet transform, or a fixed Gaussian / "
        "difference-of-Gaussians filter - all share one assumption: that a single, globally valid "
        "basis or a single, globally valid cut-off frequency describes the whole image. Real "
        "infrared scenes violate this assumption in the most direct way. A single frame routinely "
        "contains flat sky, whose spectrum is concentrated at DC; broken cloud, whose spectrum is "
        "broadband and strongly anisotropic; sea-surface glint, whose energy sits in a mid-band "
        "texture; and man-made structures, whose energy is concentrated on a few oriented "
        "harmonics. The scene is, in short, highly non-stationary. Any single global cut-off is "
        "necessarily wrong somewhere: set it low and the cloud-edge energy leaks into the "
        "high-frequency branch and becomes a false alarm; set it high and the target itself is "
        "absorbed into the \"background\" branch and is lost. This is the core difficulty that a "
        "practical decomposition must overcome.")

    add_body(doc,
        "Three further properties of the classical transforms are actively harmful in this "
        "setting. First, the Fourier and cosine bases are *global*: a spatially localised target "
        "is spread over the entire spectrum, so the transform destroys precisely the locality that "
        "defines the object of interest. Second, the wavelet transform is *decimating*: each level "
        "halves the resolution, which is fatal when the target occupies two or three pixels, and "
        "the reconstruction needed to return to full resolution reintroduces interpolation "
        "artefacts exactly at the scale of the target. Third, all of them are *fixed*: their "
        "frequency response does not depend on the content and cannot be optimised for the "
        "detection objective, so the band split is chosen for signal reconstruction rather than "
        "for discrimination.")

    add_body(doc,
        "Turning these failures around gives a precise specification. The decomposition operator "
        "must be (i) **local**, with a support of a few pixels, so that the spatial localisation "
        "of a target is preserved; (ii) **content-adaptive and spatially variant**, so that the "
        "effective cut-off differs between the sky region and the cloud edge of the same image; "
        "(iii) **learnable end to end**, so that the band split is shaped by the detection loss "
        "rather than by a reconstruction criterion; and (iv) **resolution-preserving**, so that no "
        "sub-pixel evidence is discarded. Convolution is the unique elementary operator that "
        "satisfies all four at once. It is local by construction; it preserves resolution at unit "
        "stride; it is trivially learnable; and - the key step - it becomes spatially variant as "
        "soon as its kernel is *predicted from the content at every position* instead of being a "
        "shared parameter. This is why the proposed decomposition is built from convolution rather "
        "than from a transform.", first_indent=False)

    add_body(doc,
        "The reason this construction answers the non-stationarity problem can be stated exactly. "
        "A normalised kernel predicted at position ")
    p = doc.paragraphs[-1]
    add_inline(p, r"\mathbf{p}")
    set_run(p.add_run(" has its own discrete frequency response"))

    add_equation(doc,
        r"\mathcal{H}_{\mathbf{p}}\!\left(\boldsymbol{\omega}\right)="
        r"\sum_{(u,v)\in\Omega_{k}}K_{u,v}(\mathbf{p})\,"
        r"e^{-\mathrm{j}\left(\omega_{1}u+\omega_{2}v\right)},\qquad "
        r"\mathcal{H}_{\mathbf{p}}(\mathbf{0})=\sum_{(u,v)}K_{u,v}(\mathbf{p})=1,")

    add_body(doc,
        "so the network does not learn one filter, it learns a *field of filters*: a different "
        "frequency response at every pixel, whose passband is inferred from the local background "
        "statistics. Flat sky receives a wide smoothing kernel and a low cut-off; a cloud boundary "
        "receives a kernel that collapses onto one side of the edge and therefore a locally "
        "anisotropic response; a cluttered region receives something in between. The adaptation to "
        "complex infrared backgrounds is thus not an afterthought but the defining property of the "
        "operator. The unit DC gain in the equation above, which the normalisation scheme of "
        "Section 2.1 guarantees, additionally ensures that this spatially varying filtering never "
        "biases the radiometric level of the background estimate - an indispensable property when "
        "the quantity ultimately being measured is a small intensity difference.",
        first_indent=False)

    add_heading(doc, "1.2 Framework", level=2)

    add_body(doc,
        "Guided by the above, we propose a **cascaded convolutional frequency-decomposition and "
        "low-frequency-guided fusion network**. Given an infrared image ", first_indent=False)
    p = doc.paragraphs[-1]
    add_inline(p, r"\mathbf{I}\in\mathbb{R}^{3\times H\times W}")
    set_run(p.add_run(
        ", a residual encoder with cascaded channel-spatial attention produces a five-level "
        "feature pyramid. The four deepest levels are routed through the "
        "**convFreqDecomposeBlock**, the core of this work, which is instantiated once per level. "
        "Within each instance the features are compressed to a shared width and split into a "
        "low-frequency and a high-frequency component by the pair of content-adaptive, spatially "
        "variant kernels just motivated (**convFreqDecompose**, Section 2.1). The two components "
        "are then recombined - not by concatenation, which would treat every high-frequency "
        "response as equally credible, but by a **low-frequency spiral-guided fusion** "
        "(**lowSpiralGuidedFuse**, Section 2.2) in which the low-frequency map arbitrates the "
        "high-frequency map through sparse deformable attention on a spiral neighbourhood. A "
        "cascaded top-down decoder merges the band-separated evidence from coarse to fine into a "
        "single-channel response map, and training is driven by a joint pixel-wise and region-wise "
        "objective (Section 3.2)."))

    add_body(doc,
        "The architecture follows one idea carried through three stages - **separate, arbitrate, "
        "accumulate**. Separation makes the target signature explicit but cannot by itself "
        "distinguish it from clutter, because clutter edges are high frequency too. Arbitration "
        "resolves that ambiguity by asking the reliable low-frequency context to validate each "
        "high-frequency hypothesis, which is the learned counterpart of the classical "
        "centre-surround contrast test. Accumulation repeats the first two stages at every scale "
        "and lets the coarse decisions anchor the fine ones, so that the evidence that survives is "
        "the evidence that is consistent across the pyramid. Each of the following sections "
        "presents the design idea of one stage before giving its operations.")

    # ================================================================== #
    # 2. BLOCK
    # ================================================================== #
    add_heading(doc, "2. Convolutional Frequency Decomposition Block", level=1)

    add_body(doc,
        "**Design idea.** The block embodies the *separate-then-arbitrate* principle. Its first "
        "half produces a band split that is adaptive enough to survive a non-stationary "
        "background; its second half repairs the one weakness that any band split necessarily has "
        "- namely that the high-frequency band is a set of *hypotheses*, containing targets, "
        "edges and noise indiscriminately, rather than a set of detections. Keeping the two halves "
        "separate is deliberate: it allows the decomposition to be optimised for completeness "
        "(lose no target) and the fusion to be optimised for precision (reject clutter), instead "
        "of forcing a single module to trade one against the other.", first_indent=False)

    add_body(doc, "Let the encoder produce ")
    p = doc.paragraphs[-1]
    add_inline(p, r"\{\mathbf{F}_l\}_{l=1}^{L}")
    set_run(p.add_run(" with "))
    add_inline(p, r"L=4")
    set_run(p.add_run(", "))
    add_inline(p, r"\mathbf{F}_l\in\mathbb{R}^{C_l\times H_l\times W_l}")
    set_run(p.add_run(", "))
    add_inline(p, r"C_l\in\{64,128,256,512\}")
    set_run(p.add_run(" and "))
    add_inline(p, r"(H_l,W_l)=(H/2^{\,l},\,W/2^{\,l})")
    set_run(p.add_run(
        ". Each level owns an independent triplet of projection, decomposition and fusion. The "
        "features are first compressed to a common width "))
    add_inline(p, r"d=128")
    set_run(p.add_run(" by a 1x1 convolution with normalisation and ReLU,"))

    add_equation(doc,
        r"\mathbf{X}_l=\mathrm{ReLU}\!\left(\mathrm{BN}\!\left(\mathbf{W}_l^{p}\ast\mathbf{F}_l\right)\right)"
        r"\in\mathbb{R}^{d\times H_l\times W_l}.")

    add_body(doc,
        "The compression is not merely a cost-saving device. Equalising the width across scales "
        "makes the kernel-prediction heads structurally identical at every level, so that the "
        "notion of \"low frequency\" learned at one scale is expressed in the same feature "
        "geometry as at another, which is what allows the cascade of Section 3.1 to compare and "
        "accumulate their outputs. The block then executes", first_indent=False)

    add_equation(doc,
        r"\left(\mathbf{X}_l^{\mathrm{low}},\mathbf{X}_l^{\mathrm{high}}\right)"
        r"=\mathcal{D}_l\!\left(\mathbf{X}_l\right),\qquad "
        r"\mathbf{G}_l=\mathcal{A}_l\!\left(\mathbf{X}_l^{\mathrm{low}},\mathbf{X}_l^{\mathrm{high}}\right),")

    add_body(doc, "with the levels traversed from coarse to fine.", first_indent=False)

    # ------------------------------------------------------------------ #
    add_heading(doc, "2.1 convFreqDecompose: a Per-Pixel Learned Filter Field", level=2)

    add_body(doc,
        "**Design idea.** Instead of applying one filter to the whole feature map, we let the "
        "feature map *predict its own filter at every position*. The decomposition then adapts to "
        "the background rather than assuming it. Realising the decomposition with convolution, "
        "rather than with a transform, buys five concrete advantages, and each will be visible in "
        "the operations that follow.", first_indent=False)

    add_bullet(doc,
        "**Spatial adaptivity.** The kernel is a function of the content, so the cut-off frequency "
        "varies within a single image. This is the direct answer to the non-stationarity of "
        "infrared backgrounds, which no fixed transform can provide.")
    add_bullet(doc,
        "**Preserved locality.** The support is 3 or 5 pixels, so a two-pixel target remains a "
        "two-pixel event in both branches. A global basis would smear it across the whole "
        "spectrum and a decimating transform would halve it away.")
    add_bullet(doc,
        "**Resolution preservation.** Unit stride and no sub-sampling mean the decomposition is "
        "information-preserving in the spatial sense; nothing has to be interpolated back.")
    add_bullet(doc,
        "**Task-driven band split.** The kernels are trained by the detection loss, so the "
        "boundary between \"background\" and \"target\" is placed where it maximises "
        "discriminability, not where it minimises reconstruction error.")
    add_bullet(doc,
        "**Structural guarantees at negligible cost.** Because the filter is an explicit kernel, "
        "properties that matter physically - non-negativity, unit DC gain, zero-DC high-pass, "
        "controlled side lobes - can be imposed by construction rather than hoped for, while the "
        "cost stays linear in the number of pixels.")

    add_body(doc,
        "We drop the level index and write the input as ", first_indent=False)
    p = doc.paragraphs[-1]
    add_inline(p, r"\mathbf{X}\in\mathbb{R}^{d\times h\times w}")
    set_run(p.add_run("."))

    add_body(doc,
        "**Kernel prediction: the filter is inferred, not assumed.** Two lightweight 3x3 "
        "convolutional heads regress an unnormalised kernel map for each branch,")

    add_equation(doc,
        r"\mathbf{M}^{\mathrm{low}}=\mathbf{W}^{\mathrm{low}}\ast\mathbf{X}\in"
        r"\mathbb{R}^{k_{\ell}^{2}\times h\times w},\qquad "
        r"\mathbf{M}^{\mathrm{high}}=\mathbf{W}^{\mathrm{high}}\ast\mathbf{X}\in"
        r"\mathbb{R}^{k_{h}^{2}\times h\times w}.")

    add_body(doc,
        "Every spatial position thus carries its own vector of kernel coefficients, which is the "
        "concrete form the \"filter field\" takes. The sizes are asymmetric, ", first_indent=False)
    p = doc.paragraphs[-1]
    add_inline(p, r"k_{\ell}=5")
    set_run(p.add_run(" against "))
    add_inline(p, r"k_{h}=3")
    set_run(p.add_run(
        ", and the asymmetry follows from the roles of the two branches. The low-pass branch has "
        "to *estimate* a background level, and a wider support both narrows the transition band "
        "and averages more samples, which lowers the variance of that estimate. The high-pass "
        "branch has to *localise* a few-pixel event, and a 3x3 support keeps the residual strictly "
        "local so that a target cannot be confused with structure several pixels away. The kernel "
        "is shared across the "))
    add_inline(p, r"d")
    set_run(p.add_run(
        " channels, which costs one kernel map per position instead of one per channel and, more "
        "importantly, enforces a single consistent band split for the whole feature vector - "
        "different channels of the same pixel describe the same physical location and must not be "
        "cut at different frequencies."))

    add_body(doc,
        "**Normalisation: turning a regression output into a physically valid filter.** A raw "
        "regressed kernel is neither non-negative nor normalised and would be a filter of "
        "arbitrary, uncontrolled gain. Two stages repair this. First, the ")
    p = doc.paragraphs[-1]
    add_inline(p, r"k^{2}")
    set_run(p.add_run(" coefficients at each position are passed through a softmax,"))

    add_equation(doc,
        r"\tilde{m}_{u,v}(\mathbf{p})=\frac{\exp\!\left(M_{u,v}(\mathbf{p})\right)}"
        r"{\sum_{(u',v')\in\Omega_k}\exp\!\left(M_{u',v'}(\mathbf{p})\right)},"
        r"\qquad \Omega_k=\left\{-\lfloor k/2\rfloor,\dots,\lfloor k/2\rfloor\right\}^{2},")

    add_body(doc,
        "which makes the kernel a probability distribution over the neighbourhood. The "
        "interpretation is exactly the intended one - the filtered value is a weighted average of "
        "the neighbours, i.e. a genuine smoothing operator - and the consequence is the unit DC "
        "gain of Eq. (1): whatever kernel the network predicts, it can redistribute energy within "
        "the neighbourhood but can neither create nor destroy it. Since detection ultimately rests "
        "on a small intensity difference between target and background, a branch that could "
        "silently rescale the background level would corrupt the very measurement being made.",
        first_indent=False)

    add_body(doc,
        "Second, the kernel is modulated by a fixed two-dimensional Hamming window and "
        "renormalised,")

    add_equation(doc,
        r"K_{u,v}(\mathbf{p})=\frac{\tilde{m}_{u,v}(\mathbf{p})\,\Lambda_{u,v}}"
        r"{\sum_{(u',v')\in\Omega_k}\tilde{m}_{u',v'}(\mathbf{p})\,\Lambda_{u',v'}},"
        r"\qquad \Lambda_{u,v}=\lambda(u)\,\lambda(v),\qquad "
        r"\lambda(n)=0.54-0.46\cos\!\left(\frac{2\pi n}{k-1}\right).")

    add_body(doc,
        "This step imports a piece of classical filter-design knowledge that a purely learned "
        "kernel has no way of discovering on its own. A kernel that is truncated abruptly at the "
        "boundary of its support is an ideal response multiplied by a rectangular window, and the "
        "spectrum of a rectangular window has large side lobes. The resulting spectral leakage has "
        "a specific and damaging signature here: background energy bleeds into the high-frequency "
        "branch, and the filter rings around strong clutter boundaries, producing compact bright "
        "overshoots that are indistinguishable from targets in appearance. Tapering the kernel "
        "towards its boundary suppresses those side lobes and yields a smooth, monotonically "
        "decaying response, so the two branches become genuinely complementary rather than "
        "mutually contaminated. The window is precomputed and stored as a non-trainable buffer, "
        "so this guarantee costs no parameters and cannot be undone by training; the network "
        "remains free to choose the *shape* of the kernel while the window fixes its *boundary "
        "behaviour*.", first_indent=False)

    add_body(doc,
        "**Low-frequency branch: a background estimate that respects structure.** The normalised "
        "kernel is applied by content-aware reassembly, every position aggregating its "
        "reflection-padded neighbourhood with its own kernel,")

    add_equation(doc,
        r"\mathbf{X}^{\mathrm{low}}(c,\mathbf{p})=\sum_{(u,v)\in\Omega_{k_{\ell}}}"
        r"K^{\mathrm{low}}_{u,v}(\mathbf{p})\;\mathbf{X}\!\left(c,\mathbf{p}+(u,v)\right)"
        r"\;\triangleq\;\Phi\!\left(\mathbf{X};K^{\mathrm{low}}\right).")

    add_body(doc,
        "Because the kernel depends on the position, this is a spatially variant convolution, and "
        "its behaviour differs qualitatively from a fixed low-pass filter. In homogeneous sky it "
        "can spread its mass over the full 5x5 support and act as a strong smoother, which gives a "
        "low-variance background estimate. At a cloud boundary it can concentrate its mass on one "
        "side of the edge, which prevents the background estimate from being averaged across the "
        "discontinuity. This is the practical meaning of \"adapting to a complex background\": a "
        "fixed filter smears the edge and thereby manufactures a large high-frequency residual "
        "along it - a false alarm by construction - whereas the adaptive kernel keeps the residual "
        "near zero because it never mixed the two sides in the first place.", first_indent=False)

    add_body(doc,
        "**High-frequency branch: amplify the contrast instead of extracting an edge.** A "
        "free-form high-pass filter would be under-constrained and would converge into a generic "
        "edge detector, which is the opposite of what is needed. We therefore construct the "
        "high-frequency component as an unsharp-masking residual around the identity,")

    add_equation(doc,
        r"\mathbf{X}^{\mathrm{high}}=\mathbf{X}+\underbrace{\left(\mathbf{X}-"
        r"\Phi\!\left(\mathbf{X};K^{\mathrm{high}}\right)\right)}_{\text{high-pass residual}}"
        r"=2\mathbf{X}-\Phi\!\left(\mathbf{X};K^{\mathrm{high}}\right).")

    add_body(doc, "Since ", first_indent=False)
    p = doc.paragraphs[-1]
    add_inline(p, r"K^{\mathrm{high}}")
    set_run(p.add_run(
        " is non-negative and sums to one, it is itself a smoother, so the bracketed term is the "
        "response of the complementary operator "))
    add_inline(p, r"\delta-K^{\mathrm{high}}")
    set_run(p.add_run(", whose DC gain is "))
    add_inline(p, r"1-\mathcal{H}_{\mathbf{p}}(\mathbf{0})=0")
    set_run(p.add_run(
        " by Eq. (1): it is a genuine high-pass operator, obtained without ever having to "
        "parameterise one. Three design consequences follow, and each of them maps onto a concrete "
        "difficulty of this task. First, *the branch is unbiased at initialisation*: when the "
        "predicted kernel approaches a Dirac impulse the residual vanishes and the branch reduces "
        "to the identity, so training starts from a lossless state and the block can be inserted "
        "into a backbone without first destroying its representation - important because the "
        "foreground supervision signal is far too sparse to repair a damaged representation. "
        "Second, *the target is amplified rather than extracted*: the output retains the original "
        "feature and adds the local contrast on top of it, which is the discrete analogue of the "
        "local-contrast measures used in model-driven IRSTD, and it means that a weak target is "
        "never handed to the next stage stripped of the context needed to interpret it. Third, "
        "*the amplification is itself adaptive*, because the smoothing kernel is predicted: in "
        "flat regions the residual is near zero and contributes no spurious energy, so the gain is "
        "applied where there is something to amplify and nowhere else."))

    add_body(doc, "The pair ")
    p = doc.paragraphs[-1]
    add_inline(p, r"\left(\mathbf{X}^{\mathrm{low}},\mathbf{X}^{\mathrm{high}}\right)")
    set_run(p.add_run(
        " is therefore a learned, spatially variant and approximately complementary filter bank. "
        "It has achieved completeness - no target is lost - but not precision, since edges and "
        "noise populate the high-frequency branch alongside the targets. Resolving that is the "
        "task of the fusion module, and it is the reason the block does not stop here."))

    # ------------------------------------------------------------------ #
    add_heading(doc, "2.2 lowSpiralGuidedFuse: Letting the Low Frequency Arbitrate", level=2)

    add_body(doc,
        "**Design idea: why the low frequency guides the high frequency, and not the reverse.** "
        "The direction of guidance is the central design decision of this module, and it is forced "
        "by four independent arguments.", first_indent=False)

    add_bullet(doc,
        "**Reliability is asymmetric.** The high-frequency map is a high-recall, low-precision "
        "signal: everything that is locally abrupt appears in it, targets and clutter edges and "
        "noise alike. The low-frequency map is the opposite: it is obtained by averaging many "
        "samples, so its variance is low and its estimate of the scene is stable. In any "
        "hypothesise-and-verify scheme the unreliable signal proposes and the reliable signal "
        "disposes. Making the high frequency the query and the low frequency the key and value "
        "implements exactly that division of labour. The reverse assignment would ask the noisiest "
        "signal in the network to sit in judgement over the most reliable one.")
    add_bullet(doc,
        "**The evidence needed is, by definition, low-frequency.** A target is not defined by its "
        "own intensity but by its contrast against the local background level - and the local "
        "background level *is* the low-frequency component. The information required to decide "
        "whether a given high-frequency response is a target is therefore contained in the "
        "low-frequency map and nowhere else. Guiding high by low computes a local contrast; "
        "guiding low by high would merely sharpen the background, which answers no question that "
        "the detector needs answered.")
    add_bullet(doc,
        "**False alarms are the bottleneck, and only the low frequency separates them.** At a "
        "cloud boundary the high-frequency energy is as strong as at a target, so no operation "
        "confined to the high-frequency branch can tell them apart. What differs is the *shape of "
        "the surround*: around a true target the background is unimodal and roughly the same in "
        "every direction, whereas around an edge point the surround is bimodal and remains "
        "self-consistent along the edge. That distinction lives entirely in the low-frequency map, "
        "which is why the low-frequency branch must be the one that supplies the sampled context "
        "and why the sampling geometry below is designed to probe several directions and radii.")
    add_bullet(doc,
        "**It keeps the output well-conditioned.** Using the smooth low-frequency tokens as the "
        "residual base of Eq. (15) means the fused signal inherits stable statistics; taking the "
        "high-frequency branch as the base would let noise dominate the residual stream and "
        "destabilise the normalisation that follows.")

    add_body(doc,
        "In short, the module is a learned centre-surround test: the high-frequency branch asks "
        "\"is there an isolated bright structure here?\" and the low-frequency branch answers with "
        "the evidence of the surround. The operations below implement that question and that "
        "answer.", first_indent=False)

    add_body(doc, "**Query and key: assigning the two roles.** Two 3x3 convolution-BN-ReLU stems "
        "embed the components, which are then flattened into token sequences of length ")
    p = doc.paragraphs[-1]
    add_inline(p, r"N=hw")
    set_run(p.add_run(" and layer-normalised:"))

    add_equation(doc,
        r"\hat{\mathbf{Q}}=\mathrm{LN}\!\left(\mathrm{flat}\!\left(\mathrm{ReLU}"
        r"\left(\mathrm{BN}\left(\mathbf{W}_{q}\ast\mathbf{X}^{\mathrm{high}}\right)\right)\right)\right),"
        r"\qquad "
        r"\hat{\mathbf{K}}=\mathrm{LN}\!\left(\mathrm{flat}\!\left(\mathrm{ReLU}"
        r"\left(\mathrm{BN}\left(\mathbf{W}_{k}\ast\mathbf{X}^{\mathrm{low}}\right)\right)\right)\right).")

    add_body(doc,
        "The normalisation is not cosmetic: it places the two branches, whose magnitudes differ by "
        "construction because one is a smoothed average and the other an amplified residual, on a "
        "common scale, so that the gate of Eq. (15) reflects agreement between them rather than "
        "the difference in their dynamic ranges.", first_indent=False)

    add_body(doc, "**Spiral sampling: making the surround measurable.** For head ")
    p = doc.paragraphs[-1]
    add_inline(p, r"m\in\{1,\dots,M\}")
    set_run(p.add_run(" and point "))
    add_inline(p, r"n\in\{1,\dots,P\}")
    set_run(p.add_run(", with "))
    add_inline(p, r"M=8")
    set_run(p.add_run(" and "))
    add_inline(p, r"P=4")
    set_run(p.add_run(", we define a fixed Archimedean-spiral offset"))

    add_equation(doc,
        r"\bar{\boldsymbol{\delta}}_{m,n}=\left(\rho_{n}\cos\theta_{m,n},\;"
        r"\rho_{n}\sin\theta_{m,n}\right),\qquad "
        r"\theta_{m,n}=\frac{2\pi n}{P}+\frac{2\pi m}{M},\qquad "
        r"\rho_{n}=r_{0}+n\,\Delta r,")

    add_body(doc, "with ", first_indent=False)
    p = doc.paragraphs[-1]
    add_inline(p, r"r_{0}=\Delta r=1")
    set_run(p.add_run(
        ". Within one head the radius grows linearly while the azimuth advances by a constant "
        "increment, tracing a discrete spiral; across heads the phase shift "))
    add_inline(p, r"2\pi m/M")
    set_run(p.add_run(" rotates the whole spiral, so the "))
    add_inline(p, r"M\times P=32")
    set_run(p.add_run(
        " points tile the annular neighbourhood in both radius and azimuth without collision. The "
        "geometry follows directly from the third argument above. An infrared target is an "
        "approximately isotropic point-spread function, so the evidence for it is that the centre "
        "differs from its surround *at several radii and in all directions at once*. A "
        "single-radius pattern cannot distinguish a target from a thin bright line, and an "
        "axis-aligned pattern such as a cross or a square is satisfied by a straight clutter edge "
        "whenever the edge happens to run between its arms; the multi-radius omni-directional "
        "spiral is satisfied by neither. Sampling several radii additionally makes the test "
        "scale-tolerant, since a target slightly larger than expected still produces a contrast at "
        "the outer points."))

    add_body(doc, "The pattern is stored as a non-trainable buffer and corrected by a learnable "
        "residual ")
    p = doc.paragraphs[-1]
    add_inline(p, r"\boldsymbol{\Delta}_{m,n}\in\mathbb{R}^{2}")
    set_run(p.add_run(" initialised to zero and shared by all queries,"))

    add_equation(doc,
        r"\boldsymbol{\delta}_{m,n}=\bar{\boldsymbol{\delta}}_{m,n}+\boldsymbol{\Delta}_{m,n}.")

    add_body(doc,
        "This combination of a fixed prior with a small learnable correction is a deliberate "
        "regularisation. Standard deformable attention regresses an offset per query, which has "
        "far more freedom than the supervision here can support: with foreground covering a "
        "fraction of a thousandth of the pixels, per-query offsets are driven almost entirely by "
        "background gradients and collapse onto degenerate configurations. Sharing the offsets "
        "costs only ", first_indent=False)
    p = doc.paragraphs[-1]
    add_inline(p, r"2MP")
    set_run(p.add_run(
        " parameters, preserves the geometric prior that encodes what a target looks like, and "
        "still lets the network tune the optimal surround radius for a given sensor and dataset. "
        "The prior supplies the structure that the data is too sparse to discover; the residual "
        "supplies the adaptation that the prior is too rigid to provide."))

    add_body(doc, "**Deformable cross-attention: asking the question.** Let ")
    p = doc.paragraphs[-1]
    add_inline(p, r"\mathbf{r}_{i}=\left(\tfrac{x_{i}+0.5}{w},\tfrac{y_{i}+0.5}{h}\right)\in[0,1]^{2}")
    set_run(p.add_run(" be the normalised reference point of query "))
    add_inline(p, r"i")
    set_run(p.add_run(". The sampling locations on the low-frequency map are"))

    add_equation(doc,
        r"\mathbf{p}_{i,m,n}=\mathbf{r}_{i}+\boldsymbol{\delta}_{m,n}\oslash(w,h).")

    add_body(doc,
        "The attention weights are regressed from the high-frequency query and normalised over "
        "the points of each head,", first_indent=False)

    add_equation(doc,
        r"A_{i,m,n}=\frac{\exp\!\left(\left(\mathbf{W}_{a}\hat{\mathbf{q}}_{i}\right)_{m,n}\right)}"
        r"{\sum_{n'=1}^{P}\exp\!\left(\left(\mathbf{W}_{a}\hat{\mathbf{q}}_{i}\right)_{m,n'}\right)},"
        r"\qquad \sum_{n=1}^{P}A_{i,m,n}=1,")

    add_body(doc,
        "while the values come from the low-frequency tokens, gathered by bilinear interpolation "
        "at the sampled locations and concatenated over heads,", first_indent=False)

    add_equation(doc,
        r"\mathbf{z}_{i}=\mathbf{W}_{o}\!\left[\;\|_{m=1}^{M}\;\sum_{n=1}^{P}"
        r"A_{i,m,n}\;\mathbf{W}_{v}^{(m)}\hat{\mathbf{k}}\!\left(\mathbf{p}_{i,m,n}\right)\right].")

    add_body(doc,
        "The asymmetry of the roles is realised precisely here: the weights come from the query, "
        "so *what to look at* in the surround is decided by the high-frequency evidence, while the "
        "content that is retrieved comes from the key, so *what is found* is background context. "
        "Each head, owning a different angular phase, summarises the surround along a different "
        "direction, and the concatenation of the heads is the directional profile of the "
        "surround - the quantity whose isotropy distinguishes a target from an edge.",
        first_indent=False)

    add_body(doc,
        "**Gated residual fusion: a conjunction, not a sum.** The aggregated context is recombined "
        "with the two branches by a multiplicative gate followed by layer normalisation,")

    add_equation(doc,
        r"\mathbf{G}=\mathrm{reshape}\Big(\mathrm{LN}\big(\hat{\mathbf{K}}"
        r"+\hat{\mathbf{Q}}\odot\mathbf{Z}\big)\Big)\in\mathbb{R}^{d\times h\times w}.")

    add_body(doc,
        "The form of this expression is the point of the whole module. The low-frequency token is "
        "the base, so the scene context needed to localise a target relative to its surroundings "
        "is never discarded. The correction is a *second-order interaction*: it is large only "
        "where the high-frequency response is strong **and** the spiral-sampled low-frequency "
        "surround supports it. A clutter edge yields a strong query but a surround that is "
        "self-consistent along the edge, so the attention spreads its mass over mutually similar "
        "points and the gate stays weak; an isolated target yields a surround that differs at "
        "every azimuth, so the gate opens. An additive fusion expresses a disjunction - it fires "
        "if either branch is active - and therefore cannot represent this conjunction at all, "
        "which is why the multiplicative form is used. Finally, because attention is evaluated at "
        "only ", first_indent=False)
    p = doc.paragraphs[-1]
    add_inline(p, r"MP")
    set_run(p.add_run(" locations per query, the cost is "))
    add_inline(p, r"\mathcal{O}(hw\,MPd)")
    set_run(p.add_run(" rather than the "))
    add_inline(p, r"\mathcal{O}\!\left((hw)^{2}d\right)")
    set_run(p.add_run(
        " of dense attention. This is what makes it affordable to run the arbitration at the "
        "high-resolution levels, which is exactly where small targets live and where dense "
        "attention would be out of reach."))

    # ================================================================== #
    # 3. CASCADE + LOSS
    # ================================================================== #
    add_heading(doc, "3. Cascaded Architecture and Optimisation", level=1)

    add_heading(doc, "3.1 Cascaded Encoder-Decoder Network", level=2)

    add_body(doc,
        "**Design idea.** A single decomposition at a single resolution cannot serve a target "
        "population whose apparent size ranges from one pixel to a few tens of pixels, because the "
        "cut-off that isolates a one-pixel target treats a twenty-pixel target as background. The "
        "network therefore cascades the block at three granularities, each answering a different "
        "question: *which* features matter (attention cascade inside each residual unit), *at what "
        "scale* the band should be split (frequency cascade across pyramid levels), and *which "
        "evidence survives* when the scales disagree (semantic cascade along the decoding path).",
        first_indent=False)

    add_body(doc, "**Encoder with cascaded attention.** The input is lifted to 16 channels by a "
        "1x1 convolution and processed by five stages of widths ")
    p = doc.paragraphs[-1]
    add_inline(p, r"[16,64,128,256,512]")
    set_run(p.add_run(" with "))
    add_inline(p, r"[1,2,2,2,2]")
    set_run(p.add_run(
        " residual units, each stage preceded by 2x2 max-pooling except the first. A unit applies "
        "two 3x3 convolutions and refines the result by a cascade of channel and spatial attention "
        "before the shortcut,"))

    add_equation(doc,
        r"\mathbf{U}=\mathrm{BN}\!\left(\mathbf{W}_{2}\ast\mathrm{ReLU}\!\left(\mathrm{BN}"
        r"\left(\mathbf{W}_{1}\ast\mathbf{X}\right)\right)\right),\qquad "
        r"\mathbf{V}=\mathcal{M}_{c}(\mathbf{U})\odot\mathbf{U},")

    add_equation(doc,
        r"\mathbf{Y}=\mathrm{ReLU}\!\left(\mathcal{M}_{s}(\mathbf{V})\odot\mathbf{V}"
        r"+\mathcal{S}(\mathbf{X})\right).")

    add_body(doc, "Here ", first_indent=False)
    p = doc.paragraphs[-1]
    add_inline(p, r"\mathcal{M}_{c}")
    set_run(p.add_run(
        " is a channel gate driven by the sum of global average and global max pooling, and "))
    add_inline(p, r"\mathcal{M}_{s}")
    set_run(p.add_run(
        " a spatial gate from a 7x7 convolution over the channel-wise mean and maximum maps. The "
        "order is deliberate and follows the same logic as the rest of the design: the channel "
        "gate first decides *which* frequency- and orientation-selective filters are relevant, and "
        "only then does the spatial gate decide *where* - the correct order when the spatial "
        "evidence is a few pixels wide and would be too weak to select channels reliably on its "
        "own. Retaining the max-pooled statistic in both gates is equally deliberate: average "
        "pooling over a 256x256 map dilutes a few-pixel target to nothing, whereas the maximum "
        "preserves it. The stages emit "))
    add_inline(p, r"\mathbf{F}_{0}")
    set_run(p.add_run(" at full resolution and "))
    add_inline(p, r"\{\mathbf{F}_{1},\dots,\mathbf{F}_{4}\}")
    set_run(p.add_run(" at strides 2 to 16."))

    add_body(doc,
        "**Frequency cascade in the neck.** The four levels are fed to the "
        "convFreqDecomposeBlock, which instantiates an independent triplet per level,")

    add_equation(doc,
        r"\mathbf{G}_{l}=\mathcal{A}_{l}\!\left(\mathcal{D}_{l}\!\left(\mathrm{ReLU}"
        r"\left(\mathrm{BN}\left(\mathbf{W}^{p}_{l}\ast\mathbf{F}_{l}\right)\right)\right)\right),"
        r"\qquad l=4,3,2,1.")

    add_body(doc,
        "Because each level owns its kernel-prediction heads, the effective cut-off is learned per "
        "scale: coarse levels converge to a low cut-off that models the global radiance gradient, "
        "fine levels to a high cut-off that isolates point-like responses. A shared neck would "
        "force a single compromise cut-off and would reintroduce, across scales, precisely the "
        "stationarity assumption that Section 1.1 rejected within a single image. Note also that "
        "the full-resolution feature ", first_indent=False)
    p = doc.paragraphs[-1]
    add_inline(p, r"\mathbf{F}_{0}")
    set_run(p.add_run(
        " deliberately bypasses the neck: at stride 1 a target may cover two pixels, the support "
        "of any kernel is comparable to the object itself, and filtering there risks destroying "
        "the signal instead of separating it. The raw detail is preserved and injected directly "
        "into the last decoder stage."))

    add_body(doc,
        "**Cascaded top-down decoder.** Each stage consumes the upsampled output of the previous "
        "stage concatenated with the skip connection of its level and refines it with the same "
        "residual attention unit ")
    p = doc.paragraphs[-1]
    add_inline(p, r"\mathcal{R}_{l}")
    set_run(p.add_run(" used in the encoder:"))

    add_equation(doc,
        r"\mathbf{D}_{3}=\mathcal{R}_{3}\!\left(\left[\mathbf{G}_{3}\,\|\,"
        r"\mathcal{U}\!\left(\mathbf{G}_{4}\right)\right]\right),\qquad "
        r"\mathbf{D}_{l}=\mathcal{R}_{l}\!\left(\left[\mathbf{G}_{l}\,\|\,"
        r"\mathcal{U}\!\left(\mathbf{D}_{l+1}\right)\right]\right),\quad l=2,1,")

    add_equation(doc,
        r"\mathbf{D}_{0}=\mathcal{R}_{0}\!\left(\left[\mathbf{F}_{0}\,\|\,"
        r"\mathcal{U}\!\left(\mathbf{D}_{1}\right)\right]\right),\qquad "
        r"\hat{\mathbf{Y}}=\mathbf{W}_{\mathrm{out}}\ast\mathbf{D}_{0}\in\mathbb{R}^{1\times H\times W},")

    add_body(doc, "with ", first_indent=False)
    p = doc.paragraphs[-1]
    add_inline(p, r"\mathcal{U}")
    set_run(p.add_run(" bilinear upsampling by two and "))
    add_inline(p, r"[\,\cdot\,\|\,\cdot\,]")
    set_run(p.add_run(" channel concatenation; the widths "))
    add_inline(p, r"[256,128,64,16]")
    set_run(p.add_run(
        " taper as the resolution grows so the computation stays bounded at stride 1. The cascade "
        "is what converts per-level frequency evidence into one coherent decision, and the "
        "direction matters. The coarse level contributes a hypothesis that is reliable but poorly "
        "localised, because its low-frequency estimate integrates a large area; each finer stage "
        "then refines the localisation with its own high-frequency residual while remaining "
        "anchored to what it inherited. A fine-scale response that no coarser level supports is "
        "therefore attenuated as it passes upward - which is the mechanism by which isolated "
        "high-frequency false alarms, the dominant error mode of any single-scale detector, are "
        "suppressed without an explicit post-processing rule. The response map "))
    add_inline(p, r"\hat{\mathbf{Y}}")
    set_run(p.add_run(
        " is produced at input resolution by a 1x1 convolution, and the binary mask follows from "
        "thresholding "))
    add_inline(p, r"\sigma(\hat{\mathbf{Y}})")
    set_run(p.add_run(" at 0.5."))

    # ------------------------------------------------------------------ #
    add_heading(doc, "3.2 Loss Function", level=2)

    add_body(doc,
        "**Design idea: why a region-wise term is indispensable.** The obvious objective for a "
        "binary segmentation is the pixel-wise cross entropy, and it fails here for two distinct "
        "reasons that are often conflated.", first_indent=False)

    add_bullet(doc,
        "**Imbalance.** Targets occupy far less than 0.1% of the pixels, so the gradient of a "
        "pixel-wise loss is dominated by background terms and the all-negative prediction is a "
        "strong attractor. Even after the network escapes it, the fraction of the learning signal "
        "that concerns the foreground remains of the order of the foreground ratio itself.")
    add_bullet(doc,
        "**Non-decomposability of the true objective.** This is the deeper reason. Cross entropy "
        "is a *sum over independent pixels* and therefore has no notion of an object: losing a "
        "three-pixel target entirely and mislabelling three border pixels of a hundred-pixel "
        "target cost the same, although one is a miss and the other is a negligible inaccuracy. "
        "The quantity the detector is actually judged by is the intersection over union, a "
        "*ratio of set cardinalities*, which is not a sum over pixels and consequently cannot be "
        "expressed by any per-pixel loss, no matter how it is reweighted. Class-balancing weights "
        "address the first problem but not the second.")

    add_body(doc,
        "A region-wise term is the way to optimise a set-level criterion directly. Being a ratio "
        "of region masses, it is invariant to the size of the background and is therefore immune "
        "to the imbalance by construction rather than by reweighting, and it is a differentiable "
        "surrogate of the evaluation metric itself - the Tversky index below reduces exactly to "
        "the IoU when ", first_indent=False)
    p = doc.paragraphs[-1]
    add_inline(p, r"\alpha=\beta=1")
    set_run(p.add_run(
        ", so optimising it means optimising a relaxation of what is reported."))

    add_body(doc,
        "A region-wise term alone, however, is not sufficient either: when the prediction and the "
        "ground truth do not yet overlap its gradient is weak and poorly conditioned, which is "
        "exactly the situation at the start of training, and because it is non-decomposable it "
        "provides no direct incentive for a crisp boundary. The two families are thus complementary "
        "in a strict sense - one is decomposable and dense, the other is non-decomposable and "
        "metric-aligned - and we use their weighted sum,")

    add_equation(doc,
        r"\mathcal{L}=\lambda_{1}\,\mathcal{L}_{\mathrm{BCE}}"
        r"+\lambda_{2}\,\mathcal{L}_{\mathrm{FT}},\qquad \lambda_{1}=\lambda_{2}=1.")

    add_body(doc, "**Pixel-wise term.** With ", first_indent=False)
    p = doc.paragraphs[-1]
    add_inline(p, r"p_{j}=\sigma\!\left(\hat{y}_{j}\right)")
    set_run(p.add_run(" and "))
    add_inline(p, r"y_{j}\in\{0,1\}")
    set_run(p.add_run(", the binary cross entropy is evaluated on the logits for stability,"))

    add_equation(doc,
        r"\mathcal{L}_{\mathrm{BCE}}=-\frac{1}{HW}\sum_{j=1}^{HW}\Big[y_{j}\log p_{j}"
        r"+\left(1-y_{j}\right)\log\!\left(1-p_{j}\right)\Big].")

    add_body(doc,
        "Its role in the combination is to supply a dense, well-conditioned gradient at every "
        "pixel from the first iteration, which carries the optimisation through the initial phase "
        "in which the region term has almost nothing to work with, and to sharpen the "
        "target-background boundary once the region term has placed the prediction correctly.",
        first_indent=False)

    add_body(doc,
        "**Region-wise term.** Denoting the soft true-positive, false-positive and false-negative "
        "masses of one image by")

    add_equation(doc,
        r"\mathrm{TP}=\sum_{j}p_{j}y_{j},\qquad "
        r"\mathrm{FP}=\sum_{j}p_{j}\left(1-y_{j}\right),\qquad "
        r"\mathrm{FN}=\sum_{j}\left(1-p_{j}\right)y_{j},")

    add_body(doc, "the focal Tversky loss reads", first_indent=False)

    add_equation(doc,
        r"T=\frac{\mathrm{TP}+\varepsilon}{\mathrm{TP}+\alpha\,\mathrm{FP}"
        r"+\beta\,\mathrm{FN}+\varepsilon},\qquad "
        r"\mathcal{L}_{\mathrm{FT}}=\frac{1}{B}\sum_{b=1}^{B}\left(1-T_{b}\right)^{\gamma},")

    add_body(doc, "with ", first_indent=False)
    p = doc.paragraphs[-1]
    add_inline(p, r"\varepsilon=10^{-5}")
    set_run(p.add_run(", "))
    add_inline(p, r"\alpha=0.4")
    set_run(p.add_run(", "))
    add_inline(p, r"\beta=0.6")
    set_run(p.add_run(" and "))
    add_inline(p, r"\gamma=1.33")
    set_run(p.add_run(", where "))
    add_inline(p, r"\alpha")
    set_run(p.add_run(" weights the false positives and "))
    add_inline(p, r"\beta")
    set_run(p.add_run(
        " the false negatives. The two free parameters are what make the region term expressive "
        "rather than merely imbalance-proof. Setting "))
    add_inline(p, r"\beta>\alpha")
    set_run(p.add_run(
        " penalises a missed target more heavily than a false alarm, which encodes the asymmetric "
        "cost structure of the application: a missed target is irrecoverable, whereas a false "
        "alarm can still be rejected by downstream temporal association or track confirmation. "
        "The operating point is therefore biased towards recall by design, and the precision "
        "reported alongside it in the experiments should be read in that light. The exponent "))
    add_inline(p, r"\gamma>1")
    set_run(p.add_run(
        " adds a focal reweighting at the *region* level: since the gradient magnitude scales with "
        ""))
    add_inline(p, r"\gamma\left(1-T\right)^{\gamma-1}")
    set_run(p.add_run(
        ", images that are already well segmented contribute almost nothing and the optimisation "
        "concentrates on the hard, low-contrast samples that dominate the final error. This is the "
        "region-level analogue of focal loss, and it is preferable here to its pixel-level "
        "counterpart because difficulty in this task is a property of the scene - a target "
        "embedded in cloud clutter - rather than of an individual pixel. Averaging over the images "
        "of a batch instead of pooling their counts completes the design, preventing a single "
        "image with a large target from dominating the update."))

    add_body(doc,
        "Taken together, the objective mirrors the architecture: the pixel-wise term supervises "
        "the high-frequency evidence that the decomposition exposes, and the region-wise term "
        "supervises the object-level decision that the low-frequency arbitration and the "
        "multi-scale cascade are designed to produce.")

    doc.save(OUT_PATH)
    print("saved:", OUT_PATH, "| equations:", G._eq_counter[0])


if __name__ == "__main__":
    build()

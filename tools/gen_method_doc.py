# -*- coding: utf-8 -*-
"""Generate the Method section (Word) for the ConvfreqModel / FIFANet described by
config/IRSTD-1K_conv_convfreq.py.

LaTeX -> MathML (latex2mathml) -> OMML (Office MML2OMML.XSL) so that every formula
is a native, editable Word equation.
"""
import os
import latex2mathml.converter as l2m
from lxml import etree
from docx import Document
from docx.shared import Pt, RGBColor, Inches
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT
from docx.oxml.ns import qn

XSL_PATH = r"C:\Program Files\Microsoft Office\root\Office16\MML2OMML.XSL"
OUT_PATH = r"D:\05_Code\Mycode\IRSD_AICC\FIFANet_Method_Section.docx"

_transform = etree.XSLT(etree.parse(XSL_PATH))

BODY_FONT = "Times New Roman"
BODY_SIZE = Pt(10.5)


def latex_to_omml(latex: str):
    mathml = l2m.convert(latex)
    tree = _transform(etree.fromstring(mathml))
    return tree.getroot()


# --------------------------------------------------------------------------- #
# document helpers
# --------------------------------------------------------------------------- #
def set_run(run, size=BODY_SIZE, bold=False, italic=False, font=BODY_FONT):
    run.font.name = font
    run.font.size = size
    run.bold = bold
    run.italic = italic
    run._element.rPr.rFonts.set(qn('w:eastAsia'), font)
    return run


def add_heading(doc, text, level=1):
    sizes = {0: Pt(15), 1: Pt(13), 2: Pt(11.5), 3: Pt(10.5)}
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(12 if level <= 1 else 8)
    p.paragraph_format.space_after = Pt(6)
    run = p.add_run(text)
    set_run(run, size=sizes[level], bold=True)
    return p


def add_body(doc, text, first_indent=True, space_after=Pt(6)):
    """Body text. Supports **bold** and *italic* inline markers."""
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.space_after = space_after
    p.paragraph_format.line_spacing = 1.25
    if first_indent:
        p.paragraph_format.first_line_indent = Inches(0.25)

    import re
    tokens = re.split(r'(\*\*[^*]+\*\*|\*[^*]+\*)', text)
    for tok in tokens:
        if not tok:
            continue
        if tok.startswith('**') and tok.endswith('**'):
            set_run(p.add_run(tok[2:-2]), bold=True)
        elif tok.startswith('*') and tok.endswith('*'):
            set_run(p.add_run(tok[1:-1]), italic=True)
        else:
            set_run(p.add_run(tok))
    return p


def add_bullet(doc, text):
    p = doc.add_paragraph(style='List Bullet')
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.line_spacing = 1.2
    import re
    tokens = re.split(r'(\*\*[^*]+\*\*|\*[^*]+\*)', text)
    for tok in tokens:
        if not tok:
            continue
        if tok.startswith('**') and tok.endswith('**'):
            set_run(p.add_run(tok[2:-2]), bold=True)
        elif tok.startswith('*') and tok.endswith('*'):
            set_run(p.add_run(tok[1:-1]), italic=True)
        else:
            set_run(p.add_run(tok))
    return p


_eq_counter = [0]


def add_equation(doc, latex, numbered=True):
    """Centered display equation with a right-aligned equation number."""
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(6)
    pf = p.paragraph_format
    pf.tab_stops.add_tab_stop(Inches(3.0), WD_TAB_ALIGNMENT.CENTER)
    pf.tab_stops.add_tab_stop(Inches(6.2), WD_TAB_ALIGNMENT.RIGHT)

    set_run(p.add_run("\t"))
    p._p.append(latex_to_omml(latex))
    if numbered:
        _eq_counter[0] += 1
        set_run(p.add_run("\t(%d)" % _eq_counter[0]))
    return p


def add_inline(doc_par, latex):
    doc_par._p.append(latex_to_omml(latex))


# --------------------------------------------------------------------------- #
# content
# --------------------------------------------------------------------------- #
def build():
    doc = Document()
    style = doc.styles['Normal']
    style.font.name = BODY_FONT
    style.font.size = BODY_SIZE
    style.element.rPr.rFonts.set(qn('w:eastAsia'), BODY_FONT)

    for s in doc.sections:
        s.left_margin = s.right_margin = Inches(1.0)
        s.top_margin = s.bottom_margin = Inches(1.0)

    # ------------------------------------------------------------------ #
    add_heading(doc, "Method", level=0)

    # ================================================================== #
    add_heading(doc, "1. Overview of the Proposed Framework", level=1)

    add_body(doc,
        "Infrared small target detection (IRSTD) is fundamentally a problem of separating a "
        "spatially compact, low-contrast signal from a spatially extended, structurally "
        "correlated background. In the spatial domain the two are entangled: a target occupies "
        "only a handful of pixels and carries no reliable shape, texture, or colour cue, so any "
        "purely spatial descriptor that is discriminative enough to fire on a target will also "
        "fire on clutter edges, sensor noise, and high-emissivity background fragments. In the "
        "frequency domain, however, the two components are far better separated: the background "
        "is dominated by low-frequency, slowly varying radiance, whereas point-like targets, "
        "together with clutter edges and noise, live in the high-frequency band. This observation "
        "motivates an explicit, learnable frequency decomposition inside the network rather than a "
        "hand-crafted band-pass filter applied to the input image.",
        first_indent=False)

    add_body(doc,
        "We therefore propose a **cascaded frequency-decomposition and low-frequency-guided fusion "
        "network**, built on a U-shaped encoder-decoder backbone. Given an infrared image ")
    p = doc.paragraphs[-1]
    add_inline(p, r"\mathbf{I}\in\mathbb{R}^{3\times H\times W}")
    set_run(p.add_run(
        ", a residual encoder equipped with cascaded channel-spatial attention produces a "
        "five-level feature pyramid. The four deepest levels are routed through a "
        "**convolutional frequency decomposition block** (convFreqDecomposeBlock), which is the "
        "core contribution of this work and which is instantiated once per pyramid level. Inside "
        "each instance, the features are first projected to a shared compressed width and then "
        "split into a low-frequency component and a high-frequency component by a pair of "
        "*content-adaptive, spatially variant* convolution kernels (convFreqDecompose). The two "
        "components are not simply added back together: they are recombined by a "
        "**low-frequency spiral-guided fusion** module (lowSpiralGuidedFuse), in which the "
        "high-frequency response acts as the query of a deformable cross-attention operator whose "
        "sampling pattern is an Archimedean-spiral neighbourhood, and the low-frequency map acts "
        "as key and value. The fused multi-level features are finally decoded by a cascaded "
        "top-down decoder into a single-channel response map, and the network is optimised by a "
        "joint pixel-wise and region-wise objective."))

    add_body(doc, "The design rationale can be summarised in three points.", first_indent=False)

    add_bullet(doc,
        "**Decomposition must be learned and spatially variant.** A fixed Gaussian or wavelet "
        "kernel imposes the same cut-off everywhere, which is wrong for infrared scenes where sky, "
        "sea-surface, and cloud-edge regions have radically different spectra. We predict a "
        "normalised filter kernel at every spatial location from the content itself, so the "
        "effective cut-off frequency adapts to the local background.")
    add_bullet(doc,
        "**High frequency alone is not evidence of a target.** Clutter edges are also high "
        "frequency. What distinguishes a real target is that its high-frequency energy is "
        "*locally isolated* with respect to its low-frequency surround. We encode exactly this "
        "center-surround criterion by letting the low-frequency map guide the high-frequency map "
        "through sparse deformable attention on a spiral, multi-radius, omni-directional "
        "neighbourhood.")
    add_bullet(doc,
        "**The decomposition should be applied at every scale.** A single decomposition at one "
        "resolution cannot cover the wide size range of infrared targets. We cascade the block "
        "across all four pyramid levels, so each level owns its own filter bank and its own "
        "cut-off, and the cascaded decoder progressively merges the band-separated evidence from "
        "coarse to fine.")

    # ================================================================== #
    add_heading(doc, "2. Convolutional Frequency Decomposition Block", level=1)

    add_body(doc,
        "Let the encoder produce a feature pyramid ")
    p = doc.paragraphs[-1]
    add_inline(p, r"\{\mathbf{F}_l\}_{l=1}^{L}")
    set_run(p.add_run(" with "))
    add_inline(p, r"L=4")
    set_run(p.add_run(", where "))
    add_inline(p, r"\mathbf{F}_l\in\mathbb{R}^{C_l\times H_l\times W_l}")
    set_run(p.add_run(", "))
    add_inline(p, r"C_l\in\{64,128,256,512\}")
    set_run(p.add_run(" and "))
    add_inline(p, r"(H_l,W_l)=(H/2^{\,l},\,W/2^{\,l})")
    set_run(p.add_run(
        ". The convFreqDecomposeBlock holds one independent triplet "
        "(projection, decomposition, fusion) per level. For level "))
    add_inline(p, r"l")
    set_run(p.add_run(", the features are first compressed to a common width "))
    add_inline(p, r"d=128")
    set_run(p.add_run(" by a 1x1 convolution followed by batch normalisation and ReLU,"))

    add_equation(doc,
        r"\mathbf{X}_l=\mathrm{ReLU}\!\left(\mathrm{BN}\!\left(\mathbf{W}_l^{p}\ast\mathbf{F}_l\right)\right)"
        r"\in\mathbb{R}^{d\times H_l\times W_l},")

    add_body(doc,
        "which equalises the channel budget across scales, keeps the cascade parameter-efficient, "
        "and makes the subsequent kernel-prediction heads share an identical structure at every "
        "level. The block then executes", first_indent=False)

    add_equation(doc,
        r"\left(\mathbf{X}_l^{\mathrm{low}},\mathbf{X}_l^{\mathrm{high}}\right)"
        r"=\mathcal{D}_l\!\left(\mathbf{X}_l\right),\qquad "
        r"\mathbf{G}_l=\mathcal{A}_l\!\left(\mathbf{X}_l^{\mathrm{low}},\mathbf{X}_l^{\mathrm{high}}\right),")

    add_body(doc, "where ", first_indent=False)
    p = doc.paragraphs[-1]
    add_inline(p, r"\mathcal{D}_l")
    set_run(p.add_run(" is the convFreqDecompose operator of Section 2.1 and "))
    add_inline(p, r"\mathcal{A}_l")
    set_run(p.add_run(
        " is the lowSpiralGuidedFuse operator of Section 2.2. The levels are traversed from the "
        "coarsest to the finest resolution, and the outputs "))
    add_inline(p, r"\{\mathbf{G}_l\}_{l=1}^{L}")
    set_run(p.add_run(" share the same width "))
    add_inline(p, r"d")
    set_run(p.add_run(" while retaining their native resolutions."))

    # ------------------------------------------------------------------ #
    add_heading(doc, "2.1 Content-Adaptive Convolutional Frequency Decomposition", level=2)

    add_body(doc,
        "The decomposition operator replaces the fixed transform of classical filtering with a "
        "pair of kernels that are *predicted from the feature content at every pixel*. We drop "
        "the level index for clarity and write the input as ",
        first_indent=False)
    p = doc.paragraphs[-1]
    add_inline(p, r"\mathbf{X}\in\mathbb{R}^{d\times h\times w}")
    set_run(p.add_run("."))

    add_body(doc, "**Kernel prediction.** Two lightweight encoders, implemented as 3x3 "
        "convolutions, regress an unnormalised kernel map for the low-pass and the high-pass "
        "branch respectively,")

    add_equation(doc,
        r"\mathbf{M}^{\mathrm{low}}=\mathbf{W}^{\mathrm{low}}\ast\mathbf{X}\in"
        r"\mathbb{R}^{k_{\ell}^{2}\times h\times w},\qquad "
        r"\mathbf{M}^{\mathrm{high}}=\mathbf{W}^{\mathrm{high}}\ast\mathbf{X}\in"
        r"\mathbb{R}^{k_{h}^{2}\times h\times w},")

    add_body(doc, "with kernel sizes ", first_indent=False)
    p = doc.paragraphs[-1]
    add_inline(p, r"k_{\ell}=5")
    set_run(p.add_run(" and "))
    add_inline(p, r"k_{h}=3")
    set_run(p.add_run(
        ". The asymmetry is deliberate: a larger support yields a narrower transition band and "
        "hence a purer low-frequency estimate of the background, whereas a compact support keeps "
        "the high-pass residual strictly local, which matches the few-pixel extent of infrared "
        "targets."))

    add_body(doc,
        "**Kernel normalisation with a Hamming window.** The raw kernel maps are turned into "
        "valid, energy-preserving filters by a two-stage normaliser. At every spatial position ")
    p = doc.paragraphs[-1]
    add_inline(p, r"\mathbf{p}=(x,y)")
    set_run(p.add_run(", the "))
    add_inline(p, r"k^{2}")
    set_run(p.add_run(" kernel entries are first passed through a softmax,"))

    add_equation(doc,
        r"\tilde{m}_{u,v}(\mathbf{p})=\frac{\exp\!\left(M_{u,v}(\mathbf{p})\right)}"
        r"{\sum_{(u',v')\in\Omega_k}\exp\!\left(M_{u',v'}(\mathbf{p})\right)},"
        r"\qquad (u,v)\in\Omega_k=\left\{-\lfloor k/2\rfloor,\dots,\lfloor k/2\rfloor\right\}^{2},")

    add_body(doc,
        "which guarantees non-negativity and unit gain, so that the filtered feature cannot drift "
        "in magnitude and no artificial bias is introduced into the background estimate. The "
        "softmax kernel is then modulated by a two-dimensional Hamming window and renormalised,",
        first_indent=False)

    add_equation(doc,
        r"K_{u,v}(\mathbf{p})=\frac{\tilde{m}_{u,v}(\mathbf{p})\,\Lambda_{u,v}}"
        r"{\sum_{(u',v')\in\Omega_k}\tilde{m}_{u',v'}(\mathbf{p})\,\Lambda_{u',v'}},"
        r"\qquad \Lambda_{u,v}=\lambda(u)\,\lambda(v),")

    add_body(doc, "where ", first_indent=False)
    p = doc.paragraphs[-1]
    add_inline(p, r"\lambda(n)=0.54-0.46\cos\!\left(\frac{2\pi n}{k-1}\right)")
    set_run(p.add_run(
        " is the one-dimensional Hamming window and the window is precomputed once and stored as "
        "a non-trainable buffer. The window is what makes the decomposition well behaved in the "
        "frequency domain. A kernel with abrupt truncation at the boundary of its finite support "
        "is equivalent to multiplying an ideal filter by a rectangular window, whose spectrum has "
        "large side lobes; the resulting spectral leakage causes background energy to bleed into "
        "the high-frequency branch and produces ringing around strong clutter edges, precisely the "
        "pattern that is later mistaken for a target. Tapering the kernel towards its boundary "
        "suppresses those side lobes and yields a smooth, monotonically decaying frequency "
        "response, so the two branches become genuinely complementary."))

    add_body(doc,
        "**Low-frequency branch.** The normalised kernel is applied by content-aware reassembly: "
        "every output position aggregates its reflection-padded neighbourhood with its own kernel,")

    add_equation(doc,
        r"\mathbf{X}^{\mathrm{low}}(c,\mathbf{p})=\sum_{(u,v)\in\Omega_{k_{\ell}}}"
        r"K^{\mathrm{low}}_{u,v}(\mathbf{p})\;\mathbf{X}\!\left(c,\mathbf{p}+(u,v)\right)"
        r"\;\triangleq\;\Phi\!\left(\mathbf{X};K^{\mathrm{low}}\right).")

    add_body(doc,
        "Because the kernel depends on the position, this is a spatially variant convolution: it "
        "behaves as a strong smoother inside homogeneous sky regions and automatically sharpens "
        "its response near structural boundaries, so that the background estimate does not smear "
        "across a cloud edge or a horizon line. The kernel is shared across the ",
        first_indent=False)
    p = doc.paragraphs[-1]
    add_inline(p, r"d")
    set_run(p.add_run(
        " channels, which keeps the cost at one kernel map per position instead of one per "
        "channel and enforces a consistent band split across the whole feature vector."))

    add_body(doc,
        "**High-frequency branch.** Rather than learning an unconstrained high-pass filter, which "
        "would be free to become an arbitrary edge detector, we construct the high-frequency "
        "component as an *unsharp-masking residual* around identity,")

    add_equation(doc,
        r"\mathbf{X}^{\mathrm{high}}=\mathbf{X}+\underbrace{\left(\mathbf{X}-"
        r"\Phi\!\left(\mathbf{X};K^{\mathrm{high}}\right)\right)}_{\text{high-pass residual}}"
        r"=2\mathbf{X}-\Phi\!\left(\mathbf{X};K^{\mathrm{high}}\right).")

    add_body(doc, "Since ", first_indent=False)
    p = doc.paragraphs[-1]
    add_inline(p, r"K^{\mathrm{high}}")
    set_run(p.add_run(
        " is non-negative and sums to one, it is itself a smoothing operator, and the bracketed "
        "term is exactly the response of the complementary filter "))
    add_inline(p, r"\delta-K^{\mathrm{high}}")
    set_run(p.add_run(
        ", i.e. a genuine high-pass operator with zero DC gain. Writing the branch this way has "
        "three consequences. First, the formulation is unbiased at initialisation: when the "
        "predicted kernel is close to a Dirac impulse the residual vanishes and the branch reduces "
        "to the identity, so training starts from a lossless state and the block can be inserted "
        "into a pretrained backbone without destroying it. Second, the target signal is "
        "*amplified rather than extracted*: the output preserves the original feature and adds the "
        "local contrast on top of it, which is the discrete analogue of the classical "
        "local-contrast measure used in model-driven IRSTD. Third, because the smoothing kernel is "
        "content-adaptive, the amount of amplification is itself adaptive, and flat regions, where "
        "the residual is near zero, contribute no spurious high-frequency energy."))

    add_body(doc,
        "The pair ")
    p = doc.paragraphs[-1]
    add_inline(p, r"\left(\mathbf{X}^{\mathrm{low}},\mathbf{X}^{\mathrm{high}}\right)")
    set_run(p.add_run(
        " thus forms a learned, spatially variant and approximately complementary filter bank: the "
        "first carries the smooth background context and the scene-level semantics, the second "
        "carries the target signature together with edges and noise. Disambiguating the latter two "
        "is the task of the fusion module."))

    # ------------------------------------------------------------------ #
    add_heading(doc, "2.2 Low-Frequency Spiral-Guided Fusion", level=2)

    add_body(doc,
        "A naive recombination such as concatenation or addition would treat every high-frequency "
        "response equally, and clutter edges would survive exactly as well as targets. We instead "
        "let the low-frequency map *arbitrate* the high-frequency map through a sparse deformable "
        "cross-attention whose sampling geometry is designed for center-surround reasoning.",
        first_indent=False)

    add_body(doc, "**Query / key projection.** Two 3x3 convolution-BN-ReLU stems embed the two "
        "components, and the results are flattened into token sequences of length ")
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
        "The asymmetry of the roles is the essence of the module: the *query comes from the high "
        "frequency* and therefore asks the question \"is there an isolated bright structure "
        "here?\", while the *key and value come from the low frequency* and therefore answer with "
        "the surrounding background context.", first_indent=False)

    add_body(doc, "**Spiral sampling pattern.** For each attention head ")
    p = doc.paragraphs[-1]
    add_inline(p, r"m\in\{1,\dots,M\}")
    set_run(p.add_run(" and each sampling point "))
    add_inline(p, r"n\in\{1,\dots,P\}")
    set_run(p.add_run(", with "))
    add_inline(p, r"M=8")
    set_run(p.add_run(" heads and "))
    add_inline(p, r"P=4")
    set_run(p.add_run(" points per head, we define a fixed Archimedean-spiral offset"))

    add_equation(doc,
        r"\bar{\boldsymbol{\delta}}_{m,n}=\left(\rho_{n}\cos\theta_{m,n},\;"
        r"\rho_{n}\sin\theta_{m,n}\right),\qquad "
        r"\theta_{m,n}=\frac{2\pi n}{P}+\frac{2\pi m}{M},\qquad "
        r"\rho_{n}=r_{0}+n\,\Delta r,")

    add_body(doc, "with ", first_indent=False)
    p = doc.paragraphs[-1]
    add_inline(p, r"r_{0}=\Delta r=1")
    set_run(p.add_run(
        " in feature-grid units. Within one head the radius grows linearly while the azimuth "
        "advances by a constant increment, tracing a discrete spiral; across heads an angular "
        "phase shift "))
    add_inline(p, r"2\pi m/M")
    set_run(p.add_run(" rotates the whole spiral, so the "))
    add_inline(p, r"M\times P=32")
    set_run(p.add_run(
        " points jointly tile the annular neighbourhood in both the radial and the angular "
        "direction without collision. This is precisely the geometry required by a "
        "center-surround contrast test: an infrared target is an approximately isotropic point "
        "spread function, so the evidence for it is that the center differs from its surround at "
        "*several radii and in all directions simultaneously*. A single-radius or axis-aligned "
        "pattern, such as the cross-shaped or the square neighbourhood, can be satisfied by a "
        "straight clutter edge, whereas the multi-radius omni-directional spiral cannot. The fixed "
        "pattern is stored as a non-trainable buffer and corrected by a learnable residual "))
    add_inline(p, r"\boldsymbol{\Delta}_{m,n}\in\mathbb{R}^{2}")
    set_run(p.add_run(" that is initialised to zero and shared across all queries,"))

    add_equation(doc,
        r"\boldsymbol{\delta}_{m,n}=\bar{\boldsymbol{\delta}}_{m,n}+\boldsymbol{\Delta}_{m,n}.")

    add_body(doc,
        "Sharing the offsets over spatial positions, instead of regressing them per query as in "
        "standard deformable attention, is a deliberate regularisation: it costs only ",
        first_indent=False)
    p = doc.paragraphs[-1]
    add_inline(p, r"2MP")
    set_run(p.add_run(
        " parameters, it prevents the sampling geometry from collapsing onto a degenerate "
        "configuration when the foreground occupies a negligible fraction of the pixels, and it "
        "preserves the geometric prior while still letting the network tune the optimal "
        "surround radius for a given dataset."))

    add_body(doc, "**Deformable cross-attention.** Let ")
    p = doc.paragraphs[-1]
    add_inline(p, r"\mathbf{r}_{i}=\left(\tfrac{x_{i}+0.5}{w},\tfrac{y_{i}+0.5}{h}\right)\in[0,1]^{2}")
    set_run(p.add_run(" be the normalised reference point of query "))
    add_inline(p, r"i")
    set_run(p.add_run(". The sampling locations on the low-frequency map are"))

    add_equation(doc,
        r"\mathbf{p}_{i,m,n}=\mathbf{r}_{i}+\boldsymbol{\delta}_{m,n}\oslash(w,h),")

    add_body(doc,
        "where the division normalises the offsets to the feature grid. The attention weights are "
        "regressed from the *high-frequency* query and normalised over the sampling points of each "
        "head,", first_indent=False)

    add_equation(doc,
        r"A_{i,m,n}=\frac{\exp\!\left(\left(\mathbf{W}_{a}\hat{\mathbf{q}}_{i}\right)_{m,n}\right)}"
        r"{\sum_{n'=1}^{P}\exp\!\left(\left(\mathbf{W}_{a}\hat{\mathbf{q}}_{i}\right)_{m,n'}\right)},"
        r"\qquad \sum_{n=1}^{P}A_{i,m,n}=1,")

    add_body(doc,
        "while the values are projected from the *low-frequency* tokens, and the head outputs are "
        "gathered by bilinear interpolation at the sampled locations and concatenated,",
        first_indent=False)

    add_equation(doc,
        r"\mathbf{z}_{i}=\mathbf{W}_{o}\!\left[\;\|_{m=1}^{M}\;\sum_{n=1}^{P}"
        r"A_{i,m,n}\;\mathbf{W}_{v}^{(m)}\hat{\mathbf{k}}\!\left(\mathbf{p}_{i,m,n}\right)\right].")

    add_body(doc,
        "**Gated residual fusion.** The aggregated low-frequency context is finally recombined "
        "with the two branches by a multiplicative gate followed by layer normalisation, and the "
        "token sequence is reshaped back to a feature map,")

    add_equation(doc,
        r"\mathbf{G}=\mathrm{reshape}\Big(\mathrm{LN}\big(\hat{\mathbf{K}}"
        r"+\hat{\mathbf{Q}}\odot\mathbf{Z}\big)\Big)\in\mathbb{R}^{d\times h\times w},")

    add_body(doc, "where ", first_indent=False)
    p = doc.paragraphs[-1]
    add_inline(p, r"\odot")
    set_run(p.add_run(
        " denotes the Hadamard product. The semantics of this expression deserve emphasis. The "
        "low-frequency token "))
    add_inline(p, r"\hat{\mathbf{K}}")
    set_run(p.add_run(
        " is the base signal, so the module never discards the background context that is needed "
        "to localise a target relative to its surroundings. The correction term is a "
        "*second-order interaction* "))
    add_inline(p, r"\hat{\mathbf{Q}}\odot\mathbf{Z}")
    set_run(p.add_run(
        ": it is large only where the high-frequency response is strong *and* the spiral-sampled "
        "low-frequency surround supports it. A clutter edge produces a strong query but a "
        "surround that is consistent along the edge direction, so the attention distributes its "
        "mass over points that are mutually similar and the resulting gate is weak; an isolated "
        "target produces a surround that is uniformly different at every azimuth, so the gate is "
        "strong. Pure additive fusion cannot express this conjunction, which is why the "
        "multiplicative form is used. Finally, because attention is evaluated only at "))
    add_inline(p, r"MP")
    set_run(p.add_run(" locations per query, the cost is "))
    add_inline(p, r"\mathcal{O}(hw\,MPd)")
    set_run(p.add_run(" instead of the "))
    add_inline(p, r"\mathcal{O}\!\left((hw)^{2}d\right)")
    set_run(p.add_run(
        " of dense attention, which makes it affordable to run the module at the high-resolution "
        "pyramid levels where small targets actually live."))

    # ================================================================== #
    add_heading(doc, "3. Cascaded Architecture and Optimisation", level=1)

    add_heading(doc, "3.1 Cascaded Encoder-Decoder Network", level=2)

    add_body(doc,
        "The overall network cascades the proposed block at three different granularities: inside "
        "each residual unit (attention cascade), across the pyramid levels (frequency cascade), "
        "and along the top-down decoding path (semantic cascade).", first_indent=False)

    add_body(doc,
        "**Encoder with cascaded attention.** The input is lifted to 16 channels by a 1x1 "
        "convolution and processed by five stages with widths ")
    p = doc.paragraphs[-1]
    add_inline(p, r"[16,64,128,256,512]")
    set_run(p.add_run(" and "))
    add_inline(p, r"[1,2,2,2,2]")
    set_run(p.add_run(
        " residual units, each stage preceded by a 2x2 max-pooling except the first. A residual "
        "unit applies two 3x3 convolutions and then refines the result by a *cascade* of channel "
        "and spatial attention before the identity shortcut,"))

    add_equation(doc,
        r"\mathbf{U}=\mathrm{BN}\!\left(\mathbf{W}_{2}\ast\mathrm{ReLU}\!\left(\mathrm{BN}"
        r"\left(\mathbf{W}_{1}\ast\mathbf{X}\right)\right)\right),\qquad "
        r"\mathbf{V}=\mathcal{M}_{c}(\mathbf{U})\odot\mathbf{U},")

    add_equation(doc,
        r"\mathbf{Y}=\mathrm{ReLU}\!\left(\mathcal{M}_{s}(\mathbf{V})\odot\mathbf{V}"
        r"+\mathcal{S}(\mathbf{X})\right),")

    add_body(doc, "where ", first_indent=False)
    p = doc.paragraphs[-1]
    add_inline(p, r"\mathcal{M}_{c}")
    set_run(p.add_run(
        " is a squeeze-excitation style channel gate driven by the sum of global average and "
        "global max pooling, "))
    add_inline(p, r"\mathcal{M}_{s}")
    set_run(p.add_run(
        " is a spatial gate produced by a 7x7 convolution over the channel-wise average and "
        "maximum maps, and "))
    add_inline(p, r"\mathcal{S}")
    set_run(p.add_run(
        " is the identity or a 1x1 projection when the shape changes. Applying the channel gate "
        "before the spatial gate matters here: the channel gate first decides *which* frequency-"
        "and-orientation selective filters are relevant, and the spatial gate then decides "
        "*where*, which is the correct order when the spatial evidence is only a few pixels wide. "
        "The stages emit "))
    add_inline(p, r"\mathbf{F}_{0}")
    set_run(p.add_run(" at full resolution and the pyramid "))
    add_inline(p, r"\{\mathbf{F}_{1},\mathbf{F}_{2},\mathbf{F}_{3},\mathbf{F}_{4}\}")
    set_run(p.add_run(" at strides 2, 4, 8 and 16."))

    add_body(doc,
        "**Frequency cascade in the neck.** The four pyramid levels are fed to the "
        "convFreqDecomposeBlock, which instantiates an independent projection, filter-bank and "
        "fusion triplet per level and returns band-separated features of uniform width ")
    p = doc.paragraphs[-1]
    add_inline(p, r"d=128")
    set_run(p.add_run(":"))

    add_equation(doc,
        r"\mathbf{G}_{l}=\mathcal{A}_{l}\!\left(\mathcal{D}_{l}\!\left(\mathrm{ReLU}"
        r"\left(\mathrm{BN}\left(\mathbf{W}^{p}_{l}\ast\mathbf{F}_{l}\right)\right)\right)\right),"
        r"\qquad l=4,3,2,1.")

    add_body(doc,
        "Because each level owns its kernel-prediction heads, the effective cut-off is learned "
        "per scale: the coarse levels learn a low cut-off that models the global radiance "
        "gradient, whereas the fine levels learn a high cut-off that isolates point-like "
        "responses. This is what allows a single network to cover targets ranging from one pixel "
        "to a few tens of pixels. Note that the full-resolution feature ", first_indent=False)
    p = doc.paragraphs[-1]
    add_inline(p, r"\mathbf{F}_{0}")
    set_run(p.add_run(
        " deliberately bypasses the neck; at stride 1 a target may cover only a couple of pixels, "
        "and any filtering there risks destroying the very signal to be detected, so the raw "
        "detail is preserved and injected directly into the last decoder stage."))

    add_body(doc,
        "**Cascaded top-down decoder.** The band-separated pyramid is decoded by a chain in which "
        "every stage consumes the upsampled output of the previous stage concatenated with the "
        "skip connection of the corresponding level, and refines it with the same residual "
        "attention unit "
        )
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

    add_body(doc, "where ", first_indent=False)
    p = doc.paragraphs[-1]
    add_inline(p, r"\mathcal{U}")
    set_run(p.add_run(
        " is bilinear upsampling by a factor of two and "))
    add_inline(p, r"[\,\cdot\,\|\,\cdot\,]")
    set_run(p.add_run(
        " is channel concatenation. The decoder widths follow "))
    add_inline(p, r"[256,128,64,16]")
    set_run(p.add_run(
        ", tapering as the resolution grows so that the computation stays bounded at stride 1. "
        "The cascade is what converts the per-level frequency evidence into a single coherent "
        "decision: the coarse level contributes a reliable but poorly localised hypothesis, and "
        "each finer stage refines the localisation with its own high-frequency residual while "
        "remaining anchored to the hypothesis inherited from above, which suppresses the isolated "
        "high-frequency false alarms that a single-scale detector would report. The final "
        "response map "))
    add_inline(p, r"\hat{\mathbf{Y}}")
    set_run(p.add_run(
        " is produced at the input resolution by a 1x1 convolution, and the binary mask is "
        "obtained at inference by thresholding "))
    add_inline(p, r"\sigma(\hat{\mathbf{Y}})")
    set_run(p.add_run(" at 0.5."))

    # ------------------------------------------------------------------ #
    add_heading(doc, "3.2 Loss Function", level=2)

    add_body(doc,
        "Infrared small target detection is a segmentation problem with an extreme foreground-"
        "background imbalance: targets typically occupy far less than 0.1% of the pixels. A purely "
        "pixel-wise objective is dominated by the background and converges to a degenerate "
        "all-negative solution, whereas a purely region-wise objective gives unstable gradients "
        "when the predicted and the ground-truth regions do not overlap at all. We therefore "
        "optimise a weighted combination of the two,", first_indent=False)

    add_equation(doc,
        r"\mathcal{L}=\lambda_{1}\,\mathcal{L}_{\mathrm{BCE}}"
        r"+\lambda_{2}\,\mathcal{L}_{\mathrm{FT}},\qquad \lambda_{1}=\lambda_{2}=1.")

    add_body(doc, "**Pixel-wise term.** With ", first_indent=False)
    p = doc.paragraphs[-1]
    add_inline(p, r"p_{j}=\sigma\!\left(\hat{y}_{j}\right)")
    set_run(p.add_run(" and "))
    add_inline(p, r"y_{j}\in\{0,1\}")
    set_run(p.add_run(
        " the ground-truth label of pixel "))
    add_inline(p, r"j")
    set_run(p.add_run(
        ", the binary cross entropy is computed directly on the logits for numerical stability,"))

    add_equation(doc,
        r"\mathcal{L}_{\mathrm{BCE}}=-\frac{1}{HW}\sum_{j=1}^{HW}\Big[y_{j}\log p_{j}"
        r"+\left(1-y_{j}\right)\log\!\left(1-p_{j}\right)\Big].")

    add_body(doc,
        "This term supplies a dense, well-conditioned gradient at every pixel and is responsible "
        "for the crispness of the boundary between target and background.", first_indent=False)

    add_body(doc,
        "**Region-wise term.** The second term is a focal Tversky loss. Denoting the soft "
        "true-positive, false-positive and false-negative masses of one image by")

    add_equation(doc,
        r"\mathrm{TP}=\sum_{j}p_{j}y_{j},\qquad "
        r"\mathrm{FP}=\sum_{j}p_{j}\left(1-y_{j}\right),\qquad "
        r"\mathrm{FN}=\sum_{j}\left(1-p_{j}\right)y_{j},")

    add_body(doc, "the Tversky index and the loss read", first_indent=False)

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
    set_run(p.add_run(
        ". Here "))
    add_inline(p, r"\alpha")
    set_run(p.add_run(" weights the false positives and "))
    add_inline(p, r"\beta")
    set_run(p.add_run(
        " the false negatives. Three properties of this choice are relevant. First, because the "
        "index is a ratio of region masses, it is invariant to the size of the background and "
        "therefore immune to the class imbalance that cripples the pixel-wise term; the two terms "
        "are complementary for exactly this reason. Second, setting "))
    add_inline(p, r"\beta>\alpha")
    set_run(p.add_run(
        " penalises a missed target more heavily than a false alarm, which reflects the asymmetric "
        "cost structure of the application: a missed target is irrecoverable, whereas a false "
        "alarm can be filtered by downstream temporal association. This deliberately biases the "
        "operating point towards higher recall. Third, the exponent "))
    add_inline(p, r"\gamma>1")
    set_run(p.add_run(
        " introduces a focal reweighting at the *region* level. Differentiating shows that the "
        "gradient magnitude scales with "))
    add_inline(p, r"\gamma\left(1-T\right)^{\gamma-1}")
    set_run(p.add_run(
        ", so images that are already well segmented, for which "))
    add_inline(p, r"T\to1")
    set_run(p.add_run(
        ", contribute almost nothing, and the optimisation concentrates on the hard, low-contrast "
        "samples that dominate the final error. The loss is averaged over the images of a batch "
        "rather than accumulated over the whole batch, so a single image containing a large target "
        "cannot dominate the update."))

    add_body(doc,
        "**Optimisation.** The network is trained end to end with Adam at an initial learning rate "
        "of "
        )
    p = doc.paragraphs[-1]
    add_inline(p, r"10^{-3}")
    set_run(p.add_run(", decayed by a factor of 0.8 every 10 epochs, for 100 epochs with a batch "
        "size of 32 on 256x256 crops. Results are reported under the five-fold cross-validation "
        "protocol detailed in the experimental settings, and for each fold the checkpoint with the "
        "best validation IoU is retained for testing on the fixed held-out test set."))

    doc.save(OUT_PATH)
    print("saved:", OUT_PATH, "| equations:", _eq_counter[0])


if __name__ == "__main__":
    build()

# 360°-JEPA: Latent Prediction Is All You Need

Yao Zhang1,2,8 Shijie Lian3,2,8 Bin Yu4,2,8 Haishan Liu5,2,8 Changti Wu6,2,8 Hang Phung9

Zheng Hu2 Ruoqi Yang2,8,10 Tao Luo8,11 Kai Hu8 Yichao Du8 Zhirui Zhang8 Zhaoyang Zeng8

Jingdong Wang2,8 Yu Wu1,†\\dagger Kai Chen2,7,8,†\\dagger

1Wuhan University 2Zhongguancun Academy

3Huazhong University of Science and Technology

4Harbin Institute of Technology

5Nanjing University 6East China Normal University

7Zhongguancun Institute of Artificial Intelligence 8DeepCybo 9SCUT 10BUAA 11ZJU

Project Page: [https://deepcybo-physai.github.io/360-JEPA](https://deepcybo-physai.github.io/360-JEPA "")

© none

![Overview teaser showing unlabeled panoramic adaptation via ray-aligned latent prediction and downstream results across semantic segmentation, metric depth, surface normals, human pose, scene recognition, denoising, and point-cloud visualizations.](https://arxiv.org/html/2612.22573v3/fig1.png)Figure 1. 360°-JEPA: Learning general-purpose panoramic representations through ray-aligned latent prediction. By predicting latent representations at corresponding physical rays, 360°-JEPA adapts pretrained visual encoders to unlabeled panoramas without specialized spherical architectures or task-specific pseudo-labels, supporting diverse panoramic perception, geometric understanding, and image restoration tasks.Overview teaser showing unlabeled panoramic adaptation via ray-aligned latent prediction and downstream results across semantic segmentation, metric depth, surface normals, human pose, scene recognition, denoising, and point-cloud visualizations.

###### Abstract.

Can plain pretrained visual encoders master 360∘360^{\\circ} panoramic geometry through latent prediction alone? On a sphere, 3D camera rotation neither occludes surfaces nor depends on scene depth: every viewing direction retains its physical identity while undergoing nonlinear deformation on the 2D equirectangular grid. Exploiting this exact ray correspondence, 360°-JEPA adapts unmodified visual encoders to unlabeled panoramas via a remarkably simple objective—predicting momentum-teacher representations along aligned physical rays, instantiated as either continuous embeddings or learned prototype distributions. One pass over 85k panoramas takes just 1.51.5 GPU-hours, leaves deployment inference cost unchanged, and more than doubles polar semantic retention while boosting depth accuracy by over 1010 points on DINOv3-L. Disentangling target form from coordinate transport reveals that _predicting already visible rays across rotated frames_ drives most of the gain by directly suppressing projection-induced feature drift. Without task priors or architectural customization, the same recipe improves rotated segmentation across 1515 of 1616 diverse pretrained backbones—and even upgrades task-distilled panoramic encoders—while scaling monotonically across six DINOv3 capacities from 21M to 6.7B parameters to reach 54.9854.98 upright and 54.4954.49 rotated mIoU, virtually closing the orientation gap. Finally, we introduce 360RepBench, evaluating frozen representations across 14 perception, geometric, and restoration tracks powered by our 30,000-pair PanoEnhance-10K dataset.

###### Keywords:

panoramic representation learning, omnidirectional vision, joint-embedding predictive architectures, self-supervised learning, spherical geometry

††authorsaddresses: †\\daggerCorresponding authors.
First-author email: [sydeloria@gmail.com](mailto:sydeloria@gmail.com "").

Work done during internship at DeepCybo.

## 1\. Introduction

Visual foundation models pretrained on perspective photographs learn representations that transfer across diverse recognition and geometric tasks ( [Dosovitskiy et al., 2020](https://arxiv.org/html/2612.22573#bib.bib20 ""); [Oquab et al., 2023](https://arxiv.org/html/2612.22573#bib.bib40 ""); [Siméoni et al., 2025](https://arxiv.org/html/2612.22573#bib.bib44 ""); [Mur-Labadia et al., 2026](https://arxiv.org/html/2612.22573#bib.bib39 "")). Omnidirectional perception raises a fundamental question: how can this capability be extended to the full sphere when planar image parameterization conflicts with spherical geometry? A panorama records all viewing directions I:𝕊2→ℝ3I:\\mathbb{S}^{2}\\to\\mathbb{R}^{3} from a single optical center. In the continuous spherical domain, a 3D camera rotation R∈SO⁡(3)R\\in\\mathrm{SO}(3) neither reveals unseen surfaces nor removes existing rays; every viewing direction retains its physical identity and solid angle. When unwrapped onto a 2D equirectangular projection (ERP), however, that same rotation translates content across the longitudinal seam under yaw and stretches equatorial structures into distorted polar regions under tilt (Fig. [1](https://arxiv.org/html/2612.22573#S0.F1 "Figure 1 ‣ 360°-JEPA: Latent Prediction Is All You Need")). Consequently, planar encoders degrade substantially when camera orientation departs from an upright horizon.

Existing panoramic learning methods address this mismatch through two main strategies. The first builds spherical symmetry into the backbone via spherical convolutions or gauge-equivariant attention on icosahedral meshes ( [Cohen et al., 2018](https://arxiv.org/html/2612.22573#bib.bib18 ""); [Zhou et al., 2026](https://arxiv.org/html/2612.22573#bib.bib62 "")). While geometrically principled, replacing the planar Vision Transformer (ViT) grid forfeits direct initialization from modern web-scale foundation models. The second retains a plain ViT on ERP inputs and distills multi-task pseudo-labels rendered across perspective tangent views from external semantic, depth, and normal specialists ( [Zhang et al., 2026](https://arxiv.org/html/2612.22573#bib.bib57 "")). Although effective on canonical upright benchmarks, multi-task pseudo-labeling incurs high preprocessing and training costs, and inherits the upright orientation bias of its perspective teachers.

In this work, we show that to adapt a plain pretrained encoder into a general-purpose, rotation-resilient panoramic representation, _latent prediction is all you need_—requiring neither specialized spherical operators, nor external task pseudo-labels, nor pixel reconstruction, nor auxiliary relational or regularizer heuristics. Full-sphere capture offers a uniquely clean geometric basis for self-supervision: unlike perspective video or multi-view imagery, where relating views depends on scene depth, camera translation, and disocclusions, any spherical rotation R∈SO⁡(3)R\\in\\mathrm{SO}(3) defines a known, closed-form bijection u↦R​uu\\mapsto Ru over physical rays. Projection distortion under orientation change can therefore serve directly as a dense predictive supervision signal.

We formulate 360°-JEPA around Joint-Embedding Predictive Architectures (JEPAs), which define prediction error in representation space rather than pixel space ( [LeCun, 2022](https://arxiv.org/html/2612.22573#bib.bib33 ""); [Assran et al., 2023](https://arxiv.org/html/2612.22573#bib.bib3 ""); [Bardes et al., 2024](https://arxiv.org/html/2612.22573#bib.bib6 ""); [Mur-Labadia et al., 2026](https://arxiv.org/html/2612.22573#bib.bib39 ""); [Chen et al., 2025](https://arxiv.org/html/2612.22573#bib.bib14 "")). A plain student ViT encodes a masked, rotated ERP panorama (256×512256\\times 512), and a lightweight predictor estimates the dense representation of the complete panorama (384×768384\\times 768) produced by an exponential-moving-average (EMA) teacher along corresponding physical rays. Within an identical predictive architecture, we instantiate two learned latent targets: _continuous prediction_ (360°-JEPA-C), which regresses normalized teacher feature vectors, and _probabilistic prediction_ (360°-JEPA-P), which matches categorical distributions over learned, annotation-free prototypes as in self-distillation ( [Caron et al., 2021](https://arxiv.org/html/2612.22573#bib.bib11 ""); [Zhou et al., 2021](https://arxiv.org/html/2612.22573#bib.bib61 "")). Both the predictor and the higher-resolution teacher are used only during adaptation; deployment retains the unmodified student ViT at its exact original inference cost.

These observations motivate four questions. Can a plain visual encoder master panoramic geometry from latent prediction alone? Which rays and target parameterizations drive spherical representation quality? Does the same unlabeled recipe generalize across diverse architectures, task-distilled hosts, and multi-billion-parameter scales? And how can frozen panoramic encoders be benchmarked uniformly across perception, geometry, and restoration?

- •


Latent Prediction Is All You Need for 360∘360^{\\circ} Vision. We show that a remarkably simple objective—predicting momentum-teacher representations along aligned physical rays—suffices to adapt unmodified pretrained encoders to unlabeled panoramas, requiring no architectural customization, task priors, pixel reconstruction, or auxiliary regularizers. One pass over 85k panoramas adapts DINOv3-L in just 1.21.2–1.51.5 GPU-hours (<10​GiB<\\!10\\,\\mathrm{GiB} VRAM) with zero inference overhead (335.81335.81 GFLOPs), more than doubling polar semantic retention (19.72→46.7819.72\\to 46.78 mIoU), lifting linear depth δ1\\delta\_{1} by +10.94+10.94 points, and extending seamlessly to full 180∘180^{\\circ} inversion stability under SO⁡(3)\\mathrm{SO}(3) Haar rotations.

- •


Geometric Mechanism of Spherical Predictive Learning. Controlled factorials across support, coordinate frame, and target form reveal two orthogonal principles: (i) cross-frame prediction at _already visible_ rays drives tilt robustness—accounting for +13.06+13.06 of the +13.65+13.65-point rotated mIoU gain on V-JEPA 2.1-L and lifting bare-encoder feature cosine by +0.27+0.27 (+16.0+16.0 mIoU) on DINOv3-L in the most extreme ERP warp-Jacobian anisotropy quintile; and (ii) target parameterization (360°-JEPA-P vs. 360°-JEPA-C) acts additively with frame transport to govern semantic versus 3D geometric linear readability.

- •


Cross-Architecture Generality, Host Continuation, and Scaling to 6.7B. The identical one-pass recipe improves rotated segmentation across 1515 of 1616 diverse pretrained backbones (up to +17.25+17.25 mIoU), serves as a plug-and-play unlabeled continuation stage on task-distilled panoramic hosts—recovering +25.5+25.5–+26.1+26.1 polar mIoU points while pushing upright depth δ1\\delta\_{1} to 84.09%84.09\\% and surface-normal error to 24.61∘24.61^{\\circ}—and scales monotonically across six DINOv3 capacities from 21M to 6.7B parameters to 54.9854.98 upright and 54.4954.49 rotated mIoU (<0.5<\\!0.5-point drop), tracking sub-billion segmentation scaling trends with positive three-seed cross-frame gains at every scale.

- •


360RepBench and PanoEnhance-10K. We establish a 14-track frozen-representation benchmark spanning scene perception, longitude-periodic seam-wrapped instance understanding (lifting seam-crossing recall from 26.73%26.73\\% to 67.26%67.26\\%), and parameter-free spherical diagnostics across 3939 checkpoints, together with PanoEnhance-10K, a 30,000-pair outdoor panoramic deraining, dehazing, and denoising dataset.


Three panels illustrate distributed and contiguous spherical contexts, visible and hidden prediction targets, and physical-ray correspondence under same-frame and cross-frame prediction.
Figure 2. Predictive task design on the sphere.
(a) _Context support_ ΩC\\Omega\_{C} specifies which physical directions are observed, either as distributed blocks or contiguous caps.
(b) _Target support_ ΩT\\Omega\_{T} distinguishes visible, near-hidden, and far-hidden rays by angular distance from the context boundary.
(c) _Coordinate frame_ specifies whether teacher targets share the student orientation (RT=RSR\_{T}=R\_{S}) or cross orientations (RT≠RSR\_{T}\\neq R\_{S}) under known physical-ray correspondence.Three panels illustrate distributed and contiguous spherical contexts, visible and hidden prediction targets, and physical-ray correspondence under same-frame and cross-frame prediction.

## 2\. Related Work

### 2.1. Panoramic Representation Learning

Spherical CNNs define rotation-equivariant convolutions directly on spherical manifolds or spectral domains ( [Cohen et al., 2018](https://arxiv.org/html/2612.22573#bib.bib18 "")). On icosahedral meshes, EquiSSL combines gauge-equivariant spherical attention with rotation-aligned iBOT patch distillation and masked RGB reconstruction ( [Zhou et al., 2026](https://arxiv.org/html/2612.22573#bib.bib62 "")). Other designs reuse perspective encoders by changing how they sample the sphere. SphereNet adjusts convolutional sampling locations on the equirectangular grid ( [Coors et al., 2018](https://arxiv.org/html/2612.22573#bib.bib19 "")), while tangent images render local perspective views on which ordinary planar filters can operate ( [Eder et al., 2020](https://arxiv.org/html/2612.22573#bib.bib21 "")). Here the encoder processes the ERP grid directly.

For panoramic depth, BiFuse combines equirectangular and cubemap features ( [Wang et al., 2020](https://arxiv.org/html/2612.22573#bib.bib47 "")), OmniFusion merges tangent-view features using their 3D geometry ( [Li et al., 2022a](https://arxiv.org/html/2612.22573#bib.bib34 "")), and 360MonoDepth aligns and blends disparities predicted in tangent views ( [Rey-Area et al., 2022](https://arxiv.org/html/2612.22573#bib.bib43 "")). HoHoNet uses a shared horizontal feature representation for indoor layout, depth, and semantic segmentation ( [Sun et al., 2021](https://arxiv.org/html/2612.22573#bib.bib45 "")). MTPano preserves a standard ViT on ERP panoramas and integrates dense semantic, depth, and surface-normal pseudo-labels extracted across perspective views by specialist teachers ( [Zhang et al., 2026](https://arxiv.org/html/2612.22573#bib.bib57 "")). We address a complementary question: what can a plain pretrained ERP transformer learn from a single self-supervised latent prediction objective, without spherical attention modules or external task experts? Our experiments evaluate ray-aligned latent prediction against self-supervised and spherical SSL baselines under matched panoramic exposure, profile adaptation compute and memory overhead, and further demonstrate that released task-distilled panoramic encoders themselves improve when adapted with 360°-JEPA.

### 2.2. Self-Supervised Visual Representation Learning

SimCLR contrasts image-level embeddings of augmented views ( [Chen et al., 2020](https://arxiv.org/html/2612.22573#bib.bib15 "")), while MoCo maintains a queue of keys produced by a momentum encoder ( [He et al., 2020](https://arxiv.org/html/2612.22573#bib.bib30 "")). SimSiam uses a predictor and stops gradients through its target branch to match views without negative pairs ( [Chen and He, 2021](https://arxiv.org/html/2612.22573#bib.bib16 "")). For dense transfer, DenseCL contrasts local descriptors across views ( [Wang et al., 2021](https://arxiv.org/html/2612.22573#bib.bib49 "")), and PixPro enforces consistency between corresponding pixels using feature propagation ( [Xie et al., 2021](https://arxiv.org/html/2612.22573#bib.bib53 "")). Masked Autoencoders (MAE) reconstruct masked pixels through a lightweight decoder ( [He et al., 2021](https://arxiv.org/html/2612.22573#bib.bib29 "")). DINO aligns teacher and student prototype distributions across views, and iBOT extends online tokenization to masked patches ( [Caron et al., 2021](https://arxiv.org/html/2612.22573#bib.bib11 ""); [Zhou et al., 2021](https://arxiv.org/html/2612.22573#bib.bib61 "")). DINOv2 and DINOv3 scale self-distillation to strong general-purpose dense representations, with DINOv3 introducing high-resolution Gram anchoring to stabilize dense features ( [Oquab et al., 2023](https://arxiv.org/html/2612.22573#bib.bib40 ""); [Siméoni et al., 2025](https://arxiv.org/html/2612.22573#bib.bib44 "")).

Joint-Embedding Predictive Architectures predict target representations from context representations rather than reconstructing raw signals ( [LeCun, 2022](https://arxiv.org/html/2612.22573#bib.bib33 "")). A related choice of target appears in data2vec, where a masked student predicts contextualized teacher features from the full input ( [Baevski et al., 2022](https://arxiv.org/html/2612.22573#bib.bib4 "")). I-JEPA predicts continuous embeddings of masked image blocks ( [Assran et al., 2023](https://arxiv.org/html/2612.22573#bib.bib3 "")), V-JEPA extends masked feature prediction to video ( [Bardes et al., 2024](https://arxiv.org/html/2612.22573#bib.bib6 "")), and V-JEPA 2.1 improves dense spatial features ( [Mur-Labadia et al., 2026](https://arxiv.org/html/2612.22573#bib.bib39 "")), while VL-JEPA ( [Chen et al., 2025](https://arxiv.org/html/2612.22573#bib.bib14 "")) and LeJEPA ( [Balestriero and LeCun, 2025](https://arxiv.org/html/2612.22573#bib.bib5 "")) study contrastive objectives and isotropic Gaussian regularization. In the spirit of minimal backbone adaptation for plain ViTs ( [Dosovitskiy et al., 2020](https://arxiv.org/html/2612.22573#bib.bib20 ""); [Li et al., 2022b](https://arxiv.org/html/2612.22573#bib.bib35 "")), 360°-JEPA retains unmodified pretrained encoders and unifies continuous regression and prototype-distribution matching under asymmetric-resolution physical-ray correspondence.

### 2.3. Geometric and Equivariant Representation Learning

Group convolutions tie filter weights across transformations ( [Cohen and Welling, 2016](https://arxiv.org/html/2612.22573#bib.bib17 "")). On the sphere, convolutions can be implemented in the spherical harmonic domain ( [Cohen et al., 2018](https://arxiv.org/html/2612.22573#bib.bib18 ""); [Esteves et al., 2018](https://arxiv.org/html/2612.22573#bib.bib23 "")). The Unified Spherical Frontend instead uses calibrated rays to resample camera observations and apply spatial kernels on the unit sphere ( [Yu et al., 2026](https://arxiv.org/html/2612.22573#bib.bib56 "")). Predictive self-supervision can also encode transformations in its targets: SIE splits invariant and equivariant subspaces via transformation-conditioned predictors ( [Garrido et al., 2023](https://arxiv.org/html/2612.22573#bib.bib26 "")), and seq-JEPA predicts across observation-transformation sequences ( [Ghaemi et al., 2025](https://arxiv.org/html/2612.22573#bib.bib27 "")). Spherical rotations preserve physical-ray identity while altering 2D image coordinates, providing an exact geometric correspondence for cross-frame prediction. Rather than imposing architectural equivariance, we study how cross-frame targets at visible and masked rays shape frozen plain ViT representations across latitudes and projection distortions.

## 3\. Panoramic Vision through the Lens of JEPA

##### Context and target on a common sphere.

Let I:𝕊2→ℝ3I:\\mathbb{S}^{2}\\to\\mathbb{R}^{3} denote the continuous omnidirectional observation at a fixed camera center. Unlike a perspective crop, where rotating the camera changes which surfaces lie inside the field of view, a full panorama separates the underlying spherical signal from its 2D image parameterization. A predictive task on 𝕊2\\mathbb{S}^{2} can therefore be specified in intrinsic directional coordinates along four geometric axes, independent of how the latent target is parameterized:

- •


Context support (ΩC⊆𝕊2\\Omega\_{C}\\subseteq\\mathbb{S}^{2}): spatially distributed blocks or a contiguous spherical region revealed to the student (Fig. [2](https://arxiv.org/html/2612.22573#acmlabel2 "Figure 2 ‣ 1. Introduction ‣ 360°-JEPA: Latent Prediction Is All You Need") a).

- •


Target support (ΩT⊆𝕊2\\Omega\_{T}\\subseteq\\mathbb{S}^{2}): visible directions (ΩT∩ΩC\\Omega\_{T}\\cap\\Omega\_{C}), hidden directions, or bands stratified by angular distance from ∂ΩC\\partial\\Omega\_{C} (Fig. [2](https://arxiv.org/html/2612.22573#acmlabel2 "Figure 2 ‣ 1. Introduction ‣ 360°-JEPA: Latent Prediction Is All You Need") b).

- •


Coordinate frame (RS,RT∈SO⁡(3)R\_{S},R\_{T}\\in\\mathrm{SO}(3)): shared student-teacher orientation (RT=RSR\_{T}=R\_{S}) or distinct orientations (RT≠RSR\_{T}\\neq R\_{S}) linked by physical-ray correspondence (Fig. [2](https://arxiv.org/html/2612.22573#acmlabel2 "Figure 2 ‣ 1. Introduction ‣ 360°-JEPA: Latent Prediction Is All You Need") c).

- •


Projection and sampling: ERP or tangent perspective views, with potentially asymmetric student and teacher grid densities.


Table [1](https://arxiv.org/html/2612.22573#S3.T1 "Table 1 ‣ Context and target on a common sphere. ‣ 3. Panoramic Vision through the Lens of JEPA ‣ 360°-JEPA: Latent Prediction Is All You Need") summarizes the task configurations studied in this work. Within this geometric framework, we compare continuous embeddings and learned prototype distributions inside the same predictive architecture, and include pixel-space RGB reconstruction as an external non-latent control.

Table 1. Spherical prediction-task design space. “Same” (RT=RSR\_{T}=R\_{S}) and “Cross” (RT≠RSR\_{T}\\neq R\_{S}) denote the teacher coordinate frame relative to the student.

| Task | Context ΩC\\Omega\_{C} | Target ΩT\\Omega\_{T} | Frame |
| --- | --- | --- | --- |
| Vanilla | Masked ERP | Dense sphere | Same |
| Spherical context | Sampled spherical caps | Sampled rays | Same |
| Near / far | Contiguous hemisphere | Near/far + visible | Same |
| Cross-projection | Perspective face views | ERP-aligned visible | Same |
| Cross-rotation (ours) | Masked ERP | Dense sphere | Cross |

##### Predicting visible and unseen rays.

When a target ray lies outside ΩC\\Omega\_{C}, its representation must be inferred from surrounding context. When a target ray lies inside ΩC\\Omega\_{C}, its local RGB signal is observed by the student, yet predicting the teacher’s representation remains nontrivial for two reasons. First, the teacher observes all of 𝕊2\\mathbb{S}^{2}, so its token at u∈ΩCu\\in\\Omega\_{C} incorporates global context unavailable to the masked student. Second, when RT≠RSR\_{T}\\neq R\_{S}, the local surface around uu undergoes nonlinear 2D warping between the student’s rotated ERP grid and the teacher’s canonical grid. Predicting unseen rays emphasizes contextual completion, whereas predicting visible rays across frames directly penalizes projection-induced feature drift.

##### Geometric supervision without architectural constraints.

On 𝕊2\\mathbb{S}^{2}, any rotation R∈SO⁡(3)R\\in\\mathrm{SO}(3) is a solid-angle-preserving bijection u↦R​uu\\mapsto Ru. Up to discrete raster sampling and interpolation, ray correspondence between rotated panoramas is exact and requires no depth, motion, or correspondence estimation. We embed this exact geometric relation into JEPA target construction rather than specialized spherical layers, and evaluate empirically in Sec. [5.3](https://arxiv.org/html/2612.22573#S5.SS3 "5.3. Understanding Predictive Learning on the Sphere ‣ 5. Experiments ‣ 360°-JEPA: Latent Prediction Is All You Need") and Sec. [5.3.1](https://arxiv.org/html/2612.22573#S5.SS3.SSS1 "5.3.1. Predicting the Visible versus the Unseen ‣ 5.3. Understanding Predictive Learning on the Sphere ‣ 5. Experiments ‣ 360°-JEPA: Latent Prediction Is All You Need") which geometric choices drive representation quality.

Two branches from a panorama lead through the student encoder and predictor or the momentum teacher and spherical alignment to a shared dense latent loss. A dashed arrow indicates the EMA update.
Figure 3. Overview of 360°-JEPA. The student encodes a masked, rotated panorama at 256×512256\\times 512 resolution (RSR\_{S}) and predicts dense latent targets across its grid through a lightweight transformer predictor. The momentum teacher encodes the complete panorama at 384×768384\\times 768 resolution in frame RTR\_{T}. Exact ray transport RT−1​RS​uiR\_{T}^{-1}R\_{S}u\_{i} maps each masked (MM) and visible (CC) student patch into the teacher grid for solid-angle-weighted matching over continuous embeddings (360°-JEPA-C) or learned prototype distributions (360°-JEPA-P). Only the frozen student encoder is retained downstream.Two branches from a panorama lead through the student encoder and predictor or the momentum teacher and spherical alignment to a shared dense latent loss. A dashed arrow indicates the EMA update.

## 4\. 360°-JEPA

360°-JEPA pairs a plain pretrained ViT encoder with a masked-context predictor and a momentum teacher, defining every target by its physical ray, teacher coordinate frame, and latent parameterization (Fig. [3](https://arxiv.org/html/2612.22573#acmlabel3 "Figure 3 ‣ Geometric supervision without architectural constraints. ‣ 3. Panoramic Vision through the Lens of JEPA ‣ 360°-JEPA: Latent Prediction Is All You Need")).

### 4.1. Panoramic Predictive Architecture

Given an omnidirectional observation I:𝕊2→ℝ3I:\\mathbb{S}^{2}\\to\\mathbb{R}^{3}, we partition the student’s ERP patch grid into visible context tokens CC and masked tokens MM. The student encoder fθf\_{\\theta} processes only CC, and a transformer predictor gϕg\_{\\phi} takes these context embeddings along with positional tokens for all supervised locations i∈C∪Mi\\in C\\cup M to output predictions pip\_{i}. In parallel, the teacher encoder fξf\_{\\xi} processes the unmasked panorama; its outputs are detached and ξ\\xi is updated as an exponential moving average of θ\\theta. In our controlled DINOv3 comparisons, continuous and probabilistic instances share the exact initialization, masking pattern, optimizer, and predictor gϕg\_{\\phi}, differing only in the prototype projection head and matching loss.

### 4.2. Target Frames and Physical-Ray Correspondence

Let RS,RT∈SO⁡(3)R\_{S},R\_{T}\\in\\mathrm{SO}(3) map local student and teacher camera rays to the source panorama frame, producing observations IRS​(u)=I⁡(RS​u)I\_{R\_{S}}(u)=I(R\_{S}u) and IRT​(u)=I⁡(RT​u)I\_{R\_{T}}(u)=I(R\_{T}u). Student ray ui∈𝕊2u\_{i}\\in\\mathbb{S}^{2} corresponds to the identical physical ray

|     |     |     |     |
| --- | --- | --- | --- |
| (1) |  | uiT=RT−1​RS​uiu\_{i}^{T}=R\_{T}^{-1}R\_{S}u\_{i} |  |

in the teacher frame. Writing longitude λ∈\[−π,π)\\lambda\\in\[-\\pi,\\pi) and latitude ϕ∈\[−π/2,π/2\]\\phi\\in\[-\\pi/2,\\pi/2\] for u∈𝕊2u\\in\\mathbb{S}^{2}, normalized ERP coordinates in \[0,1)×\[0,1\]\[0,1)\\times\[0,1\] are

|     |     |     |     |
| --- | --- | --- | --- |
| (2) |  | π⁡(u)=(λ2​π+12,12−ϕπ),\\pi(u)=\\left(\\frac{\\lambda}{2\\pi}+\\frac{1}{2},\\;\\frac{1}{2}-\\frac{\\phi}{\\pi}\\right), |  |

wrapping periodically in longitude at λ=±π\\lambda=\\pm\\pi. Given the teacher’s channel-normalized spatial token grid ZTZ\_{T}, the aligned continuous target at student site ii is obtained by seam-wrapped bilinear interpolation followed by layer normalization:

|     |     |     |     |
| --- | --- | --- | --- |
| (3) |  | ti=LN⁡(bilinear⁡(ZT,π⁡(RT−1​RS​ui))).t\_{i}=\\mathrm{LN}\\!\\left(\\mathrm{bilinear}\\big(Z\_{T},\\,\\pi(R\_{T}^{-1}R\_{S}u\_{i})\\big)\\right). |  |

The same ray mapping π⁡(RT−1​RS​ui)\\pi(R\_{T}^{-1}R\_{S}u\_{i}) defines aligned teacher sites for both masked (i∈Mi\\in M) and visible (i∈Ci\\in C) patches across continuous and probabilistic variants:

- •


Same-frame prediction (RT=RSR\_{T}=R\_{S}): Student and teacher share the same orientation, either both upright (RT=RS=IR\_{T}=R\_{S}=I) or sharing a common random rotation (RT=RS=RR\_{T}=R\_{S}=R).

- •


Cross-rotation prediction (RT=I,RS=RR\_{T}=I,\\;R\_{S}=R): The teacher remains in a canonical upright frame while the student is rotated. By default, for gravity-oriented indoor and street scenes we draw a uniform axis on 𝕊2\\mathbb{S}^{2} and rotation angle θ∼𝒰⁡\[0∘,90∘\]\\theta\\sim\\mathcal{U}\[0^{\\circ},90^{\\circ}\]; for unconstrained 6-DoF settings requiring full upside-down invariance, we draw RS∼Haar⁡(SO⁡(3))R\_{S}\\sim\\mathrm{Haar}(\\mathrm{SO}(3)) uniformly over the entire rotation group (Sec. [5.4](https://arxiv.org/html/2612.22573#S5.SS4.SSS0.Px3 "Full SO(3) orientation coverage. ‣ 5.4. 360RepBench Results and Generality ‣ 5. Experiments ‣ 360°-JEPA: Latent Prediction Is All You Need")).


### 4.3. Asymmetric-Resolution Targets and ERP Chart Jacobian

Away from the longitudinal seam and poles, mapping a teacher ray back to student ERP coordinates defines a smooth chart transition ΦR=π∘RT−1​RS∘π−1\\Phi\_{R}=\\pi\\circ R\_{T}^{-1}R\_{S}\\circ\\pi^{-1} on (0,1)2(0,1)^{2}. Because RT−1​RS∈SO⁡(3)R\_{T}^{-1}R\_{S}\\in\\mathrm{SO}(3) preserves spherical solid angle d​Ω=cos⁡ϕ​d​ϕ​d​λd\\Omega=\\cos\\phi\\,d\\phi\\,d\\lambda, a student site at latitude ϕS\\phi\_{S} mapped to teacher latitude ϕT\\phi\_{T} induces a 2×22\\times 2 raster Jacobian D​ΦR​(ui)D\\Phi\_{R}(u\_{i}) with area determinant \|detD​ΦR​(ui)\|=cos⁡ϕS/cos⁡ϕT\|\\det D\\Phi\_{R}(u\_{i})\|=\\cos\\phi\_{S}/\\cos\\phi\_{T}. Letting σ1≥σ2>0\\sigma\_{1}\\geq\\sigma\_{2}>0 denote the singular values of D​ΦR​(ui)D\\Phi\_{R}(u\_{i}), local ERP deformation decomposes into anisotropic shape stretching and raster area scaling:

|     |     |     |     |
| --- | --- | --- | --- |
| (4) |  | κshape​(ui,R)=log⁡(σ1σ2),κarea​(ui,R)=\|log⁡(σ1​σ2)\|.\\kappa\_{\\mathrm{shape}}(u\_{i};R)=\\log\\!\\left(\\frac{\\sigma\_{1}}{\\sigma\_{2}}\\right),\\qquad\\kappa\_{\\mathrm{area}}(u\_{i};R)=\\big\|\\log(\\sigma\_{1}\\sigma\_{2})\\big\|. |  |

As \|ϕS\|→π/2\|\\phi\_{S}\|\\to\\pi/2 under camera tilt, cos⁡ϕS→0\\cos\\phi\_{S}\\to 0 and κshape\\kappa\_{\\mathrm{shape}} grows sharply: a single 16×1616\\times 16 student patch near the pole spans an elongated longitudinal wedge on 𝕊2\\mathbb{S}^{2} while mapping to a compact equatorial neighborhood in the upright teacher. Because π⁡(RT−1​RS​ui)\\pi(R\_{T}^{-1}R\_{S}u\_{i}) indexes continuous directions rather than discrete patch indices, student and teacher grids need not match in resolution. By default, we pair a 256×512256\\times 512 student ERP (16×3216\\times 32 token grid at patch size 1616) with a denser 384×768384\\times 768 teacher ERP (24×4824\\times 48 grid) sampled directly from the source panorama, resolving finer canonical spatial structure (+4.10±1.33+4.10\\pm 1.33 depth δ1\\delta\_{1} over symmetric 256×512256\\times 512 teachers; Table [22](https://arxiv.org/html/2612.22573#A3.T22 "Table 22 ‣ Teacher resolution and grid density. ‣ C.1. Design Choices ‣ Appendix C Design and Adaptation Details ‣ 360°-JEPA: Latent Prediction Is All You Need")) while keeping student memory low and leaving deployment resolution unchanged.

### 4.4. Spherical Predictive Objectives

Under the normalized SO⁡(3)\\mathrm{SO}(3)-invariant solid-angle measure d​μ​(λ,ϕ)=14​π​cos⁡ϕ​d​ϕ​d​λd\\mu(\\lambda,\\phi)=\\frac{1}{4\\pi}\\cos\\phi\\,d\\phi\\,d\\lambda on 𝕊2\\mathbb{S}^{2}, uniform ERP raster cells have spherical weight proportional to wi=cos⁡ϕiw\_{i}=\\cos\\phi\_{i}. Approximating spherical integration over S⊆C∪MS\\subseteq C\\cup M by the quadrature average

|     |     |     |     |
| --- | --- | --- | --- |
| (5) |  | D⁡(S)=∑i∈Swi​ℓi∑i∈Swi,ℒ=D⁡(M)+λ​D​(C),D(S)=\\frac{\\sum\_{i\\in S}w\_{i}\\,\\ell\_{i}}{\\sum\_{i\\in S}w\_{i}},\\qquad\\mathcal{L}=D(M)+\\lambda\\,D(C), |  |

our objective supervises both masked and visible patches (with default λ=0.5\\lambda=0.5). We study two latent target parameterizations within the identical predictive architecture:

##### Continuous latent prediction (360°-JEPA-C)

With feature dimension dd, the predictor regresses detached normalized teacher vectors directly under an ℓ1\\ell\_{1} loss:

|     |     |     |     |
| --- | --- | --- | --- |
| (6) |  | ℓiC=1d​‖pi−sg⁡(ti)‖1.\\ell\_{i}^{\\mathrm{C}}=\\frac{1}{d}\\,\\big\\\|p\_{i}-\\operatorname{sg}(t\_{i})\\big\\\|\_{1}. |  |

##### Probabilistic latent prediction (360°-JEPA-P)

Predictor outputs and aligned teacher features are mapped by online prototype heads (using DINO/iBOT centering and temperature sharpening ( [Caron et al., 2021](https://arxiv.org/html/2612.22573#bib.bib11 ""); [Zhou et al., 2021](https://arxiv.org/html/2612.22573#bib.bib61 "")), without semantic class labels) into distributions qiS,qiT∈ΔK−1q\_{i}^{S},q\_{i}^{T}\\in\\Delta^{K-1} over K=8,192K=8{,}192 learned prototypes:

|     |     |     |     |
| --- | --- | --- | --- |
| (7) |  | ℓiP=−∑k=1Ksg(qi​kT)logqi​kS.\\ell\_{i}^{\\mathrm{P}}=-\\sum\_{k=1}^{K}\\operatorname{sg}(q\_{ik}^{T})\\log q\_{ik}^{S}. |  |

In our controlled DINOv3 factorial, all conditions omit any global \[CLS\] token loss and supervise identical masked and visible patch sets. We denote the probabilistic and continuous instances simply by P and C.

### 4.5. Cross-Orientation Consistency and Bare-Encoder Equivariance

Let (UR​h)​(u)=h⁡(R​u)(U\_{R}h)(u)=h(Ru) denote spherical field transport under R∈SO⁡(3)R\\in\\mathrm{SO}(3) on L1​(𝕊2,μ)L^{1}(\\mathbb{S}^{2},\\mu). Because RR is bijective and μ\\mu is SO⁡(3)\\mathrm{SO}(3)-invariant, URU\_{R} is an isometry: ‖UR​h‖L1​(μ)=‖h‖L1​(μ)\\\|U\_{R}h\\\|\_{L^{1}(\\mu)}=\\\|h\\\|\_{L^{1}(\\mu)}. For dense predictor fields PR,PR′P\_{R},P\_{R^{\\prime}} produced under any two camera orientations R,R′∈SO⁡(3)R,R^{\\prime}\\in\\mathrm{SO}(3) and a common detached upright teacher field TT, isometric transport and the triangle inequality yield

|     |     |     |     |
| --- | --- | --- | --- |
| (8) |  | ‖UR−1​PR−UR′−1​PR′‖L1​(μ)≤‖PR−UR​T‖L1​(μ)+‖PR′−UR′​T‖L1​(μ).\\big\\\|U\_{R}^{-1}P\_{R}-U\_{R^{\\prime}}^{-1}P\_{R^{\\prime}}\\big\\\|\_{L^{1}(\\mu)}\\;\\leq\\;\\big\\\|P\_{R}-U\_{R}T\\big\\\|\_{L^{1}(\\mu)}+\\big\\\|P\_{R^{\\prime}}-U\_{R^{\\prime}}T\\big\\\|\_{L^{1}(\\mu)}. |  |

Driving predictions across orientations toward a single canonical teacher field TT therefore upper-bounds pairwise cross-orientation prediction disagreement over SO⁡(3)\\mathrm{SO}(3), with discrete ERP quadrature (Eq. [5](https://arxiv.org/html/2612.22573#S4.E5 "In 4.4. Spherical Predictive Objectives ‣ 4. 360°-JEPA ‣ 360°-JEPA: Latent Prediction Is All You Need")) and seam-wrapped interpolation (Eq. [3](https://arxiv.org/html/2612.22573#S4.E3 "In 4.2. Target Frames and Physical-Ray Correspondence ‣ 4. 360°-JEPA ‣ 360°-JEPA: Latent Prediction Is All You Need")) approximating this continuous objective. Crucially, however, bounding predictor outputs PR=gϕ​(fθ​(⋅))P\_{R}=g\_{\\phi}(f\_{\\theta}(\\cdot)) does _not_ algebraically guarantee equivariance in the bare encoder fθf\_{\\theta} deployed after discarding gϕg\_{\\phi}. We therefore test predictor-free frozen encoder equivariance directly across latitude bands and warp-Jacobian anisotropy quintiles κshape\\kappa\_{\\mathrm{shape}} in Sec. [5.3.1](https://arxiv.org/html/2612.22573#S5.SS3.SSS1 "5.3.1. Predicting the Visible versus the Unseen ‣ 5.3. Understanding Predictive Learning on the Sphere ‣ 5. Experiments ‣ 360°-JEPA: Latent Prediction Is All You Need") and Sec. [5.4](https://arxiv.org/html/2612.22573#S5.SS4.SSS0.Px3 "Full SO(3) orientation coverage. ‣ 5.4. 360RepBench Results and Generality ‣ 5. Experiments ‣ 360°-JEPA: Latent Prediction Is All You Need").

## 5\. Experiments

We evaluate 360°-JEPA in four stages: (1) standardized benchmarking protocols across 14 omnidirectional tracks (Sec. [5.1.1](https://arxiv.org/html/2612.22573#S5.SS1.SSS1 "5.1.1. 360RepBench ‣ 5.1. Experimental Setup ‣ 5. Experiments ‣ 360°-JEPA: Latent Prediction Is All You Need")); (2) controlled comparisons against self-supervised and spherical SSL methods under matched panoramic exposure alongside compute/memory accounting (Sec. [5.2](https://arxiv.org/html/2612.22573#S5.SS2 "5.2. Effectiveness and Efficiency ‣ 5. Experiments ‣ 360°-JEPA: Latent Prediction Is All You Need")); (3) factorial ablations isolating target parameterization, spherical task geometry, visible-ray transport, and bare-encoder equivariance (Sec. [5.3](https://arxiv.org/html/2612.22573#S5.SS3 "5.3. Understanding Predictive Learning on the Sphere ‣ 5. Experiments ‣ 360°-JEPA: Latent Prediction Is All You Need")); and (4) large-scale evaluation across 360RepBench, 1616 diverse visual architectures, five cross-dataset transfer benchmarks, and six DINOv3 model capacities up to 6.7​B6.7\\mathrm{B} parameters (Secs. [5.4](https://arxiv.org/html/2612.22573#S5.SS4 "5.4. 360RepBench Results and Generality ‣ 5. Experiments ‣ 360°-JEPA: Latent Prediction Is All You Need")– [5.5](https://arxiv.org/html/2612.22573#S5.SS5 "5.5. Scaling Panoramic Latent Prediction ‣ 5. Experiments ‣ 360°-JEPA: Latent Prediction Is All You Need")).

### 5.1. Experimental Setup

##### Adaptation data and optimization.

Our 85k adaptation manifest comprises 35,437 Holo360D ( [Ou et al., 2026](https://arxiv.org/html/2612.22573#bib.bib41 "")), 24,632 SUN360 ( [Xiao et al., 2012](https://arxiv.org/html/2612.22573#bib.bib50 "")), 18,000 Structured3D ( [Zheng et al., 2019](https://arxiv.org/html/2612.22573#bib.bib60 "")), and 6,931 Matterport3D ( [Chang et al., 2017](https://arxiv.org/html/2612.22573#bib.bib13 "")) panoramas, all verified to have distinct SHA-256 file hashes. Stanford2D3D ( [Armeni et al., 2017](https://arxiv.org/html/2612.22573#bib.bib2 "")) serves as our primary benchmark; for Structured3D and Matterport3D transfer tests, held-out test building IDs are strictly excluded from the 85k adaptation manifest.

Base and Large ViT backbones have 86.83​M86.83\\mathrm{M} (d=768d=768) and 304.68​M304.68\\mathrm{M} (d=1,024d=1{,}024) parameters (303.13​M303.13\\mathrm{M} for DINOv3-L/16). Our default ViT-L predictor has 12 layers, width 384, and 12 heads, with four-block quadrant masking leaving half (256256) of the 512512 student patches visible. We train with AdamW, global batch size 32, encoder and predictor learning rates 2×10−52\\times 10^{-5} and 10−410^{-4}, weight decay 0.040.04, and constant teacher EMA momentum 0.9960.996. One pass over the 85k pool executes 2,6562{,}656 updates (84,99284{,}992 image presentations). Matched comparisons share sample ordering and evaluation draws; we report training-seed means and sample standard deviations where replicated (seeds 42, 43, 44).

#### 5.1.1. 360RepBench

Upright semantic accuracy alone cannot tell us whether an encoder preserves physical-ray identity across camera rotations, separates seam-crossing instances, or retains enough fine radiometric structure to restore a degraded panorama. We introduce 360RepBench: A Unified Benchmark for Panoramic Visual Representations, comprising 14 standardized tracks across four capability domains—ten downstream vision tasks and four geometry-aware spherical diagnostics (Table [13](https://arxiv.org/html/2612.22573#A1.T13 "Table 13 ‣ Appendix A 360RepBench: Detailed Evaluation Protocols ‣ 360°-JEPA: Latent Prediction Is All You Need") in Appendix [A](https://arxiv.org/html/2612.22573#A1 "Appendix A 360RepBench: Detailed Evaluation Protocols ‣ 360°-JEPA: Latent Prediction Is All You Need")). Every track fixes the data split, frozen readout architecture, optimization budget, and selection rule across all evaluated perspective and panoramic checkpoints (complete implementation specifications appear in Appendix [A](https://arxiv.org/html/2612.22573#A1 "Appendix A 360RepBench: Detailed Evaluation Protocols ‣ 360°-JEPA: Latent Prediction Is All You Need")).

_Scene Perception_ (Tracks 1–4) probes upright/rotated semantic segmentation, metric depth, surface normals, and room classification on Stanford2D3D. _Image Restoration_ (Tracks 5–7) evaluates deraining, dehazing, and camera denoising on PanoEnhance-10K, whose 10,000 clean outdoor street panoramas yield 30,000 pixel-aligned degraded–clean pairs split by capture sequence (8,000/1,000/1,0008{,}000/1{,}000/1{,}000 viewpoints). _Instance Understanding_ (Tracks 8–10) evaluates seven-class object detection and instance segmentation via a longitude-periodic ViTDet Mask R-CNN readout—lifting seam-crossing recall from 26.73%26.73\\% to 67.26%67.26\\% (Appendix [A](https://arxiv.org/html/2612.22573#A1 "Appendix A 360RepBench: Detailed Evaluation Protocols ‣ 360°-JEPA: Latent Prediction Is All You Need"))—alongside human pose on OmniEgoPose V5 indoor. _Spherical Understanding_ (Tracks 11–14) directly tests polar label survival, parameter-free dense ray matching under SO⁡(3)\\mathrm{SO}(3) Haar rotations, partial-view heading estimation, and 90∘90^{\\circ}-tilted cross-camera room retrieval. For cross-dataset transfer (Sec. [5.4.2](https://arxiv.org/html/2612.22573#S5.SS4.SSS2 "5.4.2. Transfer Across Panoramic Datasets ‣ 5.4. 360RepBench Results and Generality ‣ 5. Experiments ‣ 360°-JEPA: Latent Prediction Is All You Need")), held-out test splits contain 1,6971{,}697 Structured3D and 1,8501{,}850 Matterport3D panoramas alongside SynPASS, DensePASS, and Deep360 outdoor benchmarks.

Table 2. Annotation-free self-supervised panoramic representation comparison under matched 85k exposure. All ViT-L adaptations run a single pass over the same 85k unlabeled panorama manifest (2,6562{,}656 updates, 84,99284{,}992 presentations) at 256×512256\\times 512 student resolution with zero warm-up and zero external pseudo-labels. EquiSSL reports 100-epoch icosahedral pretraining (162162-node bottleneck; 4-stage multiscale readout reaches 9.749.74 U / 9.729.72 R / 5.33∘5.33^{\\circ} Match in Appendix [G.8](https://arxiv.org/html/2612.22573#A7.SS8 "G.8. EquiSSL Spatial Features ‣ Appendix G Additional Experimental Results ‣ 360°-JEPA: Latent Prediction Is All You Need")). Stars (∗) denote three-seed means (seeds 42, 43, and 44) on V-JEPA 2.1-L; DINOv3-L rows report mean ±\\pm sample SD across seeds 42, 43, and 44 on perception/pose tracks and single-seed spherical diagnostics (partial-FoV heading errors in Table [16](https://arxiv.org/html/2612.22573#A2.T16 "Table 16 ‣ Joint instance evaluation across 45 checkpoints. ‣ Appendix B 360RepBench Reference Results ‣ 360°-JEPA: Latent Prediction Is All You Need"), Appendix [B](https://arxiv.org/html/2612.22573#A2 "Appendix B 360RepBench Reference Results ‣ 360°-JEPA: Latent Prediction Is All You Need")). Best scores in each backbone group and overall are in bold.

| Frozen SSL encoder / objective | Upright ↑\\uparrow | Rotated ↑\\uparrow | Drop (%) ↓\\downarrow | Polar ↑\\uparrow | Match (∘) ↓\\downarrow | Room R@1 ↑\\uparrow | Depth δ1\\delta\_{1}↑\\uparrow | Scene ↑\\uparrow | PCK@.10 ↑\\uparrow |
| _Spherical gauge-equivariant SSL on icosahedral meshes (iBOT + masked RGB, 100 epochs)_ |
| EquiSSL (reproduced) | 7.70 | 7.34 | 4.59 | 5.85 | 7.97 | 15.45 | 34.60 | 43.70 | 52.61 |
| _One-pass 85k SSL adaptation from V-JEPA 2.1-L (2,6562{,}656 updates, 304.68​M304.68\\mathrm{M} params)_ |
| V-JEPA 2.1-L (unadapted) | 43.26 | 28.88 | 33.24 | 3.66 | 64.07 | 4.40 | 69.99 | 86.33 | 76.18 |
| \+ Masked RGB reconstruction (MAE) | 43.78 | 30.43 | 30.49 | 4.94 | 46.37 | 9.62 | 69.02 | 86.06 | 77.42 |
| \+ Same-frame iBOT | 46.06 | 33.34 | 27.62 | 4.60 | 45.06 | 4.34 | 71.08 | 87.94 | 76.67 |
| \+ Same-frame iBOT + masked RGB | 46.15 | 33.81 | 26.74 | 4.80 | 42.59 | 5.22 | 71.75 | 87.40 | 76.67 |
| \+ Pure Vanilla JEPA (256×512256\\times 512, uniform) | 43.08 | 30.68 | 28.78 | 3.82 | 60.50 | 4.88 | 65.72 | 86.86 | 73.95 |
| \+ Upright same-frame JEPA∗ | 45.86 | 34.79 | 24.14 | 5.35 | 54.02 | 2.71 | 72.68 | 87.22 | 77.50 |
| \+ Shared-rotation JEPA (RT=RSR\_{T}=R\_{S})∗ | 44.55 | 33.04 | 25.84 | 5.95 | 58.12 | 2.10 | 71.65 | 85.97 | 77.01 |
| \+ Cross-rotation iBOT (360°-JEPA-P)∗ | 47.72 | 44.06 | 7.67 | 34.54 | 20.32 | 33.47 | 73.41 | 88.38 | 76.84 |
| \+ 360°-JEPA-C (ours)∗ | 48.18 | 46.69 | 3.09 | 38.65 | 19.47 | 41.46 | 74.40 | 88.20 | 77.42 |
| _One-pass 85k SSL adaptation from DINOv3-L (2,6562{,}656 updates, 303.13​M303.13\\mathrm{M} params; three-seed mean ±\\pm SD)_ |
| DINOv3-L (unadapted) | 51.00 | 46.08 | 9.64 | 19.72 | 43.06 | 35.77 | 67.25 | 84.99 | 77.42 |
| \+ Same-frame P (DINO/iBOT-style) | 52.02±0.5152.02\\pm 0.51 | 50.33±0.8450.33\\pm 0.84 | 3.25±1.043.25\\pm 1.04 | 39.97 | 41.55 | 37.06 | 75.14±1.4275.14\\pm 1.42 | 87.04±0.15\\mathbf{87.04}\\pm 0.15 | 76.76±0.1476.76\\pm 0.14 |
| \+ Same-frame C (I-JEPA-style) | 51.47±0.3451.47\\pm 0.34 | 48.85±0.4348.85\\pm 0.43 | 5.08±0.225.08\\pm 0.22 | 35.42 | 43.75 | 34.96 | 77.62±0.8077.62\\pm 0.80 | 86.51±0.4186.51\\pm 0.41 | 75.52±0.3875.52\\pm 0.38 |
| \+ 360°-JEPA-P (ours) | 52.38±0.26\\mathbf{52.38}\\pm 0.26 | 51.54±0.61\\mathbf{51.54}\\pm 0.61 | 1.60±0.67\\mathbf{1.60}\\pm 0.67 | 46.78 | 29.76 | 44.44 | 76.33±0.9976.33\\pm 0.99 | 86.68±0.4186.68\\pm 0.41 | 77.01±0.6277.01\\pm 0.62 |
| \+ 360°-JEPA-C (ours) | 51.60±0.1951.60\\pm 0.19 | 50.04±0.2250.04\\pm 0.22 | 3.02±0.633.02\\pm 0.63 | 45.36 | 26.99 | 45.87 | 78.19±0.10\\mathbf{78.19}\\pm 0.10 | 85.52±0.4685.52\\pm 0.46 | 75.35±0.5275.35\\pm 0.52 |

### 5.2. Effectiveness and Efficiency

Table [2](https://arxiv.org/html/2612.22573#S5.T2 "Table 2 ‣ 5.1.1. 360RepBench ‣ 5.1. Experimental Setup ‣ 5. Experiments ‣ 360°-JEPA: Latent Prediction Is All You Need") evaluates 360°-JEPA against self-supervised and spherical SSL baselines without any external task labels or specialist teachers. On icosahedral meshes, we benchmark 100-epoch gauge-equivariant EquiSSL( [Zhou et al., 2026](https://arxiv.org/html/2612.22573#bib.bib62 "")) (spherical gauge attention with rotation-aligned iBOT and masked RGB reconstruction). On plain ViT-L encoders under matched one-pass panoramic exposure (85​k85\\mathrm{k} inventory, 2,6562{,}656 updates, 84,99284{,}992 presentations), we compare pixel reconstruction (MAE), online patch self-distillation (iBOT and iBOT + MAE), symmetric Vanilla JEPA, asymmetric-teacher upright JEPA, shared-rotation augmentation (RT=RS=RR\_{T}=R\_{S}=R), and cross-frame ray-aligned latent prediction (360°-JEPA-P and 360°-JEPA-C) initialized from both V-JEPA 2.1-L and DINOv3-L.

Across every self-supervised baseline, cross-frame ray-aligned latent prediction delivers decisive gains. While gauge-equivariant EquiSSL achieves tight intrinsic ray matching (7.97∘7.97^{\\circ}), forfeiting web-scale ViT pretraining limits its dense semantic discrimination (7.707.70 upright mIoU). On plain ViT-L backbones, conventional planar SSL objectives—masked RGB reconstruction (30.4330.43 rotated mIoU, 4.944.94 polar), same-frame iBOT (33.3433.34 rotated, 4.604.60 polar), Vanilla JEPA (30.6830.68 rotated, 3.823.82 polar), and even shared-rotation augmentation (33.0433.04 rotated, 5.955.95 polar, 58.12∘58.12^{\\circ} match)—fail to heal polar projection distortion. Introducing physical-ray transport in 360°-JEPA lifts V-JEPA 2.1-L rotated mIoU by +17.81+17.81 points over initialization (28.88→46.6928.88\\to 46.69, cutting orientation drop from 33.24%33.24\\% to 3.09%3.09\\%), jumps polar mIoU more than 10×10\\times (3.66→38.653.66\\to 38.65), lowers dense ray-matching error from 64.07∘64.07^{\\circ} to 19.47∘19.47^{\\circ} (1.41∘1.41^{\\circ} heading error), and boosts 90∘90^{\\circ}-tilted cross-camera room retrieval from 4.40%4.40\\% to 41.46%41.46\\%.

On DINOv3-L, same-frame latent adaptation leaves directional matching and tilted retrieval virtually unchanged relative to unadapted DINOv3-L (41.55∘41.55^{\\circ} / 43.75∘43.75^{\\circ} vs. 43.06∘43.06^{\\circ} match; 37.06%37.06\\% / 34.96%34.96\\% vs. 35.77%35.77\\% R@1). Switching to cross-frame 360°-JEPA-P raises rotated mIoU to 51.54±0.6151.54\\pm 0.61 (1.60%1.60\\% drop) and more than doubles polar semantic retention (19.72→46.7819.72\\to 46.78), while 360°-JEPA-C lifts linear-probe depth δ1\\delta\_{1} by +10.94+10.94 points (67.25%→78.19%±0.1067.25\\%\\to 78.19\\%\\pm 0.10), cuts ray-matching error to 26.99∘26.99^{\\circ} (45.87%45.87\\% tilted retrieval), and preserves periodic instance localization (17.11±0.0917.11\\pm 0.09 / 17.38±0.1617.38\\pm 0.16 Box AP and 13.68±0.2313.68\\pm 0.23 / 13.77±0.1413.77\\pm 0.14 Mask AP vs. 17.31/13.6117.31/13.61 unadapted; Appendix [B](https://arxiv.org/html/2612.22573#A2 "Appendix B 360RepBench Reference Results ‣ 360°-JEPA: Latent Prediction Is All You Need")). Extending 360°-JEPA to ten passes with stabilized teacher updates further lifts upright and rotated mIoU jointly to 53.1753.17 and 52.9552.95 (Appendix [J](https://arxiv.org/html/2612.22573#A10 "Appendix J Encoder Learning Rate, Data Scale, and Teacher Updates on DINOv3-L ‣ 360°-JEPA: Latent Prediction Is All You Need")), and capacity scaling reaches 54.98/54.4954.98/54.49 (Sec. [5.5](https://arxiv.org/html/2612.22573#S5.SS5 "5.5. Scaling Panoramic Latent Prediction ‣ 5. Experiments ‣ 360°-JEPA: Latent Prediction Is All You Need")).

##### Lightweight adaptation and zero inference overhead.

Because 360°-JEPA encodes only 256256 visible tokens at 256×512256\\times 512 resolution in the trainable student, evaluates the 384×768384\\times 768 teacher without gradients, and requires zero warm-up or offline pseudo-label rendering, one pass over 85k panoramas completes in 1.221.22–1.311.31 GPU-hours on 4×4\\times A100 (8.348.34–9.06​GiB9.06\\,\\mathrm{GiB} peak VRAM), 1.511.51 GPU-hours on 8×8\\times RTX PRO 6000, or 0.4110.411 GPU-hours (24.6​min24.6\\,\\mathrm{min}, 10.09​GiB10.09\\,\\mathrm{GiB} VRAM) on a single RTX PRO 6000 GPU (detailed hardware profiles appear in Appendix [C.2](https://arxiv.org/html/2612.22573#A3.SS2 "C.2. Adaptation Budget and Efficiency ‣ Appendix C Design and Adaptation Details ‣ 360°-JEPA: Latent Prediction Is All You Need")). After adaptation, discarding the lightweight predictor and teacher leaves the unmodified student ViT at its exact original deployment cost (335.81335.81 GFLOPs, 50.53​ms50.53\\,\\mathrm{ms} median BF16 latency on A100).

### 5.3. Understanding Predictive Learning on the Sphere

We next disentangle the two core design factors of 360°-JEPA: _latent target parameterization_ and _spherical task geometry_.

##### Target parameterization versus coordinate frame.

Table [3](https://arxiv.org/html/2612.22573#S5.T3 "Table 3 ‣ Target parameterization versus coordinate frame. ‣ 5.3. Understanding Predictive Learning on the Sphere ‣ 5. Experiments ‣ 360°-JEPA: Latent Prediction Is All You Need") presents the complete nine-metric replicated 2×22\\times 2 factorial on DINOv3-L (seeds 42, 43, 44) crossing Probabilistic (P) versus Continuous (C) targets with Same-frame versus Cross-frame supervision under identical sample orders, masks, predictors, and 2,6562{,}656-step budgets.

Table 3. Complete 2×22\\times 2 DINOv3-L adaptation factorial (mean ±\\pm sample SD across seeds 42, 43, and 44; fixed epoch-8 linear/ridge heads). Probabilistic (P) and Continuous (C) latent targets share identical quadrant masks, width-384 predictors, sample orderings, and 2,6562{,}656-step budgets alongside the unadapted DINOv3-L initialization. Best scores are in bold.

|  | Unadapted | Probabilistic target (360°-JEPA-P) | Continuous target (360°-JEPA-C) |
| --- | --- | --- | --- |
| Downstream metric | DINOv3-L | P-Same (RT=RSR\_{T}\\!=\\!R\_{S}) | P-Cross (RT≠RSR\_{T}\\!\\neq\\!R\_{S}) | C-Same (RT=RSR\_{T}\\!=\\!R\_{S}) | C-Cross (RT≠RSR\_{T}\\!\\neq\\!R\_{S}) |
| --- | --- | --- | --- | --- | --- |
| Upright mIoU (%) ↑\\uparrow | 51.00 | 52.02±0.5152.02\\pm 0.51 | 52.38±0.26\\mathbf{52.38}\\pm 0.26 | 51.47±0.3451.47\\pm 0.34 | 51.60±0.1951.60\\pm 0.19 |
| Rotated mIoU (%) ↑\\uparrow | 46.08 | 50.33±0.8450.33\\pm 0.84 | 51.54±0.61\\mathbf{51.54}\\pm 0.61 | 48.85±0.4348.85\\pm 0.43 | 50.04±0.2250.04\\pm 0.22 |
| Relative mIoU drop (%) ↓\\downarrow | 9.64 | 3.25±1.043.25\\pm 1.04 | 1.60±0.67\\mathbf{1.60}\\pm 0.67 | 5.08±0.225.08\\pm 0.22 | 3.02±0.633.02\\pm 0.63 |
| Depth δ1\\delta\_{1} (%) ↑\\uparrow | 67.25 | 75.14±1.4275.14\\pm 1.42 | 76.33±0.9976.33\\pm 0.99 | 77.62±0.8077.62\\pm 0.80 | 78.19±0.10\\mathbf{78.19}\\pm 0.10 |
| Depth RMSE (m) ↓\\downarrow | 0.3442 | 0.3078±0.00580.3078\\pm 0.0058 | 0.3042±0.00450.3042\\pm 0.0045 | 0.3032±0.0030\\mathbf{0.3032}\\pm 0.0030 | 0.3037±0.00060.3037\\pm 0.0006 |
| Depth AbsRel ↓\\downarrow | 0.2010 | 0.1752±0.00440.1752\\pm 0.0044 | 0.1722±0.00290.1722\\pm 0.0029 | 0.1718±0.00310.1718\\pm 0.0031 | 0.1704±0.0022\\mathbf{0.1704}\\pm 0.0022 |
| Scene Top-1 (%) ↑\\uparrow | 84.99 | 87.04±0.15\\mathbf{87.04}\\pm 0.15 | 86.68±0.4186.68\\pm 0.41 | 86.51±0.4186.51\\pm 0.41 | 85.52±0.4685.52\\pm 0.46 |
| Pose PCK@0.05 (%) ↑\\uparrow | 49.38 | 49.05±0.6249.05\\pm 0.62 | 48.97±0.5748.97\\pm 0.57 | 47.64±0.6647.64\\pm 0.66 | 48.80±0.5248.80\\pm 0.52 |
| Pose PCK@0.10 (%) ↑\\uparrow | 77.42 | 76.76±0.1476.76\\pm 0.14 | 77.01±0.6277.01\\pm 0.62 | 75.52±0.3875.52\\pm 0.38 | 75.35±0.5275.35\\pm 0.52 |

Two clear findings emerge. First, every latent prediction cell improves substantially over unadapted DINOv3-L on dense semantics, depth, and room recognition, and switching from same-frame to cross-frame ray transport raises rotated mIoU by +1.21±1.02+1.21\\pm 1.02 points with probabilistic targets and +1.19±0.52+1.19\\pm 0.52 points with continuous targets (within-seed paired differences), with negligible interaction (−0.02±0.93-0.02\\pm 0.93) while nearly halving relative orientation drop (3.25%→1.60%3.25\\%\\to 1.60\\% for P and 5.08%→3.02%5.08\\%\\to 3.02\\% for C). Second, target parameterization governs task readout affinity: averaged across frames, continuous prediction shifts upright and rotated mIoU by −0.66±0.28-0.66\\pm 0.28 and −1.49±0.55-1.49\\pm 0.55 points relative to probabilistic prediction while lifting Stanford linear depth δ1\\delta\_{1} by +2.16±0.79+2.16\\pm 0.79 points (and improving all six surface-normal metrics; Appendix [B](https://arxiv.org/html/2612.22573#A2 "Appendix B 360RepBench Reference Results ‣ 360°-JEPA: Latent Prediction Is All You Need")). Target form and geometric frame transport thus exert distinct, additive effects.

##### Context support and target geometry.

We also compare the five spherical task geometries in Table [1](https://arxiv.org/html/2612.22573#S3.T1 "Table 1 ‣ Context and target on a common sphere. ‣ 3. Panoramic Vision through the Lens of JEPA ‣ 360°-JEPA: Latent Prediction Is All You Need"): multi-cap spherical context, near- versus far-boundary hemisphere extrapolation, perspective-to-ERP cross-projection (which alters attention support, sampling density, and projection jointly), and dense cross-rotation. In an initial 17k-panorama V-JEPA 2.1-B screen (532532 updates; Table [30](https://arxiv.org/html/2612.22573#A5.T30 "Table 30 ‣ E.1. Short-Budget Geometry, Relational Targets, and Seam Studies ‣ Appendix E Additional Predictive Objective Studies ‣ 360°-JEPA: Latent Prediction Is All You Need") in Appendix [E](https://arxiv.org/html/2612.22573#A5 "Appendix E Additional Predictive Objective Studies ‣ 360°-JEPA: Latent Prediction Is All You Need")), cross-rotation immediately gains +9.51+9.51 rotated mIoU points over Vanilla JEPA while trailing by 8.418.41 depth points, and near extrapolation outperforms far extrapolation on both metrics. At a full 100k-panorama budget (3,1253{,}125 updates; Table [4](https://arxiv.org/html/2612.22573#S5.T4 "Table 4 ‣ Context support and target geometry. ‣ 5.3. Understanding Predictive Learning on the Sphere ‣ 5. Experiments ‣ 360°-JEPA: Latent Prediction Is All You Need")), that short-horizon depth trade-off disappears: dense cross-rotation outperforms every alternative across all metrics, improving over Vanilla JEPA in upright mIoU (+1.98+1.98), rotated mIoU (+11.12+11.12), and depth δ1\\delta\_{1} (+4.58+4.58), while near extrapolation remains stronger than far extrapolation (40.2040.20 vs. 37.5637.56 upright).

Table 4. Spherical prediction task geometries after one pass over 100k panoramas (V-JEPA 2.1-B, 3,1253{,}125 updates, single-run endpoints).

| Prediction task | Upright ↑\\uparrow | Rotated ↑\\uparrow | Depth δ1\\delta\_{1}↑\\uparrow |
| --- | --- | --- | --- |
| Vanilla JEPA | 40.86 | 27.21 | 66.97 |
| Spherical context (caps) | 40.86 | 27.33 | 66.07 |
| Near extrapolation | 40.20 | 25.07 | 68.12 |
| Far extrapolation | 37.56 | 23.11 | 67.43 |
| Cross-projection (cube →\\to ERP) | 32.62 | 20.62 | 54.33 |
| Dense cross-rotation (ours) | 42.84 | 38.33 | 71.55 |

#### 5.3.1. Predicting the Visible versus the Unseen

##### Separating target transport from rotation augmentation.

Across V-JEPA 2.1-L seeds 42, 43, and 44, rotating both student and teacher together (RT=RS=RR\_{T}=R\_{S}=R) yields 44.5544.55 upright and 33.0433.04 rotated mIoU, whereas transporting targets from an upright teacher (RT=I,RS=RR\_{T}=I,R\_{S}=R) reaches 48.1848.18 and 46.6946.69—giving paired rotated gains of +12.50+12.50, +13.86+13.86, and +14.59+14.59 points (+13.65±1.07+13.65\\pm 1.07 mean ±\\pm SD; Table [5](https://arxiv.org/html/2612.22573#S5.T5 "Table 5 ‣ Visible-ray transport accounts for most tilt robustness. ‣ 5.3.1. Predicting the Visible versus the Unseen ‣ 5.3. Understanding Predictive Learning on the Sphere ‣ 5. Experiments ‣ 360°-JEPA: Latent Prediction Is All You Need")). Decomposing by rotation axis shows that ±90∘\\pm 90^{\\circ} yaw adds +3.49+3.49 points, whereas 90∘90^{\\circ} tilts about the two horizontal axes—which warp equatorial content into polar latitudes—add +33.95+33.95 and +34.57+34.57 points.

##### Visible-ray transport accounts for most tilt robustness.

To identify which supervised locations drive this gain, we independently switch masked (MM) and visible (CC) targets between the rotated student frame (Same) and the transported upright teacher frame (Cross). In a two-factor ViT-B study, transporting visible targets while keeping masked targets in the student frame adds +7.09+7.09 and +6.83+6.83 mIoU points on the two horizontal tilt axes; once visible targets are transported, also transporting masked targets changes those scores by just −0.05-0.05 and −0.10-0.10 (and on a separate ViT-L control, masked-only supervision yields 42.9742.97 rotated mIoU and 70.51%70.51\\% depth δ1\\delta\_{1} versus 46.4046.40 and 76.90%76.90\\% for joint all-site supervision).

Table 5. Target-frame and supervision-scope ablations on V-JEPA 2.1-L (means over seeds 42, 43, 44). _Top:_ 2×22\\times 2 factorial independently setting masked (MM) and visible (CC) targets to the rotated student frame (Same) or transported upright teacher frame (Cross). _Bottom:_ Supervision-scope ablation varying active loss terms.

| Setting | Masked target | Visible target | Upright ↑\\uparrow | Rotated ↑\\uparrow | Depth δ1\\delta\_{1}↑\\uparrow |
| _Matched target-frame factorial (seeds 42, 43, 44)_ |
| Shared rotation | Same | Same | 44.55 | 33.04 | 71.65 |
| Masked cross-rotation | Cross | Same | 46.81 | 42.03 | 75.10 |
| Visible cross-rotation | Same | Cross | 47.90 | 46.10 | 76.06 |
| Dense cross-rotation (ours) | Cross | Cross | 48.18 | 46.69 | 74.40 |
| _Supervision scope (seeds 42, 43, 44)_ |
| Masked-only prediction | Cross | – | 46.90 | 43.02 | 70.53 |
| Visible-only prediction | – | Cross | 46.88 | 46.11 | 75.08 |
| Dense prediction (ours) | Cross | Cross | 48.18 | 46.69 | 74.40 |

The replicated three-seed ViT-L factorial in Table [5](https://arxiv.org/html/2612.22573#S5.T5 "Table 5 ‣ Visible-ray transport accounts for most tilt robustness. ‣ 5.3.1. Predicting the Visible versus the Unseen ‣ 5.3. Understanding Predictive Learning on the Sphere ‣ 5. Experiments ‣ 360°-JEPA: Latent Prediction Is All You Need") confirms this effect at scale. Over shared rotation (33.0433.04 rotated mIoU), transporting visible targets alone adds +13.06±0.80+13.06\\pm 0.80 rotated mIoU points (46.1046.10), exceeding masked-only transport (+8.99±0.96+8.99\\pm 0.96, reaching 42.0342.03). Once visible targets cross frames, also transporting masked targets adds only +0.59±0.38+0.59\\pm 0.38 points (reaching 46.6946.69, for total paired gains of +3.63±0.17+3.63\\pm 0.17 upright, +13.65±1.07+13.65\\pm 1.07 rotated, and +2.74±2.86+2.74\\pm 2.86 depth points). In the scope block, visible-only cross-rotation already reaches 46.1146.11 rotated mIoU and 75.08%75.08\\% depth δ1\\delta\_{1}, while combining masked and visible supervision yields the highest upright mIoU (48.1848.18). Furthermore, Table [6](https://arxiv.org/html/2612.22573#S5.T6 "Table 6 ‣ Visible-ray transport accounts for most tilt robustness. ‣ 5.3.1. Predicting the Visible versus the Unseen ‣ 5.3. Understanding Predictive Learning on the Sphere ‣ 5. Experiments ‣ 360°-JEPA: Latent Prediction Is All You Need") shows that adding visible-site supervision consistently improves upright mIoU, rotated mIoU, and depth δ1\\delta\_{1} for both iBOT-style prototype targets and continuous JEPA targets across Base and Large backbones.

Table 6. Supervision scope across iBOT and JEPA objectives on V-JEPA 2.1 Base and Large. U and R denote upright and rotated Area 5 mIoU.

| Backbone | Objective | U ↑\\uparrow | R ↑\\uparrow | δ1\\delta\_{1}↑\\uparrow |
| --- | --- | --- | --- | --- |
| ViT-B | Masked iBOT | 42.48 | 36.32 | 67.74 |
| ViT-B | Dense iBOT | 43.95 | 38.38 | 70.89 |
| ViT-B | Masked JEPA | 41.96 | 36.38 | 66.12 |
| ViT-B | Dense JEPA | 43.59 | 39.14 | 71.71 |
| ViT-L | Masked iBOT | 45.91 | 42.20 | 69.20 |
| ViT-L | Dense iBOT | 47.95 | 44.15 | 71.59 |
| ViT-L | Masked JEPA | 46.69 | 42.73 | 72.30 |
| ViT-L | Dense JEPA | 47.85 | 46.13 | 76.82 |

##### Object categories, tilted depth, and direct encoder equivariance.

Under xx-axis tilt, room-layout classes (ceiling, wall, floor) gain +55.09+55.09 IoU points and the ten remaining object classes gain +26.55+26.55 points (95%95\\% room-bootstrap interval \[24.26,28.54\]\[24.26,28.54\] across 5,0005{,}000 resamples of the 7373 test rooms). Re-querying metric depth along identical valid rays across tilt angles (Fig. [4](https://arxiv.org/html/2612.22573#acmlabel4 "Figure 4 ‣ Object categories, tilted depth, and direct encoder equivariance. ‣ 5.3.1. Predicting the Visible versus the Unseen ‣ 5.3. Understanding Predictive Learning on the Sphere ‣ 5. Experiments ‣ 360°-JEPA: Latent Prediction Is All You Need")), three-seed upright δ1\\delta\_{1} differs by 1.841.84 points, whereas at 60∘60^{\\circ} and 90∘90^{\\circ} cross-rotation improves δ1\\delta\_{1} by +30.15+30.15 and +33.29+33.29 points while curbing growth in metric RMSE and AbsRel.

Three aligned plots show depth accuracy falling and two errors rising with tilt for both models. The two curves separate most at ninety degrees.
Figure 4. Metric depth stability across camera tilt angles. Predictions are queried along identical valid world rays across 373373 Area 5 panoramas and averaged over three adaptation seeds at 0∘,30∘,60∘,90∘0^{\\circ},30^{\\circ},60^{\\circ},90^{\\circ} for threshold accuracy (δ1\\delta\_{1}), RMSE (m), and AbsRel.Three aligned plots show depth accuracy falling and two errors rising with tilt for both models. The two curves separate most at ninety degrees.

To verify that the frozen encoder fθf\_{\\theta} itself—after discarding the predictor—learns rotation-aligned features rather than a constant field, Table [7](https://arxiv.org/html/2612.22573#S5.T7 "Table 7 ‣ Object categories, tilted depth, and direct encoder equivariance. ‣ 5.3.1. Predicting the Visible versus the Unseen ‣ 5.3. Understanding Predictive Learning on the Sphere ‣ 5. Experiments ‣ 360°-JEPA: Latent Prediction Is All You Need") compares rotated tokens against transported upright tokens across 4848 held-out panoramas across student latitude bands and subtracts cosine similarity to tokens on the opposite meridian (companion ViT-B results appear in Table [37](https://arxiv.org/html/2612.22573#A5.T37 "Table 37 ‣ E.2. Schedule, Loss-Weight, Latitude, and Extrapolation Controls ‣ Appendix E Additional Predictive Objective Studies ‣ 360°-JEPA: Latent Prediction Is All You Need") in Appendix [I](https://arxiv.org/html/2612.22573#A9 "Appendix I Further Adaptation, Restoration, and Control Studies ‣ 360°-JEPA: Latent Prediction Is All You Need")). In the severely distorted polar band (60∘60^{\\circ}–90∘90^{\\circ} latitude), same-frame and shared-rotation SSL leave token cosine depressed (0.6820.682–0.7060.706 on V-JEPA 2.1-L; 0.7040.704–0.7320.732 on DINOv3-L), whereas cross-frame 360°-JEPA lifts polar token cosine to 0.9260.926 on V-JEPA 2.1-L and 0.8270.827 / 0.8820.882 on DINOv3-L (P / C) while simultaneously widening the opposite-meridian discrimination margin (0.302→0.4230.302\\to 0.423 and 0.3920.392).

Table 7. Predictor-free frozen ViT-L token cosine agreement by student latitude (4848 held-out panoramas, bounded \[0∘,90∘\]\[0^{\\circ},90^{\\circ}\] rotations). _Margin_ subtracts opposite-meridian cosine across the panorama.

| Frozen SSL encoder | 00–30∘30^{\\circ} | 3030–60∘60^{\\circ} | 6060–90∘90^{\\circ} | Margin |
| --- | --- | --- | --- | --- |
| V-JEPA 2.1-L (unadapted) | 0.729 | 0.726 | 0.657 | 0.184 |
| \+ Upright same-frame JEPA | 0.782 | 0.775 | 0.682 | 0.218 |
| \+ Shared-rotation JEPA | 0.797 | 0.787 | 0.706 | 0.217 |
| \+ Cross-rotation iBOT (P) | 0.866 | 0.848 | 0.768 | 0.402 |
| \+ 360°-JEPA-C (ours) | 0.956 | 0.952 | 0.926 | 0.264 |
| DINOv3-L (unadapted) | 0.761 | 0.738 | 0.608 | 0.302 |
| \+ Same-frame P | 0.832 | 0.801 | 0.704 | 0.370 |
| \+ 360°-JEPA-P (ours) | 0.896 | 0.884 | 0.827 | 0.423 |
| \+ Same-frame C | 0.866 | 0.843 | 0.732 | 0.321 |
| \+ 360°-JEPA-C (ours) | 0.927 | 0.921 | 0.882 | 0.392 |

Stratifying 758,358758{,}358 matched test rays across Area 5 (151,672151{,}672 rays per bin, excluding a 5∘5^{\\circ} polar cap) into five equal-count quintiles by ERP warp-Jacobian shape anisotropy κshape=log⁡(σ1/σ2)\\kappa\_{\\mathrm{shape}}=\\log(\\sigma\_{1}/\\sigma\_{2}) (Eq. [4](https://arxiv.org/html/2612.22573#S4.E4 "In 4.3. Asymmetric-Resolution Targets and ERP Chart Jacobian ‣ 4. 360°-JEPA ‣ 360°-JEPA: Latent Prediction Is All You Need")) further isolates bare-encoder resilience to severe chart deformation (Fig. [5](https://arxiv.org/html/2612.22573#acmlabel5 "Figure 5 ‣ Object categories, tilted depth, and direct encoder equivariance. ‣ 5.3.1. Predicting the Visible versus the Unseen ‣ 5.3. Understanding Predictive Learning on the Sphere ‣ 5. Experiments ‣ 360°-JEPA: Latent Prediction Is All You Need") a–b; Table [76](https://arxiv.org/html/2612.22573#A9.T76 "Table 76 ‣ I.4. Predictor, Teacher, Rotation, Perspective, and Distortion Controls ‣ Appendix I Further Adaptation, Restoration, and Control Studies ‣ 360°-JEPA: Latent Prediction Is All You Need")). Between the lowest (Q1Q\_{1}) and highest (Q5Q\_{5}) distortion quintiles, unadapted DINOv3-L collapses in both feature cosine (0.904→0.6210.904\\to 0.621) and segmentation accuracy (46.82→32.9446.82\\to 32.94 mIoU; depth AbsRel degrades from 0.2690.269 to 0.3950.395), and same-frame adaptation still drops sharply in Q5Q\_{5} (0.945→0.7260.945\\to 0.726 cosine and 47.57→43.4347.57\\to 43.43 mIoU for C-Same; 0.927→0.6720.927\\to 0.672 cosine for P-Same). In contrast, cross-frame 360°-JEPA-C maintains 0.967→0.8940.967\\to 0.894 cosine (+0.274+0.274 over unadapted DINOv3-L in Q5Q\_{5}), 47.0547.05 mIoU, and 0.1860.186 depth AbsRel, while 360°-JEPA-P holds 48.77→48.9848.77\\to 48.98 mIoU (+16.04+16.04 points over initialization in Q5Q\_{5}), eliminating accuracy loss under extreme polar stretching. Transferring a frozen Stanford segmentation head zero-shot across 0∘,30∘,60∘,90∘0^{\\circ},30^{\\circ},60^{\\circ},90^{\\circ} tilts likewise retains 36.96,35.79,34.76,32.6836.96,35.79,34.76,32.68 mIoU on 883883 Matterport3D panoramas and 45.24,44.83,44.21,43.1845.24,44.83,44.21,43.18 on 1,7761{,}776 Structured3D panoramas.

Three line plots: bare-encoder matched-ray cosine across five warp-Jacobian anisotropy quintiles, semantic mIoU across the same five quintiles showing a 16-point gain in Q5, and semantic mIoU from 0 to 180 degrees camera rotation comparing yaw-only, bounded 90-degree, 180-degree, and SO(3) Haar training distributions.
Figure 5. Resilience to ERP warp-Jacobian anisotropy and full SO⁡(3)\\mathrm{SO}(3) orientation coverage on DINOv3-L. _(a–b)_ Across 758,358758{,}358 matched Area 5 rays stratified into five equal-count quintiles (Q1Q\_{1}–Q5Q\_{5}) by local chart shape distortion κshape=log⁡(σ1/σ2)\\kappa\_{\\mathrm{shape}}=\\log(\\sigma\_{1}/\\sigma\_{2}), cross-frame latent prediction preserves bare-encoder feature agreement and eliminates the severe Q5Q\_{5} polar collapse seen in unadapted and same-frame encoders. _(c)_ Expanding training rotations from yaw-only or bounded \[0∘,90∘\]\[0^{\\circ},90^{\\circ}\] tilts to \[0∘,180∘\]\[0^{\\circ},180^{\\circ}\] or uniform SO⁡(3)\\mathrm{SO}(3) Haar sampling maintains flat segmentation accuracy all the way through 180∘180^{\\circ} camera inversion.Three line plots: bare-encoder matched-ray cosine across five warp-Jacobian anisotropy quintiles, semantic mIoU across the same five quintiles showing a 16-point gain in Q5, and semantic mIoU from 0 to 180 degrees camera rotation comparing yaw-only, bounded 90-degree, 180-degree, and SO(3) Haar training distributions.

### 5.4. 360RepBench Results and Generality

##### Unified evaluation across 39 checkpoints on 360RepBench.

Table [8](https://arxiv.org/html/2612.22573#S5.T8 "Table 8 ‣ Unified evaluation across 39 checkpoints on 360RepBench. ‣ 5.4. 360RepBench Results and Generality ‣ 5. Experiments ‣ 360°-JEPA: Latent Prediction Is All You Need") compiles our comprehensive 39-checkpoint 360RepBench leaderboard spanning Scene Perception (Tracks 1–4), Longitude-Periodic Instance Understanding (Tracks 8–10), and Geometry-Aware Spherical Diagnostics (Tracks 11–14) across five model families: autoregressive visual encoders (NEPA ( [Xu et al., 2025](https://arxiv.org/html/2612.22573#bib.bib54 "")), AIM ( [El-Nouby et al., 2024](https://arxiv.org/html/2612.22573#bib.bib22 "")), AIMv2 ( [Fini et al., 2025](https://arxiv.org/html/2612.22573#bib.bib25 ""))), masked pixel/latent predictive encoders (Web-MAE ( [Fan et al., 2025](https://arxiv.org/html/2612.22573#bib.bib24 "")), STELLAR ( [Zhao et al., 2026](https://arxiv.org/html/2612.22573#bib.bib58 "")), DSeq-JEPA ( [He et al., 2025](https://arxiv.org/html/2612.22573#bib.bib31 "")), LeVLJEPA ( [Kuhn et al., 2026](https://arxiv.org/html/2612.22573#bib.bib32 ""))), contrastive/self-distilled/multimodal planar foundation models (ResNeXt-101 ( [Xie et al., 2017](https://arxiv.org/html/2612.22573#bib.bib52 "")), ALPS ( [Liu et al., 2026](https://arxiv.org/html/2612.22573#bib.bib38 "")), KoPE ( [Xiao et al., 2026](https://arxiv.org/html/2612.22573#bib.bib51 "")), Pixio ( [Yang et al., 2025](https://arxiv.org/html/2612.22573#bib.bib55 "")), SigLIP2 NaFlex ( [Tschannen et al., 2025](https://arxiv.org/html/2612.22573#bib.bib46 "")), Web-DINO ( [Fan et al., 2025](https://arxiv.org/html/2612.22573#bib.bib24 "")), PE-Spatial ( [Bolya et al., 2025](https://arxiv.org/html/2612.22573#bib.bib7 "")), SAM 3.1 ( [Carion et al., 2025](https://arxiv.org/html/2612.22573#bib.bib10 "")), C-RADIOv4 ( [Ranzinger et al., 2026](https://arxiv.org/html/2612.22573#bib.bib42 ""))), spherical SSL and 3D/panoramic geometry specialists (EquiSSL ( [Zhou et al., 2026](https://arxiv.org/html/2612.22573#bib.bib62 "")), Depth Anything 3 ( [Lin et al., 2025a](https://arxiv.org/html/2612.22573#bib.bib36 "")), VGGT-Ω\\Omega( [Wang et al., 2026](https://arxiv.org/html/2612.22573#bib.bib48 "")), OOOPS ( [Zheng et al., 2024](https://arxiv.org/html/2612.22573#bib.bib59 "")), PanoSAMic ( [Chamseddine et al., 2026](https://arxiv.org/html/2612.22573#bib.bib12 "")), PaGeR six-face encoders ( [Bozic et al., 2026](https://arxiv.org/html/2612.22573#bib.bib8 "")), PanDA-L ( [Cao et al., 2025](https://arxiv.org/html/2612.22573#bib.bib9 "")), PanoVGGT ( [Guo et al., 2026](https://arxiv.org/html/2612.22573#bib.bib28 "")), DAP ( [Lin et al., 2025b](https://arxiv.org/html/2612.22573#bib.bib37 ""))), and our one-pass 360°-JEPA adaptations applied across three pretrained host backbones (V-JEPA 2.1-L ( [Mur-Labadia et al., 2026](https://arxiv.org/html/2612.22573#bib.bib39 "")), DINOv3-L ( [Siméoni et al., 2025](https://arxiv.org/html/2612.22573#bib.bib44 "")), and task-distilled panoramic hosts MTPano-140k and MTPano-408k ( [Zhang et al., 2026](https://arxiv.org/html/2612.22573#bib.bib57 ""))).

Table 8. 360RepBench flagship leaderboard across 39 frozen checkpoints on Scene Perception (Tracks 1–4), Longitude-Periodic Instance Understanding (Tracks 8–10), and Spherical Diagnostics (Tracks 11–14). Each row evaluates a single frozen checkpoint under identical splits, readouts, and selection rules (threshold-level AP50/AP75 and 6-metric surface-normal breakdowns in Appendix [B](https://arxiv.org/html/2612.22573#A2 "Appendix B 360RepBench Reference Results ‣ 360°-JEPA: Latent Prediction Is All You Need")). In the bottom block, 360°-JEPA adapts each host backbone in a single unlabeled pass over 85k panoramas (2,6562{,}656 updates; conservative encoder LR 2×10−62\\times 10^{-6} on task-distilled MTPano hosts, Appendix [K](https://arxiv.org/html/2612.22573#A11 "Appendix K Continuation from Task-Distilled Panoramic Encoders ‣ 360°-JEPA: Latent Prediction Is All You Need")). Best scores across general-purpose/adapted ViTs are in bold; single-task 3D/normal specialist peaks (PanoVGGT depth, PaGeR normals, EquiSSL ray match) are underlined.

|     |     |     |     |     |     |     |     |     |     |     |     |     |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
|  | Scene Perception (Tracks 1–4) | Instance (Tracks 8–10) | Spherical Geometry (Tracks 11–14) |
| Frozen checkpoint | U ↑\\uparrow | R ↑\\uparrow | δ1\\delta\_{1}↑\\uparrow | Norm ↓\\downarrow | Scene ↑\\uparrow | Box ↑\\uparrow | Mask ↑\\uparrow | Pose ↑\\uparrow | Polar ↑\\uparrow | Match ↓\\downarrow | Head ↓\\downarrow | R@1 ↑\\uparrow |
| _Autoregressive and next-token visual foundation models_ |
| NEPA-L | 7.01 | 6.04 | 37.13 | 73.95 | 62.20 | 1.07 | 0.91 | 63.77 | 4.81 | 55.33 | 2.89 | 8.88 |
| AIM-600M | 29.49 | 18.42 | 47.98 | 34.58 | 71.31 | 7.41 | 5.47 | 67.00 | 7.31 | 77.54 | 57.36 | 12.26 |
| AIMv2-L | 31.20 | 18.42 | 49.83 | 39.60 | 82.84 | 2.66 | 2.07 | 69.23 | 4.97 | 81.60 | 14.30 | 2.85 |
| _Masked pixel and latent predictive planar SSL encoders_ |
| Web-MAE | 32.13 | 19.58 | 54.95 | 32.76 | 81.77 | 10.43 | 8.17 | 67.99 | 5.36 | 52.40 | 1.34 | 13.89 |
| STELLAR-L | 30.17 | 18.38 | 57.13 | 34.24 | 82.04 | 9.72 | 7.39 | 72.95 | 5.80 | 63.48 | 1.38 | 9.35 |
| DSeq-JEPA-B | 30.98 | 18.86 | 50.40 | 34.02 | 83.65 | 9.07 | 7.32 | 69.73 | 7.12 | 72.59 | 8.48 | 10.09 |
| LeVLJEPA-B | 34.88 | 22.43 | 54.68 | 34.72 | 82.84 | 9.57 | 7.33 | 74.94 | 6.17 | 49.36 | 1.55 | 12.60 |
| _Contrastive, self-distilled, and multimodal planar foundation encoders_ |
| ResNeXt-101 (64×464\\times 4d) | 24.81 | 17.16 | 46.85 | 49.06 | 83.11 | 6.55 | 4.32 | 71.96 | 7.03 | 45.38 | 3.53 | 15.92 |
| ALPS-B | 37.87 | 24.29 | 44.79 | 34.00 | 85.52 | 9.04 | 6.88 | 70.97 | 6.19 | 69.80 | 1.96 | 5.49 |
| KoPE-L | 39.71 | 26.57 | 60.58 | 33.68 | 86.86 | 9.82 | 7.73 | 72.46 | 8.17 | 44.96 | 1.42 | 9.15 |
| Pixio-B | 40.42 | 23.76 | 65.72 | 29.93 | 84.18 | 11.07 | 8.56 | 75.43 | 3.77 | 82.87 | 11.05 | 1.56 |
| Pixio-L | 44.30 | 28.45 | 77.51 | 29.36 | 84.45 | 12.50 | 10.05 | 75.93 | 3.79 | 78.52 | 9.54 | 0.41 |
| SigLIP2 NaFlex | 40.39 | 30.62 | 59.61 | 34.33 | 85.25 | 16.82 | 12.94 | 74.94 | 7.80 | 70.25 | 4.46 | 24.59 |
| Web-DINO | 44.44 | 31.32 | 65.97 | 28.70 | 86.60 | 11.28 | 8.35 | 74.69 | 5.74 | 64.42 | 2.60 | 8.06 |
| PE-Spatial-L | 44.61 | 35.24 | 52.84 | 38.43 | 81.23 | 14.27 | 10.99 | 72.46 | 8.77 | 30.12 | 1.82 | 36.04 |
| SAM 3.1 | 48.98 | 38.74 | 66.91 | 33.82 | 85.79 | 17.55 | 12.99 | 78.16 | 10.28 | 56.16 | 1.77 | 11.65 |
| C-RADIOv4-SO400M | 51.54 | 44.75 | 74.65 | 28.75 | 87.13 | 21.09 | 16.47 | 76.18 | 17.55 | 33.35 | 1.96 | 32.45 |
| _Spherical SSL and 3D / panoramic geometry specialists_ |
| EquiSSL (icosahedral SSL) | 7.70 | 7.34 | 34.60 | 70.68 | 43.70 | 0.11 | 0.08 | 52.61 | 5.85 | 7.97 | 54.85 | 15.45 |
| Depth Anything 3 Base | 30.41 | 17.47 | 64.96 | 28.38 | 72.39 | 14.21 | 10.88 | 73.70 | 2.04 | 84.78 | 78.52 | 3.73 |
| Depth Anything 3 Large 1.1 | 31.75 | 17.55 | 44.48 | 27.79 | 78.55 | 15.08 | 12.10 | 72.21 | 2.46 | 84.25 | 88.31 | 3.32 |
| VGGT-Ω\\Omega 416 | 46.07 | 32.74 | 68.71 | 29.35 | 85.25 | 17.70 | 13.76 | 74.94 | 5.29 | 47.38 | 2.34 | 5.08 |
| OOOPS | 33.05 | 21.62 | 53.84 | 34.19 | 83.38 | 10.31 | 7.86 | 76.43 | 4.48 | 70.57 | 3.11 | 6.44 |
| PanoSAMic | 44.39 | 26.94 | 42.31 | 39.15 | 83.65 | 12.06 | 9.71 | 74.44 | 5.04 | 76.61 | 8.55 | 2.98 |
| PaGeR (6-face panoramic) | 27.16 | 18.12 | 13.63 | 23.91 | 66.49 | 16.58 | 12.79 | 75.43 | 4.18 | 83.98 | 84.94 | 1.56 |
| PaGeR depth | 27.73 | 19.25 | 34.16 | 24.88 | 56.57 | 16.72 | 12.72 | 75.68 | 6.63 | 84.20 | 87.60 | 1.15 |
| PaGeR normals | 26.20 | 17.37 | 3.25 | 23.70 | 64.88 | 15.74 | 12.12 | 70.47 | 7.14 | 85.52 | 88.78 | 3.05 |
| PanDA-L | 46.80 | 35.43 | 83.86 | 27.88 | 84.18 | 15.95 | 12.25 | 76.43 | 5.76 | 68.51 | 12.54 | 3.79 |
| PanoVGGT | 40.38 | 25.95 | 87.11 | 25.07 | 84.72 | 15.41 | 12.09 | 77.92 | 2.99 | 77.65 | 80.12 | 2.10 |
| DAP | 46.14 | 32.51 | 76.71 | 27.39 | 83.91 | 18.61 | 14.94 | 78.41 | 2.63 | 73.48 | 3.95 | 4.95 |
| _Pretrained host backbones and one-pass unlabeled 360°-JEPA adaptation (ours, paired before →\\to after)_ |
| V-JEPA 2.1-L (host) | 43.26 | 28.88 | 69.99 | 28.44 | 86.33 | 15.90 | 12.89 | 76.18 | 3.66 | 64.07 | 2.05 | 4.40 |
| \+ Shared-rotation JEPA (RT=RSR\_{T}\\!=\\!R\_{S}) | 44.08 | 33.63 | 70.85 | 25.65 | 85.52 | 15.15 | 11.95 | 78.16 | 5.95 | 58.12 | 5.56 | 2.10 |
| \+ 360°-JEPA-C (ours) | 47.85 | 46.13 | 76.82 | 28.99 | 88.20 | 16.02 | 12.51 | 77.42 | 38.65 | 19.47 | 1.41 | 41.46 |
| DINOv3-L (host) | 51.00 | 46.08 | 67.25 | 28.66 | 84.99 | 17.31 | 13.61 | 77.42 | 19.72 | 43.06 | 4.32 | 35.77 |
| \+ 360°-JEPA-P (ours) | 52.12 | 50.95 | 75.86 | 27.73 | 86.33 | 17.01 | 13.50 | 76.92 | 46.78 | 29.76 | 2.93 | 44.44 |
| \+ 360°-JEPA-C (ours) | 51.80 | 50.07 | 78.09 | 26.83 | 85.79 | 17.29 | 13.71 | 75.19 | 45.36 | 26.99 | 3.17 | 45.87 |
| MTPano-140k (task-distilled host) | 52.68 | 46.05 | 80.29 | 25.00 | 87.13 | 19.10 | 15.23 | 79.40 | 15.00 | 42.01 | 3.38 | 26.56 |
| \+ 360°-JEPA-C (ours) | 53.19 | 51.82 | 84.09 | 24.76 | 86.86 | 18.80 | 15.20 | 79.16 | 40.51 | 28.57 | 3.34 | 40.18 |
| MTPano-408k (task-distilled host) | 52.86 | 44.83 | 80.64 | 25.32 | 86.33 | 19.31 | 15.37 | 78.41 | 13.25 | 46.10 | 2.89 | 22.36 |
| \+ 360°-JEPA-C (ours) | 53.08 | 50.92 | 81.05 | 24.61 | 85.79 | 18.93 | 15.65 | 78.66 | 39.34 | 29.34 | 2.92 | 38.89 |

Viewing all 12 perception, instance, and spherical tracks side by side exposes sharp structural trade-offs across existing visual paradigms. Planar foundation encoders (such as C-RADIOv4-SO400M, which leads periodic Box and Mask AP at 21.09/16.4721.09/16.47, and DINOv3-L) transfer well upright yet suffer severe polar collapse (17.5517.55 and 19.7219.72 polar mIoU). Conversely, narrow 3D and panoramic geometry specialists excel on their single target modality—such as PanoVGGT on linear depth (87.11%87.11\\%) or six-face PaGeR normals on surface orientation (23.70∘23.70^{\\circ})—while collapsing on semantic segmentation (17.3717.37–25.9525.95 rotated mIoU) and spherical correspondence (77.65∘77.65^{\\circ}–85.52∘85.52^{\\circ} matching error, ≤3.05%\\leq 3.05\\% tilted retrieval). Across all three host backbones in the bottom block, one unlabeled pass of 360°-JEPA consistently unlocks omnidirectional equivariance while strengthening dense 3D perception:

- •


Annotation-free planar hosts (V-JEPA 2.1-L and DINOv3-L): Without any task pseudo-labels, adapting DINOv3-L with 360°-JEPA-P and 360°-JEPA-C achieves the strongest overall spherical equivariance in the benchmark—reaching 46.7846.78 polar mIoU (+27.06+27.06 over DINOv3-L and >3×>3\\times unadapted task-distilled hosts) and 45.87%45.87\\% tilted cross-camera room retrieval—while continuous prediction lowers surface-normal error from 28.66∘28.66^{\\circ} to 26.83∘26.83^{\\circ} across all six normal metrics (Appendix [B](https://arxiv.org/html/2612.22573#A2 "Appendix B 360RepBench Reference Results ‣ 360°-JEPA: Latent Prediction Is All You Need")) and V-JEPA 2.1-L + 360°-JEPA-C reaches 88.20%88.20\\% scene Top-1, 19.47∘19.47^{\\circ} ray matching, and 1.41∘1.41^{\\circ} heading error.

- •


Task-distilled panoramic hosts (MTPano-140k and MTPano-408k): Applying one conservative unlabeled pass of 360°-JEPA-C (LR=2×10−6\\mathrm{LR}=2\\times 10^{-6}, 2.372.37 GPU-hours; Appendix [K](https://arxiv.org/html/2612.22573#A11 "Appendix K Continuation from Task-Distilled Panoramic Encoders ‣ 360°-JEPA: Latent Prediction Is All You Need")) simultaneously heals perspective-teacher orientation bias—recovering +25.51+25.51 and +26.09+26.09 polar mIoU points, +5.77+5.77 and +6.09+6.09 rotated mIoU, and +13.62%+13.62\\% and +16.53%+16.53\\% tilted retrieval— _and_ regularizes perspective-stitching inconsistencies on canonical upright geometry, achieving the highest upright mIoU (53.1953.19), rotated mIoU (51.8251.82), general-purpose ViT depth δ1\\delta\_{1} (84.09%84.09\\%, RMSE 0.2617​m0.2617\\,\\mathrm{m}), and ViT surface-normal accuracy (24.61∘24.61^{\\circ}) alongside improved periodic Mask AP (15.37→15.6515.37\\to 15.65) and pose PCK (78.41→78.6678.41\\to 78.66) on MTPano-408k.


##### Image restoration as a dense information-bottleneck probe.

To test how much fine spatial and radiometric detail survives inside frozen 16×3216\\times 32 (stride-16) token grids without high-frequency pixel bypasses, Tracks 5–7 fit a _feature-only_ coordinate decoder on PanoEnhance-10K (Table [9](https://arxiv.org/html/2612.22573#S5.T9 "Table 9 ‣ Image restoration as a dense information-bottleneck probe. ‣ 5.4. 360RepBench Results and Generality ‣ 5. Experiments ‣ 360°-JEPA: Latent Prediction Is All You Need")). Because stride-16 patchification discards sub-patch detail, feature-only reconstructions naturally fall below high-SNR noisy inputs on camera noise (21.6321.63 vs. 29.62​dB29.62\\,\\mathrm{dB}), making the protocol a strict diagnostic of latent detail retention rather than a standalone denoiser. Across all three degradations, annotation-free 360°-JEPA-C and 360°-JEPA-P adapted from DINOv3-L achieve the highest WS-PSNR (21.3221.32, 20.1820.18, and 21.63​dB21.63\\,\\mathrm{dB}), while 360°-JEPA-C continuation on MTPano-408k improves dehazing and denoising WS-PSNR (19.99→20.1519.99\\to 20.15 and 21.50→21.54​dB21.50\\to 21.54\\,\\mathrm{dB}) and attains the highest denoising WS-SSIM (0.67140.6714). Enabling standard RGB pixel skip connections raises PSNR to 32.40/24.63/33.48​dB32.40/24.63/33.48\\,\\mathrm{dB} on rain, fog, and noise (Appendix [I.2](https://arxiv.org/html/2612.22573#A9.SS2 "I.2. PanoEnhance-10K: A Dataset for Panoramic Image Enhancement ‣ Appendix I Further Adaptation, Restoration, and Control Studies ‣ 360°-JEPA: Latent Prediction Is All You Need")).

Table 9. Feature-only image restoration leaderboard on PanoEnhance-10K (Tracks 5–7, 1,0001{,}000 test panoramas per track, without RGB skip connections). Columns report solid-angle-weighted WS-PSNR (dB) and luminance WS-SSIM isolating low-level structure retained in frozen 16×3216\\times 32 latent grids (unweighted PSNR/SSIM and RGB-assisted residual readouts in Tables [18](https://arxiv.org/html/2612.22573#A2.T18 "Table 18 ‣ B.1. Feature-Only Restoration ‣ Appendix B 360RepBench Reference Results ‣ 360°-JEPA: Latent Prediction Is All You Need") and [67](https://arxiv.org/html/2612.22573#A9.T67 "Table 67 ‣ I.2. PanoEnhance-10K: A Dataset for Panoramic Image Enhancement ‣ Appendix I Further Adaptation, Restoration, and Control Studies ‣ 360°-JEPA: Latent Prediction Is All You Need")). Best frozen-encoder scores are in bold.

|  | Track 5: Deraining | Track 6: Dehazing | Track 7: Denoising |
| Frozen encoder | WS-PSNR ↑\\uparrow | WS-SSIM ↑\\uparrow | WS-PSNR ↑\\uparrow | WS-SSIM ↑\\uparrow | WS-PSNR ↑\\uparrow | WS-SSIM ↑\\uparrow |
| Degraded input (pixel reference) | 20.97 | 0.8079 | 11.12 | 0.7027 | 29.62 | 0.8243 |
| EquiSSL (icosahedral SSL) | 18.81 | 0.6363 | 14.98 | 0.6026 | 19.66 | 0.6472 |
| DINOv3-L (host) | 20.97 | 0.6628 | 19.98 | 0.6530 | 21.21 | 0.6668 |
| \+ 360°-JEPA-P (ours) | 21.27 | 0.6651 | 20.12 | 0.6553 | 21.63 | 0.6705 |
| \+ 360°-JEPA-C (ours) | 21.32 | 0.6656 | 20.18 | 0.6558 | 21.63 | 0.6704 |
| MTPano-140k (task-distilled host) | 21.22 | 0.6648 | 20.06 | 0.6536 | 21.55 | 0.6704 |
| \+ 360°-JEPA-C (ours) | 21.11 | 0.6653 | 20.06 | 0.6541 | 21.48 | 0.6709 |
| MTPano-408k (task-distilled host) | 21.28 | 0.6669 | 19.99 | 0.6534 | 21.50 | 0.6708 |
| \+ 360°-JEPA-C (ours) | 21.14 | 0.6660 | 20.15 | 0.6553 | 21.54 | 0.6714 |

Qualitative comparisons across ten representative encoders (evaluating pure annotation-free 360°-JEPA adapted directly from DINOv3-L) highlight these geometric and perceptual behaviors. Figure [6](https://arxiv.org/html/2612.22573#acmlabel6 "Figure 6 ‣ Image restoration as a dense information-bottleneck probe. ‣ 5.4. 360RepBench Results and Generality ‣ 5. Experiments ‣ 360°-JEPA: Latent Prediction Is All You Need") demonstrates semantic stability under severe non-upright camera tilt, while Figs. [7](https://arxiv.org/html/2612.22573#acmlabel7 "Figure 7 ‣ Image restoration as a dense information-bottleneck probe. ‣ 5.4. 360RepBench Results and Generality ‣ 5. Experiments ‣ 360°-JEPA: Latent Prediction Is All You Need"), [8](https://arxiv.org/html/2612.22573#acmlabel8 "Figure 8 ‣ Image restoration as a dense information-bottleneck probe. ‣ 5.4. 360RepBench Results and Generality ‣ 5. Experiments ‣ 360°-JEPA: Latent Prediction Is All You Need"), and [9](https://arxiv.org/html/2612.22573#acmlabel9 "Figure 9 ‣ Image restoration as a dense information-bottleneck probe. ‣ 5.4. 360RepBench Results and Generality ‣ 5. Experiments ‣ 360°-JEPA: Latent Prediction Is All You Need") compare panoramic depth, surface-normal, and upright semantic readouts. Figures [11](https://arxiv.org/html/2612.22573#acmlabel10 "Figure 11 ‣ Image restoration as a dense information-bottleneck probe. ‣ 5.4. 360RepBench Results and Generality ‣ 5. Experiments ‣ 360°-JEPA: Latent Prediction Is All You Need"), [11](https://arxiv.org/html/2612.22573#acmlabel11 "Figure 11 ‣ Image restoration as a dense information-bottleneck probe. ‣ 5.4. 360RepBench Results and Generality ‣ 5. Experiments ‣ 360°-JEPA: Latent Prediction Is All You Need"), [15](https://arxiv.org/html/2612.22573#acmlabel14 "Figure 15 ‣ Image restoration as a dense information-bottleneck probe. ‣ 5.4. 360RepBench Results and Generality ‣ 5. Experiments ‣ 360°-JEPA: Latent Prediction Is All You Need"), and [15](https://arxiv.org/html/2612.22573#acmlabel15 "Figure 15 ‣ Image restoration as a dense information-bottleneck probe. ‣ 5.4. 360RepBench Results and Generality ‣ 5. Experiments ‣ 360°-JEPA: Latent Prediction Is All You Need") illustrate human pose localization, panoramic deraining, and longitude-periodic object detection and instance segmentation (companion dehazing and denoising galleries follow in Figs. [13](https://arxiv.org/html/2612.22573#acmlabel12 "Figure 13 ‣ Image restoration as a dense information-bottleneck probe. ‣ 5.4. 360RepBench Results and Generality ‣ 5. Experiments ‣ 360°-JEPA: Latent Prediction Is All You Need")– [13](https://arxiv.org/html/2612.22573#acmlabel13 "Figure 13 ‣ Image restoration as a dense information-bottleneck probe. ‣ 5.4. 360RepBench Results and Generality ‣ 5. Experiments ‣ 360°-JEPA: Latent Prediction Is All You Need") alongside Table [67](https://arxiv.org/html/2612.22573#A9.T67 "Table 67 ‣ I.2. PanoEnhance-10K: A Dataset for Panoramic Image Enhancement ‣ Appendix I Further Adaptation, Restoration, and Control Studies ‣ 360°-JEPA: Latent Prediction Is All You Need") in Appendix [I.2](https://arxiv.org/html/2612.22573#A9.SS2 "I.2. PanoEnhance-10K: A Dataset for Panoramic Image Enhancement ‣ Appendix I Further Adaptation, Restoration, and Control Studies ‣ 360°-JEPA: Latent Prediction Is All You Need")).

![Two tilted panoramas with aligned prediction and ground-truth crops across ten encoders.](https://arxiv.org/html/2612.22573v3/tilt.png)Figure 6. Panoramic semantic segmentation under camera tilt. Qualitative comparison across visual encoders under non-upright orientations. Enlarged regions highlight semantic consistency under severe polar projection distortions.Two tilted panoramas with aligned prediction and ground-truth crops across ten encoders.![Two indoor panoramas, each with model predictions and a reference. Boxed regions are enlarged beside the maps.](https://arxiv.org/html/2612.22573v3/depth.png)Figure 7. Panoramic depth estimation. Qualitative comparison of panoramic depth predictions across different visual encoders. Enlarged regions highlight local depth variations and geometric structures.Two indoor panoramas, each with model predictions and a reference. Boxed regions are enlarged beside the maps.![Two indoor panoramas, each with model predictions and a reference. Boxed regions are enlarged beside the maps.](https://arxiv.org/html/2612.22573v3/normal.png)Figure 8. Panoramic surface-normal estimation. Qualitative comparison of surface-normal predictions across different visual encoders. Enlarged regions highlight fine-grained surface orientations and geometric boundaries.Two indoor panoramas, each with model predictions and a reference. Boxed regions are enlarged beside the maps.![Two indoor panoramas comparing semantic segmentation predictions and enlarged detail crops across ten frozen visual encoders and ground truth.](https://arxiv.org/html/2612.22573v3/semantic.png)Figure 9. Panoramic semantic segmentation. Qualitative comparison of panoramic semantic predictions across different visual encoders. Enlarged regions highlight local semantic consistency and object boundaries.Two indoor panoramas comparing semantic segmentation predictions and enlarged detail crops across ten frozen visual encoders and ground truth.

![Model predictions and the reference skeleton for each panorama, with matched zooms.](https://arxiv.org/html/2612.22573v3/pose.png)

Figure 10. Panoramic human pose estimation. Qualitative comparison of human pose predictions from frozen visual representations using ground-truth person boxes. Enlarged regions highlight local keypoint localization.Model predictions and the reference skeleton for each panorama, with matched zooms.Two scenes with a panorama and a matched detail crop for each output and reference.

![Refer to caption](https://arxiv.org/html/2612.22573v3/rain.png)

Figure 11. Panoramic image deraining on PanoEnhance-10K. Qualitative comparison across visual encoders using RGB-assisted readouts. Enlarged regions highlight rain-streak removal and local detail preservation (dehazing and denoising comparisons appear in Figs. [13](https://arxiv.org/html/2612.22573#acmlabel12 "Figure 13 ‣ Image restoration as a dense information-bottleneck probe. ‣ 5.4. 360RepBench Results and Generality ‣ 5. Experiments ‣ 360°-JEPA: Latent Prediction Is All You Need")– [13](https://arxiv.org/html/2612.22573#acmlabel13 "Figure 13 ‣ Image restoration as a dense information-bottleneck probe. ‣ 5.4. 360RepBench Results and Generality ‣ 5. Experiments ‣ 360°-JEPA: Latent Prediction Is All You Need")).

![Two scenes with a panorama and a matched detail crop for each output and reference.](https://arxiv.org/html/2612.22573v3/fog.png)

Figure 12. Panoramic image dehazing on PanoEnhance-10K. Qualitative comparison across visual encoders using RGB-assisted readouts. Enlarged regions highlight visibility recovery and distant structural detail.Two scenes with a panorama and a matched detail crop for each output and reference.Two scenes with a panorama and a matched detail crop for each output and reference.

![Refer to caption](https://arxiv.org/html/2612.22573v3/noise.png)

Figure 13. Panoramic image denoising on PanoEnhance-10K. Qualitative comparison across visual encoders using RGB-assisted readouts. Enlarged regions highlight noise suppression and texture preservation.

![Two indoor panoramas comparing object detection bounding boxes and enlarged crops across ten visual encoders and periodic ground truth.](https://arxiv.org/html/2612.22573v3/detection.png)

Figure 14. Panoramic object detection on Stanford2D3D. Qualitative comparison across frozen visual encoders using the longitude-periodic ViTDet readout against periodic mask-derived reference boxes (Pseudo-GT). Enlarged regions highlight bounding-box localization across furniture clutter and ERP boundaries.Two indoor panoramas comparing object detection bounding boxes and enlarged crops across ten visual encoders and periodic ground truth.Two indoor panoramas comparing instance segmentation masks and enlarged crops across ten visual encoders and periodic ground truth.

![Refer to caption](https://arxiv.org/html/2612.22573v3/instance.png)

Figure 15. Panoramic instance segmentation on Stanford2D3D. Qualitative comparison across frozen visual encoders using the longitude-periodic Mask R-CNN readout. Enlarged regions highlight instance mask delineation and boundary fidelity across wide-angle indoor scenes.

##### Full SO⁡(3)\\mathrm{SO}(3) orientation coverage.

Evaluating across the full 0∘0^{\\circ}–180∘180^{\\circ} rotation spectrum also clarifies the role of training orientation support (Fig. [5](https://arxiv.org/html/2612.22573#acmlabel5 "Figure 5 ‣ Object categories, tilted depth, and direct encoder equivariance. ‣ 5.3.1. Predicting the Visible versus the Unseen ‣ 5.3. Understanding Predictive Learning on the Sphere ‣ 5. Experiments ‣ 360°-JEPA: Latent Prediction Is All You Need") c; Table [77](https://arxiv.org/html/2612.22573#A9.T77 "Table 77 ‣ I.4. Predictor, Teacher, Rotation, Perspective, and Distortion Controls ‣ Appendix I Further Adaptation, Restoration, and Control Studies ‣ 360°-JEPA: Latent Prediction Is All You Need") in Appendix [I](https://arxiv.org/html/2612.22573#A9 "Appendix I Further Adaptation, Restoration, and Control Studies ‣ 360°-JEPA: Latent Prediction Is All You Need")). When student rotations are restricted to yaw-only (θz∈\[0∘,360∘\]\\theta\_{z}\\in\[0^{\\circ},360^{\\circ}\]) or bounded tilts (θ∈\[0∘,90∘\]\\theta\\in\[0^{\\circ},90^{\\circ}\]), segmentation holds within the training support (47.9447.94 at 90∘90^{\\circ} for bounded DINOv3-L vs. 25.4825.48 for yaw-only) but drops under out-of-support 180∘180^{\\circ} camera inversion (36.1936.19 mIoU; Table [77](https://arxiv.org/html/2612.22573#A9.T77 "Table 77 ‣ I.4. Predictor, Teacher, Rotation, Perspective, and Distortion Controls ‣ Appendix I Further Adaptation, Restoration, and Control Studies ‣ 360°-JEPA: Latent Prediction Is All You Need")). Simply widening student rotation sampling to \[0∘,180∘\]\[0^{\\circ},180^{\\circ}\] or uniform SO⁡(3)\\mathrm{SO}(3) Haar eliminates this inversion cliff entirely: on DINOv3-L, uniform SO⁡(3)\\mathrm{SO}(3) Haar cross-rotation achieves 52.6852.68 upright, 51.8051.80 at 90∘90^{\\circ}, 50.7650.76 at full 180∘180^{\\circ} inversion, and 50.9650.96 Haar-averaged mIoU (40.7740.77 for bounded \[0∘,90∘\]\[0^{\\circ},90^{\\circ}\]), confirming that ray-aligned latent prediction scales naturally to the entire SO⁡(3)\\mathrm{SO}(3) group.

#### 5.4.1. Generality Across Visual Encoders

To test whether cross-frame ray prediction transfers beyond a single pretraining paradigm, we apply the identical one-pass continuous cross-frame recipe (85​k85\\mathrm{k} panoramas, 2,6562{,}656 updates) to sixteen released backbones spanning predictive learning (V-JEPA 2.1 ( [Mur-Labadia et al., 2026](https://arxiv.org/html/2612.22573#bib.bib39 "")), I-JEPA ( [Assran et al., 2023](https://arxiv.org/html/2612.22573#bib.bib3 ""))), self-distillation (DINOv3 ( [Siméoni et al., 2025](https://arxiv.org/html/2612.22573#bib.bib44 "")), DINOv2 ( [Oquab et al., 2023](https://arxiv.org/html/2612.22573#bib.bib40 "")), DINO ( [Caron et al., 2021](https://arxiv.org/html/2612.22573#bib.bib11 "")), iBOT ( [Zhou et al., 2021](https://arxiv.org/html/2612.22573#bib.bib61 ""))), masked pixel reconstruction (MAE ( [He et al., 2021](https://arxiv.org/html/2612.22573#bib.bib29 ""))), 3D geometric and segmentation models (Depth Anything 3 ( [Lin et al., 2025a](https://arxiv.org/html/2612.22573#bib.bib36 "")), VGGT-Ω\\Omega( [Wang et al., 2026](https://arxiv.org/html/2612.22573#bib.bib48 "")), SAM 3.1 ( [Carion et al., 2025](https://arxiv.org/html/2612.22573#bib.bib10 ""))), and a convolutional network (ResNeXt-101 ( [Xie et al., 2017](https://arxiv.org/html/2612.22573#bib.bib52 ""))), respecting each host backbone’s native positional and masking interface (interface details and 16×3216\\times 32 spatial-adapter controls in Appendix [G](https://arxiv.org/html/2612.22573#A7 "Appendix G Additional Experimental Results ‣ 360°-JEPA: Latent Prediction Is All You Need")).

Table 10. Cross-architecture generality: paired unadapted ( _Orig._) and adapted ( _+360°-JEPA-C_) frozen downstream scores across sixteen pretrained backbones (one pass on 85k, 2,6562{,}656 updates). Each pair uses the host backbone’s native spatial/positional interface; Δ​R\\Delta R and Δ​δ1\\Delta\\delta\_{1} denote adapted-minus-unadapted gains computed prior to rounding. Positive gains in rotated segmentation (15/1615/16) and depth δ1\\delta\_{1} (13/1613/16) are in bold.

|  | Upright mIoU | Rotated mIoU | Depth δ1\\delta\_{1} (%) | Scene Top-1 | PCK@0.05 | PCK@0.10 |
| --- | --- | --- | --- | --- | --- | --- |
| Backbone | Orig. | Adapt. | Orig. | Adapt. | Δ​R\\Delta R | Orig. | Adapt. | Δ​δ1\\Delta\\delta\_{1} | Orig. | Adapt. | Orig. | Adapt. | Orig. | Adapt. |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| V-JEPA 2.1-B | 39.91 | 43.59 | 25.12 | 39.14 | +14.02 | 65.39 | 71.71 | +6.32 | 83.38 | 85.25 | 44.67 | 43.92 | 76.18 | 75.93 |
| V-JEPA 2.1-L | 43.26 | 47.85 | 28.88 | 46.13 | +17.25 | 69.99 | 76.82 | +6.83 | 86.33 | 88.20 | 48.64 | 47.64 | 76.18 | 77.42 |
| DINOv3-B | 48.06 | 48.77 | 38.85 | 46.60 | +7.76 | 63.96 | 74.05 | +10.09 | 83.91 | 85.25 | 46.90 | 45.41 | 76.18 | 75.19 |
| DINOv3-L | 51.00 | 51.80 | 46.08 | 50.07 | +3.99 | 67.25 | 78.09 | +10.84 | 84.99 | 85.79 | 49.38 | 48.64 | 77.42 | 75.19 |
| DINOv2-B | 43.21 | 43.89 | 31.09 | 42.06 | +10.97 | 64.99 | 68.86 | +3.87 | 88.20 | 86.06 | 49.38 | 44.91 | 76.67 | 74.69 |
| DINOv2-L | 45.71 | 44.77 | 36.31 | 43.84 | +7.53 | 62.52 | 75.75 | +13.23 | 86.86 | 86.06 | 48.14 | 45.16 | 77.92 | 73.70 |
| MAE-B | 30.50 | 30.44 | 18.37 | 24.56 | +6.20 | 53.65 | 57.78 | +4.14 | 80.70 | 63.00 | 36.48 | 39.21 | 65.51 | 70.72 |
| MAE-L | 33.52 | 32.02 | 19.71 | 27.72 | +8.02 | 53.94 | 60.90 | +6.96 | 82.31 | 76.41 | 38.71 | 40.94 | 69.23 | 71.22 |
| DINO-B | 34.29 | 29.80 | 21.72 | 26.17 | +4.46 | 53.81 | 52.70 | −1.11-1.11 | 81.77 | 71.31 | 42.68 | 38.71 | 73.45 | 68.98 |
| iBOT-B | 36.67 | 33.28 | 23.23 | 30.46 | +7.22 | 55.58 | 55.84 | +0.26 | 85.25 | 75.07 | 45.16 | 39.95 | 75.68 | 71.46 |
| I-JEPA-H/14 | 27.96 | 31.33 | 15.08 | 28.31 | +13.23 | 53.60 | 59.71 | +6.10 | 80.70 | 73.46 | 43.92 | 38.96 | 75.93 | 72.46 |
| DA3-Base | 30.40 | 31.33 | 17.46 | 22.08 | +4.62 | 64.96 | 63.84 | −1.12-1.12 | 72.39 | 68.36 | 43.92 | 43.92 | 73.70 | 73.45 |
| DA3-Large 1.1 | 31.73 | 21.40 | 17.55 | 15.96 | −1.58-1.58 | 44.48 | 26.95 | −17.53-17.53 | 78.55 | 47.99 | 40.69 | 33.25 | 72.46 | 63.77 |
| ResNeXt-101 | 24.81 | 26.83 | 17.16 | 23.70 | +6.54 | 46.80 | 47.50 | +0.70 | 83.11 | 82.04 | 39.21 | 42.43 | 71.96 | 73.70 |
| VGGT-Ω\\Omega 416 | 46.07 | 51.29 | 32.73 | 49.74 | +17.00 | 68.58 | 80.01 | +11.43 | 85.25 | 84.18 | 46.15 | 46.40 | 74.94 | 76.67 |
| SAM 3.1 | 49.00 | 49.42 | 38.75 | 48.07 | +9.32 | 66.89 | 74.05 | +7.17 | 85.79 | 87.94 | 46.40 | 46.15 | 77.92 | 75.93 |

Table [10](https://arxiv.org/html/2612.22573#S5.T10 "Table 10 ‣ 5.4.1. Generality Across Visual Encoders ‣ 5.4. 360RepBench Results and Generality ‣ 5. Experiments ‣ 360°-JEPA: Latent Prediction Is All You Need") demonstrates broad cross-paradigm improvements: rotated segmentation improves in 1515 of 1616 backbones—including V-JEPA 2.1-L (+17.25+17.25), VGGT-Ω\\Omega (+17.00+17.00), V-JEPA 2.1-B (+14.02+14.02), I-JEPA-H/14 (+13.23+13.23), DINOv2-B (+10.97+10.97), SAM 3.1 (+9.32+9.32), and convolutional ResNeXt-101 (+6.54+6.54)—while linear depth δ1\\delta\_{1} improves in 1313 of 1616 encoders (by up to +13.23+13.23 on DINOv2-L and +11.43+11.43 on VGGT-Ω\\Omega), upright mIoU improves in 1010 of 1616, and scene Top-1 improves in 55 cases. Combined with the task-distilled host continuations on MTPano-140k (+5.77+5.77 rotated mIoU, +3.80+3.80 depth δ1\\delta\_{1}) and MTPano-408k (+6.09+6.09 rotated mIoU, −0.71∘-0.71^{\\circ} normal error) in Table [8](https://arxiv.org/html/2612.22573#S5.T8 "Table 8 ‣ Unified evaluation across 39 checkpoints on 360RepBench. ‣ 5.4. 360RepBench Results and Generality ‣ 5. Experiments ‣ 360°-JEPA: Latent Prediction Is All You Need"), cross-frame ray prediction acts as a universal omnidirectional upgrade across both planar and panoramic visual encoders.

#### 5.4.2. Transfer Across Panoramic Datasets

Table 11. Cross-dataset frozen SSL transfer across five indoor and outdoor panoramic benchmarks. Held-out Structured3D (1,6971{,}697 panos) and Matterport3D (1,8501{,}850 panos) test buildings are strictly disjoint from the 85k adaptation manifest; SynPASS (690690) and zero-shot DensePASS (100100) evaluate a single SynPASS-trained linear head; Deep360 evaluates monocular driving depth up to 1,000​m1{,}000\\,\\mathrm{m} (600600 test panos). Bottom group reports ten-pass drift-stabilized continuation (LR=2×10−6\\mathrm{LR}=2\\times 10^{-6} or EMA=0.9999\\mathrm{EMA}=0.9999; Table [86](https://arxiv.org/html/2612.22573#A11.T86 "Table 86 ‣ K.3. Street-Scene Retention Across Learning-Rate and Teacher Schedules ‣ Appendix K Continuation from Task-Distilled Panoramic Encoders ‣ 360°-JEPA: Latent Prediction Is All You Need")) preserving outdoor street priors on our indoor-heavy 85k pool. Best scores within each matched-exposure group are in bold.

|  | Structured3D (Indoor) | Matterport3D (Indoor) | Outdoor Street & Driving |
| Frozen SSL encoder | mIoU ↑\\uparrow | δ1\\delta\_{1}↑\\uparrow | RMSE ↓\\downarrow | mIoU ↑\\uparrow | δ1\\delta\_{1}↑\\uparrow | RMSE ↓\\downarrow | SynPASS ↑\\uparrow | DensePASS ↑\\uparrow | Deep360 δ1\\delta\_{1}↑\\uparrow |
| _One-pass 85k SSL adaptation from V-JEPA 2.1-L (2,6562{,}656 updates)_ |
| V-JEPA 2.1-L (unadapted) | 42.07 | 77.79 | 0.4112 | 25.07 | 57.63 | 2.0035 | 32.94 | 31.02 | 21.62 |
| \+ Upright same-frame JEPA-L | 46.08 | 82.88 | 0.3834 | 25.91 | 65.07 | 1.8240 | 34.18 | 33.43 | 25.94 |
| \+ Cross-rotation iBOT (360°-JEPA-P) | 47.81 | 83.97 | 0.3805 | 26.57 | 64.20 | 1.8973 | 34.98 | 34.32 | 25.22 |
| \+ 360°-JEPA-C (ours) | 47.11 | 78.76 | 0.3932 | 26.97 | 64.23 | 1.8868 | 34.96 | 33.84 | 22.58 |
| _One-pass 85k SSL adaptation from DINOv3-L (2,6562{,}656 updates)_ |
| DINOv3-L (unadapted) | 50.14 | 77.09 | 0.4226 | 32.52 | 57.71 | 2.0226 | 36.33 | 38.74 | 9.36 |
| \+ 360°-JEPA-P (ours, 1 pass) | 51.38 | 82.95 | 0.3790 | 32.37 | 64.13 | 1.9695 | 36.11 | 37.65 | 5.93 |
| \+ 360°-JEPA-C (ours, 1 pass) | 50.08 | 82.70 | 0.3813 | 31.55 | 64.04 | 2.0142 | 35.72 | 36.41 | 7.04 |
| _Multi-pass drift-stabilized continuation from DINOv3-L (10 passes on 85k, 26,56026{,}560 updates)_ |
| \+ 360°-JEPA-C (10p, LR=×10−6\\mathrm{LR}\\!=\\!2\\!\\times\\!10^{-6}) | 52.58 | 77.74 | 0.3935 | 33.28 | 63.28 | 1.9635 | 36.57 | 38.12 | 7.51 |
| \+ 360°-JEPA-C (10p, EMA=0.9999\\mathrm{EMA}\\!=\\!0.9999) | 52.56 | 84.19 | 0.3683 | 32.58 | 63.75 | 1.9850 | 36.78 | 37.96 | 5.94 |

Evaluating dataset-specific frozen probes beyond Stanford2D3D (Table [11](https://arxiv.org/html/2612.22573#S5.T11 "Table 11 ‣ 5.4.2. Transfer Across Panoramic Datasets ‣ 5.4. 360RepBench Results and Generality ‣ 5. Experiments ‣ 360°-JEPA: Latent Prediction Is All You Need")) confirms strong generalization across unseen buildings and outdoor domains. On V-JEPA 2.1-L, annotation-free latent prediction improves over initialization across every indoor, street, and driving benchmark (+5.74+5.74 mIoU and +6.18+6.18 depth δ1\\delta\_{1} on Structured3D; +1.90+1.90 mIoU and +6.60+6.60δ1\\delta\_{1} on Matterport3D; +2.04+2.04 / +3.30+3.30 mIoU on SynPASS / DensePASS; and +4.32+4.32δ1\\delta\_{1} on Deep360, lowering driving RMSE from 203.29203.29 to 183.06​m183.06\\,\\mathrm{m} for C and 165.13​m165.13\\,\\mathrm{m} for same-frame JEPA). On DINOv3-L, one pass lifts indoor depth δ1\\delta\_{1} by +5.86+5.86 on Structured3D and +6.42+6.42 on Matterport3D, with 360°-JEPA-P outperforming one-pass 360°-JEPA-C across all ten Structured3D, Matterport3D, SynPASS, and DensePASS metrics (including AbsRel, Table [55](https://arxiv.org/html/2612.22573#A7.T55 "Table 55 ‣ Cross-dataset ordering of 360°-JEPA-P and 360°-JEPA-C. ‣ G.7. Cross-Dataset Transfer ‣ Appendix G Additional Experimental Results ‣ 360°-JEPA: Latent Prediction Is All You Need")), showing that Stanford’s depth ordering between P and C is dataset-dependent. Moreover, controlled ten-pass schedules on our indoor-heavy 85k corpus (LR=2×10−6\\mathrm{LR}=2\\times 10^{-6} or EMA=0.9999\\mathrm{EMA}=0.9999; Appendix [K](https://arxiv.org/html/2612.22573#A11 "Appendix K Continuation from Task-Distilled Panoramic Encoders ‣ 360°-JEPA: Latent Prediction Is All You Need"), Table [86](https://arxiv.org/html/2612.22573#A11.T86 "Table 86 ‣ K.3. Street-Scene Retention Across Learning-Rate and Teacher Schedules ‣ Appendix K Continuation from Task-Distilled Panoramic Encoders ‣ 360°-JEPA: Latent Prediction Is All You Need")) lift Structured3D to 52.5852.58 mIoU and 84.19%84.19\\% depth δ1\\delta\_{1} (0.3683​m0.3683\\,\\mathrm{m} RMSE), Matterport3D to 33.2833.28 mIoU, and SynPASS above unadapted DINOv3-L (36.7836.78 vs. 36.3336.33) while retaining DensePASS (38.1238.12), and continuing from street-aware MTPano-408k at LR=2×10−6\\mathrm{LR}=2\\times 10^{-6} improves both SynPASS (37.09→37.1537.09\\to 37.15) and zero-shot DensePASS (40.07→40.6240.07\\to 40.62, +0.55+0.55).

### 5.5. Scaling Panoramic Latent Prediction

Four plots compare six original and adapted encoders by capacity on upright, rotated and polar mIoU and angular correspondence error.

Figure 16. Scaling panoramic latent prediction across six DINOv3 capacities. Released DINOv3 encoders and their one-pass continuous cross-frame adaptations from 21M to 6.7B parameters on a logarithmic parameter axis. Correspondence uses the spherical area-weighted median angular error.Four plots compare six original and adapted encoders by capacity on upright, rotated and polar mIoU and angular correspondence error.Three panels plot upright mIoU, rotated mIoU, and depth delta-one accuracy against encoder parameter count with saturating power-law fits and held-out 6.7B measurements.

Figure 17. Saturating power-law fits and 6.7​B6.7\\mathrm{B} extrapolation across three DINOv3 downstream tracks.Table 12. Scaling one-pass continuous cross-frame adaptation across six DINOv3 capacities from 21M to 6.7B parameters (85​k85\\mathrm{k} pool, 2,6562{,}656 updates, width-384 predictor).R0R\_{0} denotes unadapted rotated mIoU; ΔC−S\\Delta\_{\\mathrm{C-S}} reports the three-seed paired rotated mIoU gain of Cross-frame over Same-frame adaptation (seeds 42, 43, 44). Best scores are in bold.

|     |     |     |     |     |     |     |     |     |     |     |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
|  |  | Unadapted / Same | Cross-Frame 360°-JEPA-C (Ours) | 3D & Spherical Tracks (Cross-Frame) |
| DINOv3 scale | Params | Orig. R0R\_{0} | Same RR | Upright ↑\\uparrow | Rotated ↑\\uparrow | 3-seed ΔC−S\\Delta\_{\\mathrm{C-S}}↑\\uparrow | Depth δ1\\delta\_{1}↑\\uparrow | Polar ↑\\uparrow | Match (∘) ↓\\downarrow | Room R@1 ↑\\uparrow |
| ViT-S | 21M | 29.30 | 17.98 | 41.35 | 38.26 | +19.62±0.72+19.62\\pm 0.72 | 61.71 | 25.32 | 41.00 | 16.26 |
| ViT-S+ | 29M | 31.91 | 19.03 | 44.08 | 42.62 | +23.30±1.00+23.30\\pm 1.00 | 60.98 | 31.11 | 35.56 | 28.66 |
| ViT-B | 86M | 38.85 | 20.35 | 47.74 | 45.58 | +23.99±1.47+23.99\\pm 1.47 | 74.93 | 39.20 | 38.41 | 41.73 |
| ViT-L | 300M | 46.08 | 49.32 | 51.38 | 49.85 | +0.91±0.44+0.91\\pm 0.44 | 77.89 | 45.73 | 25.75 | 45.66 |
| ViT-H+ | 840M | 48.79 | 51.11 | 52.71 | 52.85 | +1.52±0.19+1.52\\pm 0.19 | 77.73 | 51.07 | 23.58 | 45.53 |
| ViT-7B | 6.7B | 50.42 | 51.93 | 54.98 | 54.49 | +2.98±0.36\\mathbf{+2.98\\pm 0.36} | 82.12 | 51.68 | 9.39 | 51.90 |

##### Empirical growth across encoder capacity.

Complementing breadth across model families, we examine how representation quality scales with encoder capacity within DINOv3 (Fig. [17](https://arxiv.org/html/2612.22573#acmlabel16 "Figure 17 ‣ 5.5. Scaling Panoramic Latent Prediction ‣ 5. Experiments ‣ 360°-JEPA: Latent Prediction Is All You Need") and Table [12](https://arxiv.org/html/2612.22573#S5.T12 "Table 12 ‣ 5.5. Scaling Panoramic Latent Prediction ‣ 5. Experiments ‣ 360°-JEPA: Latent Prediction Is All You Need")). Applying our fixed continuous cross-frame recipe (85​k85\\mathrm{k} panoramas, 2,6562{,}656 updates, width-384 predictor) across six sizes from 21M to 6.7B parameters yields gains in upright segmentation (41.35→54.9841.35\\to 54.98), rotated segmentation (38.26→54.4938.26\\to 54.49), depth δ1\\delta\_{1} (61.71%→82.12%61.71\\%\\to 82.12\\%), and polar retention (25.32→51.6825.32\\to 51.68). Spherical ray-matching median error falls dramatically to 9.39∘9.39^{\\circ} at 6.7​B6.7\\mathrm{B} (7.79∘7.79^{\\circ} after two passes; Appendix [H](https://arxiv.org/html/2612.22573#A8 "Appendix H Encoder Scaling Details ‣ 360°-JEPA: Latent Prediction Is All You Need")), and 90∘90^{\\circ}-tilted cross-camera room retrieval climbs from 16.26%16.26\\% to 51.90%51.90\\%, narrowing the upright-to-rotated semantic gap to just 0.490.49 points.

##### Adaptation gains and paired frame controls across scales.

Comparing each adapted checkpoint to its unadapted initialization confirms consistent adaptation benefits across all six capacities: rotated mIoU increases by +8.96+8.96, +10.71+10.71, +6.73+6.73, +3.77+3.77, +4.06+4.06, and +4.07+4.07 points from 21M to 6.7B, retaining a +3.97+3.97-point mean gain across the three largest models (300M–6.7B). Moreover, paired same- versus cross-frame experiments across seeds 42, 43, and 44 improve rotated mIoU in all 1818 seed-scale pairs (ΔC−S\\Delta\_{\\mathrm{C-S}} in Table [12](https://arxiv.org/html/2612.22573#S5.T12 "Table 12 ‣ 5.5. Scaling Panoramic Latent Prediction ‣ 5. Experiments ‣ 360°-JEPA: Latent Prediction Is All You Need")), growing from +0.91±0.44+0.91\\pm 0.44 at 300M to +1.52±0.19+1.52\\pm 0.19 at 840M and +2.98±0.36+2.98\\pm 0.36 at 6.7B (54.49,54.45,54.4654.49,54.45,54.46 vs. 51.93,51.23,51.3151.93,51.23,51.31).

##### Empirical trend fitting and extrapolation.

To test whether larger-scale performance can be anticipated from smaller models within this family and budget, we fit a saturating power law P⁡(N)=P∞−A​N−αP(N)=P\_{\\infty}-AN^{-\\alpha} (NN in billions of parameters) to the five sub-billion encoders (21​M21\\mathrm{M}–840​M840\\mathrm{M}) by constrained nonlinear least squares, holding out the 6.7​B6.7\\mathrm{B} run:

|     |     |     |     |     |
| --- | --- | --- | --- | --- |
| (9) |  | Pupright​(N)\\displaystyle P\_{\\mathrm{upright}}(N) | =55.318−2.385​N−0.451,\\displaystyle=55.318-2.385\\,N^{-0.451}, |  |
| (10) |  | Protated​(N)\\displaystyle P\_{\\mathrm{rotated}}(N) | =60.071−7.119​N−0.277,\\displaystyle=60.071-7.119\\,N^{-0.277}, |  |
| (11) |  | Pdepth​(N)\\displaystyle P\_{\\mathrm{depth}}(N) | =79.899−1.011​N−0.774.\\displaystyle=79.899-1.011\\,N^{-0.774}. |  |

Extrapolating to 6.7​B6.7\\mathrm{B} predicts 54.3154.31 upright, 55.8755.87 rotated mIoU, and 79.6779.67 depth δ1\\delta\_{1}, within 0.670.67, 1.381.38, and 2.452.45 points of the measurements (Fig. [17](https://arxiv.org/html/2612.22573#acmlabel17 "Figure 17 ‣ 5.5. Scaling Panoramic Latent Prediction ‣ 5. Experiments ‣ 360°-JEPA: Latent Prediction Is All You Need"); Appendix [H](https://arxiv.org/html/2612.22573#A8 "Appendix H Encoder Scaling Details ‣ 360°-JEPA: Latent Prediction Is All You Need")).

## 6\. Discussion

##### Why a single latent prediction objective suffices.

Across our systematic ablations (Appendices [C](https://arxiv.org/html/2612.22573#A3 "Appendix C Design and Adaptation Details ‣ 360°-JEPA: Latent Prediction Is All You Need")– [I](https://arxiv.org/html/2612.22573#A9 "Appendix I Further Adaptation, Restoration, and Control Studies ‣ 360°-JEPA: Latent Prediction Is All You Need")), adding pairwise relational losses, multi-frame teacher ensembles, context-gain residuals, Frozen-Gram anchors, isotropic Gaussian regularizers (SIGReg), or pixel-space RGB reconstruction did not consistently improve upon a single dense ray-aligned latent objective in frozen transfer. Modern pretrained ViTs already encode rich semantic and geometric structure; aligning their latent predictions across spherical coordinate frames suffices to counteract ERP chart distortion and unlock general-purpose omnidirectional transfer at minimal cost. Moreover, this geometric alignment is complementary rather than mutually exclusive with supervised task priors: while adapting plain DINOv3 directly yields the purest spherical equivariance in 1.51.5 GPU-hours without external specialists, applying one unlabeled pass of 360°-JEPA to specialist-distilled panoramic backbones simultaneously heals their polar collapse and calibrates their upright 3D depth and surface normals to new highs.

##### Chart-equivariant transport versus masked completion.

In perspective images or video, predictive learning must infer unobserved regions under inherent uncertainty from unknown depth, camera motion, and disocclusions. On 𝕊2\\mathbb{S}^{2}, camera rotation alters the 2D raster parameterization while preserving exact physical-ray identity across the entire sphere, turning cross-frame prediction at _observed_ rays into a direct supervision signal against projection-induced feature drift (Table [5](https://arxiv.org/html/2612.22573#S5.T5 "Table 5 ‣ Visible-ray transport accounts for most tilt robustness. ‣ 5.3.1. Predicting the Visible versus the Unseen ‣ 5.3. Understanding Predictive Learning on the Sphere ‣ 5. Experiments ‣ 360°-JEPA: Latent Prediction Is All You Need")). Even at 0%0\\% masking—when every patch is visible to the student—switching from same-frame to cross-frame targets lifts three-seed DINOv3-L rotated segmentation from 39.24±2.4439.24\\pm 2.44 to 48.82±0.6348.82\\pm 0.63 mIoU, while 50%50\\% block masking adds complementary global contextual inference to reach 50.04±0.2250.04\\pm 0.22 (Table [58](https://arxiv.org/html/2612.22573#A7.T58 "Table 58 ‣ G.10. Three-Seed Mask-Ratio and Feature-Equivariance Replications ‣ Appendix G Additional Experimental Results ‣ 360°-JEPA: Latent Prediction Is All You Need"); sweep in Table [44](https://arxiv.org/html/2612.22573#A6.T44 "Table 44 ‣ Context mask ratio. ‣ F.3. Mask Ratio and Projection Warp Formulation ‣ Appendix F Additional Main-Experiment Controls ‣ 360°-JEPA: Latent Prediction Is All You Need")). Coordinate transport and masked completion thus serve distinct, synergistic roles on the sphere.

##### Continuous embeddings versus prototype distributions.

Within an identical predictive architecture (Table [3](https://arxiv.org/html/2612.22573#S5.T3 "Table 3 ‣ Target parameterization versus coordinate frame. ‣ 5.3. Understanding Predictive Learning on the Sphere ‣ 5. Experiments ‣ 360°-JEPA: Latent Prediction Is All You Need")), target parameterization governs which scene properties become most linearly accessible downstream: temperature-sharpened prototype distributions cluster features into view-stable semantic modes—leading segmentation and all ten cross-dataset transfer scores—whereas unquantized vector regression preserves smooth metric and directional variation, favoring depth, surface normals, and dense ray correspondence. Crucially, cross-frame ray transport improves orientation stability additively across both target forms, demonstrating that spherical coordinate alignment and latent target parameterization act orthogonally.

##### Full SO⁡(3)\\mathrm{SO}(3) symmetry versus gravity priors.

Varying training orientation support reveals an intrinsic physical trade-off between full rotation-group invariance and horizon-aligned geometric priors (Fig. [5](https://arxiv.org/html/2612.22573#acmlabel5 "Figure 5 ‣ Object categories, tilted depth, and direct encoder equivariance. ‣ 5.3.1. Predicting the Visible versus the Unseen ‣ 5.3. Understanding Predictive Learning on the Sphere ‣ 5. Experiments ‣ 360°-JEPA: Latent Prediction Is All You Need") c; Table [77](https://arxiv.org/html/2612.22573#A9.T77 "Table 77 ‣ I.4. Predictor, Teacher, Rotation, Perspective, and Distortion Controls ‣ Appendix I Further Adaptation, Restoration, and Control Studies ‣ 360°-JEPA: Latent Prediction Is All You Need")). Because monocular metric depth in indoor and street scenes relies heavily on vertical gravity cues (floors below the horizon, ceilings above), enforcing strict 180∘180^{\\circ} upside-down invariance under uniform SO⁡(3)\\mathrm{SO}(3) Haar sampling naturally attenuates linear orientation cues relative to gravity-bounded \[0∘,90∘\]\[0^{\\circ},90^{\\circ}\] tilts while guaranteeing flat accuracy across arbitrary inversions. Practitioners can therefore match rotation support directly to sensor deployment—bounded tilts for gravity-referenced terrestrial platforms, and SO⁡(3)\\mathrm{SO}(3) Haar sampling for unconstrained 6-DoF cameras.

## 7\. Limitations and Future Work

Our formulation exploits the exact, occlusion-free ray bijection induced by 3D camera rotations about a fixed optical center; extending ray-aligned latent prediction to 360∘360^{\\circ} video with camera translation, depth-dependent parallax, and dynamic scene motion is a natural next step. Because 360°-JEPA aligns stride-16 token representations through a lightweight predictor rather than enforcing algebraic group equivariance or pixel-level reconstruction, sub-patch high-frequency restoration still benefits from pixel skip connections or multi-scale decoders. Finally, multi-pass continuation on indoor-heavy corpora requires conservative update schedules to prevent outdoor domain drift, and full SO⁡(3)\\mathrm{SO}(3) invariance trades a modest gravity-aligned depth prior—motivating broader indoor–outdoor omnidirectional corpora and orientation-conditioned readouts.

## 8\. Conclusion

We have shown that ray-aligned latent prediction alone suffices to adapt plain pretrained visual encoders into rotation-resilient, general-purpose 360∘360^{\\circ} representations in 1.51.5 GPU-hours with zero additional deployment cost. Controlled factorials across continuous and probabilistic targets reveal that cross-frame prediction at _already visible_ rays is the primary driver of tilt robustness, preserving bare-encoder equivariance even under extreme polar warp-Jacobian anisotropy and extending seamlessly to full SO⁡(3)\\mathrm{SO}(3) invariance under Haar rotation sampling. Evaluated across 360RepBench and PanoEnhance-10K, these gains transfer across 1515 of 1616 pretrained backbones, upgrade task-distilled panoramic encoders on both spherical equivariance and upright 3D geometry, and scale predictably across DINOv3 capacities up to 6.7​B6.7\\mathrm{B} parameters—nearly closing the gap between upright and rotated omnidirectional perception.

## References

- Armeni et al. (2017)
  Iro Armeni, Sasha Sax,
  Amir R. Zamir, and Silvio Savarese.
  2017.

  Joint 2D-3D-Semantic Data for Indoor Scene
  Understanding.

  arXiv:1702.01105.

  [https://arxiv.org/abs/1702.01105](https://arxiv.org/abs/1702.01105 "")
- Assran et al. (2023)
  Mahmoud Assran, Quentin
  Duval, Ishan Misra, Piotr Bojanowski,
  Pascal Vincent, Michael Rabbat,
  Yann LeCun, and Nicolas Ballas.
  2023.

  Self-Supervised Learning from Images with a
  Joint-Embedding Predictive Architecture.

  arXiv:2301.08243.

  [https://arxiv.org/abs/2301.08243](https://arxiv.org/abs/2301.08243 "")
- Baevski et al. (2022)
  Alexei Baevski, Wei-Ning
  Hsu, Qiantong Xu, Arun Babu,
  Jiatao Gu, and Michael Auli.
  2022.

  data2vec: A General Framework for Self-supervised
  Learning in Speech, Vision and Language. In
  _Proceedings of the 39th International Conference on_
  _Machine Learning_ _(Proceedings of Machine Learning_
  _Research, Vol. 162)_. PMLR,
  1298–1312.

  [https://proceedings.mlr.press/v162/baevski22a.html](https://proceedings.mlr.press/v162/baevski22a.html "")
- Balestriero and LeCun (2025)
  Randall Balestriero and
  Yann LeCun. 2025.

  LeJEPA: Provable and Scalable Self-Supervised
  Learning Without the Heuristics.

  arXiv:2511.08544.

  [https://arxiv.org/abs/2511.08544](https://arxiv.org/abs/2511.08544 "")
- Bardes et al. (2024)
  Adrien Bardes, Quentin
  Garrido, Jean Ponce, Xinlei Chen,
  Michael Rabbat, Yann LeCun,
  Mahmoud Assran, and Nicolas Ballas.
  2024.

  Revisiting Feature Prediction for Learning Visual
  Representations from Video.

  arXiv:2404.08471.

  [https://arxiv.org/abs/2404.08471](https://arxiv.org/abs/2404.08471 "")
- Bolya et al. (2025)
  Daniel Bolya, Po-Yao
  Huang, Peize Sun, Jang Hyun Cho,
  Andrea Madotto, Chen Wei,
  Tengyu Ma, Jiale Zhi,
  Jathushan Rajasegaran, Hanoona Rasheed,
  Junke Wang, Marco Monteiro,
  Hu Xu, Shiyu Dong,
  Nikhila Ravi, Daniel Li,
  Piotr Dollár, and Christoph
  Feichtenhofer. 2025.

  Perception Encoder: The best visual embeddings are
  not at the output of the network.

  arXiv:2504.13181.

  [https://arxiv.org/abs/2504.13181](https://arxiv.org/abs/2504.13181 "")
- Bozic et al. (2026)
  Vukasin Bozic, Isidora
  Slavkovic, Dominik Narnhofer, Nando
  Metzger, Denis Rozumny, Konrad
  Schindler, and Nikolai Kalischek.
  2026.

  Unified Panoramic Geometry Estimation via Multi-View
  Foundation Models.

  arXiv:2605.26368.

  [https://arxiv.org/abs/2605.26368](https://arxiv.org/abs/2605.26368 "")
- Cao et al. (2025)
  Zidong Cao, Jinjing Zhu,
  Weiming Zhang, Hao Ai,
  Haotian Bai, Hengshuang Zhao, and
  Lin Wang. 2025.

  PanDA: Towards Panoramic Depth Anything with
  Unlabeled Panoramas and Mobius Spatial Augmentation. In
  _Proceedings of the IEEE/CVF Conference on Computer_
  _Vision and Pattern Recognition (CVPR)_. 982–992.

  [https://openaccess.thecvf.com/content/CVPR2025/html/Cao\_PanDA\_Towards\_Panoramic\_Depth\_Anything\_with\_Unlabeled\_Panoramas\_and\_Mobius\_CVPR\_2025\_paper.html](https://openaccess.thecvf.com/content/CVPR2025/html/Cao_PanDA_Towards_Panoramic_Depth_Anything_with_Unlabeled_Panoramas_and_Mobius_CVPR_2025_paper.html "")
- Carion et al. (2025)
  Nicolas Carion, Laura
  Gustafson, Yuan-Ting Hu, Shoubhik
  Debnath, Ronghang Hu, Didac Suris,
  Chaitanya Ryali, Kalyan Vasudev Alwala,
  Haitham Khedr, Andrew Huang,
  Jie Lei, Tengyu Ma,
  Baishan Guo, Arpit Kalla,
  Markus Marks, Joseph Greer,
  Meng Wang, Peize Sun,
  Roman Rädle, Triantafyllos Afouras,
  Effrosyni Mavroudi, Katherine Xu,
  Tsung-Han Wu, Yu Zhou,
  Liliane Momeni, Rishi Hazra,
  Shuangrui Ding, Sagar Vaze,
  Francois Porcher, Feng Li,
  Siyuan Li, Aishwarya Kamath,
  Ho Kei Cheng, Piotr Dollár,
  Nikhila Ravi, Kate Saenko,
  Pengchuan Zhang, and Christoph
  Feichtenhofer. 2025.

  SAM 3: Segment Anything with Concepts.

  arXiv:2511.16719.

  [https://arxiv.org/abs/2511.16719](https://arxiv.org/abs/2511.16719 "")
- Caron et al. (2021)
  Mathilde Caron, Hugo
  Touvron, Ishan Misra, Hervé Jégou,
  Julien Mairal, Piotr Bojanowski, and
  Armand Joulin. 2021.

  Emerging Properties in Self-Supervised Vision
  Transformers.

  arXiv:2104.14294.

  [https://arxiv.org/abs/2104.14294](https://arxiv.org/abs/2104.14294 "")
- Chamseddine et al. (2026)
  Mahdi Chamseddine, Didier
  Stricker, and Jason Raphael Rambach.
  2026.

  PanoSAMic: Panoramic Image Segmentation from SAM
  Feature Encoding and Dual View Fusion.

  arXiv:2601.07447.

  [https://arxiv.org/abs/2601.07447](https://arxiv.org/abs/2601.07447 "")
- Chang et al. (2017)
  Angel Chang, Angela Dai,
  Thomas Funkhouser, Maciej Halber,
  Matthias Nießner, Manolis Savva,
  Shuran Song, Andy Zeng, and
  Yinda Zhang. 2017.

  Matterport3D: Learning from RGB-D Data in Indoor
  Environments.

  arXiv:1709.06158.

  [https://arxiv.org/abs/1709.06158](https://arxiv.org/abs/1709.06158 "")
- Chen et al. (2025)
  Delong Chen, Mustafa
  Shukor, Theo Moutakanni, Willy Chung,
  Jade Yu, Tejaswi Kasarla,
  Allen Bolourchi, Yann LeCun, and
  Pascale Fung. 2025.

  VL-JEPA: Joint Embedding Predictive Architecture
  for Vision-language.

  arXiv:2512.10942v1.

  [https://arxiv.org/abs/2512.10942v1](https://arxiv.org/abs/2512.10942v1 "")
- Chen et al. (2020)
  Ting Chen, Simon
  Kornblith, Mohammad Norouzi, and
  Geoffrey Hinton. 2020.

  A Simple Framework for Contrastive Learning of
  Visual Representations. In _Proceedings of the_
  _37th International Conference on Machine Learning_ _(Proceedings of Machine Learning Research,_
  _Vol. 119)_. PMLR,
  1597–1607.

  [https://proceedings.mlr.press/v119/chen20j.html](https://proceedings.mlr.press/v119/chen20j.html "")
- Chen and He (2021)
  Xinlei Chen and Kaiming
  He. 2021.

  Exploring Simple Siamese Representation
  Learning. In _Proceedings of the IEEE/CVF_
  _Conference on Computer Vision and Pattern Recognition (CVPR)_.
  15750–15758.

  [https://openaccess.thecvf.com/content/CVPR2021/html/Chen\_Exploring\_Simple\_Siamese\_Representation\_Learning\_CVPR\_2021\_paper.html](https://openaccess.thecvf.com/content/CVPR2021/html/Chen_Exploring_Simple_Siamese_Representation_Learning_CVPR_2021_paper.html "")
- Cohen and Welling (2016)
  Taco Cohen and Max
  Welling. 2016.

  Group Equivariant Convolutional Networks. In
  _Proceedings of The 33rd International Conference on_
  _Machine Learning_ _(Proceedings of Machine Learning_
  _Research, Vol. 48)_. PMLR,
  New York, New York, USA, 2990–2999.

  [https://proceedings.mlr.press/v48/cohenc16.html](https://proceedings.mlr.press/v48/cohenc16.html "")
- Cohen et al. (2018)
  Taco S. Cohen, Mario
  Geiger, Jonas Koehler, and Max
  Welling. 2018.

  Spherical CNNs.

  arXiv:1801.10130.

  [https://arxiv.org/abs/1801.10130](https://arxiv.org/abs/1801.10130 "")
- Coors et al. (2018)
  Benjamin Coors,
  Alexandru Paul Condurache, and Andreas
  Geiger. 2018.

  SphereNet: Learning Spherical Representations for
  Detection and Classification in Omnidirectional Images. In
  _Proceedings of the European Conference on Computer_
  _Vision (ECCV)_.

  [https://openaccess.thecvf.com/content\_ECCV\_2018/html/Benjamin\_Coors\_SphereNet\_Learning\_Spherical\_ECCV\_2018\_paper.html](https://openaccess.thecvf.com/content_ECCV_2018/html/Benjamin_Coors_SphereNet_Learning_Spherical_ECCV_2018_paper.html "")
- Dosovitskiy et al. (2020)
  Alexey Dosovitskiy, Lucas
  Beyer, Alexander Kolesnikov, Dirk
  Weissenborn, Xiaohua Zhai, Thomas
  Unterthiner, Mostafa Dehghani, Matthias
  Minderer, Georg Heigold, Sylvain Gelly,
  Jakob Uszkoreit, and Neil Houlsby.
  2020.

  An Image is Worth 16x16 Words: Transformers for
  Image Recognition at Scale.

  arXiv:2010.11929.

  [https://arxiv.org/abs/2010.11929](https://arxiv.org/abs/2010.11929 "")
- Eder et al. (2020)
  Marc Eder, Mykhailo
  Shvets, John Lim, and Jan-Michael
  Frahm. 2020.

  Tangent Images for Mitigating Spherical
  Distortion. In _Proceedings of the IEEE/CVF_
  _Conference on Computer Vision and Pattern Recognition (CVPR)_.

  [https://openaccess.thecvf.com/content\_CVPR\_2020/html/Eder\_Tangent\_Images\_for\_Mitigating\_Spherical\_Distortion\_CVPR\_2020\_paper.html](https://openaccess.thecvf.com/content_CVPR_2020/html/Eder_Tangent_Images_for_Mitigating_Spherical_Distortion_CVPR_2020_paper.html "")
- El-Nouby et al. (2024)
  Alaaeldin El-Nouby, Michal
  Klein, Shuangfei Zhai, Miguel Ángel
  Bautista, Vaishaal Shankar, Alexander T.
  Toshev, Joshua M. Susskind, and Armand
  Joulin. 2024.

  Scalable Pre-training of Large Autoregressive
  Image Models. In _Proceedings of the 41st_
  _International Conference on Machine Learning_ _(Proceedings of Machine Learning Research,_
  _Vol. 235)_. PMLR.

  [https://arxiv.org/abs/2401.08541](https://arxiv.org/abs/2401.08541 "")
- Esteves et al. (2018)
  Carlos Esteves, Christine
  Allen-Blanchette, Ameesh Makadia, and
  Kostas Daniilidis. 2018.

  Learning SO(3) Equivariant Representations with
  Spherical CNNs. In _Proceedings of the European_
  _Conference on Computer Vision (ECCV)_.

  [https://openaccess.thecvf.com/content\_ECCV\_2018/html/Carlos\_Esteves\_Learning\_SO3\_Equivariant\_ECCV\_2018\_paper.html](https://openaccess.thecvf.com/content_ECCV_2018/html/Carlos_Esteves_Learning_SO3_Equivariant_ECCV_2018_paper.html "")
- Fan et al. (2025)
  David Fan, Shengbang
  Tong, Jiachen Zhu, Koustuv Sinha,
  Zhuang Liu, Xinlei Chen,
  Michael Rabbat, Nicolas Ballas,
  Yann LeCun, Amir Bar, and
  Saining Xie. 2025.

  Scaling Language-Free Visual Representation
  Learning.

  arXiv:2504.01017.

  [https://arxiv.org/abs/2504.01017](https://arxiv.org/abs/2504.01017 "")
- Fini et al. (2025)
  Enrico Fini, Mustafa
  Shukor, Xiujun Li, Philipp Dufter,
  Michal Klein, David Haldimann,
  Sai Aitharaju, Victor Guilherme Turrisi da
  Costa, Louis Béthune, Zhe Gan,
  Alexander T. Toshev, Marcin Eichner,
  Moin Nabi, Yinfei Yang,
  Joshua M. Susskind, and Alaaeldin
  El-Nouby. 2025.

  Multimodal Autoregressive Pre-training of Large
  Vision Encoders. In _Proceedings of the IEEE/CVF_
  _Conference on Computer Vision and Pattern Recognition (CVPR)_.

  [https://arxiv.org/abs/2411.14402](https://arxiv.org/abs/2411.14402 "")
- Garrido et al. (2023)
  Quentin Garrido, Laurent
  Najman, and Yann Lecun.
  2023.

  Self-supervised learning of Split Invariant
  Equivariant representations.

  arXiv:2302.10283.

  [https://arxiv.org/abs/2302.10283](https://arxiv.org/abs/2302.10283 "")
- Ghaemi et al. (2025)
  Hafez Ghaemi, Eilif
  Muller, and Shahab Bakhtiari.
  2025.

  seq-JEPA: Autoregressive Predictive Learning of
  Invariant-Equivariant World Models.

  arXiv:2505.03176.

  [https://arxiv.org/abs/2505.03176](https://arxiv.org/abs/2505.03176 "")
- Guo et al. (2026)
  Yijing Guo, Mengjun Chao,
  Luo Wang, Tianyang Zhao,
  Haizhao Dai, Yingliang Zhang,
  Jingyi Yu, and Yujiao Shi.
  2026.

  PanoVGGT: Feed-Forward 3D Reconstruction from
  Panoramic Imagery. In _Proceedings of the IEEE/CVF_
  _Conference on Computer Vision and Pattern Recognition (CVPR)_.
  36444–36453.

  [https://openaccess.thecvf.com/content/CVPR2026/html/Guo\_PanoVGGT\_Feed-Forward\_3D\_Reconstruction\_from\_Panoramic\_Imagery\_CVPR\_2026\_paper.html](https://openaccess.thecvf.com/content/CVPR2026/html/Guo_PanoVGGT_Feed-Forward_3D_Reconstruction_from_Panoramic_Imagery_CVPR_2026_paper.html "")
- He et al. (2021)
  Kaiming He, Xinlei Chen,
  Saining Xie, Yanghao Li,
  Piotr Dollár, and Ross Girshick.
  2021.

  Masked Autoencoders Are Scalable Vision Learners.

  arXiv:2111.06377.

  [https://arxiv.org/abs/2111.06377](https://arxiv.org/abs/2111.06377 "")
- He et al. (2020)
  Kaiming He, Haoqi Fan,
  Yuxin Wu, Saining Xie, and
  Ross Girshick. 2020.

  Momentum Contrast for Unsupervised Visual
  Representation Learning. In _Proceedings of the_
  _IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)_.

  [https://openaccess.thecvf.com/content\_CVPR\_2020/html/He\_Momentum\_Contrast\_for\_Unsupervised\_Visual\_Representation\_Learning\_CVPR\_2020\_paper.html](https://openaccess.thecvf.com/content_CVPR_2020/html/He_Momentum_Contrast_for_Unsupervised_Visual_Representation_Learning_CVPR_2020_paper.html "")
- He et al. (2025)
  Xiangteng He, Shunsuke
  Sakai, Shivam Chandhok, Sara Beery,
  Kun Yuan, Nicolas Padoy,
  Tatsuhito Hasegawa, and Leonid Sigal.
  2025.

  DSeq-JEPA: Discriminative Sequential Joint-Embedding
  Predictive Architecture.

  arXiv:2511.17354.

  [https://arxiv.org/abs/2511.17354](https://arxiv.org/abs/2511.17354 "")
- Kuhn et al. (2026)
  Lukas Kuhn, Giuseppe
  Serra, Randall Balestriero, and Florian
  Buettner. 2026.

  LeVLJEPA: End-to-End Vision-Language Pretraining
  Without Negatives.

  arXiv:2607.00784.

  [https://arxiv.org/abs/2607.00784](https://arxiv.org/abs/2607.00784 "")
- LeCun (2022)
  Yann LeCun.
  2022.

  A Path Towards Autonomous Machine Intelligence.

  [https://openreview.net/pdf?id=BZ5a1r-kVsf](https://openreview.net/pdf?id=BZ5a1r-kVsf "")Version 0.9.2.

- Li et al. (2022a)
  Yuyan Li, Yuliang Guo,
  Zhixin Yan, Xinyu Huang,
  Ye Duan, and Liu Ren.
  2022a.

  OmniFusion: 360 Monocular Depth Estimation via
  Geometry-Aware Fusion. In _Proceedings of the_
  _IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)_.
  2801–2810.

  [https://openaccess.thecvf.com/content/CVPR2022/html/Li\_OmniFusion\_360\_Monocular\_Depth\_Estimation\_via\_Geometry-Aware\_Fusion\_CVPR\_2022\_paper.html](https://openaccess.thecvf.com/content/CVPR2022/html/Li_OmniFusion_360_Monocular_Depth_Estimation_via_Geometry-Aware_Fusion_CVPR_2022_paper.html "")
- Li et al. (2022b)
  Yanghao Li, Hanzi Mao,
  Ross Girshick, and Kaiming He.
  2022b.

  Exploring Plain Vision Transformer Backbones for
  Object Detection.

  arXiv:2203.16527.

  [https://arxiv.org/abs/2203.16527](https://arxiv.org/abs/2203.16527 "")
- Lin et al. (2025a)
  Haotong Lin, Sili Chen,
  Jun Hao Liew, Donny Y. Chen,
  Zhenyu Li, Guang Shi,
  Jiashi Feng, and Bingyi Kang.
  2025a.

  Depth Anything 3: Recovering the Visual Space from
  Any Views.

  arXiv:2511.10647.

  [https://arxiv.org/abs/2511.10647](https://arxiv.org/abs/2511.10647 "")
- Lin et al. (2025b)
  Xin Lin, Meixi Song,
  Dizhe Zhang, Wenxuan Lu,
  Haodong Li, Bo Du,
  Ming-Hsuan Yang, Truong Nguyen, and
  Lu Qi. 2025b.

  Depth Any Panoramas: A Foundation Model for
  Panoramic Depth Estimation.

  arXiv:2512.16913.

  [https://arxiv.org/abs/2512.16913](https://arxiv.org/abs/2512.16913 "")
- Liu et al. (2026)
  Yanqing Liu, Letian
  Zhang, Chengzhi Liu, Zijun Wang,
  Jieru Mei, Hongliang Fei,
  Yuyin Zhou, and Cihang Xie.
  2026.

  ALPS: Visual State Encoders for World Models.

  arXiv:2610.30120.

  [https://arxiv.org/abs/2610.30120](https://arxiv.org/abs/2610.30120 "")
- Mur-Labadia et al. (2026)
  Lorenzo Mur-Labadia,
  Matthew Muckley, Amir Bar,
  Mido Assran, Koustuv Sinha,
  Mike Rabbat, Yann LeCun,
  Nicolas Ballas, and Adrien Bardes.
  2026.

  V-JEPA 2.1: Unlocking Dense Features in Video
  Self-Supervised Learning.

  arXiv:2603.14482.

  [https://arxiv.org/abs/2603.14482](https://arxiv.org/abs/2603.14482 "")
- Oquab et al. (2023)
  Maxime Oquab, Timothée
  Darcet, Théo Moutakanni, Huy Vo,
  Marc Szafraniec, Vasil Khalidov,
  Pierre Fernandez, Daniel Haziza,
  Francisco Massa, Alaaeldin El-Nouby,
  Mahmoud Assran, Nicolas Ballas,
  Wojciech Galuba, Russell Howes,
  Po-Yao Huang, Shang-Wen Li,
  Ishan Misra, Michael Rabbat,
  Vasu Sharma, Gabriel Synnaeve,
  Hu Xu, Hervé Jegou,
  Julien Mairal, Patrick Labatut,
  Armand Joulin, and Piotr Bojanowski.
  2023.

  DINOv2: Learning Robust Visual Features without
  Supervision.

  arXiv:2304.07193.

  [https://arxiv.org/abs/2304.07193](https://arxiv.org/abs/2304.07193 "")
- Ou et al. (2026)
  Jing Ou, Zidong Cao,
  Yinrui Ren, Zhuoxiao Li,
  Jinjing Zhu, Tongyan Hua,
  Shuai Zhang, Hui Xiong, and
  Wufan Zhao. 2026.

  Holo360D: A Large-Scale Real-World Dataset with
  Continuous Trajectories for Advancing Panoramic 3D Reconstruction and
  Beyond.

  arXiv:2604.22482.

  [https://arxiv.org/abs/2604.22482](https://arxiv.org/abs/2604.22482 "")
- Ranzinger et al. (2026)
  Mike Ranzinger, Greg
  Heinrich, Collin McCarthy, Jan Kautz,
  Andrew Tao, Bryan Catanzaro, and
  Pavlo Molchanov. 2026.

  C-RADIOv4 (Tech Report).

  arXiv:2601.17237.

  [https://arxiv.org/abs/2601.17237](https://arxiv.org/abs/2601.17237 "")
- Rey-Area et al. (2022)
  Manuel Rey-Area, Mingze
  Yuan, and Christian Richardt.
  2022.

  360MonoDepth: High-Resolution 360∘360^{\\circ}
  Monocular Depth Estimation. In _Proceedings of the_
  _IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)_.
  3762–3772.

  [https://openaccess.thecvf.com/content/CVPR2022/html/Rey-Area\_360MonoDepth\_High-Resolution\_360deg\_Monocular\_Depth\_Estimation\_CVPR\_2022\_paper.html](https://openaccess.thecvf.com/content/CVPR2022/html/Rey-Area_360MonoDepth_High-Resolution_360deg_Monocular_Depth_Estimation_CVPR_2022_paper.html "")
- Siméoni et al. (2025)
  Oriane Siméoni, Huy V.
  Vo, Maximilian Seitzer, Federico
  Baldassarre, Maxime Oquab, Cijo Jose,
  Vasil Khalidov, Marc Szafraniec,
  Seungeun Yi, Michaël Ramamonjisoa,
  Francisco Massa, Daniel Haziza,
  Luca Wehrstedt, Jianyuan Wang,
  Timothée Darcet, Théo Moutakanni,
  Leonel Sentana, Claire Roberts,
  Andrea Vedaldi, Jamie Tolan,
  John Brandt, Camille Couprie,
  Julien Mairal, Hervé Jégou,
  Patrick Labatut, and Piotr Bojanowski.
  2025.

  DINOv3.

  arXiv:2508.10104.

  [https://arxiv.org/abs/2508.10104](https://arxiv.org/abs/2508.10104 "")
- Sun et al. (2021)
  Cheng Sun, Min Sun, and
  Hwann-Tzong Chen. 2021.

  HoHoNet: 360 Indoor Holistic Understanding With
  Latent Horizontal Features. In _Proceedings of the_
  _IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)_.
  2573–2582.

  [https://openaccess.thecvf.com/content/CVPR2021/html/Sun\_HoHoNet\_360\_Indoor\_Holistic\_Understanding\_With\_Latent\_Horizontal\_Features\_CVPR\_2021\_paper.html](https://openaccess.thecvf.com/content/CVPR2021/html/Sun_HoHoNet_360_Indoor_Holistic_Understanding_With_Latent_Horizontal_Features_CVPR_2021_paper.html "")
- Tschannen et al. (2025)
  Michael Tschannen, Alexey
  Gritsenko, Xiao Wang, Muhammad Ferjad
  Naeem, Ibrahim Alabdulmohsin, Nikhil
  Parthasarathy, Talfan Evans, Lucas
  Beyer, Ye Xia, Basil Mustafa,
  Olivier Hénaff, Jeremiah Harmsen,
  Andreas Steiner, and Xiaohua Zhai.
  2025.

  SigLIP 2: Multilingual Vision-Language Encoders with
  Improved Semantic Understanding, Localization, and Dense Features.

  arXiv:2502.14786.

  [https://arxiv.org/abs/2502.14786](https://arxiv.org/abs/2502.14786 "")
- Wang et al. (2020)
  Fu-En Wang, Yu-Hsuan Yeh,
  Min Sun, Wei-Chen Chiu, and
  Yi-Hsuan Tsai. 2020.

  BiFuse: Monocular 360 Depth Estimation via
  Bi-Projection Fusion. In _Proceedings of the_
  _IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)_.

  [https://openaccess.thecvf.com/content\_CVPR\_2020/html/Wang\_BiFuse\_Monocular\_360\_Depth\_Estimation\_via\_Bi-Projection\_Fusion\_CVPR\_2020\_paper.html](https://openaccess.thecvf.com/content_CVPR_2020/html/Wang_BiFuse_Monocular_360_Depth_Estimation_via_Bi-Projection_Fusion_CVPR_2020_paper.html "")
- Wang et al. (2026)
  Jianyuan Wang, Minghao
  Chen, Shangzhan Zhang, Nikita Karaev,
  Johannes Schönberger, Patrick
  Labatut, Piotr Bojanowski, David
  Novotny, Andrea Vedaldi, and Christian
  Rupprecht. 2026.

  VGGT-Ω\\Omega.

  arXiv:2605.15195.

  [https://arxiv.org/abs/2605.15195](https://arxiv.org/abs/2605.15195 "")
- Wang et al. (2021)
  Xinlong Wang, Rufeng
  Zhang, Chunhua Shen, Tao Kong, and
  Lei Li. 2021.

  Dense Contrastive Learning for Self-Supervised
  Visual Pre-Training. In _Proceedings of the_
  _IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)_.
  3024–3033.

  [https://openaccess.thecvf.com/content/CVPR2021/html/Wang\_Dense\_Contrastive\_Learning\_for\_Self-Supervised\_Visual\_Pre-Training\_CVPR\_2021\_paper.html](https://openaccess.thecvf.com/content/CVPR2021/html/Wang_Dense_Contrastive_Learning_for_Self-Supervised_Visual_Pre-Training_CVPR_2021_paper.html "")
- Xiao et al. (2012)
  Jianxiong Xiao, Krista A.
  Ehinger, Aude Oliva, and Antonio
  Torralba. 2012.

  Recognizing Scene Viewpoint using Panoramic Place
  Representation. In _IEEE Conference on Computer_
  _Vision and Pattern Recognition_.

  [https://3dvision.princeton.edu/projects/2012/SUN360/](https://3dvision.princeton.edu/projects/2012/SUN360/ "")
- Xiao et al. (2026)
  Mingqing Xiao, Yansen
  Wang, Dongqi Han, Caihua Shan, and
  Dongsheng Li. 2026.

  Kuramoto Oscillatory Phase Encoding: Neuro-inspired
  Synchronization for Improved Learning Efficiency.

  arXiv:2604.07904.

  [https://arxiv.org/abs/2604.07904](https://arxiv.org/abs/2604.07904 "")
- Xie et al. (2017)
  Saining Xie, Ross
  Girshick, Piotr Dollár, Zhuowen Tu,
  and Kaiming He. 2017.

  Aggregated Residual Transformations for Deep
  Neural Networks. In _Proceedings of the IEEE/CVF_
  _Conference on Computer Vision and Pattern Recognition (CVPR)_.
  1492–1500.

  [https://arxiv.org/abs/1611.05431](https://arxiv.org/abs/1611.05431 "")
- Xie et al. (2021)
  Zhenda Xie, Yutong Lin,
  Zheng Zhang, Yue Cao,
  Stephen Lin, and Han Hu.
  2021.

  Propagate Yourself: Exploring Pixel-Level
  Consistency for Unsupervised Visual Representation Learning. In
  _Proceedings of the IEEE/CVF Conference on Computer_
  _Vision and Pattern Recognition (CVPR)_. 16684–16693.

  [https://openaccess.thecvf.com/content/CVPR2021/html/Xie\_Propagate\_Yourself\_Exploring\_Pixel-Level\_Consistency\_for\_Unsupervised\_Visual\_Representation\_Learning\_CVPR\_2021\_paper.html](https://openaccess.thecvf.com/content/CVPR2021/html/Xie_Propagate_Yourself_Exploring_Pixel-Level_Consistency_for_Unsupervised_Visual_Representation_Learning_CVPR_2021_paper.html "")
- Xu et al. (2025)
  Sihan Xu, Ziqiao Ma,
  Wenhao Chai, Xuweiyi Chen,
  Weiyang Jin, Joyce Chai,
  Saining Xie, and Stella X. Yu.
  2025.

  Next-Embedding Prediction Makes Strong Vision
  Learners.

  arXiv:2512.16922.

  [https://arxiv.org/abs/2512.16922](https://arxiv.org/abs/2512.16922 "")
- Yang et al. (2025)
  Lihe Yang, Shang-Wen Li,
  Yang Li, Xinjie Lei,
  Dong Wang, Abdelrahman Mohamed,
  Hengshuang Zhao, and Hu Xu.
  2025.

  In Pursuit of Pixel Supervision for Visual
  Pre-training.

  arXiv:2512.15715.

  [https://arxiv.org/abs/2512.15715](https://arxiv.org/abs/2512.15715 "")
- Yu et al. (2026)
  Mukai Yu, Mosam Dabhi,
  Liuyue Xie, Sebastian Scherer, and
  László A. Jeni. 2026.

  Unified Spherical Frontend: Learning
  Rotation-Equivariant Representations of Spherical Images from Any Camera.
  In _Proceedings of the IEEE/CVF Conference on_
  _Computer Vision and Pattern Recognition (CVPR)_.
  6106–6115.

  [https://openaccess.thecvf.com/content/CVPR2026/html/Yu\_Unified\_Spherical\_Frontend\_Learning\_Rotation-Equivariant\_Representations\_of\_Spherical\_Images\_from\_CVPR\_2026\_paper.html](https://openaccess.thecvf.com/content/CVPR2026/html/Yu_Unified_Spherical_Frontend_Learning_Rotation-Equivariant_Representations_of_Spherical_Images_from_CVPR_2026_paper.html "")
- Zhang et al. (2026)
  Jingdong Zhang, Xiaohang
  Zhan, Lingzhi Zhang, Yizhou Wang,
  Zhengming Yu, Jionghao Wang,
  Wenping Wang, and Xin Li.
  2026.

  MTPano: Multi-Task Panoramic Scene Understanding via
  Label-Free Integration of Dense Prediction Priors.

  arXiv:2602.05330.

  [https://arxiv.org/abs/2602.05330](https://arxiv.org/abs/2602.05330 "")
- Zhao et al. (2026)
  Theodore Zhengde Zhao, Sid
  Kiblawi, Jianwei Yang, Naoto Usuyama,
  Reuben Tan, Noel C. Codella,
  Tristan Naumann, Hoifung Poon, and
  Mu Wei. 2026.

  Learning Sparse Visual Representations via
  Spatial-Semantic Factorization.

  arXiv:2602.01905.

  [https://arxiv.org/abs/2602.01905](https://arxiv.org/abs/2602.01905 "")
- Zheng et al. (2024)
  Junwei Zheng, Ruiping
  Liu, Yufan Chen, Kunyu Peng,
  Chengzhi Wu, Kailun Yang,
  Jiaming Zhang, and Rainer
  Stiefelhagen. 2024.

  Open Panoramic Segmentation. In
  _Proceedings of the European Conference on Computer_
  _Vision (ECCV)_.

  [https://arxiv.org/abs/2407.02685](https://arxiv.org/abs/2407.02685 "")
- Zheng et al. (2019)
  Jia Zheng, Junfei Zhang,
  Jing Li, Rui Tang,
  Shenghua Gao, and Zihan Zhou.
  2019.

  Structured3D: A Large Photo-realistic Dataset for
  Structured 3D Modeling.

  arXiv:1908.00222.

  [https://arxiv.org/abs/1908.00222](https://arxiv.org/abs/1908.00222 "")
- Zhou et al. (2021)
  Jinghao Zhou, Chen Wei,
  Huiyu Wang, Wei Shen,
  Cihang Xie, Alan Yuille, and
  Tao Kong. 2021.

  iBOT: Image BERT Pre-Training with Online
  Tokenizer.

  arXiv:2111.07832.

  [https://arxiv.org/abs/2111.07832](https://arxiv.org/abs/2111.07832 "")
- Zhou et al. (2026)
  Tianjian Zhou, Yishan Li,
  Jie Jiang, and Yifei Zhang.
  2026.

  Gauge-Equivariant Attention for Rotation-Stable
  360∘360^{\\circ} Scene Understanding.

  arXiv:2609.31755.

  [https://arxiv.org/abs/2609.31755](https://arxiv.org/abs/2609.31755 "")

## Appendix A 360RepBench: Detailed Evaluation Protocols

A benchmark entry identifies the encoder checkpoint, readout version and test split. Training seeds refer to encoder adaptation; readout initialization and sample order use seed 42 unless explicitly varied in a control. We keep the encoder in evaluation mode. Reported seed means use the same set of encoder seeds for each metric. The following protocols define the benchmark; the subsequent mechanism and scaling studies retain their recorded readouts.

Table 13. Overview of the 14 standardized evaluation tracks in 360RepBench. All encoders remain strictly frozen during evaluation. Tracks 5–7 evaluate our 30,000-pair PanoEnhance-10K dataset without RGB pixel skip connections to isolate spatial detail retained inside stride-16 latent grids (RGB-assisted readouts in Appendix [I.2](https://arxiv.org/html/2612.22573#A9.SS2 "I.2. PanoEnhance-10K: A Dataset for Panoramic Image Enhancement ‣ Appendix I Further Adaptation, Restoration, and Control Studies ‣ 360°-JEPA: Latent Prediction Is All You Need")); Tracks 8–9 use longitude-periodic ViTDet Mask R-CNN readouts across the λ=±π\\lambda=\\pm\\pi ERP seam; Tracks 12–14 are parameter-free spherical feature probes.

| Track | Capability domain & task | Dataset & test scale | Input grid & frozen readout protocol | Primary metric(s) |
| _Domain I: Scene Perception (8-epoch AdamW linear probes on frozen final-layer 16×3216\\times 32 spatial tokens)_ |
| 1 | Panoramic semantic segmentation | Stanford2D3D Area 5 (373373 panos) | 256×512256\\times 512 ERP; 1×11\\times 1 linear head (13 classes) | Upright & Rotated mIoU ↑\\uparrow, Drop ↓\\downarrow |
| 2 | Monocular metric depth | Stanford2D3D Area 5 (373373 panos) | 256×512256\\times 512 ERP; 1×11\\times 1 linear L1L\_{1} head (d>0.01​md>0.01\\,\\mathrm{m}) | δ1\\delta\_{1} (%) ↑\\uparrow, RMSE (m) ↓\\downarrow, AbsRel ↓\\downarrow |
| 3 | Panoramic surface normals | Stanford2D3D Area 5 (141.5​M141.5\\mathrm{M} px) | 256×512→512×1024256\\times 512\\to 512\\times 1024 linear 1−cos1-\\cos head | Mean / Med / RMSE (∘) ↓\\downarrow, <11.25∘<\\!11.25^{\\circ}↑\\uparrow |
| 4 | Omnidirectional room recognition | Stanford2D3D Area 5 (373373 panos) | 256×512256\\times 512 ERP; global-pooled linear classifier | Scene Top-1 accuracy (%) ↑\\uparrow |
| _Domain II: Image Restoration on PanoEnhance-10K (8-epoch / 4,0004{,}000-step feature-only coordinate decoder from ViT blocks 6, 12, 18, 24)_ |
| 5 | Panoramic image deraining | PanoEnhance-10K (1,0001{,}000 test pairs) | 256×512→512×1024256\\times 512\\to 512\\times 1024 feature-only solid-angle L1L\_{1} | WS-PSNR (dB) ↑\\uparrow, WS-SSIM ↑\\uparrow |
| 6 | Panoramic image dehazing | PanoEnhance-10K (1,0001{,}000 test pairs) | 256×512→512×1024256\\times 512\\to 512\\times 1024 feature-only solid-angle L1L\_{1} | WS-PSNR (dB) ↑\\uparrow, WS-SSIM ↑\\uparrow |
| 7 | Panoramic camera denoising | PanoEnhance-10K (1,0001{,}000 test pairs) | 256×512→512×1024256\\times 512\\to 512\\times 1024 feature-only solid-angle L1L\_{1} | WS-PSNR (dB) ↑\\uparrow, WS-SSIM ↑\\uparrow |
| _Domain III: Longitude-Periodic Instance Understanding (seam-wrapped detection, segmentation, and human pose)_ |
| 8 | Panoramic object detection | Stanford2D3D Area 5 (10,73310{,}733 inst.) | 768×1536768\\times 1536; 40-ep. periodic ViTDet Mask R-CNN | Circular Box AP, AP50, AP75 ↑\\uparrow |
| 9 | Panoramic instance segmentation | Stanford2D3D Area 5 (10,73310{,}733 inst.) | 768×1536768\\times 1536; 3-tile ROIAlign + folded masks | Periodic Mask AP, AP50, AP75 ↑\\uparrow |
| 10 | Egocentric human pose estimation | OmniEgoPose V5 (403403 visible joints) | 512×1024512\\times 1024; seam-rolled 4×44\\times 4 RoI ridge (α=1\\alpha\\!=\\!1) | PCK@0.10 (%) ↑\\uparrow, PCK@0.05 (%) ↑\\uparrow |
| _Domain IV: Geometry-Aware Spherical Diagnostics (intrinsic ray consistency across SO⁡(3)\\mathrm{SO}(3) orientations on 373373 Area 5 panoramas)_ |
| 11 | Polar semantic retention | Equator-to-pole rays (\|ϕ\|<30∘→>60∘\|\\phi\|\\!<\\!30^{\\circ}\\!\\to\\!>\\!60^{\\circ}) | 256×512256\\times 512 ERP; Track-1 head under ±90∘\\pm 90^{\\circ} pitch/roll | Polar mIoU (%) ↑\\uparrow |
| 12 | Dense directional correspondence | 3,055,6163{,}055{,}616 ray queries (1616 Haar rot.) | 256×512256\\times 512 ERP; parameter-free nearest-cosine match | Solid-angle median error (∘) ↓\\downarrow |
| 13 | Partial-FoV heading recovery | 2,9842{,}984 sector queries (90∘90^{\\circ} visible band) | 256×512256\\times 512 ERP; parameter-free 72-yaw cyclic match | Mean angular heading error (∘) ↓\\downarrow |
| 14 | Tilted cross-camera room retrieval | 369369 multi-camera queries (90∘90^{\\circ} tilt) | 256×512256\\times 512 ERP; parameter-free solid-angle descriptor | Cross-camera Recall@1 (%) ↑\\uparrow |

##### Scene perception (tracks 1–4)

Stanford2D3D supplies 1,000 training panoramas, 40 validation panoramas and all 373 Area 5 test panoramas. The dense probes use ImageNet-normalized 256×512256\\times 512 ERP input and a 16×3216\\times 32 spatial token grid. Prefix and register tokens are discarded. For an image evaluated with a video encoder we use its single-image interface. Native convolutional, multiview and spherical encoders use the spatial adapters described in Appendix [G.1](https://arxiv.org/html/2612.22573#A7.SS1 "G.1. Frozen Image Encoders from Released Models ‣ Appendix G Additional Experimental Results ‣ 360°-JEPA: Latent Prediction Is All You Need") and Sec. [G.8](https://arxiv.org/html/2612.22573#A7.SS8 "G.8. EquiSSL Spatial Features ‣ Appendix G Additional Experimental Results ‣ 360°-JEPA: Latent Prediction Is All You Need"). The first four probes use AdamW at constant learning rate and the final head after eight epochs, with weight decay 0.01.

_Semantic segmentation._ A pointwise linear classifier learns 13 foreground categories by cross-entropy, ignoring label zero. Bilinearly sample the 14-channel score grid at the fixed annotation directions with border padding. Rotating the RGB input uses spherical longitude wrap. Use batches of eight and learning rate 10−310^{-3}. Score the upright view and average the rotated evaluation over the same three banks of ten bounded rotations across encoders. For each orientation, accumulate the confusion matrix across test images before computing class IoU. Report upright and rotated mIoU and their relative drop as one track.

_Metric depth._ On the frozen final-layer spatial features of each 256×512256\\times 512 ERP image, fit a single-channel 1×11\\times 1 convolution by minimizing L1L\_{1} error over valid depth samples (stored target greater than 0.01). Use AdamW with constant learning rate 10−310^{-3}, weight decay 0.01, batch size eight. Evaluate the epoch-eight head on Area 5 and report δ1\\delta\_{1}, RMSE in metres and AbsRel.

_Surface normals._ The three-channel linear head predicts the supplied Stanford normal components. RGB and decoded labels undergo the same pose-derived circular yaw shift in longitude. The reader reverses the green channel, maps RGB codes to \[−1,1\]\[-1,1\], and excludes the all-128 invalid code. The spatial roll relocates samples and leaves their vector components in the stored label convention. Bilinearly upsample predictions to 512×1024512\\times 1024 and minimize mean 1−cos1-\\cos on valid pixels (batch eight, 10−310^{-3}). Report mean and median angular errors, angular RMSE and the fractions within 11.25∘11.25^{\\circ}, 22.5∘22.5^{\\circ} and 30∘30^{\\circ}.

_Room classification._ Average the spatial tokens of each panorama and fit a linear room-type classifier by cross-entropy (batch 16, 10−310^{-3}). The vocabulary is defined on the training split. Top-1 is the fraction of correctly classified test panoramas.

##### Image restoration (tracks 5–7)

Deraining, dehazing and denoising use separate heads and paired targets from the same PanoEnhance-10K sequence-disjoint splits. Each encoder sees the 256×512256\\times 512 degraded panorama. The frozen ViT readout takes blocks 6, 12, 18 and 24; the spherical adapter samples four feature levels onto the common grid. Fit the feature-only coordinate decoder with one 128×128128\\times 128 crop per reference per epoch, solid-angle-weighted RGB L1L\_{1}, AdamW (weight decay 10−410^{-4}), batch 16 and a cosine learning rate from 3×10−43\\times 10^{-4} to 3×10−53\\times 10^{-5}. Evaluate the eighth epoch (4,000 updates) on the 1,000 full 512×1024512\\times 1024 test pairs per task. Report cosine-latitude-weighted WS-PSNR and luminance WS-SSIM alongside PSNR and luminance SSIM. The RGB-assisted residual decoder is reported separately in Table [67](https://arxiv.org/html/2612.22573#A9.T67 "Table 67 ‣ I.2. PanoEnhance-10K: A Dataset for Panoramic Image Enhancement ‣ Appendix I Further Adaptation, Restoration, and Control Studies ‣ 360°-JEPA: Latent Prediction Is All You Need"); its pixel skip changes the information available to the head. Section [I.2](https://arxiv.org/html/2612.22573#A9.SS2 "I.2. PanoEnhance-10K: A Dataset for Panoramic Image Enhancement ‣ Appendix I Further Adaptation, Restoration, and Control Studies ‣ 360°-JEPA: Latent Prediction Is All You Need") describes construction, attribution, spatial separation and duplicate screening.

##### Instance understanding (tracks 8–10)

The Stanford2D3D box and mask tracks (chair, table, sofa, bookcase, board, door and window) share a longitude-periodic ViTDet Mask R-CNN head ( [Li et al., 2022b](https://arxiv.org/html/2612.22573#bib.bib35 "")). They use the fixed training, validation and Area 5 splits above. Resize upright ERP RGB bicubically to 768×1536768\\times 1536 and apply ImageNet normalization; cache frozen BF16 features on a 48×9648\\times 96 grid. The head uses a stride-16 feature map and simple feature pyramid. Native adapters retain each encoder’s own positional and sampling conventions. The head consumes 1,024 channels, with identity at that width or a learned 1×11\\times 1 projection otherwise. COCO initialization covers compatible feature-pyramid, region-proposal and ROI-head parameters. The seven-class classifier, box regressor and mask output layer are initialized anew, as is any channel adapter. The benchmark encoder retains its specified weights.

For each labeled instance on the 256×512256\\times 512 mask grid, we find the longest run of unoccupied columns around the longitude circle. Its complement gives the shortest horizontal interval containing the mask. We retain the vertical mask bounds and store the horizontal interval as a start and width, allowing the right edge to exceed the image width. The region proposal network and ROI heads match boxes and suppress duplicates using circular IoU. For regression, we translate the target by an integer number of image widths to put its center nearest the proposal center. Box and mask ROIAlign sample from three horizontally tiled copies of the feature map. The mask head uses periodic target crops; its predictions are pasted onto a tiled canvas, folded onto the original grid and intersected with the valid-pixel mask. Each panorama passes through the frozen encoder once in its upright orientation. Box scores use the regressed boxes directly.

Train with the sum of RPN and ROI classification, box regression and mask losses for 40 epochs (5,000 updates, 125 per epoch), effective batch eight, AdamW at 10−410^{-4} and weight decay 0.05. Each update averages the losses of eight images processed serially on one GPU. Warm up linearly for 250 updates and reduce the rate to 10−510^{-5} and 10−610^{-6} after steps 3,750 and 4,500. Validate every five epochs and keep the earliest head attaining the highest validation mask AP. Evaluate that same head once for test box and mask AP, AP50 and AP75. COCO-style AP averages ten IoU thresholds from 0.50 through 0.95. Boxes use circular IoU and masks use pixel IoU on the original ERP grid.

Pose uses the OmniEgoPose V5 indoor scene-disjoint 64/16/24 panorama split (16/4/6 scenes). Roll each 512×1024512\\times 1024 image horizontally to move the seam away from the annotated person. RoIAlign the final 32×6432\\times 64 feature grid to 4×44\\times 4 within the ground-truth box. Fit a separate centered ridge regression (α=1\\alpha=1) for each joint’s normalized coordinates. The closed-form fit uses the fixed training set and requires no epoch selection. PCK@0.05 and PCK@0.10 count correct predictions among the same 403 visible test joints, using the box’s longer side to normalize the pixel distance.

##### Spherical understanding (tracks 11–14)

Use the same 373 Area 5 panoramas and 256×512256\\times 512 inputs. Polar retention reuses the track-1 head: pool confusion counts over positive and negative 90∘90^{\\circ} tilts about the two horizontal axes for directions moving from \|ϕ\|<30∘\|\\phi\|<30^{\\circ} to \|ϕ\|>60∘\|\\phi\|>60^{\\circ}. Dense correspondence matches each rotated patch to its nearest upright patch by feature cosine under 16 fixed Haar rotations (seed 731). Report the solid-angle-weighted median geodesic error over 3,055,616 queries. Heading recovery uses eight continuous yaws per image (seed 191). Mask RGB outside a 90∘90^{\\circ} longitude band before encoding and compare the visible tokens against 72 candidate headings using cyclic interpolation; report mean shortest angular error. For room retrieval, area-average normalized tokens and normalize the descriptor. Match 90∘90^{\\circ}-tilted queries to the upright 373-view gallery, excluding identical camera centers. Report R@1 over the 369 queries with a same-room positive at a different camera. Tracks 12–14 have no learned head or checkpoint selection.

## Appendix B 360RepBench Reference Results

##### Joint instance evaluation across 45 checkpoints.

Tables [14](https://arxiv.org/html/2612.22573#A2.T14 "Table 14 ‣ Joint instance evaluation across 45 checkpoints. ‣ Appendix B 360RepBench Reference Results ‣ 360°-JEPA: Latent Prediction Is All You Need") and [15](https://arxiv.org/html/2612.22573#A2.T15 "Table 15 ‣ Joint instance evaluation across 45 checkpoints. ‣ Appendix B 360RepBench Reference Results ‣ 360°-JEPA: Latent Prediction Is All You Need") report the two instance tracks for 13 core and 32 additional encoder checkpoints using the longitude-periodic ViTDet Mask R-CNN protocol in Appendix [A](https://arxiv.org/html/2612.22573#A1 "Appendix A 360RepBench: Detailed Evaluation Protocols ‣ 360°-JEPA: Latent Prediction Is All You Need").

Across representation seeds 42, 43 and 44, 360°-JEPA-P achieves 17.11±0.0917.11\\pm 0.09 box AP and 13.68±0.2313.68\\pm 0.23 mask AP, while 360°-JEPA-C achieves 17.38±0.1617.38\\pm 0.16 and 13.77±0.1413.77\\pm 0.14, respectively. Unadapted DINOv3-L obtains 17.31 box AP and 13.61 mask AP. One-pass MTPano reaches 18.47 and 14.67 under the same panoramic exposure; the final 85k reproduction uses 60,328 updates. Among the two released MTPano checkpoints, 408k gives higher box AP (19.31) and mask AP (15.37).

Table 14. Periodic instance readouts for the 13 core checkpoints on Stanford2D3D Area 5. All heads train for 40 epochs (5,0005{,}000 updates) under the uniform schedule in Appendix [A](https://arxiv.org/html/2612.22573#A1 "Appendix A 360RepBench: Detailed Evaluation Protocols ‣ 360°-JEPA: Latent Prediction Is All You Need"), selecting the checkpoint with the highest validation mask AP and evaluating once on test. Group summaries report mean ±\\pm sample SD across three adaptation seeds.

| Encoder | Box AP | AP50 | AP75 | Mask AP | AP50 | AP75 |
| DINOv3-L | 17.31 | 32.99 | 16.37 | 13.61 | 26.28 | 12.56 |
| 360°-JEPA-P (seed 42) | 17.01 | 32.14 | 16.38 | 13.50 | 25.46 | 12.69 |
| 360°-JEPA-P (seed 43) | 17.14 | 33.01 | 15.68 | 13.93 | 26.45 | 13.06 |
| 360°-JEPA-P (seed 44) | 17.19 | 32.69 | 15.86 | 13.60 | 25.87 | 12.61 |
| 360°-JEPA-C (seed 42) | 17.29 | 32.39 | 16.48 | 13.71 | 25.56 | 12.85 |
| 360°-JEPA-C (seed 43) | 17.28 | 32.47 | 16.73 | 13.67 | 25.44 | 12.78 |
| 360°-JEPA-C (seed 44) | 17.57 | 33.03 | 17.63 | 13.93 | 25.96 | 13.42 |
| _Task-distilled panoramic host trajectories and one-pass 360°-JEPA-C host continuation_ |
| MTPano-85k (1-pass trajectory ref.) | 18.47 | 34.58 | 17.68 | 14.67 | 27.74 | 13.27 |
| MTPano-85k (22.7-pass final ref.) | 18.52 | 34.95 | 17.68 | 15.11 | 28.70 | 13.96 |
| MTPano-140k (host) | 19.10 | 35.94 | 18.11 | 15.23 | 28.89 | 14.01 |
| \+ 360°-JEPA-C | 18.80 | 34.89 | 18.05 | 15.20 | 28.31 | 14.57 |
| MTPano-408k (host) | 19.31 | 36.26 | 18.34 | 15.37 | 29.07 | 14.30 |
| \+ 360°-JEPA-C | 18.93 | 35.53 | 17.60 | 15.65 | 29.25 | 14.56 |
| 360°-JEPA-P (mean ±\\pm SD) | 17.11±0.0917.11\\pm 0.09 | – | – | 13.68±0.2313.68\\pm 0.23 | – | – |
| 360°-JEPA-C (mean ±\\pm SD) | 17.38±0.1617.38\\pm 0.16 | – | – | 13.77±0.1413.77\\pm 0.14 | – | – |

Table 15. Periodic instance readouts for 32 additional checkpoints under the identical 40-epoch schedule, validation mask AP selection rule, and Area 5 test protocol. PaGeR entries evaluate distinct task-specific encoders.

| Encoder | Box AP | AP50 | AP75 | Mask AP | AP50 | AP75 |
| --- | --- | --- | --- | --- | --- | --- |
| AIM-600M | 7.41 | 15.92 | 6.32 | 5.47 | 11.63 | 4.54 |
| AIMv2-L | 2.66 | 6.93 | 1.65 | 2.07 | 4.60 | 1.77 |
| ALPS-B | 9.04 | 19.23 | 7.42 | 6.88 | 14.11 | 5.87 |
| C-RADIOv4-SO400M | 21.09 | 37.33 | 21.31 | 16.47 | 30.38 | 15.76 |
| Depth Anything 3 Base | 14.21 | 27.21 | 13.72 | 10.88 | 20.94 | 10.09 |
| Depth Anything 3 Large 1.1 | 15.08 | 29.33 | 14.36 | 12.10 | 22.81 | 11.53 |
| DAP | 18.61 | 34.62 | 18.10 | 14.94 | 27.08 | 14.21 |
| DSeq-JEPA-B | 9.07 | 18.23 | 8.20 | 7.32 | 13.82 | 7.01 |
| EquiSSL (reproduced) | 0.11 | 0.44 | 0.03 | 0.08 | 0.32 | 0.03 |
| KoPE-L | 9.82 | 20.69 | 8.58 | 7.73 | 15.31 | 7.01 |
| V-JEPA 2.1-L | 15.90 | 30.37 | 15.19 | 12.89 | 24.29 | 12.22 |
| Shared-rotation JEPA (V-JEPA 2.1-L) | 15.15 | 28.70 | 14.38 | 11.95 | 22.57 | 11.28 |
| LeVLJEPA-B | 9.57 | 19.50 | 8.33 | 7.33 | 14.33 | 6.74 |
| NEPA-L | 1.07 | 2.86 | 0.52 | 0.91 | 2.23 | 0.61 |
| VGGT-Ω\\Omega 416 | 17.70 | 32.97 | 17.39 | 13.76 | 26.16 | 12.79 |
| OOOPS | 10.31 | 21.79 | 9.11 | 7.86 | 16.05 | 6.93 |
| PaGeR | 16.58 | 31.65 | 15.86 | 12.79 | 24.77 | 11.62 |
| PaGeR depth ERP | 16.72 | 31.75 | 16.38 | 12.72 | 24.57 | 11.43 |
| PaGeR normals ERP | 15.74 | 30.48 | 14.67 | 12.12 | 23.24 | 11.33 |
| PanDA-L | 15.95 | 30.85 | 14.89 | 12.25 | 24.09 | 11.03 |
| PanoSAMic | 12.06 | 25.91 | 9.92 | 9.71 | 19.49 | 8.45 |
| PanoVGGT | 15.41 | 29.34 | 14.69 | 12.09 | 23.22 | 11.59 |
| PE-Spatial-L | 14.27 | 30.02 | 12.26 | 10.99 | 22.90 | 9.27 |
| Pixio-B | 11.07 | 21.99 | 10.12 | 8.56 | 16.56 | 7.76 |
| Pixio-L | 12.50 | 25.64 | 10.84 | 10.05 | 19.49 | 9.45 |
| ResNeXt-101 | 6.55 | 15.35 | 5.08 | 4.32 | 10.15 | 3.24 |
| SAM 3.1 | 17.55 | 33.01 | 17.04 | 12.99 | 25.56 | 11.79 |
| SigLIP2 NaFlex | 16.82 | 32.35 | 16.20 | 12.94 | 25.40 | 11.74 |
| STELLAR-L | 9.72 | 20.07 | 8.27 | 7.39 | 14.61 | 6.51 |
| 360°-JEPA-C (V-JEPA 2.1-L) | 16.02 | 30.47 | 15.11 | 12.51 | 23.50 | 11.73 |
| Web-DINO | 11.28 | 24.66 | 8.81 | 8.35 | 17.71 | 6.89 |
| Web-MAE | 10.43 | 21.22 | 9.43 | 8.17 | 15.73 | 7.46 |

Table 16. Four geometry-aware spherical diagnostics (Tracks 11–14, including partial-FoV heading error) across core annotation-free SSL checkpoints on 373373 Area 5 panoramas.

| Frozen SSL encoder | Polar ↑\\uparrow | Match (∘) ↓\\downarrow | Head (∘) ↓\\downarrow | R@1 ↑\\uparrow |
| --- | --- | --- | --- | --- |
| EquiSSL (icosahedral) | 5.85 | 7.97 | 54.85 | 15.45 |
| --- | --- | --- | --- | --- |
| V-JEPA 2.1-L (unadapted) | 3.66 | 64.07 | 2.05 | 4.40 |
| \+ Shared-rotation (RT=RSR\_{T}\\!=\\!R\_{S}) | 5.95 | 58.12 | 5.56 | 2.10 |
| \+ 360°-JEPA-C (ours) | 38.65 | 19.47 | 1.41 | 41.46 |
| DINOv3-L (unadapted) | 19.72 | 43.06 | 4.32 | 35.77 |
| \+ 360°-JEPA-P (ours) | 46.78 | 29.76 | 2.93 | 44.44 |
| \+ 360°-JEPA-C (ours) | 45.36 | 26.99 | 3.17 | 45.87 |

Table 17. Four geometry-aware spherical diagnostics (Tracks 11–14) across 41 checkpoints under the unified Area 5 evaluation protocol (373 panoramas).

| Checkpoint | Polar mIoU ↑\\uparrow | Match median (∘) ↓\\downarrow | Heading mean (∘) ↓\\downarrow | Room R@1 ↑\\uparrow |
| --- | --- | --- | --- | --- |
| AIM-600M | 7.31 | 77.54 | 57.36 | 12.26 |
| AIMv2-L | 4.97 | 81.60 | 14.30 | 2.85 |
| ALPS-B | 6.19 | 69.80 | 1.96 | 5.49 |
| C-RADIOv4-SO400M | 17.55 | 33.35 | 1.96 | 32.45 |
| DAP | 2.63 | 73.48 | 3.95 | 4.95 |
| Depth Anything 3 Base | 2.04 | 84.78 | 78.52 | 3.73 |
| Depth Anything 3 Large 1.1 | 2.46 | 84.25 | 88.31 | 3.32 |
| DINOv3-L | 19.72 | 43.06 | 4.32 | 35.77 |
| \+ 360°-JEPA-P | 46.78 | 29.76 | 2.93 | 44.44 |
| \+ 360°-JEPA-C | 45.36 | 26.99 | 3.17 | 45.87 |
| DSeq-JEPA-B | 7.12 | 72.59 | 8.48 | 10.09 |
| EquiSSL (reproduction, epoch 100) | 5.85 | 7.97 | 54.85 | 15.45 |
| KoPE-L | 8.17 | 44.96 | 1.42 | 9.15 |
| LeVLJEPA-B | 6.17 | 49.36 | 1.55 | 12.60 |
| MTPano-85k (1-pass trajectory ref.) | 24.03 | 38.51 | 3.00 | 26.90 |
| MTPano-85k (22.7-pass final ref.) | 22.24 | 35.67 | 2.61 | 29.27 |
| MTPano-140k (host) | 15.00 | 42.01 | 3.38 | 26.56 |
| \+ 360°-JEPA-C | 40.51 | 28.57 | 3.34 | 40.18 |
| MTPano-408k (host) | 13.25 | 46.10 | 2.89 | 22.36 |
| \+ 360°-JEPA-C | 39.34 | 29.34 | 2.92 | 38.89 |
| NEPA-L | 4.81 | 55.33 | 2.89 | 8.88 |
| OOOPS | 4.48 | 70.57 | 3.11 | 6.44 |
| PE-Spatial-L | 8.77 | 30.12 | 1.82 | 36.04 |
| PaGeR | 4.18 | 83.98 | 84.94 | 1.56 |
| PaGeR depth | 6.63 | 84.20 | 87.60 | 1.15 |
| PaGeR normals | 7.14 | 85.52 | 88.78 | 3.05 |
| PanDA-L | 5.76 | 68.51 | 12.54 | 3.79 |
| PanoSAMic | 5.04 | 76.61 | 8.55 | 2.98 |
| PanoVGGT | 2.99 | 77.65 | 80.12 | 2.10 |
| Pixio-B | 3.77 | 82.87 | 11.05 | 1.56 |
| Pixio-L | 3.79 | 78.52 | 9.54 | 0.41 |
| ResNeXt-101 (64×464\\times 4d) | 7.03 | 45.38 | 3.53 | 15.92 |
| SAM 3.1 | 10.28 | 56.16 | 1.77 | 11.65 |
| STELLAR-L | 5.80 | 63.48 | 1.38 | 9.35 |
| SigLIP2 NaFlex | 7.80 | 70.25 | 4.46 | 24.59 |
| V-JEPA 2.1-L | 3.66 | 64.07 | 2.05 | 4.40 |
| \+ Shared-rotation JEPA (RT=RSR\_{T}\\!=\\!R\_{S}) | 5.95 | 58.12 | 5.56 | 2.10 |
| \+ 360°-JEPA-C | 38.65 | 19.47 | 1.41 | 41.46 |
| VGGT-Ω\\Omega 416 | 5.29 | 47.38 | 2.34 | 5.08 |
| Web-DINO | 5.74 | 64.42 | 2.60 | 8.06 |
| Web-MAE | 5.36 | 52.40 | 1.34 | 13.89 |

### B.1. Feature-Only Restoration

Table 18. Feature-only readout on PanoEnhance-10K (1,0001{,}000 test panoramas per task, without RGB skip connections).

| Task | Encoder | PSNR | WS-PSNR | SSIM | WS-SSIM |
| --- | --- | --- | --- | --- | --- |
| Rain | Input | 22.61 | 20.97 | 0.8556 | 0.8079 |
|  | DINOv3-L | 21.09 | 20.97 | 0.7016 | 0.6628 |
|  | EquiSSL | 19.05 | 18.81 | 0.6785 | 0.6363 |
|  | MTPano-85k Final | 21.10 | 20.97 | 0.7024 | 0.6631 |
|  | 360°-JEPA-P | 21.41 | 21.27 | 0.7041 | 0.6651 |
| Fog | Input | 12.39 | 11.12 | 0.7546 | 0.7027 |
|  | DINOv3-L | 20.22 | 19.98 | 0.6928 | 0.6530 |
|  | EquiSSL | 15.53 | 14.98 | 0.6462 | 0.6026 |
|  | MTPano-85k Final | 20.21 | 19.97 | 0.6927 | 0.6525 |
|  | 360°-JEPA-P | 20.35 | 20.12 | 0.6952 | 0.6553 |
| Camera noise | Input | 29.85 | 29.62 | 0.8212 | 0.8243 |
|  | DINOv3-L | 21.39 | 21.21 | 0.7064 | 0.6668 |
|  | EquiSSL | 19.82 | 19.66 | 0.6875 | 0.6472 |
|  | MTPano-85k Final | 21.65 | 21.46 | 0.7080 | 0.6688 |
|  | 360°-JEPA-P | 21.81 | 21.63 | 0.7100 | 0.6705 |

### B.2. External Checkpoint Scene, Surface-Normal, and Pose Readouts

We benchmark 26 external released checkpoints—spanning autoregressive (AIM ( [El-Nouby et al., 2024](https://arxiv.org/html/2612.22573#bib.bib22 "")), AIMv2 ( [Fini et al., 2025](https://arxiv.org/html/2612.22573#bib.bib25 "")), NEPA ( [Xu et al., 2025](https://arxiv.org/html/2612.22573#bib.bib54 ""))), contrastive and self-distilled (C-RADIOv4 ( [Ranzinger et al., 2026](https://arxiv.org/html/2612.22573#bib.bib42 "")), SigLIP2 NaFlex ( [Tschannen et al., 2025](https://arxiv.org/html/2612.22573#bib.bib46 "")), Web-DINO ( [Fan et al., 2025](https://arxiv.org/html/2612.22573#bib.bib24 "")), Pixio ( [Yang et al., 2025](https://arxiv.org/html/2612.22573#bib.bib55 "")), PE-Spatial ( [Bolya et al., 2025](https://arxiv.org/html/2612.22573#bib.bib7 "")), KoPE ( [Xiao et al., 2026](https://arxiv.org/html/2612.22573#bib.bib51 "")), ALPS ( [Liu et al., 2026](https://arxiv.org/html/2612.22573#bib.bib38 ""))), predictive (DSeq-JEPA ( [He et al., 2025](https://arxiv.org/html/2612.22573#bib.bib31 "")), LeVLJEPA ( [Kuhn et al., 2026](https://arxiv.org/html/2612.22573#bib.bib32 "")), STELLAR ( [Zhao et al., 2026](https://arxiv.org/html/2612.22573#bib.bib58 "")), Web-MAE ( [Fan et al., 2025](https://arxiv.org/html/2612.22573#bib.bib24 ""))), and panoramic models (MTPano ( [Zhang et al., 2026](https://arxiv.org/html/2612.22573#bib.bib57 "")), PaGeR six-face encoders ( [Bozic et al., 2026](https://arxiv.org/html/2612.22573#bib.bib8 "")), PanoSAMic half-turn views ( [Chamseddine et al., 2026](https://arxiv.org/html/2612.22573#bib.bib12 "")), OOOPS side adapter ( [Zheng et al., 2024](https://arxiv.org/html/2612.22573#bib.bib59 "")), DAP ( [Lin et al., 2025b](https://arxiv.org/html/2612.22573#bib.bib37 "")), PanDA-L ( [Cao et al., 2025](https://arxiv.org/html/2612.22573#bib.bib9 "")), and PanoVGGT ( [Guo et al., 2026](https://arxiv.org/html/2612.22573#bib.bib28 "")); 141141 and 216216 of our 373373 Area 5 test panoramas appear in PanoVGGT’s published validation and test indices and 00 in its training index). V-JEPA-initialized 360°-JEPA-C reaches rotated mIoU comparable to unadapted DINOv3-L (46.1346.13 vs. DINOv3-L’s 46.0846.08), and reaches 38.6538.65 polar mIoU compared with 19.7219.72 for DINOv3-L and 15.0015.00 for MTPano-140k (Table [17](https://arxiv.org/html/2612.22573#A2.T17 "Table 17 ‣ Joint instance evaluation across 45 checkpoints. ‣ Appendix B 360RepBench Reference Results ‣ 360°-JEPA: Latent Prediction Is All You Need")).

Table 19. Segmentation, linear depth, surface normals, room classification, and pose across 26 external released checkpoints alongside 360°-JEPA-C (V-JEPA 2.1-L).

| Checkpoint | Upright ↑\\uparrow | Rotated ↑\\uparrow | δ1\\delta\_{1}↑\\uparrow | Normal MAE (∘) ↓\\downarrow | Scene top-1 ↑\\uparrow | PCK@.10 ↑\\uparrow |
| --- | --- | --- | --- | --- | --- | --- |
| MTPano-140k | 52.68 | 46.05 | 80.29 | 25.00 | 87.13 | 79.40 |
| 360°-JEPA-C (V-JEPA 2.1-L) | 47.85 | 46.13 | 76.82 | 28.99 | 88.20 | 77.42 |
| AIM-600M | 29.49 | 18.42 | 47.98 | 34.58 | 71.31 | 67.00 |
| AIMv2-L | 31.20 | 18.42 | 49.83 | 39.60 | 82.84 | 69.23 |
| ALPS-B | 37.87 | 24.29 | 44.79 | 34.00 | 85.52 | 70.97 |
| C-RADIOv4-SO400M | 51.54 | 44.75 | 74.65 | 28.75 | 87.13 | 76.18 |
| DAP | 46.14 | 32.51 | 76.71 | 27.39 | 83.91 | 78.41 |
| DINOv3-L | 51.00 | 46.08 | 67.25 | 28.66 | 84.99 | 77.42 |
| DSeq-JEPA-B | 30.98 | 18.86 | 50.40 | 34.02 | 83.65 | 69.73 |
| KoPE-L | 39.71 | 26.57 | 60.58 | 33.68 | 86.86 | 72.46 |
| LeVLJEPA-B | 34.88 | 22.43 | 54.68 | 34.72 | 82.84 | 74.94 |
| MTPano-408k | 52.86 | 44.83 | 80.64 | 25.32 | 86.33 | 78.41 |
| NEPA-L | 7.01 | 6.04 | 37.13 | 73.95 | 62.20 | 63.77 |
| OOOPS | 33.05 | 21.62 | 53.84 | 34.19 | 83.38 | 76.43 |
| PE-Spatial-L | 44.61 | 35.24 | 52.84 | 38.43 | 81.23 | 72.46 |
| PaGeR | 27.16 | 18.12 | 13.63 | 23.91 | 66.49 | 75.43 |
| PaGeR depth | 27.73 | 19.25 | 34.16 | 24.88 | 56.57 | 75.68 |
| PaGeR normals | 26.20 | 17.37 | 3.25 | 23.70 | 64.88 | 70.47 |
| PanDA-L | 46.80 | 35.43 | 83.86 | 27.88 | 84.18 | 76.43 |
| PanoSAMic | 44.39 | 26.94 | 42.31 | 39.15 | 83.65 | 74.44 |
| PanoVGGT | 40.38 | 25.95 | 87.11 | 25.07 | 84.72 | 77.92 |
| Pixio-B | 40.42 | 23.76 | 65.72 | 29.93 | 84.18 | 75.43 |
| Pixio-L | 44.30 | 28.45 | 77.51 | 29.36 | 84.45 | 75.93 |
| STELLAR-L | 30.17 | 18.38 | 57.13 | 34.24 | 82.04 | 72.95 |
| SigLIP2 NaFlex | 40.39 | 30.62 | 59.61 | 34.33 | 85.25 | 74.94 |
| Web-DINO | 44.44 | 31.32 | 65.97 | 28.70 | 86.60 | 74.69 |
| Web-MAE | 32.13 | 19.58 | 54.95 | 32.76 | 81.77 | 67.99 |

##### Surface normals.

Each head is fitted independently on the same 1,000 training images. Table [20](https://arxiv.org/html/2612.22573#A2.T20 "Table 20 ‣ Surface normals. ‣ B.2. External Checkpoint Scene, Surface-Normal, and Pose Readouts ‣ Appendix B 360RepBench Reference Results ‣ 360°-JEPA: Latent Prediction Is All You Need") reports epoch-eight results on 141,488,254 valid pixels from the 373 Area 5 panoramas. The two 85k initialization-study checkpoints are reported separately from the DINOv3-L factorial pair.

Table 20. Frozen linear surface-normal readouts on Stanford2D3D Area 5. Mean, median, and RMSE angular errors are in degrees; threshold columns report the percentage of valid pixels within the indicated angle.

| Checkpoint | Mean ↓\\downarrow | Median ↓\\downarrow | RMSE ↓\\downarrow | <11.25∘<11.25^{\\circ}↑\\uparrow | <22.5∘<22.5^{\\circ}↑\\uparrow | <30∘<30^{\\circ}↑\\uparrow |
| --- | --- | --- | --- | --- | --- | --- |
| DINOv3-L + 360°-JEPA-P | 27.73 | 20.25 | 35.83 | 27.85 | 53.91 | 64.79 |
| DINOv3-L + 360°-JEPA-C | 26.83 | 19.29 | 34.97 | 29.65 | 55.73 | 66.37 |
| MTPano-140k (host) | 25.00 | 17.24 | 33.58 | 35.38 | 59.29 | 69.23 |
| \+ 360°-JEPA-C | 24.76 | 16.68 | 33.49 | 36.42 | 60.19 | 69.77 |
| MTPano-408k (host) | 25.32 | 17.56 | 33.58 | 33.42 | 58.85 | 69.03 |
| \+ 360°-JEPA-C | 24.61 | 16.60 | 33.07 | 35.93 | 60.52 | 70.27 |
| V-JEPA 2.1-L + 360°-JEPA-C | 28.99 | 22.60 | 36.90 | 24.85 | 49.83 | 61.79 |
| DINOv3-L + 360°-JEPA-C (init. study) | 27.20 | 19.67 | 35.36 | 29.12 | 55.03 | 65.69 |
| DINOv3-L + 360°-JEPA-P (Frozen Gram) | 27.83 | 20.37 | 35.96 | 28.00 | 53.70 | 64.60 |

For the three-seed Frozen-Gram 360°-JEPA-P replication, the eight-epoch linear probes give mean normal errors of 27.83∘27.83^{\\circ}, 28.13∘28.13^{\\circ}, and 27.88∘27.88^{\\circ} across seeds 42, 43, and 44, with corresponding depth δ1\\delta\_{1} of 76.42%76.42\\%, 77.50%77.50\\%, and 76.97%76.97\\%. Linear depth probing at seed 42 gives 76.43%76.43\\%δ1\\delta\_{1}, 0.30260.3026 RMSE, and 0.17260.1726 AbsRel for Frozen-Gram 360°-JEPA-P, versus 80.29%80.29\\%, 0.27720.2772, and 0.14850.1485 for unadapted MTPano-140k.

### B.3. Effect of Longitude-Periodic Instance Readouts

The ERP seam introduces an artificial discontinuity for conventional planar instance readouts. A chair spanning the first and last columns can occupy a narrow longitude interval while its planar bounding box spans the image width. Table [21](https://arxiv.org/html/2612.22573#A2.T21 "Table 21 ‣ B.3. Effect of Longitude-Periodic Instance Readouts ‣ Appendix B 360RepBench Reference Results ‣ 360°-JEPA: Latent Prediction Is All You Need") compares planar and periodic readouts across representative encoders. For a controlled comparison on 360°-JEPA-P, we rescore the original planar head against the periodic ground truth. Under identical periodic annotations and scoring, the periodic readout increases seam-crossing recall from 26.73% to 67.26% (151 to 380 of 565 instances), while non-seam recall remains comparable (39.24% to 38.70%; 3,990 to 3,935 of 10,168 instances). We therefore use longitude-periodic readouts for both instance tracks in 360RepBench.

Table 21. Effect of longitude-periodic instance readouts. Top: planar and periodic instance evaluation across representative frozen encoders, using their respective box definitions and IoU rules. Bottom: a controlled comparison on 360°-JEPA-P under identical periodic annotations and scoring. Seam R50 and Other R50 denote recall at IoU 0.50 for seam-crossing and non-seam instances, respectively. Group AP summaries report mean ±\\pm sample SD over three adaptation seeds.

| Encoder | Planar Box AP | Periodic Box AP | Planar Mask AP | Periodic Mask AP |
| DINOv3-L | 15.81 | 17.31 | 12.28 | 13.61 |
| MTPano-85k E1 | 17.52 | 18.47 | 13.58 | 14.67 |
| MTPano-140k | 17.68 | 19.10 | 13.96 | 15.23 |
| C-RADIOv4-SO400M | 19.70 | 21.09 | 14.92 | 16.47 |
| 360°-JEPA-P | 16.11±0.1516.11\\pm 0.15 | 17.11±0.0917.11\\pm 0.09 | 12.55±0.3012.55\\pm 0.30 | 13.68±0.2313.68\\pm 0.23 |
| 360°-JEPA-C | 16.01±0.4816.01\\pm 0.48 | 17.38±0.1617.38\\pm 0.16 | 12.48±0.1212.48\\pm 0.12 | 13.77±0.1413.77\\pm 0.14 |

| Readout | Box AP | AP50 | AP75 | Mask AP | AP50 | AP75 | Seam R50 | Other R50 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Planar, rescored | 14.91 | 29.31 | 13.95 | 12.69 | 24.64 | 11.45 | 26.73 | 39.24 |
| Periodic | 17.01 | 32.14 | 16.38 | 13.50 | 25.46 | 12.69 | 67.26 | 38.70 |

## Appendix C Design and Adaptation Details

### C.1. Design Choices

Appendices [C](https://arxiv.org/html/2612.22573#A3 "Appendix C Design and Adaptation Details ‣ 360°-JEPA: Latent Prediction Is All You Need")– [I](https://arxiv.org/html/2612.22573#A9 "Appendix I Further Adaptation, Restoration, and Control Studies ‣ 360°-JEPA: Latent Prediction Is All You Need") examine resolution, seam handling, auxiliary targets, and optimization schedules. Raising teacher resolution from 256×512256\\times 512 to 384×768384\\times 768 adds +4.10±1.33+4.10\\pm 1.33 depth δ1\\delta\_{1} points across three paired seeds, driven by denser teacher grids rather than source pixel detail. Solid-angle weighting and half-turn seam randomization provide modest gains (+0.94+0.94 upright mIoU for seam shifting), whereas pairwise feature differences or context-gain residuals trade off semantic or scene accuracy for isolated depth gains. Over multi-epoch schedules, constant 2×10−52\\times 10^{-5} encoder learning rates eventually degrade transfer, while conservative rates (5×10−75\\times 10^{-7} on DINOv3-L) improve monotonically through 10 epochs (52.1352.13 upright / 51.5151.51 rotated mIoU).

##### Teacher longitudinal seam randomization.

A 180∘180^{\\circ} longitudinal shift relocates the λ=±π\\lambda=\\pm\\pi ERP seam while preserving exact patch correspondences. Shifting half (1616 of 3232) of the teacher inputs per update by half a panorama and inverting the shift on the teacher grid prior to target interpolation requires no extra forward passes. In Table [33](https://arxiv.org/html/2612.22573#A5.T33 "Table 33 ‣ Teacher field of view, seam diagnostics, and mask topology. ‣ E.1. Short-Budget Geometry, Relational Targets, and Seam Studies ‣ Appendix E Additional Predictive Objective Studies ‣ 360°-JEPA: Latent Prediction Is All You Need"), sampling one shifted teacher view raises upright mIoU from 47.9947.99 to 48.9348.93 (+0.94+0.94) and rotated mIoU from 46.1646.16 to 47.0147.01 (+0.85+0.85), while maintaining room recognition (88.20%88.20\\%) and pose (77.67%77.67\\%).

##### Teacher resolution and grid density.

Holding the 256×512256\\times 512 student fixed, increasing native teacher resolution from 256×512256\\times 512 to 384×768384\\times 768 raises depth δ1\\delta\_{1} from 72.46%72.46\\% to 77.25%77.25\\% and rotated mIoU from 45.2945.29 to 46.1346.13 (Table [22](https://arxiv.org/html/2612.22573#A3.T22 "Table 22 ‣ Teacher resolution and grid density. ‣ C.1. Design Choices ‣ Appendix C Design and Adaptation Details ‣ 360°-JEPA: Latent Prediction Is All You Need")), adding +4.10±1.33+4.10\\pm 1.33 depth points across paired seeds 42, 43, and 44. To separate source pixel detail from token-grid density (24×4824\\times 48 vs. 16×3216\\times 32), we compare native 384×768384\\times 768 teacher inputs against bicubic upsampling of the 256×512256\\times 512 student raster (Table [26](https://arxiv.org/html/2612.22573#A4.T26 "Table 26 ‣ Appendix D Released-Model Comparisons and Full Metrics ‣ 360°-JEPA: Latent Prediction Is All You Need")). Across the three paired seeds, native minus upsampled inputs change upright mIoU by +0.29±0.02+0.29\\pm 0.02, rotated mIoU by +0.18±0.23+0.18\\pm 0.23, and depth δ1\\delta\_{1} by −0.53±0.81-0.53\\pm 0.81, showing that the depth gain persists even when high-frequency pixels are interpolated (further increasing native resolution to 512×1024512\\times 1024 yields 47.6047.60 upright, 45.9745.97 rotated, and 77.06%77.06\\% depth).

Table 22. Teacher resolution ablation at fixed 256×512256\\times 512 student input (ViT-L). Top pair uses 8 GPUs; lower three rows use 4 GPUs. _Upsampled_ bicubically resizes the 256×512256\\times 512 source raster.

| Teacher | Upright | Rotated | δ1\\delta\_{1} |
| Native 256×512256\\times 512 | 47.20 | 45.29 | 72.46 |
| Native 384×768384\\times 768 | 47.90 | 46.13 | 77.25 |
| Native 384×768384\\times 768 (4 GPUs) | 47.85 | 46.13 | 76.82 |
| Native 512×1024512\\times 1024 | 47.60 | 45.97 | 77.06 |
| Upsampled 384×768384\\times 768 | 47.53 | 46.20 | 76.75 |

##### Solid-angle weighting and auxiliary predictive constraints.

Weighting student sites by solid angle (wi=cos⁡ϕiw\_{i}=\\cos\\phi\_{i}) rather than uniform averaging adds +0.30+0.30 upright mIoU, +0.16+0.16 rotated mIoU, and +1.05+1.05 depth δ1\\delta\_{1} points on average across three paired ViT-L runs (with one pair declining slightly on all three), motivating solid-angle aggregation while showing that target-frame selection has a much larger effect. Adding a pairwise feature-difference loss (weight 0.250.25) raises depth δ1\\delta\_{1} by +1.21+1.21 points on ViT-B and +0.88+0.88 on ViT-L, while changing rotated mIoU by −0.02-0.02 and −0.25-0.25 and room Top-1 by −0.54-0.54 (Table [26](https://arxiv.org/html/2612.22573#A4.T26 "Table 26 ‣ Appendix D Released-Model Comparisons and Full Metrics ‣ 360°-JEPA: Latent Prediction Is All You Need")). Across three paired seeds, distant pairwise differences add +1.88+1.88 depth points with −0.19-0.19 rotated mIoU, whereas context-gain heads trade substantial segmentation and scene accuracy for depth (Appendix [E](https://arxiv.org/html/2612.22573#A5 "Appendix E Additional Predictive Objective Studies ‣ 360°-JEPA: Latent Prediction Is All You Need")). We therefore retain a single dense prediction loss by default.

### C.2. Adaptation Budget and Efficiency

##### Optimization schedules across epochs.

Because both student and teacher evolve during continuation, training loss alone does not indicate optimal transfer duration. Under a constant 2×10−52\\times 10^{-5} encoder learning rate, transfer degrades between epochs 5 and 20, ending at 38.9238.92 rotated mIoU (37.4637.46 with cosine and layer-wise decay; Table [23](https://arxiv.org/html/2612.22573#A3.T23 "Table 23 ‣ Optimization schedules across epochs. ‣ C.2. Adaptation Budget and Efficiency ‣ Appendix C Design and Adaptation Details ‣ 360°-JEPA: Latent Prediction Is All You Need"), Table [35](https://arxiv.org/html/2612.22573#A5.T35 "Table 35 ‣ E.2. Schedule, Loss-Weight, Latitude, and Extrapolation Controls ‣ Appendix E Additional Predictive Objective Studies ‣ 360°-JEPA: Latent Prediction Is All You Need")). Reducing the encoder rate tenfold (2×10−62\\times 10^{-6}) eliminates this drop, reaching 45.9445.94 rotated mIoU (76.18%76.18\\% depth) at epoch 5 and 46.4846.48 (78.14%78.14\\% depth) at epoch 10; uniform 5×10−65\\times 10^{-6} reaches 46.7246.72 rotated mIoU (74.69%74.69\\% depth) at epoch 5, and 0.75×0.75\\times layer decay from 2×10−52\\times 10^{-5} yields 44.1044.10 and 76.98%76.98\\% (predictor LR fixed at 10−410^{-4}).

Table 23. Epoch checkpoints on 85k panoramas. Each block lists upright mIoU (U), rotated mIoU (R), and depth δ1\\delta\_{1} across separate runs ( _Long_: constant-rate 20-epoch schedule; _Short_: separate 2-epoch run; _MTP_: controlled MTPano reproduction). Separate runs are not joined into a single curve; one-pass baselines appear in Table [40](https://arxiv.org/html/2612.22573#A6.T40 "Table 40 ‣ F.1. Additional Learning-Objective Comparisons ‣ Appendix F Additional Main-Experiment Controls ‣ 360°-JEPA: Latent Prediction Is All You Need"). N/A indicates an epoch beyond the run’s training budget. A dash indicates that no evaluation result is available for that checkpoint.

| Epoch | Updates | Long U | Long R | Long δ1\\delta\_{1} | Short U | Short R | Short δ1\\delta\_{1} | MTP U | MTP R | MTP δ1\\delta\_{1} |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 2,656 | – | – | – | 48.05 | 46.30 | 76.71 | 52.63 | 47.41 | 77.61 |
| 2 | 5,312 | – | – | – | 48.09 | 46.67 | 74.50 | – | – | – |
| 5 | 13,280 | 46.70 | 45.39 | 67.24 | N/A | N/A | N/A | 52.48 | 46.98 | 75.94 |
| 10 | 26,560 | 42.47 | 39.68 | 66.36 | N/A | N/A | N/A | 52.48 | 46.20 | 73.74 |
| 15 | 39,840 | 41.42 | 38.85 | 65.90 | N/A | N/A | N/A | 52.56 | 46.19 | 72.37 |
| 20 | 53,120 | 40.79 | 38.92 | 67.73 | N/A | N/A | N/A | – | – | – |

##### Distinct panoramas versus repeated passes.

At 5,3145{,}314 fixed updates (≈170​k\\approx 170\\mathrm{k} presentations) on ViT-B, replacing repeated passes over 17​k17\\mathrm{k} panoramas with two passes over 85​k85\\mathrm{k} raises zero-shot Stanford-head transfer by +0.28+0.28 mIoU across 250250 held-out Structured3D buildings (doors +3.51+3.51, windows −2.04-2.04) and +0.57+0.57 across 1111 Matterport3D buildings (sign-invariant to dropping any single building). On ViT-L, expanding one pass from 85​k85\\mathrm{k} to 140​k140\\mathrm{k} panoramas (increasing both inventory and updates) changes rotated mIoU from 46.1346.13 to 46.0646.06 and depth δ1\\delta\_{1} from 77.25%77.25\\% to 73.57%73.57\\%.

##### Adaptation resources and inference parity.

On one RTX PRO 6000 GPU, a single 85​k85\\mathrm{k} pass (2,6562{,}656 updates, global batch 32) of our native-teacher ViT-L takes 1,478.43​s1{,}478.43\\,\\mathrm{s} (0.4110.411 GPU-hours) and 10.09​GiB10.09\\,\\mathrm{GiB} peak memory (23.15​min23.15\\,\\mathrm{min} and 10.17​GiB10.17\\,\\mathrm{GiB} for shared rotation), while 4-GPU runs take 1.691.69–1.741.74 GPU-hours across seeds (1.7371.737 at seed 42; Table [24](https://arxiv.org/html/2612.22573#A3.T24 "Table 24 ‣ Adaptation resources and inference parity. ‣ C.2. Adaptation Budget and Efficiency ‣ Appendix C Design and Adaptation Details ‣ 360°-JEPA: Latent Prediction Is All You Need")). After discarding the teacher and predictor, the deployed 304.68​M304.68\\mathrm{M}-parameter ViT-L matches its starting encoder exactly in forward operations: at batch 1 on an A100-SXM4-80GB (bfloat16), both execute 335.81335.81 GFLOPs with median forward times of 50.53​ms50.53\\,\\mathrm{ms} and 50.93​ms50.93\\,\\mathrm{ms}.

Table 24. Measured adaptation-loop resources and student inference FLOPs. Adaptation GPU-hours exclude upstream pretraining and downstream probing. A dash indicates an unavailable measurement. Zero pseudo-label GPU-hours means that the method requires no pseudo-label generation.

| Run | Images seen | Updates | GPU-h | Peak GiB | Pseudo-label GPU-h | Inference GFLOPs |
| --- | --- | --- | --- | --- | --- | --- |
| 360°-JEPA-L (one GPU) | 84,992 | 2,656 | 0.411 | 10.09 | 0 | 335.81 |
| 360°-JEPA-L (four GPUs) | 84,992 | 2,656 | 1.737 | – | 0 | 335.81 |
| MTPano-L reproduction (8 RTX PRO 6000) | 84,992 | 2,656 | 7.87 | 76.46 | 173.91 | – |

##### Hardware and first-use costs.

GPU-hours distinguish main-loop training, warm-up, and the estimated cost of generating the pseudo-labels.

Table 25. End-to-end first-use adaptation GPU-hours and peak per-GPU memory across 1×1\\times/8×8\\times RTX PRO 6000 and 4×4\\times A100 nodes (84,99284{,}992 presentations, 2,6562{,}656 main-loop updates). Single-GPU 1×1\\times RTX PRO 6000 peak VRAM for ViT-L is 10.09​GiB10.09\\,\\mathrm{GiB} (Table [24](https://arxiv.org/html/2612.22573#A3.T24 "Table 24 ‣ Adaptation resources and inference parity. ‣ C.2. Adaptation Budget and Efficiency ‣ Appendix C Design and Adaptation Details ‣ 360°-JEPA: Latent Prediction Is All You Need")).

| Adaptation run | Hardware | Main loop | Warm-up | Pseudo-labels (est.) | First-use total | Peak GiB |
| --- | --- | --- | --- | --- | --- | --- |
| MTPano-85k (32-view specialist distillation) | 8×8\\times RTX PRO 6000 | 7.87 | 2.37 | 173.91 | 184.15 | 76.46 |
| 360°-JEPA-C (DINOv3-L) | 8×8\\times RTX PRO 6000 | 1.51 | 0.00 | 0.00 | 1.51 | 10.09∗ |
| 360°-JEPA-C (DINOv3-L / V-JEPA-L, 1 GPU) | 1×1\\times RTX PRO 6000 | 0.411 | 0.00 | 0.00 | 0.411 | 10.09 |
| 360°-JEPA-P (DINOv3-L) | 4×4\\times A100 | 1.31 | 0.00 | 0.00 | 1.31 | 9.06 |
| 360°-JEPA-C (DINOv3-L) | 4×4\\times A100 | 1.22 | 0.00 | 0.00 | 1.22 | 8.34 |
| 360°-JEPA-C (V-JEPA 2.1-L) | 4×4\\times A100 | 1.74 | 0.00 | 0.00 | 1.74 | – |

## Appendix D Released-Model Comparisons and Full Metrics

Tables [26](https://arxiv.org/html/2612.22573#A4.T26 "Table 26 ‣ Appendix D Released-Model Comparisons and Full Metrics ‣ 360°-JEPA: Latent Prediction Is All You Need")– [29](https://arxiv.org/html/2612.22573#A4.T29 "Table 29 ‣ Appendix D Released-Model Comparisons and Full Metrics ‣ 360°-JEPA: Latent Prediction Is All You Need") report additional frozen readouts for unadapted initializations, one-pass adaptations, paired native-versus-upsampled teacher runs, and published MTPano checkpoints (140​k140\\mathrm{k} and 408​k408\\mathrm{k}). In the ViT-B benchmark (Table [29](https://arxiv.org/html/2612.22573#A4.T29 "Table 29 ‣ Appendix D Released-Model Comparisons and Full Metrics ‣ 360°-JEPA: Latent Prediction Is All You Need")), DINOv2-B achieves strong room recognition (88.20%88.20\\%), DINOv3-B leads upright segmentation (48.0648.06), and one pass of same-frame panoramic distillation raises DINOv3-B rotated mIoU from 38.8538.85 to 43.9743.97 and depth δ1\\delta\_{1} from 63.96%63.96\\% to 68.78%68.78\\%.

Table 26. Additional ViT-L frozen evaluations. _Top:_ Unadapted initializations. _Middle:_ One-pass adaptations at seed 42. _Bottom:_ Paired training seeds comparing native 384×768384\\times 768 versus bicubically upsampled 384×768384\\times 768 teacher inputs at fixed 24×4824\\times 48 grid density.

| Encoder or teacher input | Upright | Rotated | Depth | Top-1 | PCK@.10 |
| Random ViT-L/16 | 12.26 | 8.76 | 39.04 | 69.17 | 65.01 |
| MAE-L | 33.52 | 19.71 | 53.94 | 82.31 | 69.23 |
| DINOv2-L | 45.71 | 36.31 | 62.52 | 86.86 | 77.92 |
| DINOv3-L distillation | 51.37 | 50.90 | 73.96 | 84.99 | 77.17 |
| 360°-JEPA-L | 47.85 | 46.13 | 76.82 | 88.20 | 77.42 |
| 360°-JEPA-L + feature differences | 47.50 | 45.88 | 77.70 | 87.67 | 76.67 |
| Native, seed 42 | 47.85 | 46.13 | 76.82 | 88.20 | 77.42 |
| Upsampled, seed 42 | 47.53 | 46.20 | 76.75 | 87.67 | 77.67 |
| Native, seed 43 | 48.10 | 46.71 | 73.47 | 88.20 | 76.92 |
| Upsampled, seed 43 | 47.82 | 46.34 | 73.68 | 89.28 | 77.42 |
| Native, seed 44 | 48.60 | 47.25 | 72.90 | 88.20 | 77.92 |
| Upsampled, seed 44 | 48.33 | 47.01 | 74.35 | 88.47 | 77.42 |

Table 27. Frozen transfer endpoint for V-JEPA-initialized 360°-JEPA-L (one pass).

| Model | Upright | Rotated | δ1\\delta\_{1} | RMSE | AbsRel | Top-1 | PCK@.10 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 360°-JEPA-L | 47.85 | 46.13 | 76.82 | 0.2962 | 0.1739 | 88.20 | 77.42 |

Table 28. Published MTPano host weights (140k and 408k) before and after one unlabeled pass of 360°-JEPA-C.

| Encoder | Upright | Rotated | δ1\\delta\_{1} | RMSE | AbsRel | Top-1 | PCK@.10 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| MTPano-140k (host) | 52.68 | 46.05 | 80.29 | 0.2772 | 0.1485 | 87.13 | 79.40 |
| \+ 360°-JEPA-C (one pass) | 53.19 | 51.82 | 84.09 | 0.2617 | 0.1379 | 86.86 | 79.16 |
| MTPano-408k (host) | 52.86 | 44.83 | 80.64 | 0.2739 | 0.1456 | 86.33 | 78.41 |
| \+ 360°-JEPA-C (one pass) | 53.08 | 50.92 | 81.05 | 0.2647 | 0.1453 | 85.79 | 78.66 |

Table 29. Frozen Base-scale (and I-JEPA-H) checkpoints alongside one-pass DINOv3-B panoramic distillation.

| Encoder / objective | Upright | Rotated | Depth δ1\\delta\_{1} | Room | PCK@.10 |
| --- | --- | --- | --- | --- | --- |
| Random initialization | 11.15 | 8.33 | 36.95 | 66.76 | 63.03 |
| MAE-B | 30.50 | 18.37 | 53.65 | 80.70 | 65.51 |
| iBOT-B | 36.67 | 23.23 | 55.58 | 85.25 | 75.68 |
| DINO-B | 34.29 | 21.72 | 53.81 | 81.77 | 73.45 |
| DINOv2-B | 43.21 | 31.09 | 64.99 | 88.20 | 76.67 |
| I-JEPA-H | 27.96 | 15.08 | 53.60 | 80.70 | 75.93 |
| DINOv3-B | 48.06 | 38.85 | 63.96 | 83.91 | 76.18 |
| DINOv3-B + panoramic distillation | 48.14 | 43.97 | 68.78 | 86.06 | 75.43 |
| V-JEPA 2.1-B | 39.91 | 25.12 | 65.39 | 83.38 | 76.18 |

## Appendix E Additional Predictive Objective Studies

### E.1. Short-Budget Geometry, Relational Targets, and Seam Studies

Table 30. Matched 17k ViT-B task-geometry study (one pass, 532532 updates). Each run keeps 256256 visible sites and supervises 128128 hidden sites plus visible sites on 256×512256\\times 512 ERP (cross-projection encodes visible perspective cube faces independently).

| Prediction task | Upright | Rotated | δ1\\delta\_{1} | RMSE (m) | Top-1 | PCK@.10 |
| --- | --- | --- | --- | --- | --- | --- |
| Vanilla JEPA | 40.88 | 26.51 | 66.33 | 0.68 | 83.91 | 70.72 |
| Dense cross-rotation | 41.67 | 36.02 | 57.92 | 0.72 | 84.18 | 75.19 |
| Spherical context | 40.72 | 26.14 | 66.28 | 0.68 | 83.65 | 70.97 |
| Near extrapolation | 40.67 | 25.40 | 63.36 | 0.70 | 83.11 | 71.46 |
| Far extrapolation | 39.97 | 24.57 | 62.50 | 0.71 | 83.65 | 70.72 |
| Cross-projection | 38.27 | 23.86 | 66.14 | 0.72 | 83.65 | 73.70 |

##### Pairwise feature-difference targets.

Adding an auxiliary pairwise feature-difference loss (weight 0.250.25) improves depth δ1\\delta\_{1} across all tested angular ray separations without favoring a unique pair distance (Table [31](https://arxiv.org/html/2612.22573#A5.T31 "Table 31 ‣ Pairwise feature-difference targets. ‣ E.1. Short-Budget Geometry, Relational Targets, and Seam Studies ‣ Appendix E Additional Predictive Objective Studies ‣ 360°-JEPA: Latent Prediction Is All You Need")). Across seeds 42, 43, and 44, adjacent and re-paired differences raise depth δ1\\delta\_{1} by +1.24±0.80+1.24\\pm 0.80 and +1.88±0.86+1.88\\pm 0.86 points while changing rotated mIoU by −0.13-0.13 and −0.19-0.19.

Table 31. Angular separation of paired rays in the auxiliary feature-difference target (ViT-L). Angles specify paired target rays rather than camera tilt.

| Target | Upright | Rotated | δ1\\delta\_{1} | AbsRel | PCK@.10 |
| --- | --- | --- | --- | --- | --- |
| Absolute only | 47.93 | 46.20 | 76.69 | 0.1729 | 77.67 |
| 10∘ | 47.95 | 46.24 | 77.70 | 0.1729 | 77.42 |
| 45∘ | 48.10 | 46.33 | 77.56 | 0.1726 | 77.42 |
| 90∘ | 47.70 | 46.11 | 77.40 | 0.1763 | 76.92 |
| 135∘ | 47.55 | 45.90 | 77.02 | 0.1794 | 77.17 |
| 175∘ | 47.83 | 46.16 | 77.09 | 0.1775 | 76.67 |
| Mixed ranges | 47.78 | 46.03 | 77.57 | 0.1754 | 76.92 |

##### Residual, multi-frame, and regularizer controls.

In same-frame controls on ViT-L (85​k85\\mathrm{k}, 2,6562{,}656 updates; Table [32](https://arxiv.org/html/2612.22573#A5.T32 "Table 32 ‣ Residual, multi-frame, and regularizer controls. ‣ E.1. Short-Budget Geometry, Relational Targets, and Seam Studies ‣ Appendix E Additional Predictive Objective Studies ‣ 360°-JEPA: Latent Prediction Is All You Need")), alternative relational targets reach at most 35.5435.54 rotated mIoU (aligned vs. shuffled context differences give 35.4035.40 vs. 35.3135.31). Under cross-rotation, combining two teacher frames yields 44.0444.04 (equal weights) and 44.2344.23 (latitude weights) rotated mIoU versus 46.1346.13 for a single teacher frame. Predicting full-sphere minus hemisphere _context-gain_ residuals raises depth δ1\\delta\_{1} from 76.74%76.74\\% to 78.85%78.85\\% but reduces rotated mIoU (46.14→41.7546.14\\to 41.75) and scene Top-1 (88.47%→81.77%88.47\\%\\to 81.77\\%), whereas a matched auxiliary absolute-feature head retains 78.51%78.51\\% depth and 45.7145.71 rotated mIoU. Adding prototype distillation to ViT-L regression raises room Top-1 (88.47%→89.54%88.47\\%\\to 89.54\\%) while reducing rotated mIoU (46.14→44.1046.14\\to 44.10). In a 100​k100\\mathrm{k}-image shared-weight detached experiment, ordinary and spherical SIGReg ( [Balestriero and LeCun, 2025](https://arxiv.org/html/2612.22573#bib.bib5 "")) yield 60.55%60.55\\% and 62.56%62.56\\% depth δ1\\delta\_{1} versus 68.82%68.82\\% without regularization, while backpropagating into a shared target without regularization reduces rotated mIoU to 2.302.30.

Table 32. Target construction controls on ViT-L (85k panoramas, 4 GPUs, 2,6562{,}656 updates). Upper block predicts in a shared frame; lower block transports targets across frames.

|     |     |     |     |     |     |     |
| --- | --- | --- | --- | --- | --- | --- |
| Target construction | Upright | Rotated | δ1\\delta\_{1} | RMSE | AbsRel | Top-1 |
| Same-frame point target | 45.55 | 35.21 | 73.45 | 0.3085 | 0.1806 | 86.06 |
| Random pairs | 45.90 | 34.84 | 71.71 | 0.3123 | 0.1817 | 87.40 |
| Ring pairs | 45.98 | 35.54 | 72.42 | 0.3122 | 0.1799 | 86.86 |
| Aligned context difference | 45.46 | 35.40 | 71.76 | 0.3181 | 0.1855 | 86.86 |
| Shuffled context difference | 45.39 | 35.31 | 72.28 | 0.3150 | 0.1865 | 86.86 |
| Cross-rotation point target | 47.85 | 46.13 | 76.82 | 0.2962 | 0.1739 | 88.20 |
| Four-point footprint | 47.79 | 45.81 | 76.17 | 0.2994 | 0.1747 | 88.47 |
| Adjacent feature differences | 47.99 | 46.25 | 77.51 | 0.2960 | 0.1741 | 87.94 |
| Re-paired feature differences | 47.50 | 45.88 | 77.70 | 0.2948 | 0.1742 | 87.67 |
| Two teacher frames, equal weights | 45.44 | 44.04 | 76.68 | 0.2991 | 0.1729 | 87.67 |
| Two teacher frames, latitude weights | 45.82 | 44.23 | 76.23 | 0.3017 | 0.1748 | 87.94 |
| Teacher latitude, aligned | 48.05 | 46.44 | 75.80 | 0.3023 | 0.1773 | 88.47 |
| Teacher latitude, shifted | 47.91 | 46.16 | 77.00 | 0.2945 | 0.1732 | 88.47 |

##### Teacher field of view, seam diagnostics, and mask topology.

Restricting supervision to a random 90∘90^{\\circ} viewport with a full-ERP teacher reduces rotated mIoU from 46.1646.16 to 45.2045.20 and depth δ1\\delta\_{1} from 77.60%77.60\\% to 74.25%74.25\\%; rendering a perspective teacher for those rays further lowers rotated mIoU to 35.7735.77 and room Top-1 from 88.20%88.20\\% to 66.76%66.76\\% (Table [33](https://arxiv.org/html/2612.22573#A5.T33 "Table 33 ‣ Teacher field of view, seam diagnostics, and mask topology. ‣ E.1. Short-Budget Geometry, Relational Targets, and Seam Studies ‣ Appendix E Additional Predictive Objective Studies ‣ 360°-JEPA: Latent Prediction Is All You Need")). Replacing visible absolute targets with feature differences lowers depth (75.19%75.19\\%).

On unadapted V-JEPA (6464 panoramas, 73,72873{,}728 patches), same-ray cosine across a half-turn is 0.8110.811 within 15∘15^{\\circ} of the seam versus 0.9540.954 at 75∘75^{\\circ}–90∘90^{\\circ}; referenced against quarter-turn views on another 6464 images (12,28812{,}288 near-seam sites), near-seam, two-view mean, and far-seam cosines are 0.8360.836, 0.9490.949, and 0.9700.970. Averaging two half-turn teacher views improves upright IoU on 12 of 13 classes (up to +4.06+4.06 on sofas; student near-seam cosine rises 0.946→0.9680.946\\to 0.968 while cross-image cosine moves 0.587→0.6030.587\\to 0.603, a net +0.006+0.006 margin shift). Sampling one shifted teacher view takes 49.049.0 versus 63.8​min63.8\\,\\mathrm{min} and adds +0.94+0.94 upright mIoU (95%95\\% room-bootstrap interval \[0.51,1.43\]\[0.51,1.43\] over 7373 rooms; adding longitude loss weighting shifts upright/rotated mIoU by −0.65/−0.50-0.65/-0.50). In Table [34](https://arxiv.org/html/2612.22573#A5.T34 "Table 34 ‣ Teacher field of view, seam diagnostics, and mask topology. ‣ E.1. Short-Budget Geometry, Relational Targets, and Seam Studies ‣ Appendix E Additional Predictive Objective Studies ‣ 360°-JEPA: Latent Prediction Is All You Need"), pooling all supervised sites in one solid-angle loss adds +3.43+3.43 rotated mIoU and +6.39+6.39 depth points over masked-only supervision, while substituting contiguous hemisphere masks on 20%20\\% of samples changes upright mIoU by +0.58+0.58 (interval \[−0.02,1.32\]\[-0.02,1.32\]).

Table 33. Target and teacher field-of-view / seam variants (ViT-L, 85k, one pass).

| Variant | Upright | Rotated | δ1\\delta\_{1} | RMSE | AbsRel | Top-1 | PCK@.10 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Dense baseline | 47.99 | 46.16 | 77.60 | 0.2941 | 0.1731 | 88.20 | 77.67 |
| Sphere-centered target | 47.58 | 45.23 | 77.31 | 0.2929 | 0.1710 | 88.74 | 76.92 |
| Interpolated target | 48.02 | 46.39 | 76.00 | 0.3004 | 0.1755 | 89.01 | 77.42 |
| Masked difference, nearest visible anchor | 46.48 | 45.03 | 77.83 | 0.2956 | 0.1738 | 88.20 | 76.92 |
| Masked difference, same-latitude pairing | 46.72 | 45.03 | 76.06 | 0.3021 | 0.1743 | 88.20 | 76.43 |
| Absolute masked / relative visible | 47.67 | 45.45 | 75.19 | 0.3027 | 0.1800 | 88.74 | 77.42 |
| Full ERP teacher, viewport loss | 47.85 | 45.20 | 74.25 | 0.2991 | 0.1891 | 88.20 | 77.67 |
| Perspective teacher, viewport loss | 41.09 | 35.77 | 72.67 | 0.3104 | 0.1890 | 66.76 | 73.20 |
| Two half-turn views, aligned average | 48.78 | 46.79 | 73.84 | 0.3033 | 0.1799 | 87.67 | 77.67 |
| Two views, select farther from seam | 48.45 | 46.60 | 75.29 | 0.2994 | 0.1768 | 87.40 | 77.42 |
| One sampled teacher view | 48.93 | 47.01 | 75.66 | 0.2994 | 0.1748 | 88.20 | 77.67 |
| Sampled view + longitude weighting | 48.27 | 46.51 | 75.72 | 0.2988 | 0.1750 | 87.67 | 77.67 |

Table 34. Visible-site supervision and context geometry on ViT-L. Hemisphere rows replace four-block contexts on 20%20\\% of samples.

| Context and prediction target | Upright | Rotated | δ1\\delta\_{1} | Room | PCK@.05 |
| --- | --- | --- | --- | --- | --- |
| Four blocks, masked + 0.5 visible loss | 47.99 | 46.16 | 77.60 | 88.20 | 47.39 |
| Add feature differences | 47.65 | 45.96 | 77.14 | 88.47 | 47.39 |
| Include hemisphere contexts | 48.57 | 46.34 | 77.06 | 87.67 | 47.89 |
| Hemisphere contexts + differences | 47.91 | 46.26 | 76.34 | 88.47 | 48.64 |
| Four blocks, masked sites only | 46.68 | 42.97 | 70.51 | 88.74 | 49.38 |
| Four blocks, joint all-site loss | 47.69 | 46.40 | 76.90 | 87.94 | 48.39 |

### E.2. Schedule, Loss-Weight, Latitude, and Extrapolation Controls

Tables [35](https://arxiv.org/html/2612.22573#A5.T35 "Table 35 ‣ E.2. Schedule, Loss-Weight, Latitude, and Extrapolation Controls ‣ Appendix E Additional Predictive Objective Studies ‣ 360°-JEPA: Latent Prediction Is All You Need")– [39](https://arxiv.org/html/2612.22573#A5.T39 "Table 39 ‣ E.2. Schedule, Loss-Weight, Latitude, and Extrapolation Controls ‣ Appendix E Additional Predictive Objective Studies ‣ 360°-JEPA: Latent Prediction Is All You Need") report learning-rate schedules on V-JEPA-L, visible-loss weight λ\\lambda sweeps (+3.39+3.39 rotated mIoU from λ=0\\lambda=0 to 0.50.5, and +0.15+0.15 more at λ=1.0\\lambda=1.0), ViT-L latitude-grouped encoder agreement across 1212 checkpoints (cross-frame prediction raises polar 60∘60^{\\circ}–90∘90^{\\circ} cosine from 0.7040.704 to 0.8270.827 on DINOv3-P and 0.7320.732 to 0.8820.882 on DINOv3-C, with opposite-meridian margins 0.4230.423 and 0.3920.392), and rotation extrapolation to 135∘135^{\\circ} and 180∘180^{\\circ} when trained with maximum angle 90∘90^{\\circ}.

Table 35. Encoder learning-rate schedules on V-JEPA-initialized ViT-L (85k panoramas).

| Encoder schedule | Epoch | Upright | Rotated | δ1\\delta\_{1} | RMSE | AbsRel | Top-1 | PCK@.10 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Uniform 2×10−52\\times 10^{-5} | 5 | 46.70 | 45.39 | 67.24 | 0.3147 | 0.1948 | 83.65 | 76.67 |
| Uniform 2×10−52\\times 10^{-5} | 10 | 42.47 | 39.68 | 66.36 | 0.3301 | 0.2131 | 81.50 | 76.18 |
| Uniform 2×10−52\\times 10^{-5} | 15 | 41.42 | 38.85 | 65.90 | 0.3391 | 0.2139 | 83.38 | 75.93 |
| Uniform 2×10−52\\times 10^{-5} | 20 | 40.79 | 38.92 | 67.73 | 0.3278 | 0.2245 | 79.09 | 74.44 |
| Cosine + layer decay | 5 | 46.19 | 44.78 | 58.60 | 0.3422 | 0.2140 | 83.65 | 77.17 |
| Cosine + layer decay | 10 | 43.43 | 41.27 | 56.05 | 0.3565 | 0.2270 | 81.23 | 75.43 |
| Cosine + layer decay | 15 | 40.61 | 37.76 | 51.15 | 0.3789 | 0.2447 | 79.62 | 73.45 |
| Cosine + layer decay | 20 | 39.92 | 37.46 | 68.21 | 0.3405 | 0.1985 | 76.68 | 74.44 |
| Uniform 5×10−65\\times 10^{-6} | 1 | 48.08 | 45.22 | 76.33 | 0.3016 | 0.1741 | 87.94 | 77.42 |
| Uniform 5×10−65\\times 10^{-6} | 5 | 48.03 | 46.72 | 74.69 | 0.3002 | 0.1893 | 85.25 | 77.17 |
| Layer decay 0.750.75 | 1 | 46.58 | 40.82 | 76.87 | 0.3018 | 0.1774 | 87.40 | 77.67 |
| Layer decay 0.750.75 | 5 | 46.37 | 44.10 | 76.98 | 0.2941 | 0.1800 | 87.67 | 78.66 |

Table 36. Visible-site loss weight λ\\lambda on ViT-L (masked weight fixed at 11).

| Weight λ\\lambda | Upright | Rotated | δ1\\delta\_{1} |
| --- | --- | --- | --- |
| 0 | 46.69 | 42.73 | 72.30 |
| 0.10 | 47.25 | 44.74 | 73.69 |
| 0.25 | 47.82 | 45.61 | 76.49 |
| 0.50 | 47.85 | 46.13 | 76.82 |
| 1.00 | 47.61 | 46.27 | 77.62 |

Table 37. Cosine agreement between rotated and transported upright ViT-B encoder tokens by student latitude (4848 panoramas, 18k 10-epoch run). _Margin_ subtracts opposite-meridian cosine.

| Encoder | 00–30∘30^{\\circ} | 3030–60∘60^{\\circ} | 6060–90∘90^{\\circ} | Margin |
| --- | --- | --- | --- | --- |
| Original ViT-B | 0.815 | 0.816 | 0.795 | 0.101 |
| Dense cross-rotation ViT-B | 0.923 | 0.919 | 0.897 | 0.186 |

Table 38. Frozen ViT-L encoder agreement by student latitude (4848 held-out panoramas, 256×512256\\times 512, rotation seed 27 in \[0∘,90∘\]\[0^{\\circ},90^{\\circ}\]). _Margin_ subtracts 16-column opposite-meridian cosine.

| Encoder | 00–30∘30^{\\circ} | 3030–60∘60^{\\circ} | 6060–90∘90^{\\circ} | Margin |
| V-JEPA 2.1-L | 0.729 | 0.726 | 0.657 | 0.184 |
| Upright same-frame JEPA-L | 0.782 | 0.775 | 0.682 | 0.218 |
| Shared-rotation JEPA-L | 0.797 | 0.787 | 0.706 | 0.217 |
| Dense cross-rotation iBOT-L | 0.866 | 0.848 | 0.768 | 0.402 |
| Cross-rotation JEPA-L | 0.956 | 0.952 | 0.926 | 0.264 |
| DINOv3-L | 0.761 | 0.738 | 0.608 | 0.302 |
| DINOv3-L P same | 0.832 | 0.801 | 0.704 | 0.370 |
| DINOv3-L P cross | 0.896 | 0.884 | 0.827 | 0.423 |
| DINOv3-L C same | 0.866 | 0.843 | 0.732 | 0.321 |
| DINOv3-L C cross | 0.927 | 0.921 | 0.882 | 0.392 |
| MTPano-85k E1 (task-distilled ref.) | 0.794 | 0.776 | 0.730 | 0.360 |
| MTPano-140k (unadapted host ref.) | 0.807 | 0.795 | 0.756 | 0.297 |

Table 39. Rotation magnitude extrapolation along identical world rays (ViT-L, trained on \[0∘,90∘\]\[0^{\\circ},90^{\\circ}\]).

|  | mIoU | δ1\\delta\_{1} |
| Model | 90∘90^{\\circ} | 135∘135^{\\circ} | 180∘180^{\\circ} | 90∘90^{\\circ} | 135∘135^{\\circ} | 180∘180^{\\circ} |
| _Yaw_ |
| V-JEPA 2.1-L | 43.17 | 43.25 | 43.47 | 69.84 | 69.70 | 69.82 |
| Shared rotation JEPA-L | 44.27 | 44.40 | 44.53 | 70.41 | 70.68 | 70.94 |
| Dense cross-rotation iBOT-L | 48.02 | 48.07 | 48.18 | 72.35 | 72.29 | 71.84 |
| 360°-JEPA-L | 48.02 | 48.06 | 48.03 | 76.95 | 77.02 | 77.07 |
| _Pitch_ |
| V-JEPA 2.1-L | 5.69 | 8.15 | 16.68 | 27.90 | 27.92 | 52.34 |
| Shared rotation JEPA-L | 5.56 | 11.84 | 17.03 | 25.41 | 33.11 | 50.43 |
| Dense cross-rotation iBOT-L | 36.00 | 17.60 | 19.39 | 60.23 | 45.45 | 36.70 |
| 360°-JEPA-L | 39.73 | 19.35 | 21.58 | 58.15 | 42.93 | 45.73 |
| _Roll_ |
| V-JEPA 2.1-L | 6.64 | 9.23 | 16.73 | 23.55 | 29.09 | 52.34 |
| Shared rotation JEPA-L | 7.06 | 12.22 | 16.84 | 22.14 | 30.09 | 50.31 |
| Dense cross-rotation iBOT-L | 36.36 | 17.75 | 19.63 | 58.37 | 43.84 | 36.87 |
| 360°-JEPA-L | 40.95 | 19.72 | 21.51 | 56.33 | 42.28 | 46.10 |

## Appendix F Additional Main-Experiment Controls

### F.1. Additional Learning-Objective Comparisons

Tables [40](https://arxiv.org/html/2612.22573#A6.T40 "Table 40 ‣ F.1. Additional Learning-Objective Comparisons ‣ Appendix F Additional Main-Experiment Controls ‣ 360°-JEPA: Latent Prediction Is All You Need") and [41](https://arxiv.org/html/2612.22573#A6.T41 "Table 41 ‣ F.1. Additional Learning-Objective Comparisons ‣ Appendix F Additional Main-Experiment Controls ‣ 360°-JEPA: Latent Prediction Is All You Need") compare 360°-JEPA against masked RGB prediction (MAE), iBOT, iBOT + masked RGB, and same-frame JEPA controls at matched 85​k85\\mathrm{k}, 2,6562{,}656-update budgets starting from V-JEPA 2.1-L, DINOv3-L, and V-JEPA 2.1-B.

Table 40. Matched-exposure ViT-L comparison (85​k85\\mathrm{k} panoramas, one pass, 2,6562{,}656 updates). Stars (∗) denote three-seed means (seeds 42, 43, and 44); other rows report seed-42 endpoints.

| Model | Initialization | Pseudo-labels | Upright | Rotated | δ1\\delta\_{1} | Top-1 | PCK@.10 |
| _No panoramic adaptation_ |
| DINOv3-L | DINOv3-L | – | 51.00 | 46.08 | 67.25 | 84.99 | 77.42 |
| V-JEPA 2.1-L | V-JEPA 2.1-L | – | 43.26 | 28.88 | 69.99 | 86.33 | 76.18 |
| _One-pass panoramic adaptation_ |
| DINOv3-L distillation | DINOv3-L | No | 51.37 | 50.90 | 73.96 | 84.99 | 77.17 |
| 360°-JEPA-L | DINOv3-L | No | 51.33 | 49.82 | 77.87 | 86.06 | 75.68 |
| Masked RGB (MAE-L) | V-JEPA 2.1-L | No | 43.78 | 30.43 | 69.02 | 86.06 | 77.42 |
| iBOT-L | V-JEPA 2.1-L | No | 46.06 | 33.34 | 71.08 | 87.94 | 76.67 |
| iBOT + masked RGB-L | V-JEPA 2.1-L | No | 46.15 | 33.81 | 71.75 | 87.40 | 76.67 |
| Cross-rotation iBOT-L | V-JEPA 2.1-L | No | 45.91 | 42.20 | 69.20 | 88.20 | 78.16 |
| Dense cross-rotation iBOT-L∗ | V-JEPA 2.1-L | No | 47.72 | 44.06 | 73.41 | 88.38 | 76.84 |
| Pure Vanilla JEPA-L | V-JEPA 2.1-L | No | 43.08 | 30.68 | 65.72 | 86.86 | 73.95 |
| Upright same-frame JEPA-L∗ | V-JEPA 2.1-L | No | 45.86 | 34.79 | 72.68 | 87.22 | 77.50 |
| Shared rotation JEPA-L∗ | V-JEPA 2.1-L | No | 44.55 | 33.04 | 71.65 | 85.97 | 77.01 |
| 360°-JEPA-L∗ | V-JEPA 2.1-L | No | 48.18 | 46.69 | 74.40 | 88.20 | 77.42 |
| _Task-distilled pseudo-label reference (32-view specialist teachers, 512×1024512\\times 1024 student)_ |
| MTPano-85k E1 (trajectory ref.) | DINOv3-L | Yes | 52.63 | 47.41 | 77.61 | 87.13 | 77.92 |

On V-JEPA 2.1-L, _Pure Vanilla JEPA-L_ (symmetric 256×512256\\times 512 upright inputs, uniform patch loss) moves rotated mIoU from 28.8828.88 to 30.6830.68 (43.26→43.0843.26\\to 43.08 upright, 69.99%→65.72%69.99\\%\\to 65.72\\% depth), whereas adding asymmetric 384×768384\\times 768 teacher inputs and cos⁡ϕ\\cos\\phi weighting ( _Upright same-frame JEPA-L_) reaches 35.2335.23 rotated mIoU and 73.06%73.06\\% depth (34.79±0.3834.79\\pm 0.38 rotated over three seeds). Adding cross-rotation ( _360°-JEPA-L_) reaches 46.69±0.5646.69\\pm 0.56 rotated mIoU, ahead of three-seed _Dense cross-rotation iBOT-L_ (44.06±0.3444.06\\pm 0.34) in segmentation and depth. Starting from DINOv3-L (303.13​M303.13\\mathrm{M} parameters, retaining rotary coordinates on the 256256 visible patches with random coordinate rescaling disabled), continuous cross-rotation raises rotated mIoU from 46.0846.08 to 49.8249.82 and depth δ1\\delta\_{1} from 67.25%67.25\\% to 77.87%77.87\\% (51.33/49.8251.33/49.82 vs. 47.85/46.1347.85/46.13 mIoU for V-JEPA; AbsRel 0.17010.1701 vs. 0.17390.1739; RMSE 0.30490.3049 vs. 0.29620.2962; room Top-1 86.06%86.06\\% vs. 88.20%88.20\\%). Same-frame DINOv3-L distillation reaches 50.9050.90 rotated mIoU (0.92%0.92\\% vs. 3.60%3.60\\% relative drop) with lower depth (73.96%73.96\\%). Across ViT-B and ViT-L (Table [41](https://arxiv.org/html/2612.22573#A6.T41 "Table 41 ‣ F.1. Additional Learning-Objective Comparisons ‣ Appendix F Additional Main-Experiment Controls ‣ 360°-JEPA: Latent Prediction Is All You Need")), switching from upright same-frame to cross-rotation JEPA yields similar gains of +11.25+11.25 (ViT-B, 27.89→39.1427.89\\to 39.14; seed 43 repeat 27.0527.05) and +10.90+10.90 (ViT-L) rotated mIoU (+3.82/+2.23+3.82/+2.23 upright, +2.07/+3.76+2.07/+3.76 depth; same-frame DINOv3 distillation adds +5.13+5.13 on B and +4.82+4.82 on L).

Table 41. Controlled ViT-B objective comparison from V-JEPA 2.1-B (85​k85\\mathrm{k} manifest, 2,6562{,}656 updates, seed 42 plus seed-43 repeat).

| Encoder / objective | Upright | Rotated | Depth δ1\\delta\_{1} | Room | PCK@.10 |
| --- | --- | --- | --- | --- | --- |
| Masked RGB prediction | 37.14 | 25.31 | 64.62 | 83.11 | 74.94 |
| Same-frame iBOT | 41.52 | 29.22 | 70.29 | 84.18 | 75.19 |
| Same-frame iBOT + masked RGB | 41.69 | 29.78 | 66.77 | 83.38 | 74.94 |
| Same-frame JEPA (seed 42) | 39.77 | 27.89 | 69.64 | 82.57 | 76.43 |
| Same-frame JEPA (seed 43) | 39.18 | 27.05 | 69.20 | 83.38 | 75.93 |
| Cross-rotation iBOT | 42.48 | 36.32 | 67.74 | 84.99 | 75.43 |
| Dense cross-rotation iBOT | 43.95 | 38.38 | 70.89 | 84.72 | 76.18 |
| Masked-only cross-rotation JEPA | 41.96 | 36.38 | 66.12 | 85.25 | 77.17 |
| Cross-rotation JEPA | 43.59 | 39.14 | 71.71 | 85.25 | 75.93 |
| Cross-rotation JEPA + relative prediction | 43.39 | 39.12 | 72.92 | 84.18 | 75.68 |

### F.2. Additional Cross-Dataset Evaluations

Table [42](https://arxiv.org/html/2612.22573#A6.T42 "Table 42 ‣ F.2. Additional Cross-Dataset Evaluations ‣ Appendix F Additional Main-Experiment Controls ‣ 360°-JEPA: Latent Prediction Is All You Need") reports dataset-specific frozen probes for V-JEPA-initialized models alongside DINOv3-L and MTPano-85k. On indoor scenes, 360°-JEPA-L improves over V-JEPA 2.1-L by +5.05+5.05 mIoU on Structured3D and +1.91+1.91 on Matterport3D (reducing Stanford normal MAE from 55.02∘55.02^{\\circ} to 54.49∘54.49^{\\circ} and Structured3D normal MAE from 24.16∘24.16^{\\circ} to 23.76∘23.76^{\\circ}), while dense cross-rotation iBOT-L reaches 83.97%83.97\\% Structured3D depth δ1\\delta\_{1}. On synthetic driving panoramas (Deep360: 8-epoch head trained on 2,1002{,}100 frames and evaluated on 600600 frames across six episodes, 23.94​M23.94\\mathrm{M} valid directions up to 1,000​m1{,}000\\,\\mathrm{m}; Table [43](https://arxiv.org/html/2612.22573#A6.T43 "Table 43 ‣ F.2. Additional Cross-Dataset Evaluations ‣ Appendix F Additional Main-Experiment Controls ‣ 360°-JEPA: Latent Prediction Is All You Need")), 360°-JEPA-L improves over initialization (22.58%22.58\\% vs. 21.62%21.62\\%δ1\\delta\_{1}; RMSE 183.06183.06 vs. 203.29​m203.29\\,\\mathrm{m}) while upright same-frame JEPA-L reaches 25.94%25.94\\% (165.13​m165.13\\,\\mathrm{m} RMSE); rays between 999999 and 1,000​m1{,}000\\,\\mathrm{m} account for 70.5%70.5\\% of the squared error of 360°-JEPA-L.

Table 42. Cross-dataset frozen evaluation with dataset-specific heads. S3D: Structured3D; MP3D: Matterport3D.

|  | S3D | MP3D | Outdoor |
| --- | --- | --- | --- |
| Model | mIoU | δ1\\delta\_{1} | Normal MAE | mIoU | δ1\\delta\_{1} | SynPASS | DensePASS | Deep360 δ1\\delta\_{1} |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DINOv3-L | 50.14 | 77.09 | – | 32.52 | 57.71 | 36.33 | 38.74 | 9.36 |
| V-JEPA 2.1-L | 42.07 | 77.79 | 24.16 | 25.07 | 57.63 | 32.94 | 31.02 | 21.62 |
| Upright same-frame JEPA-L | 46.08 | 82.88 | – | 25.91 | 65.07 | 34.18 | 33.43 | 25.94 |
| Dense cross-rotation iBOT-L | 47.81 | 83.97 | 24.60 | 26.57 | 64.20 | 34.98 | 34.32 | 25.22 |
| 360°-JEPA-L | 47.11 | 78.76 | 23.76 | 26.97 | 64.23 | 34.96 | 33.84 | 22.58 |
| MTPano-85k E1 (task-distilled ref.) | 51.70 | 83.04 | – | 32.78 | 63.58 | 36.41 | 40.79 | – |

Table 43. Deep360 monocular depth up to 1,000​m1{,}000\\,\\mathrm{m}.

| Encoder | δ1\\delta\_{1} (%) | RMSE (m) | AbsRel |
| --- | --- | --- | --- |
| DINOv3-L | 9.36 | 464.80 | 2.159 |
| V-JEPA 2.1-L | 21.62 | 203.29 | 4.583 |
| Upright same-frame JEPA-L | 25.94 | 165.13 | 4.641 |
| Dense cross-rotation iBOT-L | 25.22 | 173.56 | 3.062 |
| 360°-JEPA-L | 22.58 | 183.06 | 3.634 |

### F.3. Mask Ratio and Projection Warp Formulation

##### Context mask ratio.

Varying quadrant masking across 0%,25%,50%,75%0\\%,25\\%,50\\%,75\\% (8×48\\times 4, 8×88\\times 8, or 8×128\\times 12 masked patches per quadrant; at 0%0\\%, all 512512 sites are visible under 0.5​D​(C)0.5\\,D(C)) for DINOv3-L continuous prediction (Table [44](https://arxiv.org/html/2612.22573#A6.T44 "Table 44 ‣ Context mask ratio. ‣ F.3. Mask Ratio and Projection Warp Formulation ‣ Appendix F Additional Main-Experiment Controls ‣ 360°-JEPA: Latent Prediction Is All You Need"); three-seed replication in Table [58](https://arxiv.org/html/2612.22573#A7.T58 "Table 58 ‣ G.10. Three-Seed Mask-Ratio and Feature-Equivariance Replications ‣ Appendix G Additional Experimental Results ‣ 360°-JEPA: Latent Prediction Is All You Need")) shows that with all patches visible (0%0\\%), cross-frame supervision raises rotated mIoU from 38.0838.08 to 48.1348.13. Adding 25%25\\%–75%75\\% masking raises cross-frame rotated mIoU further to 50.0650.06–50.3950.39, with 50%50\\% achieving the highest cross-frame upright mIoU (51.8051.80).

Table 44. DINOv3-L mask-ratio sweep (2,6562{,}656 updates).

| Mask | Visible | Frame | Upright | Rotated | GPU-h |
| --- | --- | --- | --- | --- | --- |
| 0% | 512 | Same | 43.17 | 38.08 | 1.16 |
| 0% | 512 | Cross | 48.52 | 48.13 | 1.21 |
| 25% | 384 | Same | 50.77 | 48.91 | 1.35 |
| 25% | 384 | Cross | 51.66 | 50.39 | 1.26 |
| 50% | 256 | Same | 51.84 | 49.33 | 1.23 |
| 50% | 256 | Cross | 51.80 | 50.07 | 1.22 |
| 75% | 128 | Same | 50.32 | 46.63 | 1.18 |
| 75% | 128 | Cross | 51.33 | 50.06 | 1.15 |

##### Local ERP projection deformation.

Away from the seam and poles, the composite raster warp π∘R∘π−1\\pi\\circ R\\circ\\pi^{-1} has a 2×22\\times 2 Jacobian whose singular values (σ1,σ2)(\\sigma\_{1},\\sigma\_{2}) measure local anisotropic shape distortion (log⁡(σ1/σ2)\\log(\\sigma\_{1}/\\sigma\_{2})) and area scaling (\|log⁡(σ1​σ2)\|\|\\log(\\sigma\_{1}\\sigma\_{2})\|). Appendix [I](https://arxiv.org/html/2612.22573#A9 "Appendix I Further Adaptation, Restoration, and Control Studies ‣ 360°-JEPA: Latent Prediction Is All You Need") stratifies matched test rays into distortion quintiles to examine feature cosine and segmentation accuracy at low versus high projection deformation.

## Appendix G Additional Experimental Results

All evaluations below retain the checkpoint weights and head-selection protocols of their respective studies.

##### Target frame and objective under DINOv3-L initialization.

Table [45](https://arxiv.org/html/2612.22573#A7.T45 "Table 45 ‣ Target frame and objective under DINOv3-L initialization. ‣ Appendix G Additional Experimental Results ‣ 360°-JEPA: Latent Prediction Is All You Need") reports all eleven downstream metrics for the controlled DINOv3-L 2×22\\times 2 factorial across seeds 42, 43, and 44 (2,6562{,}656 updates, 84,99284{,}992 shared-order presentations per seed; 8,1928{,}192 prototypes for P; no \[CLS\] token loss in any condition, unlike the earlier 50.9050.90-mIoU DINOv3 distillation baseline that included a \[CLS\] loss and masked-only patch targets). Switching to cross-frame prediction raises rotated mIoU by +1.21±1.02+1.21\\pm 1.02 points with probability targets and +1.19±0.52+1.19\\pm 0.52 points with continuous targets (interaction −0.02±0.93-0.02\\pm 0.93, changing sign across seeds). Under cross-frame supervision, probability targets attain higher rotated mIoU (51.5451.54 vs. 50.0450.04) and lower relative rotation drop (1.60%1.60\\% vs. 3.02%3.02\\%), while continuous targets attain higher fixed-head depth δ1\\delta\_{1} (78.19%78.19\\% vs. 76.33%76.33\\%).

Table 45. Full DINOv3-L target-frame and patch-target comparison (mean ±\\pm sample SD across training seeds 42, 43, 44; fixed final heads).

|  | Probability target | Continuous target |
| --- | --- | --- |
| Metric | Same frame | Cross-frame | Same frame | Cross-frame |
| --- | --- | --- | --- | --- |
| Upright mIoU | 52.02±0.5152.02\\pm 0.51 | 52.38±0.2652.38\\pm 0.26 | 51.47±0.3451.47\\pm 0.34 | 51.60±0.1951.60\\pm 0.19 |
| Rotated mIoU | 50.33±0.8450.33\\pm 0.84 | 51.54±0.6151.54\\pm 0.61 | 48.85±0.4348.85\\pm 0.43 | 50.04±0.2250.04\\pm 0.22 |
| Relative mIoU drop (%) | 3.25±1.043.25\\pm 1.04 | 1.60±0.671.60\\pm 0.67 | 5.08±0.225.08\\pm 0.22 | 3.02±0.633.02\\pm 0.63 |
| Depth δ1\\delta\_{1} (%) | 75.14±1.4275.14\\pm 1.42 | 76.33±0.9976.33\\pm 0.99 | 77.62±0.8077.62\\pm 0.80 | 78.19±0.1078.19\\pm 0.10 |
| Depth RMSE | 0.3078±0.00580.3078\\pm 0.0058 | 0.3042±0.00450.3042\\pm 0.0045 | 0.3032±0.00300.3032\\pm 0.0030 | 0.3037±0.00060.3037\\pm 0.0006 |
| Depth AbsRel | 0.1752±0.00440.1752\\pm 0.0044 | 0.1722±0.00290.1722\\pm 0.0029 | 0.1718±0.00310.1718\\pm 0.0031 | 0.1704±0.00220.1704\\pm 0.0022 |
| Scene top-1 (%) | 87.04±0.1587.04\\pm 0.15 | 86.68±0.4186.68\\pm 0.41 | 86.51±0.4186.51\\pm 0.41 | 85.52±0.4685.52\\pm 0.46 |
| PCK@.05 | 49.05±0.6249.05\\pm 0.62 | 48.97±0.5748.97\\pm 0.57 | 47.64±0.6647.64\\pm 0.66 | 48.80±0.5248.80\\pm 0.52 |
| PCK@.10 | 76.76±0.1476.76\\pm 0.14 | 77.01±0.6277.01\\pm 0.62 | 75.52±0.3875.52\\pm 0.38 | 75.35±0.5275.35\\pm 0.52 |

##### Matched ERP seam versus center evaluation.

Applying eight horizontal cyclic shifts spaced by 45∘45^{\\circ} to all 373373 Area 5 test panoramas places identical labeled surfaces in both seam and center regions. Periodic interpolation reduces the seam penalty even on unadapted encoders, and adapted ViT-L exhibits a smaller border-readout penalty (−1.33-1.33, or −1.11-1.11 under periodic interpolation) than unadapted ViT-L (−2.29-2.29) or MTPano-140k (−1.86-1.86).

Table 46. Matched seam and center mIoU across 45∘45^{\\circ} cyclic shifts on 373373 Area 5 panoramas.

| Encoder | Border seam | Center | Difference | Periodic seam | Center | Difference |
| --- | --- | --- | --- | --- | --- | --- |
| Original ViT-B | 38.31 | 40.13 | -1.82 | 38.52 | 40.13 | -1.61 |
| Original ViT-L | 41.16 | 43.45 | -2.29 | 41.44 | 43.45 | -2.01 |
| Adapted ViT-L | 47.00 | 48.33 | -1.33 | 47.22 | 48.33 | -1.11 |
| MTPano-140k | 51.26 | 53.12 | -1.86 | 51.57 | 53.12 | -1.55 |

##### Downstream label budget, data diversity, and feature extraction resolution.

With 128128 labeled training panoramas, dense cross-rotation retains a +4.03+4.03-point upright mIoU lead over shared rotation (+3.46+3.46 with all 1,0001{,}000 images). In the repeated-17​k17\\mathrm{k} ViT-L study, fixing each image’s orientation across epochs lowers rotated mIoU from 46.9046.90 to 45.7545.75 and zero-shot Structured3D mIoU by −2.81-2.81 points (building interval \[−3.15,−2.45\]\[-3.15,-2.45\]; Matterport3D +0.08+0.08, \[−0.26,0.56\]\[-0.26,0.56\]). Increasing Holo360D pose coverage gives 46.3646.36 rotated mIoU and 75.92%75.92\\% depth δ1\\delta\_{1} (vs. 75.20%75.20\\% for repeated 17​k17\\mathrm{k}), and Structured3D subsets of 2,0112{,}011 and 2,9772{,}977 scenes yield 46.6646.66 and 46.5546.55 rotated mIoU. On a student trained at height 256256, raising readout height to 384384 changes mIoU from 44.8144.81 to 48.0048.00 and depth δ1\\delta\_{1} from 75.09%75.09\\% to 74.38%74.38\\%; exporting the EMA teacher in a separate ViT-L run raises rotated mIoU from 46.2546.25 to 46.8346.83 and depth from 77.43%77.43\\% to 77.69%77.69\\%.

Table 47. Area 5 upright mIoU across labeled subset budgets (128128-image subset SD vs. full 1,0001{,}000-image split).

| Encoder | 128 images | Subset SD | 1,000 images |
| --- | --- | --- | --- |
| Dense cross-rotation | 45.85 | 1.40 | 47.86 |
| Shared rotation | 41.82 | 0.66 | 44.39 |
| Original V-JEPA-L | 39.92 | 1.00 | 43.28 |
| MTPano-140k | 52.25 | 0.52 | 52.68 |

##### ViT-G continuation, backbone fine-tuning, depth head capacity, and DDP sync.

One 85​k85\\mathrm{k} pass on ViT-G raises rotated mIoU from 27.8727.87 to 41.6841.68 and depth δ1\\delta\_{1} from 70.48%70.48\\% to 76.67%76.67\\%. On our locally trained 100-epoch EquiSSL checkpoint, linear probing of the 162162-node bottleneck yields 7.707.70 upright and 7.347.34 rotated mIoU versus 47.8547.85 and 46.2346.23 for 85​k85\\mathrm{k} ViT-L (multiscale and native-decoder comparisons appear in Sec. [G.8](https://arxiv.org/html/2612.22573#A7.SS8 "G.8. EquiSSL Spatial Features ‣ Appendix G Additional Experimental Results ‣ 360°-JEPA: Latent Prediction Is All You Need")). Full fine-tuning of V-JEPA-B (50-epoch head warm-up + 350-epoch backbone updates) yields 48.3248.32 and 45.9545.95 Area 5 mIoU at seeds 42 and 123 without panoramic pre-adaptation versus 45.8045.80 and 47.6347.63 with pre-adaptation. Replacing a linear depth head with a GELU head raises three-checkpoint mean δ1\\delta\_{1} from 77.67%77.67\\% to 84.78%84.78\\% on adapted ViT-L and from 81.70%81.70\\% to 89.55%89.55\\% on MTPano-140k. Synchronizing gradients only on the final microbatch raises 4-GPU throughput from 62.7162.71 to 77.05​img/s77.05\\,\\mathrm{img/s} on RTX PRO 6000 (55.14→55.7855.14\\to 55.78 on A100).

### G.1. Frozen Image Encoders from Released Models

Table [48](https://arxiv.org/html/2612.22573#A7.T48 "Table 48 ‣ G.1. Frozen Image Encoders from Released Models ‣ Appendix G Additional Experimental Results ‣ 360°-JEPA: Latent Prediction Is All You Need") evaluates five released encoders without panoramic continuation—ResNeXt-101 64×464\\times 4d (ImageNet-1K final convolutional stage), Depth Anything 3 Base and Large-1.1 (bilinearly resized to multiples of patch size 14 in single-image mode), VGGT-Ω\\Omega 416 (single-image ViT prior to multi-view aggregation), and SAM 3.1 (visual trunk on aspect-padded 1008×10081008\\times 1008 squares cropped back to 504×1008504\\times 1008)—bilinearly sampled onto a common H/16×W/16H/16\\times W/16 grid under frozen heads. At comparable parameter counts (≈304​M\\approx 304\\mathrm{M}), VGGT-Ω\\Omega exceeds DA3-Large-1.1 by +15.19+15.19 rotated mIoU (32.7432.74 vs. 17.5517.55), and MTPano-140k has the smallest rotation drop (12.59%12.59\\%).

Table 48. Frozen transfer across six panoramic tasks for five unadapted image encoders alongside MTPano-140k.

|  | ResNeXt-101 | DA3 | DA3 | VGGT-Ω\\Omega | SAM 3.1 | MTPano |
| --- | --- | --- | --- | --- | --- | --- |
|  | 64×464\\times 4d | Base | Large-1.1 | 416 |  | 140k |
| --- | --- | --- | --- | --- | --- | --- |
| Encoder (M parameters) | 81.4 | 86.6 | 304.4 | 303.2 | 446.2 | – |
| --- | --- | --- | --- | --- | --- | --- |
| Upright mIoU | 24.81 | 30.41 | 31.75 | 46.07 | 48.98 | 52.68 |
| Rotated mIoU | 17.16 | 17.47 | 17.55 | 32.74 | 38.74 | 46.05 |
| Relative drop (%) | 30.82 | 42.57 | 44.73 | 28.93 | 20.91 | 12.59 |
| Depth δ1\\delta\_{1} | 46.85 | 64.96 | 44.48 | 68.71 | 66.91 | 80.29 |
| Depth RMSE | 0.5122 | 0.3414 | 0.4368 | 0.3292 | 0.3259 | 0.2772 |
| Depth AbsRel | 0.3175 | 0.2179 | 0.4113 | 0.1871 | 0.2257 | 0.1485 |
| Scene top-1 | 83.11 | 72.39 | 78.55 | 85.25 | 85.79 | 87.13 |
| PCK@.05 | 39.70 | 44.17 | 40.45 | 46.15 | 46.40 | 52.61 |
| PCK@.10 | 71.96 | 73.70 | 72.21 | 74.94 | 78.16 | 79.40 |

### G.2. Panoramic Continuation Across Sixteen Released Backbones

Each of the sixteen adaptation runs in Sec. [5.4.1](https://arxiv.org/html/2612.22573#S5.SS4.SSS1 "5.4.1. Generality Across Visual Encoders ‣ 5.4. 360RepBench Results and Generality ‣ 5. Experiments ‣ 360°-JEPA: Latent Prediction Is All You Need") uses the ordered 85​k85\\mathrm{k} inventory, and 2,6562{,}656 updates of batch 32 (84,99284{,}992 presentations), minimizing solid-angle latent L1L\_{1} error (1.01.0 masked + 0.50.5 visible, 50%50\\% quadrant masking, 256×512256\\times 512 student, 384×768384\\times 768 upright EMA teacher, encoder LR 2×10−52\\times 10^{-5}, predictor LR 10−410^{-4}, weight decay 0.040.04, EMA 0.9960.996, 12-layer width-384 predictor initialized from size-compatible V-JEPA predictor weights where available). Backbone masking interfaces preserve native positional encodings: DINOv3 and VGGT-Ω\\Omega retain prefix tokens and rotary coordinates of visible patches; DINOv2 and I-JEPA-H/14 resize to 224×448224\\times 448 (336×672336\\times 672 teacher) and pass visible tokens; MAE, DINO, and iBOT retain native positional interpolation; DA3 masks pixels at patch-14 multiples; ResNeXt-101 masks pixels with frozen BatchNorm statistics; and SAM 3.1 uses normalized 1008×10081008\\times 1008 square inputs, crops valid ERP features, and uses an unfused student MLP for backpropagation.

Table 49. Single-seed downstream scores across sixteen released backbones after one pass of 85k continuous cross-frame adaptation.

| Encoder | Upright | Rotated | δ1\\delta\_{1} | Top-1 | PCK@.05 | Δ\\Delta rotated |
| --- | --- | --- | --- | --- | --- | --- |
| V-JEPA 2.1-B | 43.59 | 39.14 | 71.71 | 85.25 | 43.92 | +14.02 |
| V-JEPA 2.1-L | 47.85 | 46.13 | 76.82 | 88.20 | 47.64 | +17.25 |
| DINOv3-L | 51.80 | 50.07 | 78.09 | 85.79 | 48.64 | +3.99 |
| DINOv3-B | 48.77 | 46.60 | 74.05 | 85.25 | 45.41 | +7.76 |
| DINOv2-B | 43.89 | 42.06 | 68.86 | 86.06 | 44.91 | +10.97 |
| DINOv2-L | 44.77 | 43.84 | 75.75 | 86.06 | 45.16 | +7.53 |
| MAE-B | 30.44 | 24.56 | 57.78 | 63.00 | 39.21 | +6.20 |
| MAE-L | 32.02 | 27.72 | 60.90 | 76.41 | 40.94 | +8.02 |
| DINO-B | 29.80 | 26.17 | 52.70 | 71.31 | 38.71 | +4.46 |
| iBOT-B | 33.28 | 30.46 | 55.84 | 75.07 | 39.95 | +7.22 |
| I-JEPA-H/14 | 31.33 | 28.31 | 59.71 | 73.46 | 38.96 | +13.23 |
| DA3-Base | 31.33 | 22.08 | 63.84 | 68.36 | 43.92 | +4.62 |
| DA3-Large 1.1 | 21.40 | 15.96 | 26.95 | 47.99 | 33.25 | -1.58 |
| ResNeXt-101 | 26.83 | 23.70 | 47.50 | 82.04 | 42.43 | +6.54 |
| VGGT-Ω\\Omega | 51.29 | 49.74 | 80.01 | 84.18 | 46.40 | +17.00 |
| SAM 3.1 | 49.42 | 48.07 | 74.05 | 87.94 | 46.15 | +9.32 |

### G.3. Variations on Cross-Frame Probability Targets

Starting from DINOv3-L 360°-JEPA-P (8,1928{,}192 prototypes, student/teacher temperatures 0.10/0.040.10/0.04, center momentum 0.950.95, loss weights 1.01.0 masked / 0.50.5 visible), we screen five variants at seed 42 and replicate two at seeds 43 and 44: _Frozen Gram_ (matching pairwise cosine similarities among visible student tokens to an additional frozen DINOv3 encoder at aligned rays, scaled to an initial gradient RMS ratio of 0.10.1), _Joint L1_ (+0.5+0.5 continuous aligned loss), _Probability interpolation_ (computing teacher probabilities on the native grid prior to spherical interpolation), _25% upright_ student rotation mixing, and student-versus-EMA readout from a common trajectory replay. Across seeds 42, 43, and 44, Frozen Gram and Probability interpolation change upright mIoU by +0.07±0.33+0.07\\pm 0.33 and +0.11±0.35+0.11\\pm 0.35 over 360°-JEPA-P (51.72±0.1451.72\\pm 0.14 and 51.82±0.2351.82\\pm 0.23 rotated mIoU; 76.96±0.54%76.96\\pm 0.54\\% and 75.09±1.94%75.09\\pm 1.94\\% depth δ1\\delta\_{1}).

Table 50. Cross-frame probability-target variants on DINOv3-L.

| Variant | Upright | Rotated | δ1\\delta\_{1} | Top-1 | PCK@.05 |
| --- | --- | --- | --- | --- | --- |
| 360°-JEPA-P | 52.12 | 50.95 | 75.86 | 86.33 | 48.64 |
| Frozen Gram | 52.48 | 51.58 | 76.43 | 86.86 | 48.88 |
| Joint L1 | 52.25 | 51.10 | 76.70 | 86.33 | 49.13 |
| Probability interpolation | 52.62 | 51.87 | 72.89 | 86.06 | 48.14 |
| 25% upright | 52.37 | 50.85 | 77.64 | 86.60 | 49.88 |
| Replay student | 52.13 | 50.93 | 75.90 | 86.33 | 48.88 |
| Replay EMA teacher | 52.26 | 51.18 | 77.11 | 86.33 | 48.64 |

Table 51. Three-seed comparison (42, 43, 44) of 360°-JEPA-P, Frozen Gram, and Probability Interpolation alongside MTPano-140k.

| Metric | 360°-JEPA-P | Frozen Gram | Probability interpolation | MTPano-140k |
| --- | --- | --- | --- | --- |
| Upright mIoU | 52.38±0.2652.38\\pm 0.26 | 52.45±0.0852.45\\pm 0.08 | 52.49±0.1252.49\\pm 0.12 | 52.68 |
| Rotated mIoU | 51.54±0.6151.54\\pm 0.61 | 51.72±0.1451.72\\pm 0.14 | 51.82±0.2351.82\\pm 0.23 | 46.05 |
| Depth δ1\\delta\_{1} | 76.33±0.9976.33\\pm 0.99 | 76.96±0.5476.96\\pm 0.54 | 75.09±1.9475.09\\pm 1.94 | 80.29 |
| Scene top-1 | 86.68±0.4186.68\\pm 0.41 | 86.77±0.4186.77\\pm 0.41 | 86.68±0.5686.68\\pm 0.56 | 87.13 |
| PCK@.05 | 48.97±0.5748.97\\pm 0.57 | 49.30±0.3849.30\\pm 0.38 | 48.88±0.6648.88\\pm 0.66 | 52.61 |
| Depth RMSE | 0.3042±0.00450.3042\\pm 0.0045 | 0.3033±0.00230.3033\\pm 0.0023 | 0.3089±0.00530.3089\\pm 0.0053 | 0.2772 |
| Depth AbsRel | 0.1722±0.00290.1722\\pm 0.0029 | 0.1685±0.00360.1685\\pm 0.0036 | 0.1764±0.00450.1764\\pm 0.0045 | 0.1485 |
| PCK@.10 | 77.01±0.6277.01\\pm 0.62 | 76.92±0.4376.92\\pm 0.43 | 77.17±0.5077.17\\pm 0.50 | 79.40 |

### G.4. Early Checkpoints of 85k Task-Prior Adaptation

Our 85k MTPano reproduction initializes from DINOv3-L and trains DPT-based multi-task heads on equal-weighted semantic (InternImage), depth, and normal (MoGe) pseudo-labels generated across 3232 perspective views per panorama (85,00085{,}000 verified IDs; Adam LR 2×10−52\\times 10^{-5}, weight decay 5×10−65\\times 10^{-6}, polynomial schedule over 60,32860{,}328 steps, gradient clip 1010, 1,0001{,}000 warm-up updates, 8×48\\times 4 batch). Comparing epochs 1 (2,6562{,}656 updates) and 5 (13,28013{,}280 updates) against continuous JEPA runs initialized from V-JEPA 2.1-L (LR 5×10−65\\times 10^{-6}) and DINOv3-L shows that DINOv3-JEPA attains higher rotated mIoU (49.8249.82).

Table 52. Continuous 360°-JEPA from V-JEPA (V) and DINOv3 (D) at matched 85k adaptation epochs. Table [57](https://arxiv.org/html/2612.22573#A7.T57 "Table 57 ‣ G.9. Later Checkpoints of Task-Prior Adaptation ‣ Appendix G Additional Experimental Results ‣ 360°-JEPA: Latent Prediction Is All You Need") gives the corresponding MTPano measurements.

| Metric | V ep. 1 | V ep. 5 | D ep. 1 |
| --- | --- | --- | --- |
| Upright mIoU | 48.08 | 48.03 | 51.33 |
| Rotated mIoU | 45.22 | 46.72 | 49.82 |
| Relative drop (%) | 5.94 | 2.73 | 2.95 |
| Depth δ1\\delta\_{1} | 76.33 | 74.69 | 77.87 |
| Depth RMSE | 0.3016 | 0.3002 | 0.3049 |
| Depth AbsRel | 0.1741 | 0.1893 | 0.1701 |
| Scene top-1 | 87.94 | 85.25 | 86.06 |
| PCK@.05 | 48.39 | 46.15 | 48.88 |
| PCK@.10 | 77.42 | 77.17 | 75.68 |

### G.5. Cross-Dataset Transfer of One-Epoch MTPano-85k

Evaluating 8-epoch dataset-specific frozen heads (Structured3D 18,351/1,69718{,}351/1{,}697 positive finite depths; Matterport3D 6,946/1,8506{,}946/1{,}850 radial depths in (0.05,50)​m(0.05,50)\\,\\mathrm{m}; SynPASS 5,7005{,}700 train →690\\to 690 SynPASS / 100100 DensePASS test) records the reference transfer profile of one-epoch DINOv3-initialized perspective pseudo-label distillation (MTPano-85k) and released MTPano-140k alongside annotation-free V-JEPA-initialized 360°-JEPA-L (64.23%64.23\\% vs. 63.58%63.58\\% Matterport3D δ1\\delta\_{1}; host continuation results appear in Appendix [K](https://arxiv.org/html/2612.22573#A11 "Appendix K Continuation from Task-Distilled Panoramic Encoders ‣ 360°-JEPA: Latent Prediction Is All You Need")).

Table 53. Cross-dataset frozen transfer comparing V-JEPA-L + 85k, one-epoch MTPano-85k, and released MTPano-140k.

| Dataset and metric | V-JEPA-L + 85k | MTPano-85k | MTPano-140k |
| --- | --- | --- | --- |
| Structured3D mIoU | 47.11 | 51.70 | 55.22 |
| Structured3D δ1\\delta\_{1} (%) | 78.76 | 83.04 | 85.38 |
| Structured3D RMSE (m) | 0.3932 | 0.3609 | 0.3258 |
| Structured3D AbsRel | 0.1678 | 0.1441 | 0.1305 |
| Matterport3D mIoU | 26.97 | 32.78 | 33.43 |
| Matterport3D δ1\\delta\_{1} (%) | 64.23 | 63.58 | 68.35 |
| Matterport3D RMSE (m) | 1.8868 | 1.9945 | 1.9086 |
| Matterport3D AbsRel | 0.2431 | 0.2362 | 0.2222 |
| SynPASS mIoU | 34.96 | 36.41 | 36.93 |
| DensePASS mIoU | 33.84 | 40.79 | 40.65 |

### G.6. Frozen-Gram Prediction Alongside Panoramic Reference Checkpoints

We compare our Frozen-Gram DINOv3-L variant (Sec. [G.3](https://arxiv.org/html/2612.22573#A7.SS3 "G.3. Variations on Cross-Frame Probability Targets ‣ Appendix G Additional Experimental Results ‣ 360°-JEPA: Latent Prediction Is All You Need")) against EquiSSL, V-JEPA-initialized 360°-JEPA-C, MTPano-85k epochs 1 and 5, and released MTPano-140k. Across three independent adaptation seeds (42, 43, and 44), Frozen-Gram 360°-JEPA-P achieves 52.45±0.0852.45\\pm 0.08 upright mIoU, 51.72±0.1451.72\\pm 0.14 rotated mIoU, and 1.39±0.40%1.39\\pm 0.40\\% relative drop.

Table 54. Frozen readouts across released and reproduced panoramic models alongside Frozen-Gram 360°-JEPA-P (three-seed mean ±\\pm sample SD).

| Metric | EquiSSL | 360°-JEPA-C (V-JEPA) | MTPano-85k E1 | MTPano-85k E5 | MTPano-140k | Frozen-Gram (3 seeds) |
| --- | --- | --- | --- | --- | --- | --- |
| Upright mIoU | 7.70 | 47.85 | 52.63 | 52.48 | 52.68 | 52.45±0.0852.45\\pm 0.08 |
| Rotated mIoU | 7.34 | 46.13 | 47.41 | 46.98 | 46.05 | 51.72±0.1451.72\\pm 0.14 |
| Relative drop (%) | 4.59 | 3.60 | 9.90 | 10.49 | 12.59 | 1.39±0.401.39\\pm 0.40 |
| Depth δ1\\delta\_{1} | 34.60 | 76.82 | 77.61 | 75.94 | 80.29 | 76.96±0.5476.96\\pm 0.54 |
| Depth RMSE | 0.6416 | 0.2962 | 0.2987 | 0.3021 | 0.2772 | 0.3033±0.00230.3033\\pm 0.0023 |
| Depth AbsRel | 0.4513 | 0.1739 | 0.1591 | 0.1632 | 0.1485 | 0.1685±0.00360.1685\\pm 0.0036 |
| Scene top-1 | 43.70 | 88.20 | 87.13 | 86.60 | 87.13 | 86.77±0.4186.77\\pm 0.41 |
| PCK@.05 | 25.56 | 47.64 | 50.12 | 51.36 | 52.61 | 49.30±0.3849.30\\pm 0.38 |
| PCK@.10 | 52.61 | 77.42 | 77.92 | 78.16 | 79.40 | 76.92±0.4376.92\\pm 0.43 |

### G.7. Cross-Dataset Transfer

##### Cross-dataset ordering of 360°-JEPA-P and 360°-JEPA-C.

Across all ten Structured3D, Matterport3D, SynPASS, and DensePASS transfer metrics, one-pass 360°-JEPA-P scores higher than one-pass 360°-JEPA-C on DINOv3-L—including indoor depth—showing that C’s Stanford depth advantage does not generalize across datasets (Table [55](https://arxiv.org/html/2612.22573#A7.T55 "Table 55 ‣ Cross-dataset ordering of 360°-JEPA-P and 360°-JEPA-C. ‣ G.7. Cross-Dataset Transfer ‣ Appendix G Additional Experimental Results ‣ 360°-JEPA: Latent Prediction Is All You Need")).

Table 55. Cross-dataset transfer on DINOv3-L with dataset-specific frozen probes (RMSE in meters).

| Dataset and metric | DINOv3-L | \+ 360°-JEPA-P | \+ 360°-JEPA-C | MTPano-85k | MTPano-140k |
| --- | --- | --- | --- | --- | --- |
| Structured3D mIoU | 50.14 | 51.38 | 50.08 | 51.70 | 55.22 |
| Structured3D δ1\\delta\_{1} | 77.09 | 82.95 | 82.70 | 83.04 | 85.38 |
| Structured3D RMSE | 0.4226 | 0.3790 | 0.3813 | 0.3609 | 0.3258 |
| Structured3D AbsRel | 0.1799 | 0.1550 | 0.1577 | 0.1441 | 0.1305 |
| Matterport3D mIoU | 32.52 | 32.37 | 31.55 | 32.78 | 33.43 |
| Matterport3D δ1\\delta\_{1} | 57.71 | 64.13 | 64.04 | 63.58 | 68.35 |
| Matterport3D RMSE | 2.0226 | 1.9695 | 2.0142 | 1.9945 | 1.9086 |
| Matterport3D AbsRel | 0.2772 | 0.2437 | 0.2519 | 0.2362 | 0.2222 |
| SynPASS mIoU | 36.33 | 36.11 | 35.72 | 36.41 | 36.93 |
| DensePASS mIoU | 38.74 | 37.65 | 36.41 | 40.79 | 40.65 |

### G.8. EquiSSL Spatial Features

On our locally reproduced epoch-100 EquiSSL encoder (19,26719{,}267 Structured3D panoramas), interpolating four intermediate icosahedral stages plus the 162162-node bottleneck onto the common 16×3216\\times 32 ERP grid using inverse-distance weights over the three nearest nodes raises upright mIoU from 7.707.70 to 9.749.74 (23.3423.34 test mIoU when using its native 50-epoch spherical decoder) and lowers median direction-matching error from 7.96∘7.96^{\\circ} to 5.33∘5.33^{\\circ} (Table [56](https://arxiv.org/html/2612.22573#A7.T56 "Table 56 ‣ G.8. EquiSSL Spatial Features ‣ Appendix G Additional Experimental Results ‣ 360°-JEPA: Latent Prediction Is All You Need")), while ViT adaptations achieve much stronger dense segmentation.

Table 56. Frozen readouts at common evaluation directions comparing EquiSSL bottleneck and multiscale features with ViT adaptations.

| Encoder | Upright | Rotated | Match error (∘) |
| --- | --- | --- | --- |
| EquiSSL bottleneck | 7.70 | 7.34 | 7.96 |
| EquiSSL multiscale | 9.74 | 9.72 | 5.33 |
| DINOv3-L + 360°-JEPA-P | 52.12 | 50.95 | 29.76 |
| DINOv3-L + 360°-JEPA-C | 51.80 | 50.07 | 26.99 |
| MTPano-140k | 52.68 | 46.05 | 42.01 |
| MTPano-85k (epoch 1) | 52.63 | 47.41 | 38.51 |

### G.9. Later Checkpoints of Task-Prior Adaptation

Evaluating six checkpoints across the 60,32860{,}328-step (≈22.71\\approx 22.71-pass) MTPano-85k run alongside one-pass DINOv3-L 360°-JEPA-P (52.1252.12 upright and 50.9550.95 rotated mIoU: −0.51-0.51 and +3.53+3.53 vs. epoch-1 MTPano before rounding) shows that upright mIoU changes little (52.63→52.7052.63\\to 52.70) and rotated mIoU decreases from 47.4147.41 to 46.3946.39 (Table [57](https://arxiv.org/html/2612.22573#A7.T57 "Table 57 ‣ G.9. Later Checkpoints of Task-Prior Adaptation ‣ Appendix G Additional Experimental Results ‣ 360°-JEPA: Latent Prediction Is All You Need")).

Table 57. Frozen transfer across six MTPano-85k checkpoints alongside one-pass 360°-JEPA-P and released MTPano-140k.

|  |  | MTPano-85k | Released |
| --- | --- | --- | --- |
| Metric | 360°-JEPA-P | Ep. 1 | Ep. 5 | Ep. 10 | Ep. 15 | Ep. 20 | Final | MTPano-140k |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Upright mIoU | 52.12 | 52.63 | 52.48 | 52.48 | 52.56 | 52.62 | 52.70 | 52.68 |
| Rotated mIoU | 50.95 | 47.41 | 46.98 | 46.20 | 46.19 | 46.35 | 46.39 | 46.05 |
| Relative drop (%) | 2.25 | 9.90 | 10.49 | 11.97 | 12.12 | 11.92 | 11.98 | 12.59 |
| Depth δ1\\delta\_{1} | 75.86 | 77.61 | 75.94 | 73.74 | 72.37 | 75.03 | 74.74 | 80.29 |
| Depth RMSE | 0.3029 | 0.2987 | 0.3021 | 0.3102 | 0.3151 | 0.3095 | 0.3103 | 0.2772 |
| Depth AbsRel | 0.1755 | 0.1591 | 0.1632 | 0.1693 | 0.1725 | 0.1677 | 0.1691 | 0.1485 |
| Scene top-1 | 86.33 | 87.13 | 86.60 | 87.13 | 86.06 | 84.99 | 84.99 | 87.13 |
| PCK@.05 | 48.64 | 50.12 | 51.36 | 52.85 | 51.86 | 50.87 | 49.88 | 52.61 |
| PCK@.10 | 76.92 | 77.92 | 78.16 | 79.90 | 79.65 | 79.16 | 79.16 | 79.40 |

### G.10. Three-Seed Mask-Ratio and Feature-Equivariance Replications

Tables [58](https://arxiv.org/html/2612.22573#A7.T58 "Table 58 ‣ G.10. Three-Seed Mask-Ratio and Feature-Equivariance Replications ‣ Appendix G Additional Experimental Results ‣ 360°-JEPA: Latent Prediction Is All You Need") and [59](https://arxiv.org/html/2612.22573#A7.T59 "Table 59 ‣ G.10. Three-Seed Mask-Ratio and Feature-Equivariance Replications ‣ Appendix G Additional Experimental Results ‣ 360°-JEPA: Latent Prediction Is All You Need") report three-seed replications (seeds 42, 43, and 44) of the DINOv3-L continuous mask-ratio factorial (48.82±0.6348.82\\pm 0.63 vs. 39.24±2.4439.24\\pm 2.44 rotated mIoU for Cross vs. Same at 0%0\\% masking) and predictor-free latitude-grouped encoder feature agreement across DINOv3-L and V-JEPA 2.1-L adaptations.

Table 58. Three-seed DINOv3-L continuous mask-ratio study (2,6562{,}656 updates; mean ±\\pm sample SD across seeds 42, 43, and 44).

| Frame | Mask | Upright | Rotated | GPU-hours |
| --- | --- | --- | --- | --- |
| Same | 0% | 44.36 ±\\pm 2.27 | 39.24 ±\\pm 2.44 | 1.15 ±\\pm 0.01 |
| Same | 25% | 50.20 ±\\pm 0.50 | 47.66 ±\\pm 1.10 | 1.22 ±\\pm 0.12 |
| Same | 50% | 51.47 ±\\pm 0.34 | 48.85 ±\\pm 0.43 | 1.23 ±\\pm 0.01 |
| Same | 75% | 50.23 ±\\pm 0.14 | 46.81 ±\\pm 0.26 | 1.17 ±\\pm 0.03 |
| Cross | 0% | 49.17 ±\\pm 0.61 | 48.82 ±\\pm 0.63 | 1.19 ±\\pm 0.02 |
| Cross | 25% | 51.39 ±\\pm 0.86 | 50.39 ±\\pm 0.84 | 1.19 ±\\pm 0.07 |
| Cross | 50% | 51.60 ±\\pm 0.19 | 50.04 ±\\pm 0.22 | 1.19 ±\\pm 0.04 |
| Cross | 75% | 51.29 ±\\pm 0.04 | 49.77 ±\\pm 0.50 | 1.12 ±\\pm 0.02 |

Table 59. Three-seed predictor-free encoder feature agreement under bounded \[0∘,90∘\]\[0^{\\circ},90^{\\circ}\] rotation on 4848 panoramas (mean ±\\pm sample SD across seeds 42, 43, and 44).

| Adapted encoder | 00–30∘30^{\\circ} | 3030–60∘60^{\\circ} | 6060–90∘90^{\\circ} | Margin |
| --- | --- | --- | --- | --- |
| DINOv3-L + Same-frame P | 0.825 ±\\pm 0.007 | 0.792 ±\\pm 0.008 | 0.690 ±\\pm 0.012 | 0.362 ±\\pm 0.018 |
| DINOv3-L + 360°-JEPA-P | 0.897 ±\\pm 0.001 | 0.885 ±\\pm 0.001 | 0.828 ±\\pm 0.002 | 0.418 ±\\pm 0.023 |
| DINOv3-L + Same-frame C | 0.857 ±\\pm 0.008 | 0.834 ±\\pm 0.008 | 0.729 ±\\pm 0.014 | 0.316 ±\\pm 0.005 |
| DINOv3-L + 360°-JEPA-C | 0.923 ±\\pm 0.005 | 0.915 ±\\pm 0.006 | 0.872 ±\\pm 0.011 | 0.398 ±\\pm 0.005 |
| V-JEPA 2.1-L + Upright same-frame JEPA | 0.786 ±\\pm 0.008 | 0.778 ±\\pm 0.009 | 0.691 ±\\pm 0.017 | 0.214 ±\\pm 0.015 |
| V-JEPA 2.1-L + Shared-rotation JEPA | 0.790 ±\\pm 0.006 | 0.781 ±\\pm 0.005 | 0.707 ±\\pm 0.005 | 0.216 ±\\pm 0.003 |
| V-JEPA 2.1-L + Cross-rotation iBOT (360°-JEPA-P) | 0.867 ±\\pm 0.001 | 0.851 ±\\pm 0.002 | 0.773 ±\\pm 0.004 | 0.397 ±\\pm 0.006 |
| V-JEPA 2.1-L + 360°-JEPA-C | 0.956 ±\\pm 0.000 | 0.952 ±\\pm 0.000 | 0.926 ±\\pm 0.000 | 0.258 ±\\pm 0.007 |

## Appendix H Encoder Scaling Details

Table [60](https://arxiv.org/html/2612.22573#A8.T60 "Table 60 ‣ Appendix H Encoder Scaling Details ‣ 360°-JEPA: Latent Prediction Is All You Need") reports the six DINOv3 continuous cross-frame endpoints shown in Fig. [17](https://arxiv.org/html/2612.22573#acmlabel16 "Figure 17 ‣ 5.5. Scaling Panoramic Latent Prediction ‣ 5. Experiments ‣ 360°-JEPA: Latent Prediction Is All You Need") (R0R\_{0} is reconstructed from paired Δ​R\\Delta R gains; at 300​M300\\mathrm{M}, the matched same-frame checkpoint scores 49.3249.32 rotated mIoU).

Table 60. DINOv3 encoder scaling under the fixed 85k, one-pass continuous cross-frame recipe.R0R\_{0} denotes unadapted rotated mIoU and Δ​R\\Delta R the adaptation gain.

| Encoder | Params | Upright | Rotated | δ1\\delta\_{1} | R0R\_{0} | Δ​R\\Delta R |
| --- | --- | --- | --- | --- | --- | --- |
| S | 21M | 41.35 | 38.26 | 61.71 | 29.30 | +8.96 |
| S+ | 29M | 44.08 | 42.62 | 60.98 | 31.91 | +10.71 |
| B | 86M | 47.74 | 45.58 | 74.93 | 38.85 | +6.73 |
| L | 300M | 51.38 | 49.85 | 77.89 | 46.08 | +3.77 |
| H+ | 840M | 52.71 | 52.85 | 77.73 | 48.79 | +4.06 |
| 7B | 6.7B | 54.98 | 54.49 | 82.12 | 50.42 | +4.07 |

##### Fitting protocol.

For each metric independently, we minimize squared residuals over the five smaller encoders N∈{0.021,0.029,0.086,0.300,0.840}N\\in\\{0.021,\\allowbreak 0.029,\\allowbreak 0.086,\\allowbreak 0.300,\\allowbreak 0.840\\} subject to maxi≤5⁡Pi≤P∞≤100\\max\_{i\\leq 5}P\_{i}\\leq P\_{\\infty}\\leq 100, 0≤A≤10000\\leq A\\leq 1000, and 10−7≤α≤510^{-7}\\leq\\alpha\\leq 5 across nine initializations, and evaluate the unrounded curve at N=6.7N=6.7 (Table [61](https://arxiv.org/html/2612.22573#A8.T61 "Table 61 ‣ Fitting protocol. ‣ Appendix H Encoder Scaling Details ‣ 360°-JEPA: Latent Prediction Is All You Need")). Here P∞P\_{\\infty} is a curve-fitting parameter rather than a theoretical upper bound.

Table 61. Saturating power-law fits using only the five encoders up to 840M parameters, evaluated at 6.7B.

| Metric | P∞P\_{\\infty} | AA | α\\alpha | Predicted 7B | Measured 7B | Abs. error |
| --- | --- | --- | --- | --- | --- | --- |
| Upright mIoU | 55.31815 | 2.38499 | 0.45134 | 54.31 | 54.98 | 0.67 |
| Rotated mIoU | 60.07078 | 7.11926 | 0.27699 | 55.87 | 54.49 | 1.38 |
| Depth δ1\\delta\_{1} | 79.89904 | 1.01105 | 0.77403 | 79.67 | 82.12 | 2.45 |

### H.1. Matched Frame, Data, and Update Budgets Across Scales

Holding the 384384-width predictor, learning rates (2×10−52\\times 10^{-5} encoder, 10−410^{-4} predictor), batch size 3232, and downstream readouts fixed across DINOv3 sizes separates target frame, candidate pool size, and update count. Across all six sizes and all three paired seeds, cross-frame prediction improves rotated mIoU over same-frame prediction in every pair; the paired gap is largest on S–B because smaller encoders drop below initialization under same-frame adaptation at 2×10−52\\times 10^{-5} (38.85→20.3538.85\\to 20.35 on B), whereas L–7B improve even in the same frame (46.08→49.3246.08\\to 49.32 on L) and gain a further +0.91+0.91 to +2.98+2.98 points from cross-frame targets. Varying candidate pool size from 8,5008{,}500 to 140,000140{,}000 images at 84,99284{,}992 fixed presentations yields stable accuracy across scales (54.4954.49 vs. 54.4554.45 rotated mIoU on 7B at 85​k85\\mathrm{k} vs. 140​k140\\mathrm{k}). Extending constant-rate 2×10−52\\times 10^{-5} training to 26,56026{,}560 updates (1010 passes) lowers rotated mIoU across S–H+ (52.85→52.53→38.8652.85\\to 52.53\\to 38.86 at 1,5,101,5,10 passes on H+). On H+, widening the predictor from 384384 to 768768 at 2×10−52\\times 10^{-5} changes rotated mIoU from 52.8552.85 to 52.5152.51; on 7B, widening the predictor from 384384 to 1,0241{,}024 changes rotated mIoU from 54.4954.49 to 54.3554.35 and polar mIoU from 51.6851.68 to 53.2953.29.

Table 62. Effect of cross-frame target transport across DINOv3 scales (2,6562{,}656 updates). Left columns report rotated test mIoU; right columns report within-seed cross-minus-same differences across seeds 42, 43, and 44.

| Encoder | Original | Same | Cross | Δ42\\Delta\_{42} | Δ43\\Delta\_{43} | Δ44\\Delta\_{44} | Mean ±\\pm SD |
| --- | --- | --- | --- | --- | --- | --- | --- |
| S | 29.30 | 17.98 | 38.26 | 20.27 | 19.75 | 18.84 | 19.62 ±\\pm 0.72 |
| S+ | 31.91 | 19.03 | 42.62 | 23.59 | 24.12 | 22.18 | 23.30 ±\\pm 1.00 |
| B | 38.85 | 20.35 | 45.58 | 25.23 | 24.36 | 22.37 | 23.99 ±\\pm 1.47 |
| L | 46.08 | 49.32 | 49.85 | 0.52 | 0.83 | 1.38 | 0.91 ±\\pm 0.44 |
| H+ | 48.79 | 51.11 | 52.85 | 1.73 | 1.36 | 1.47 | 1.52 ±\\pm 0.19 |
| 7B | 50.42 | 51.93 | 54.49 | 2.56 | 3.22 | 3.15 | 2.98 ±\\pm 0.36 |

Table 63. Candidate data-pool size at 84,99284{,}992 fixed presentations. Entries report rotated test mIoU (%). Pools up to 42,50042{,}500 are nested source-stratified subsets of the 85​k85\\mathrm{k} pool. At all six sizes the 140k pool supplies 84,992 distinct images over 2,656 updates.

| Encoder | 8,500 | 17,000 | 42,500 | 85,000 | 140,000 |
| --- | --- | --- | --- | --- | --- |
| S | 37.87 | 38.00 | 37.77 | 38.26 | 38.01 |
| S+ | 41.23 | 41.85 | 42.07 | 42.62 | 41.98 |
| B | 44.89 | 44.66 | 45.20 | 45.58 | 45.01 |
| L | 50.23 | 49.97 | 50.82 | 49.85 | 52.03 |
| H+ | 52.92 | 53.03 | 52.83 | 52.85 | 52.48 |
| 7B | 54.19 | 54.56 | 54.11 | 54.49 | 54.45 |

Table 64. Cross-frame rotated test mIoU across optimizer updates on the 85k pool (constant 2×10−52\\times 10^{-5} encoder LR).

| Encoder | 664 | 1,328 | 2,656 | 5,312 | 13,280 | 26,560 |
| --- | --- | --- | --- | --- | --- | --- |
| S | 36.68 | 37.84 | 38.26 | 37.17 | 32.88 | 32.42 |
| S+ | 40.80 | 42.13 | 42.62 | 36.72 | 30.05 | 30.18 |
| B | 45.90 | 45.90 | 45.58 | 36.32 | 30.67 | 30.29 |
| L | 50.19 | 49.82 | 49.85 | 49.50 | 44.40 | 32.52 |
| H+ | 52.29 | 52.48 | 52.85 | 52.62 | 52.53 | 38.86 |
| 7B | 53.75 | 54.21 | 54.49 | 54.80 | 54.17 | 52.87 |

Table 65. Predictor width and encoder learning-rate sensitivity on H+ and 7B (one pass, Area 5 test mIoU).

| Encoder | Width | Encoder LR | Rotated | Upright | Polar |
| --- | --- | --- | --- | --- | --- |
| H+ | 384 | 2e-05 | 52.85 | 52.71 | 51.07 |
| H+ | 384 | 5e-06 | 52.28 | 52.40 | 48.30 |
| H+ | 384 | 2e-06 | 52.41 | 52.47 | 46.51 |
| H+ | 768 | 2e-05 | 52.51 | 52.72 | 51.06 |
| H+ | 768 | 5e-06 | 52.95 | 53.01 | 50.77 |
| H+ | 768 | 2e-06 | 52.92 | 52.67 | 49.33 |
| 7B | 384 | 2e-05 | 54.49 | 54.98 | 51.68 |
| 7B | 384 | 5e-06 | 53.84 | 54.29 | 51.92 |
| 7B | 384 | 2e-06 | 54.08 | 54.42 | 51.69 |
| 7B | 1024 | 2e-05 | 54.35 | 54.74 | 53.29 |
| 7B | 1024 | 5e-06 | 54.07 | 54.22 | 53.51 |
| 7B | 1024 | 2e-06 | 54.32 | 54.44 | 52.82 |

##### Training duration at 7B.

At one, two, five, and ten passes, the 7B encoder reaches 54.49, 54.80, 54.17, and 52.87 rotated mIoU. Among these budgets, two passes give the lowest median ray-matching error (7.79∘7.79^{\\circ}), while one pass gives the highest upright mIoU (54.9854.98). The two-, five-, and ten-pass checkpoints come from a single trajectory.

## Appendix I Further Adaptation, Restoration, and Control Studies

### I.1. TaskPrompter with Matched Panoramic Supervision

We train TaskPrompter-L/16 (initialized from official ImageNet-21k/1k 384px AugReg ViT-L/16 weights) on the ordered 85​k85\\mathrm{k} manifest and 150-class semantic, metric-depth, and surface-normal pseudo-labels used in MTPano-85k (256×512256\\times 512 inputs; loss weights 1,1,101,1,10; batch 32; Adam LR 10−510^{-5}, 0.90.9-power polynomial decay, weight decay 10−610^{-6}, gradient clip 1010). Freezing post-prompt shared patch tokens up to 40,00040{,}000 updates (1515 epochs plus 160160 updates), depth δ1\\delta\_{1} increases from 61.22%61.22\\% at epoch 1 to 65.06%65.06\\% at step 40,00040{,}000 and scene Top-1 peaks at epoch 1 (88.74%88.74\\%), while rotated mIoU stays between 31.6631.66 and 32.4632.46.

Table 66. TaskPrompter-L/16 frozen transfer across panoramic adaptation steps on the 85k pseudo-labeled corpus.

| Step | Upright | Rotated | δ1\\delta\_{1} | RMSE | AbsRel | Scene | Pose |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2656 | 42.36 | 31.66 | 61.22 | 0.3480 | 0.2265 | 88.74 | 76.67 |
| 13280 | 43.74 | 32.46 | 56.96 | 0.3513 | 0.2293 | 86.86 | 78.91 |
| 26560 | 44.79 | 31.96 | 62.93 | 0.3360 | 0.2133 | 86.33 | 77.92 |
| 39840 | 44.56 | 32.16 | 64.88 | 0.3283 | 0.2088 | 86.60 | 77.17 |
| 40000 | 44.59 | 32.20 | 65.06 | 0.3280 | 0.2081 | 86.60 | 77.17 |

### I.2. PanoEnhance-10K: A Dataset for Panoramic Image Enhancement

We contribute PanoEnhance-10K, a paired outdoor enhancement benchmark of 10,00010{,}000 distinct 512×1024512\\times 1024 CC BY-SA 4.0 street panoramas from 3,1403{,}140 Panoramax sequences, each paired with three pixel-aligned synthetic degradations— _rain_ (falling droplets, occlusion, and veiling), _fog_ (depth-dependent scattering from 12-view perspective radial depth capped at 65.5​m65.5\\,\\mathrm{m}), and _camera noise_ (Bayer sampling, shot/read noise, banding, pixel-response variation, demosaicing, and JPEG compression)—totaling 30,00030{,}000 pairs. Sequence-disjoint splits (8,000/1,000/1,0008{,}000/1{,}000/1{,}000 viewpoints; 24,000/3,000/3,00024{,}000/3{,}000/3{,}000 pairs) enforce ≥200​m\\geq 200\\,\\mathrm{m} within-split and ≥1​km\\geq 1\\,\\mathrm{km} cross-split camera spacing, hash-screened against our 100​k100\\mathrm{k} pretraining manifest with per-record checksums. Metadata identify the photographer, original source URL and license for each photograph and its adaptations. Spatial spacing and sequence isolation reduce near-duplicate viewpoints; the digest check detects exact file matches. A three-layer RGB sanity network (192192 training images, eight 64×6464\\times 64 crops, 250250 Adam updates) raises validation crop PSNR across 9696 panoramas from 22.8922.89 to 25.02​dB25.02\\,\\mathrm{dB} on rain, 12.4412.44 to 15.54​dB15.54\\,\\mathrm{dB} on fog, and 29.6429.64 to 31.18​dB31.18\\,\\mathrm{dB} on noise.

We benchmark unadapted DINOv3-L, epoch-100 EquiSSL, full-schedule MTPano-85k (60,32860{,}328 updates), and one-pass 360°-JEPA-P (2,6562{,}656 updates) on 256×512256\\times 512 degraded inputs (blocks 6, 12, 18, 24 for ViTs; four resampled spherical levels for EquiSSL on 16×3216\\times 32). All 2424 heads train for 8 epochs (4,0004{,}000 AdamW updates, batch 16, cosine LR 3×10−4→3×10−53\\times 10^{-4}\\to 3\\times 10^{-5}, one 128×128128\\times 128 solid-angle L1L\_{1} crop per image/epoch) and are evaluated on all 1,0001{,}000 test panoramas at 512×1024512\\times 1024 using either an _RGB-assisted_ residual head (Table [67](https://arxiv.org/html/2612.22573#A9.T67 "Table 67 ‣ I.2. PanoEnhance-10K: A Dataset for Panoramic Image Enhancement ‣ Appendix I Further Adaptation, Restoration, and Control Studies ‣ 360°-JEPA: Latent Prediction Is All You Need")) or a _feature-only_ coordinate head without pixel skip connections (Table [18](https://arxiv.org/html/2612.22573#A2.T18 "Table 18 ‣ B.1. Feature-Only Restoration ‣ Appendix B 360RepBench Reference Results ‣ 360°-JEPA: Latent Prediction Is All You Need")). With RGB assistance, 360°-JEPA-P improves PSNR over DINOv3-L by +0.07​dB+0.07\\,\\mathrm{dB} on rain and +0.10​dB+0.10\\,\\mathrm{dB} on fog (33.4833.48 vs. 33.51​dB33.51\\,\\mathrm{dB} on noise). With features alone, 360°-JEPA-P achieves the highest PSNR and SSIM among all four encoders on every task, gaining +0.32+0.32, +0.13+0.13, and +0.42​dB+0.42\\,\\mathrm{dB} over DINOv3-L on rain, fog (12.39→20.35​dB12.39\\to 20.35\\,\\mathrm{dB}), and noise, while comparison against input PSNR underscores the dominant role of direct pixel skip connections for high-frequency detail.

Table 67. RGB-assisted readout on PanoEnhance-10K (1,0001{,}000 test panoramas per task).

| Task | Encoder | PSNR | WS-PSNR | SSIM | WS-SSIM |
| --- | --- | --- | --- | --- | --- |
| Rain | Input | 22.61 | 20.97 | 0.8556 | 0.8079 |
|  | DINOv3-L | 32.33 | 30.87 | 0.9375 | 0.9179 |
|  | EquiSSL | 27.79 | 26.44 | 0.8927 | 0.8578 |
|  | MTPano-85k Final | 32.34 | 30.86 | 0.9379 | 0.9180 |
|  | 360°-JEPA-P | 32.40 | 30.95 | 0.9346 | 0.9140 |
| Fog | Input | 12.39 | 11.12 | 0.7546 | 0.7027 |
|  | DINOv3-L | 24.53 | 23.34 | 0.8919 | 0.8605 |
|  | EquiSSL | 18.07 | 16.76 | 0.8375 | 0.7899 |
|  | MTPano-85k Final | 24.26 | 23.02 | 0.8850 | 0.8488 |
|  | 360°-JEPA-P | 24.63 | 23.44 | 0.8886 | 0.8538 |
| Camera noise | Input | 29.85 | 29.62 | 0.8212 | 0.8243 |
|  | DINOv3-L | 33.51 | 32.83 | 0.9274 | 0.9168 |
|  | EquiSSL | 32.53 | 31.96 | 0.9074 | 0.8973 |
|  | MTPano-85k Final | 33.52 | 32.85 | 0.9275 | 0.9169 |
|  | 360°-JEPA-P | 33.48 | 32.81 | 0.9275 | 0.9169 |

### I.3. Additional Scaling and Long-Training Controls

At 7B, same-frame training gives rotated mIoUs of 51.93, 51.23 and 51.31 at seeds 42, 43 and 44. The paired cross-frame runs score 54.49, 54.45 and 54.46. The within-seed gain is 2.98±0.362.98\\pm 0.36 points (mean and sample standard deviation). On DINOv3-L, varying the constant encoder learning rate over 26,56026{,}560 updates (1010 passes, 14.1114.11 vs. 14.1614.16 GPU-hours) removes the long-run degradation seen at 2×10−52\\times 10^{-5}: at 5×10−75\\times 10^{-7}, accuracy increases monotonically to 52.1352.13 upright and 51.5151.51 rotated mIoU. Separately, pose-diversity sampling across 3,4613{,}461 Holo360D poses in 5858 scenes raises median nearest-neighbor pose distance from 0.760.76 to 2.112.11 while lowering 90th-percentile candidate-to-selected distance from 3.903.90 to 2.742.74.

Table 68. Long-training DINOv3-L segmentation across constant encoder learning rates. Top: upright / rotated Area 5 mIoU along three trajectories. Bottom: all nine rates after one and ten passes.

| Updates | 10−710^{-7} | 5×10−75\\times 10^{-7} | 2×10−52\\times 10^{-5} |
| --- | --- | --- | --- |
| 664 | 51.24 / 47.30 | 51.41 / 48.74 | 51.69 / 50.19 |
| 1328 | 51.35 / 47.90 | 51.57 / 49.40 | 51.56 / 49.82 |
| 2656 | 51.39 / 48.42 | 51.73 / 50.08 | 51.38 / 49.85 |
| 5312 | 51.47 / 48.96 | 51.82 / 50.49 | 50.58 / 49.50 |
| 7968 | 51.53 / 49.33 | 51.88 / 50.71 | – |
| 13280 | 51.58 / 49.71 | 51.97 / 51.02 | 45.68 / 44.40 |
| 21248 | 51.64 / 49.92 | 52.11 / 51.37 | – |
| 26560 | 51.65 / 49.99 | 52.13 / 51.51 | 33.76 / 32.52 |
| Encoder LR | Upright / rotated (1 pass) | Upright / rotated (10 passes) |  |
| 1e-07 | 51.39 / 48.42 | 51.65 / 49.99 |  |
| 5e-07 | 51.73 / 50.08 | 52.13 / 51.51 |  |
| 1e-06 | 51.82 / 50.53 | 52.57 / 52.02 |  |
| 2e-06 | 51.87 / 50.94 | 52.91 / 52.45 |  |
| 5e-06 | 52.13 / 51.30 | 49.43 / 48.60 |  |
| 1e-05 | 52.28 / 51.20 | 43.00 / 41.98 |  |
| 2e-05 | 51.38 / 49.85 | 33.76 / 32.52 |  |
| 5e-05 | 51.41 / 50.58 | 27.27 / 24.40 |  |
| 0.0001 | 50.36 / 49.63 | 29.44 / 28.68 |  |

##### Learning-rate schedules.

At the fixed encoder rate 2×10−62\\times 10^{-6}, increasing training from one to ten passes improves upright / rotated mIoU from 51.87 / 50.94 to 52.91 / 52.45. At the same peak rate and ten-pass budget, cosine decay lowers rotated mIoU to 52.11.

Table 69. Encoder learning-rate schedules on 85k panoramas after 26,560 updates. Fixed-rate counterparts appear in the preceding table.

| Peak LR | Schedule | Upright | Rotated |
| 2e-05 | Cosine to zero | 41.73 | 39.76 |
| 2e-05 | Cosine to 10% | 37.55 | 35.15 |
| 2e-05 | Linear | 41.33 | 39.31 |
| 2e-05 | Warmup + cosine | 41.05 | 39.58 |
| 2e-05 | Warmup + linear | 40.91 | 39.48 |
| 2e-05 | Exponential | 46.38 | 44.83 |
| 2e-05 | Step decay | 50.12 | 49.25 |
| 2e-05 | Warmup, stable, decay | 33.10 | 32.00 |
| 2e-05 | Inverse | 47.54 | 45.91 |
| 1e-06 | Cosine to 10% | 52.34 | 51.79 |
| 1e-06 | Warmup + cosine | 52.33 | 51.78 |
| 1e-06 | Warmup, stable, decay | 52.49 | 51.89 |
| 2e-06 | Cosine to 10% | 52.75 | 52.11 |
| 2e-06 | Warmup + cosine | 52.75 | 52.19 |
| 2e-06 | Warmup, stable, decay | 52.88 | 52.48 |
| 5e-06 | Cosine to 10% | 51.59 | 50.64 |
| 5e-06 | Warmup + cosine | 50.63 | 49.50 |
| 5e-06 | Warmup, stable, decay | 49.01 | 47.95 |
| 1e-05 | Cosine to 10% | 47.87 | 46.49 |
| 1e-05 | Warmup + cosine | 48.16 | 46.87 |
| 1e-05 | Warmup, stable, decay | 44.14 | 42.69 |

##### Pool size and repeated exposure.

We compare candidate pools at fixed numbers of cumulative image presentations, evaluating checkpoints along each multi-pass pool trajectory.

Table 70. Rotated mIoU at matched cumulative image presentations. Column headings give actual image counts. A pool can be revisited within a training run.

| Pool | 16,992 | 42,496 | 84,992 | 169,984 | 424,992 |
| --- | --- | --- | --- | --- | --- |
| 8,500 | 49.91 | 50.26 | 50.47 | 49.20 | 42.91 |
| 17,000 | 49.54 | 50.34 | 50.41 | 49.30 | 45.48 |
| 42,500 | 49.50 | 50.57 | 50.43 | 48.37 | 41.95 |
| 85,000 | 50.38 | 50.74 | 51.07 | 51.25 | 46.13 |
| 140,000 | 50.00 | 51.00 | 51.94 | 51.92 | 41.74 |

##### Diversity of viewpoints and prediction tasks.

At 84,992 image presentations, sampling for scene diversity improves rotated mIoU over the random reference by 1.22 points on the 8,500-image pool and 1.25 on the 17,000-image pool. The camera-pose variant changes rotated mIoU by −0.06-0.06 points on the smaller pool. We also repeat each image with either fixed or resampled rotations and masks to distinguish diversity of the prediction task from diversity of the images.

Table 71. Curated pool sampling at fixed exposure (84,99284{,}992 presentations). Differences are relative to random sampling at the same pool size and seed.

| Sampling strategy | Pool | Rotated | Δ\\Delta rotated |
| --- | --- | --- | --- |
| Scene diversity | 8,500 | 51.46 | +1.22 |
| Camera pose | 8,500 | 50.17 | -0.06 |
| Feature diversity | 8,500 | 49.70 | -0.54 |
| Scene diversity | 17,000 | 51.22 | +1.25 |
| Feature diversity | 17,000 | 49.87 | -0.10 |

Table 72. Fixed versus resampled assignments at 2,656 updates. The first term in each column describes rotation and the second describes masking. Entries give rotated mIoU.

| Pool | Fixed / fixed | Fixed / resampled | Resampled / fixed | Resampled / resampled |
| --- | --- | --- | --- | --- |
| 8500 | 50.15 | 49.97 | 51.44 | 50.23 |
| 17000 | 50.40 | 51.02 | 50.26 | 49.97 |

### I.4. Predictor, Teacher, Rotation, Perspective, and Distortion Controls

Starting from DINOv3-L on the 85​k85\\mathrm{k} pool, we evaluate predictor depth/width and MLP variants, teacher update schedules (five-pass endpoints for frozen, EMA=0.996\\mathrm{EMA}=0.996, and EMA=0.999\\mathrm{EMA}=0.999 teachers), continuous matching losses, teacher longitude context spans, mixed visible/masked target frames, and training rotation distributions. Expanding training rotations from bounded \[0∘,90∘\]\[0^{\\circ},90^{\\circ}\] tilts to \[0∘,180∘\]\[0^{\\circ},180^{\\circ}\] or full SO⁡(3)\\mathrm{SO}(3) Haar sampling maintains segmentation through 180∘180^{\\circ} inversion (49.4649.46 and 50.7650.76 mIoU at 180∘180^{\\circ}, versus 36.1936.19 for \[0∘,90∘\]\[0^{\\circ},90^{\\circ}\] and 21.9021.90 for yaw-only), with lower linear depth δ1\\delta\_{1} on Haar (71.56%71.56\\%).

Perspective transfer on ADE20K (20,210/2,00020{,}210/2{,}000) and NYUv2 (795/654795/654) with 8-epoch heads, along with partial-field evaluations on 360°-JEPA-P (at 60∘60^{\\circ} horizontal coverage, mIoU moves from 56.8756.87 to 52.6852.68 and depth from 74.68%74.68\\% to 64.24%64.24\\%; at 120∘120^{\\circ} coverage, 57.3457.34 to 55.5355.53 mIoU and 75.12%75.12\\% to 68.20%68.20\\% depth), confirms strong retention on bounded fields of view. Finally, sampling 2,0482{,}048 rays per Area 5 panorama, excluding rays within approximately 5∘5^{\\circ} of a pole in either frame, and binning matched rays into five equal-count quintiles by warp-Jacobian shape distortion log⁡(σ1/σ2)\\log(\\sigma\_{1}/\\sigma\_{2}) (retaining the natural class and latitude composition of each bin) shows that between the lowest (Q1Q\_{1}) and highest (Q5Q\_{5}) distortion quintiles, same-frame P feature cosine drops from 0.9270.927 to 0.6720.672, whereas cross-frame 360°-JEPA-P (0.951→0.8200.951\\to 0.820) and 360°-JEPA-C (0.967→0.8940.967\\to 0.894) maintain high feature agreement and stable mIoU.

Table 73. Predictor capacity and teacher update controls on DINOv3-L. Frozen, EMA 0.9960.996, and EMA 0.9990.999 teacher rows report five-pass endpoints.

| Factor | Condition | Upright | Rotated | δ1\\delta\_{1} |
| --- | --- | --- | --- | --- |
| Predictor | 1 block, 384 | 49.74 | 48.71 | 76.10 |
| Predictor | 2 blocks, 384 | 50.61 | 49.71 | 77.75 |
| Predictor | 4 blocks, 384 | 51.10 | 50.27 | 78.90 |
| Predictor | 6 blocks, 384 | 52.39 | 51.65 | 79.09 |
| Predictor | 8 blocks, 384 | 52.08 | 51.51 | 79.19 |
| Predictor | 12 blocks, 384 | 52.33 | 51.62 | 78.14 |
| Predictor | 12 blocks, 192 | 50.14 | 49.02 | 77.71 |
| Predictor | 12 blocks, 768 | 52.23 | 51.31 | 76.87 |
| Predictor | MLP, 384 | 49.10 | 47.87 | 75.04 |
| Teacher | Frozen | 52.69 | 52.85 | 76.53 |
| Teacher | EMA 0.99 | 50.60 | 48.54 | 77.66 |
| Teacher | EMA 0.996 (5 passes) | 44.96 | 44.57 | 77.81 |
| Teacher | EMA 0.999 (5 passes) | 51.70 | 51.46 | 73.13 |
| Teacher | EMA 0.9999 | 52.61 | 51.62 | 76.68 |
| Teacher | Scheduled EMA | 52.33 | 51.01 | 78.52 |
| Teacher | Shared weights | 47.31 | 45.17 | 76.48 |

Table 74. Objectives, teacher context spans, mixed target frames, and training rotation distributions on DINOv3-L.

| Factor | Condition | Upright | Rotated | δ1\\delta\_{1} |
| Objective | Normalized L2L\_{2} | 52.51 | 51.46 | 77.92 |
| Objective | Smooth regression | 51.73 | 50.05 | 77.63 |
| Objective | Cosine | 52.19 | 51.20 | 75.50 |
| Objective | Unit-vector L2L\_{2} | 51.35 | 49.85 | 75.37 |
| Objective | Channel probability | 52.05 | 50.70 | 75.50 |
| Objective | Signed target | 49.87 | 48.18 | 73.38 |
| Context | 90∘90^{\\circ} span | 51.83 | 50.83 | 72.71 |
| Context | 180∘180^{\\circ} span | 51.56 | 50.50 | 76.09 |
| Context | 270∘270^{\\circ} span | 51.72 | 50.41 | 75.68 |
| Context | 360∘360^{\\circ} span | 51.59 | 50.27 | 75.40 |
| Frame | C, masked cross | 50.85 | 48.45 | 78.80 |
| Frame | C, visible cross | 51.67 | 49.77 | 77.12 |
| Frame | P, masked cross | 51.99 | 50.27 | 75.62 |
| Frame | P, visible cross | 52.59 | 51.29 | 74.99 |
| Rotation | Yaw only | 51.96 | 42.68 | 77.33 |
| Rotation | Bounded \[0∘,30∘\]\[0^{\\circ},30^{\\circ}\] | 51.22 | 46.53 | 78.16 |
| Rotation | Bounded \[0∘,60∘\]\[0^{\\circ},60^{\\circ}\] | 51.31 | 49.45 | 77.39 |
| Rotation | Bounded \[0∘,135∘\]\[0^{\\circ},135^{\\circ}\] | 52.12 | 51.43 | 76.70 |
| Rotation | Bounded \[0∘,180∘\]\[0^{\\circ},180^{\\circ}\] | 51.92 | 51.28 | 74.54 |
| Rotation | SO⁡(3)\\mathrm{SO}(3) Haar | 52.68 | 52.07 | 71.56 |
| Rotation | Mixture | 52.10 | 51.06 | 77.12 |

Table 75. Perspective transfer on ADE20K segmentation and NYUv2 depth (fixed 8-epoch heads).

| Checkpoint | ADE mIoU | NYU δ1\\delta\_{1} | NYU RMSE | NYU AbsRel |
| DINOv3-L (unadapted) | 49.77 | 74.70 | 0.63 | 0.17 |
| \+ Same-frame P | 47.04 | 77.55 | 0.59 | 0.15 |
| \+ 360°-JEPA-P | 47.97 | 77.52 | 0.59 | 0.15 |
| \+ Same-frame C | 44.80 | 76.59 | 0.61 | 0.16 |
| \+ 360°-JEPA-C | 45.30 | 75.60 | 0.61 | 0.16 |
| MTPano-85k (1 pass) | 49.20 | 78.01 | 0.58 | 0.15 |
| MTPano-140k | 50.24 | 79.81 | 0.55 | 0.14 |

Table 76. Feature cosine agreement and semantic mIoU on matched rays in the lowest (Q1Q\_{1}) and highest (Q5Q\_{5}) ERP warp-Jacobian shape-distortion quintiles.

| Checkpoint | Cosine Q1Q\_{1} | Cosine Q5Q\_{5} | mIoU Q1Q\_{1} | mIoU Q5Q\_{5} |
| --- | --- | --- | --- | --- |
| DINOv3-L (unadapted) | 0.904 | 0.621 | 46.82 | 32.94 |
| \+ Same-frame P | 0.927 | 0.672 | 48.99 | 47.14 |
| \+ 360°-JEPA-P | 0.951 | 0.820 | 48.77 | 48.98 |
| \+ Same-frame C | 0.945 | 0.726 | 47.57 | 43.43 |
| \+ 360°-JEPA-C | 0.967 | 0.894 | 48.13 | 47.05 |

Table 77. Test mIoU at fixed rotation angles (0∘0^{\\circ}–180∘180^{\\circ}) and SO⁡(3)\\mathrm{SO}(3) Haar rotations across training orientation distributions on DINOv3-L.

| Training rotation support | 0∘0^{\\circ} | 15∘15^{\\circ} | 30∘30^{\\circ} | 45∘45^{\\circ} | 60∘60^{\\circ} | 75∘75^{\\circ} | 90∘90^{\\circ} | 135∘135^{\\circ} | 180∘180^{\\circ} | Haar |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Yaw only (θz∈\[0∘,360∘\]\\theta\_{z}\\in\[0^{\\circ},360^{\\circ}\]) | 51.97 | 50.73 | 49.06 | 46.03 | 40.39 | 31.52 | 25.48 | 20.66 | 21.90 | 24.02 |
| Bounded \[0∘,30∘\]\[0^{\\circ},30^{\\circ}\] | 51.22 | 50.90 | 50.05 | 48.36 | 45.24 | 40.57 | 36.63 | 28.93 | 28.11 | 31.98 |
| Bounded \[0∘,60∘\]\[0^{\\circ},60^{\\circ}\] | 51.31 | 51.13 | 50.59 | 49.89 | 48.43 | 47.54 | 45.51 | 33.42 | 32.41 | 36.96 |
| Bounded \[0∘,90∘\]\[0^{\\circ},90^{\\circ}\] (default) | 51.80 | 51.47 | 50.63 | 50.01 | 49.62 | 48.92 | 47.94 | 38.31 | 36.19 | 40.77 |
| Bounded \[0∘,135∘\]\[0^{\\circ},135^{\\circ}\] | 52.12 | 52.08 | 51.48 | 51.63 | 51.49 | 51.06 | 50.87 | 49.70 | 45.90 | 49.56 |
| Bounded \[0∘,180∘\]\[0^{\\circ},180^{\\circ}\] | 51.91 | 51.75 | 51.76 | 51.44 | 51.09 | 51.07 | 50.44 | 49.80 | 49.46 | 50.29 |
| Uniform SO⁡(3)\\mathrm{SO}(3) Haar | 52.68 | 52.59 | 52.50 | 52.77 | 52.32 | 51.71 | 51.80 | 50.63 | 50.76 | 50.96 |
| Orientation mixture | 52.10 | 51.87 | 51.35 | 50.68 | 50.33 | 50.02 | 50.14 | 49.09 | 48.56 | 49.44 |

##### Matched teacher-update budgets.

We evaluate 37 adaptation configurations alongside the four DINOv3-L factorial reference checkpoints. Across the teacher context-span controls (90∘90^{\\circ}–360∘360^{\\circ}), the student context and supervised rays are shared. Widening the teacher’s longitude span from 90∘90^{\\circ} to 180∘180^{\\circ} increases depth δ1\\delta\_{1} from 72.7172.71 to 76.0976.09 while rotated mIoU changes from 50.8350.83 to 50.5050.50; further widening to 360∘360^{\\circ} yields 75.4075.40 and 50.2750.27, respectively. Table [78](https://arxiv.org/html/2612.22573#A9.T78 "Table 78 ‣ Matched teacher-update budgets. ‣ I.4. Predictor, Teacher, Rotation, Perspective, and Distortion Controls ‣ Appendix I Further Adaptation, Restoration, and Control Studies ‣ 360°-JEPA: Latent Prediction Is All You Need") compares the three extended teacher trajectories at identical update counts. For the 0.9960.996 EMA teacher, rotated mIoU is 50.4050.40 after one pass and 44.5744.57 after five passes. Predictor-capacity comparisons use random predictor initialization, including the 12-block width-384 control.

Table 78. Teacher update trajectories at matched training budgets. Entries give upright mIoU / rotated mIoU / depth δ1\\delta\_{1} on a 0–100 scale. One pass contains 2,656 updates.

| Updates | Frozen teacher | EMA 0.996 | EMA 0.999 |
| --- | --- | --- | --- |
| 664 | 52.03 / 51.01 / 75.63 | 51.95 / 50.76 / 75.50 | 52.06 / 50.92 / 75.54 |
| 1,328 | 51.94 / 50.91 / 73.89 | 51.90 / 50.52 / 75.94 | 51.89 / 50.78 / 75.28 |
| 2,656 | 52.61 / 51.70 / 76.38 | 51.84 / 50.40 / 78.29 | 52.40 / 51.26 / 78.15 |
| 5,312 | 52.71 / 52.14 / 76.89 | 50.55 / 49.56 / 76.87 | 52.13 / 51.61 / 78.21 |
| 13,280 | 52.69 / 52.85 / 76.53 | 44.96 / 44.57 / 77.81 | 51.70 / 51.46 / 73.13 |

##### Matched-ray diagnostics.

Table [76](https://arxiv.org/html/2612.22573#A9.T76 "Table 76 ‣ I.4. Predictor, Teacher, Rotation, Perspective, and Distortion Controls ‣ Appendix I Further Adaptation, Restoration, and Control Studies ‣ 360°-JEPA: Latent Prediction Is All You Need") summarizes matched-ray shape-distortion endpoints across unadapted DINOv3-L and its four same- versus cross-frame adaptations. In the highest shape-distortion quintile (Q5Q\_{5}), switching continuous targets from same-frame to cross-frame raises bare-encoder feature cosine from 0.7260.726 to 0.8940.894 and semantic mIoU from 43.4343.43 to 47.0547.05.

## Appendix J Encoder Learning Rate, Data Scale, and Teacher Updates on DINOv3-L

We study how conservative encoder learning rates, data-pool scale, and teacher momentum stabilize multi-pass adaptation on DINOv3-L, evaluating all checkpoints on the 373 Stanford2D3D Area 5 test panoramas.

##### Data scale at conservative encoder learning rate.

We train for five passes at each pool size under constant encoder learning rate 2×10−62\\times 10^{-6}. Increasing the pool from 8,500 to 42,500 images raises rotated test mIoU by 1.37 points. From 85,000 to 140,000 images, rotated mIoU rises by another 0.22 points. Pool size changes the number of optimizer updates in this comparison, and the 140k pool also changes the source composition.

Table 79. Five-pass adaptation across pool sizes at constant encoder learning rate 2×10−62\\times 10^{-6}, batch size 32, and teacher EMA 0.996.

| Pool | Updates | Upright | Rotated |
| --- | --- | --- | --- |
| 8,500 | 1,325 | 51.96 | 50.43 |
| 17,000 | 2,655 | 51.90 | 50.87 |
| 42,500 | 6,640 | 52.44 | 51.80 |
| 85,000 | 13,280 | 52.76 | 52.10 |
| 140,000 | 21,875 | 52.93 | 52.32 |

##### Interaction between encoder learning rate and teacher updates.

For the teacher sweep we fix the 85k pool, a width-384 predictor with learning rate 10−410^{-4}, batch size 32, and 26,560 updates. With encoder rate 2×10−52\\times 10^{-5}, increasing fixed EMA momentum from 0.996 to 0.9999 raises rotated mIoU from 32.52 to 52.95. Freezing the initial teacher gives 52.81. At encoder rate 2×10−62\\times 10^{-6} the same increase in EMA momentum changes rotated mIoU by only 0.17 points. These are within-seed comparisons.

Under the same frozen evaluation, the released MTPano-140k reference reaches 46.05 rotated mIoU and 87.13% scene Top-1, whereas stabilized ten-pass unlabeled adaptation on plain DINOv3-L reaches 52.9552.95 rotated mIoU (+6.90+6.90 over unadapted MTPano-140k’s 46.0546.05); starting directly from task-distilled MTPano hosts combines specialist depth priors with spherical equivariance (Appendix [K](https://arxiv.org/html/2612.22573#A11 "Appendix K Continuation from Task-Distilled Panoramic Encoders ‣ 360°-JEPA: Latent Prediction Is All You Need")).

Table 80. Frozen readouts after ten passes on DINOv3-L. Cosine momentum starts at 0.996; Frozen uses the initial teacher throughout.

| Encoder LR | Teacher | Upright | Rotated | Scene |
| --- | --- | --- | --- | --- |
| 2e-5 | 0.99 | 28.23 | 27.07 | 72.65 |
| 2e-5 | 0.996 | 33.76 | 32.52 | 78.82 |
| 2e-5 | 0.999 | 46.78 | 46.35 | 80.43 |
| 2e-5 | 0.9999 | 53.17 | 52.95 | 85.79 |
| 2e-5 | Cosine to 1 | 43.31 | 42.71 | 82.84 |
| 2e-5 | Frozen | 52.75 | 52.81 | 84.99 |
| 2e-6 | 0.99 | 52.85 | 52.45 | 85.52 |
| 2e-6 | 0.996 | 52.91 | 52.45 | 85.52 |
| 2e-6 | 0.999 | 52.83 | 52.33 | 85.79 |
| 2e-6 | 0.9999 | 52.97 | 52.62 | 85.79 |
| 2e-6 | Cosine to 1 | 52.86 | 52.38 | 85.52 |
| 2e-6 | Frozen | 52.60 | 52.34 | 84.72 |

Table 81. Rotated test mIoU along ten-pass teacher trajectories across optimizer updates on the 85k pool.

| Encoder LR | Teacher | 664 | 1,328 | 2,656 | 5,312 | 13,280 | 26,560 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2e-5 | 0.99 | 50.45 | 50.40 | 50.54 | 50.22 | 35.98 | 27.07 |
| 2e-5 | 0.996 | 50.19 | 49.82 | 49.85 | 49.50 | 44.40 | 32.52 |
| 2e-5 | 0.999 | 50.68 | 50.68 | 51.03 | 51.21 | 50.95 | 46.35 |
| 2e-5 | 0.9999 | 51.01 | 51.05 | 51.37 | 52.06 | 52.74 | 52.95 |
| 2e-5 | Cosine to 1 | 50.59 | 50.73 | 51.02 | 51.29 | 48.73 | 42.71 |
| 2e-5 | Frozen | 51.03 | 50.98 | 51.42 | 51.82 | 52.51 | 52.81 |
| 2e-6 | 0.99 | 49.87 | 50.42 | 50.90 | 51.50 | 52.12 | 52.45 |
| 2e-6 | 0.996 | 49.90 | 50.44 | 50.94 | 51.51 | 52.10 | 52.45 |
| 2e-6 | 0.999 | 49.92 | 50.53 | 51.07 | 51.58 | 52.31 | 52.33 |
| 2e-6 | 0.9999 | 49.91 | 50.56 | 51.14 | 51.66 | 52.33 | 52.62 |
| 2e-6 | Cosine to 1 | 49.90 | 50.45 | 50.95 | 51.52 | 52.21 | 52.38 |
| 2e-6 | Frozen | 49.94 | 50.57 | 51.14 | 51.64 | 52.18 | 52.34 |

##### Predictor learning rate.

With the encoder learning rate fixed at 2×10−62\\times 10^{-6} and teacher EMA at 0.996, we vary the predictor learning rate across six values. All runs use the same 85k pool, batch size 32 and 26,560 updates. Lowering the predictor rate from 10−410^{-4} to 5×10−55\\times 10^{-5} reduces rotated mIoU by 0.47 points. A further reduction to 10−510^{-5} gives 40.57 rotated mIoU.

Table 82. Predictor learning-rate sweep after ten passes (26,56026{,}560 updates) on the 373 Area 5 test panoramas.

| Predictor LR | Upright | Rotated | Scene |
| --- | --- | --- | --- |
| 1e-05 | 41.73 | 40.57 | 82.84 |
| 2e-05 | 51.30 | 50.19 | 84.18 |
| 5e-05 | 52.66 | 51.98 | 84.99 |
| 0.0001 | 52.91 | 52.45 | 85.52 |
| 0.0002 | 52.51 | 52.25 | 85.52 |
| 0.0005 | 51.56 | 51.14 | 85.25 |

##### Warmup at matched peak rates.

At teacher EMA 0.996, we compare schedules with the same peak and terminal encoder rates and the same predictor rate (10−410^{-4}). Linear warmup occupies the first 1,328 of 26,560 updates. With cosine decay to one tenth of the peak, warmup gives a larger segmentation gain at the higher peak rate.

Table 83. Effect of 5% linear warmup on rotated Area 5 test mIoU after ten passes. Differences are computed before rounding.

| Peak encoder LR | Decay | Without warmup | With warmup | Δ\\Delta (points) |
| --- | --- | --- | --- | --- |
| 2e-5 | Cosine to 10% | 35.15 | 39.58 | +4.44 |
| 2e-5 | Linear to zero | 39.31 | 39.48 | +0.17 |
| 2e-6 | Cosine to 10% | 52.11 | 52.19 | +0.08 |

##### Multi-pass progression under slow teacher momentum.

Under slow teacher updates (EMA=0.9999\\mathrm{EMA}=0.9999, constant encoder LR 2×10−52\\times 10^{-5}, predictor LR 10−410^{-4}), rotated test mIoU rises steadily from 51.3751.37 after one pass to 52.0652.06, 52.7452.74, and 52.9552.95 after two, five, and ten passes—a +1.58+1.58-point gain from one to ten passes, outperforming EMA=0.996\\mathrm{EMA}=0.996 by +20.43+20.43 points at ten passes under identical single-seed budgets.

## Appendix K Continuation from Task-Distilled Panoramic Encoders

To test whether ray-aligned latent prediction complements—rather than merely competes with—supervised multi-task specialist distillation, we initialize both the student and EMA teacher from the publicly released MTPano-140k and MTPano-408k DINOv3-L/16 checkpoints ( [Zhang et al., 2026](https://arxiv.org/html/2612.22573#bib.bib57 "")) and run a single unlabeled pass of continuous cross-frame prediction (360°-JEPA-C) over our 85k mixed panorama manifest. We also isolate how encoder learning rate and teacher momentum govern outdoor street-scene retention over one- and ten-pass schedules.

### K.1. Shared Continuation Protocol on MTPano-140k and MTPano-408k

##### Adaptation configuration and compute.

Both continuation runs use the continuous cross-frame objective (adaptation seed 42, mask seed 420, rotation seed 1234) over the identical ordered 85k manifest (2,6562{,}656 updates, 84,99284{,}992 presentations; the final eight images do not fill a batch of 32). On each step, a uniform axis on 𝕊2\\mathbb{S}^{2} and angle in \[0∘,90∘\]\[0^{\\circ},90^{\\circ}\] rotate the 256×512256\\times 512 student ERP, with one 8×88\\times 8 block masked per quadrant (256256 of 512512 patch tokens visible). The EMA teacher (constant momentum 0.9960.996) encodes the complete upright 384×768384\\times 768 view (24×4824\\times 48 grid, width 1,0241{,}024), applying layer normalization before and after seam-wrapped bilinear ray interpolation (Eq. [3](https://arxiv.org/html/2612.22573#S4.E3 "In 4.2. Target Frames and Physical-Ray Correspondence ‣ 4. 360°-JEPA ‣ 360°-JEPA: Latent Prediction Is All You Need")). A 12-layer, 12-head, width-384 predictor (initialized from size-compatible V-JEPA predictor weights) predicts masked and visible targets under solid-angle-weighted L1L\_{1} losses combined with weights 1.01.0 and 0.50.5. To preserve upstream task-distilled priors while adapting spherical geometry, AdamW uses a conservative constant encoder learning rate of 2×10−62\\times 10^{-6} (predictor learning rate 10−410^{-4}, weight decay 0.040.04) in BF16 at global batch size 32 (microbatches of four across 2×2\\times RTX PRO 6000 GPUs for MTPano-140k, and across 6×6\\times RTX PRO 6000 GPUs for MTPano-408k, where the full 2,6562{,}656-step loop completes in 23​min​ 43​s23\\,\\mathrm{min}\\;43\\,\\mathrm{s}, or 2.372.37 GPU-hours).

##### Frozen readouts and model selection.

All downstream evaluations freeze the encoder and follow the exact 14-track 360RepBench protocols in Appendix [A](https://arxiv.org/html/2612.22573#A1 "Appendix A 360RepBench: Detailed Evaluation Protocols ‣ 360°-JEPA: Latent Prediction Is All You Need") (1,000/40/373 Stanford2D3D splits; epoch-eight linear probes for semantics, depth, normals over 141,488,254141{,}488{,}254 valid pixels, and room classification; parameter-free feature diagnostics for 1616-rotation dense correspondence, 90∘90^{\\circ}-band 7272-heading recovery, and 369369-query tilted room retrieval; closed-form ridge pose over 403403 visible test joints; three independent 4,000-update feature-only restoration decoders from blocks 6, 12, 18, and 24 using per-epoch crop seed 42+e42+e and excluding a 10-pixel crop border during L1L\_{1} fitting; and the uniform 40-epoch, 5,0005{,}000-update longitude-periodic ViTDet Mask R-CNN protocol on upright 768×1536768\\times 1536 ERPs with checkpoint selection by validation mask AP in Table [14](https://arxiv.org/html/2612.22573#A2.T14 "Table 14 ‣ Joint instance evaluation across 45 checkpoints. ‣ Appendix B 360RepBench Reference Results ‣ 360°-JEPA: Latent Prediction Is All You Need")).

### K.2. Paired Results on MTPano-140k

Tables [85](https://arxiv.org/html/2612.22573#A11.T85 "Table 85 ‣ K.2. Paired Results on MTPano-140k ‣ Appendix K Continuation from Task-Distilled Panoramic Encoders ‣ 360°-JEPA: Latent Prediction Is All You Need") and [85](https://arxiv.org/html/2612.22573#A11.T85 "Table 85 ‣ K.2. Paired Results on MTPano-140k ‣ Appendix K Continuation from Task-Distilled Panoramic Encoders ‣ 360°-JEPA: Latent Prediction Is All You Need") report paired before-and-after measurements from identical local evaluation pipelines on MTPano-140k (paired changes are computed prior to rounding). One unlabeled pass lifts rotated mIoU by +5.77+5.77 points (cutting relative rotation drop from 12.59%12.59\\% to 2.57%2.57\\%) and polar mIoU by +25.51+25.51 points (15.00→40.5115.00\\to 40.51), while reducing median directional correspondence error by 13.44∘13.44^{\\circ} and boosting tilted cross-camera room R@1 by +13.62+13.62 points (26.56→40.1826.56\\to 40.18). Crucially, enforcing global ray consistency also improves canonical upright 3D perception: upright mIoU rises by +0.51+0.51 (52.68→53.1952.68\\to 53.19), linear depth δ1\\delta\_{1} jumps by +3.80+3.80 points (80.29→84.0980.29\\to 84.09, with RMSE dropping from 0.27720.2772 to 0.2617​m0.2617\\,\\mathrm{m}), and all six surface-normal metrics improve (<11.25∘<11.25^{\\circ} accuracy +1.05+1.05 points). Periodic Mask AP remains essentially unchanged (15.23→15.2015.23\\to 15.20, with AP75 rising +0.56+0.56 to 14.5714.57), Box AP shifts by −0.30-0.30, and feature-only luminance WS-SSIM edges upward across all three degradations alongside minor WS-PSNR decreases on rain and noise.

Table 84. Scene perception on MTPano-140k before and after one pass of 360°-JEPA-C. Accuracies, mIoU, and relative drop are percentages; paired changes are computed before rounding.

| Metric | MTPano-140k | +1 pass | Change |
| --- | --- | --- | --- |
| Upright mIoU | 52.68 | 53.19 | +0.51 |
| Rotated mIoU | 46.05 | 51.82 | +5.77 |
| Relative rotation drop | 12.59 | 2.57 | -10.02 |
| Depth δ1\\delta\_{1} | 80.29 | 84.09 | +3.80 |
| Depth δ2\\delta\_{2} | 95.32 | 95.95 | +0.63 |
| Depth δ3\\delta\_{3} | 98.33 | 98.50 | +0.16 |
| Depth RMSE (m) | 0.2772 | 0.2617 | -0.0154 |
| Depth MAE (m) | 0.1537 | 0.1391 | -0.0145 |
| Depth AbsRel | 0.1485 | 0.1379 | -0.0106 |
| Normal mean error (deg) | 25.00 | 24.76 | -0.23 |
| Normal median error (deg) | 17.24 | 16.68 | -0.55 |
| Normal angular RMSE (deg) | 33.58 | 33.49 | -0.09 |
| Normal accuracy within 11.25∘11.25^{\\circ} | 35.37 | 36.42 | +1.05 |
| Normal accuracy within 22.5∘22.5^{\\circ} | 59.30 | 60.19 | +0.90 |
| Normal accuracy within 30∘30^{\\circ} | 69.23 | 69.77 | +0.54 |
| Room Top-1 | 87.13 | 86.86 | -0.27 |

Table 85. Instance, spherical, and feature-only restoration readouts on MTPano-140k before and after one pass of 360°-JEPA-C. AP, PCK, polar mIoU, and R@1 use a 0–100 scale; Y denotes luminance.

| Metric | MTPano-140k | +1 pass | Change |
| --- | --- | --- | --- |
| Box AP | 19.10 | 18.80 | -0.30 |
| Box AP50 | 35.94 | 34.89 | -1.05 |
| Box AP75 | 18.11 | 18.05 | -0.06 |
| Mask AP | 15.23 | 15.20 | -0.03 |
| Mask AP50 | 28.89 | 28.31 | -0.58 |
| Mask AP75 | 14.01 | 14.57 | +0.56 |
| Pose PCK05 | 52.61 | 51.86 | -0.74 |
| Pose PCK10 | 79.40 | 79.16 | -0.25 |
| Polar mIoU | 15.00 | 40.51 | +25.51 |
| Median correspondence error (deg) | 42.01 | 28.57 | -13.44 |
| Mean heading error (deg) | 3.38 | 3.34 | -0.04 |
| Cross-camera room R@1 | 26.56 | 40.18 | +13.62 |
| Deraining, PSNR (dB) | 21.414 | 21.254 | -0.160 |
| Deraining, WS-PSNR (dB) | 21.222 | 21.115 | -0.107 |
| Deraining, SSIM (Y) | 0.70451 | 0.70458 | +0.00006 |
| Deraining, WS-SSIM (Y) | 0.66478 | 0.66528 | +0.00049 |
| Dehazing, PSNR (dB) | 20.341 | 20.286 | -0.055 |
| Dehazing, WS-PSNR (dB) | 20.060 | 20.057 | -0.003 |
| Dehazing, SSIM (Y) | 0.69386 | 0.69444 | +0.00058 |
| Dehazing, WS-SSIM (Y) | 0.65358 | 0.65413 | +0.00055 |
| Denoising, PSNR (dB) | 21.731 | 21.645 | -0.086 |
| Denoising, WS-PSNR (dB) | 21.548 | 21.483 | -0.065 |
| Denoising, SSIM (Y) | 0.70966 | 0.71009 | +0.00043 |
| Denoising, WS-SSIM (Y) | 0.67043 | 0.67094 | +0.00050 |

### K.3. Street-Scene Retention Across Learning-Rate and Teacher Schedules

To examine outdoor transfer when adapting on our indoor-heavy 85k pool, we fit a 13-class 1×11\\times 1 linear classifier on 5,700 labeled SynPASS ERPs (256×512256\\times 512 ImageNet-normalized inputs, BF16-cached 16×3216\\times 32 final-layer features read in FP32, bilinearly upsampled logits, pixel cross-entropy ignoring label 255, AdamW for eight epochs at constant LR 10−310^{-3}, weight decay 0.010.01, batch eight) and evaluate that single head on 690 SynPASS test images and 100 zero-shot DensePASS images by pooling pixel confusion matrices across each split (Table [86](https://arxiv.org/html/2612.22573#A11.T86 "Table 86 ‣ K.3. Street-Scene Retention Across Learning-Rate and Teacher Schedules ‣ Appendix K Continuation from Task-Distilled Panoramic Encoders ‣ 360°-JEPA: Latent Prediction Is All You Need")).

On MTPano-140k at LR=2×10−6\\mathrm{LR}=2\\times 10^{-6}, one pass shifts SynPASS and DensePASS by only −0.15-0.15 points (36.93→36.7836.93\\to 36.78 and 40.65→40.5040.65\\to 40.50). Extending plain DINOv3-L adaptation to ten passes (26,56026{,}560 updates; Appendix [J](https://arxiv.org/html/2612.22573#A10 "Appendix J Encoder Learning Rate, Data Scale, and Teacher Updates on DINOv3-L ‣ 360°-JEPA: Latent Prediction Is All You Need")) reveals why aggressive updates affect zero-shot outdoor transfer: the default configuration (LR=2×10−5\\mathrm{LR}=2\\times 10^{-5}, EMA=0.996\\mathrm{EMA}=0.996) loses 9.769.76 DensePASS points relative to the locally re-evaluated initialization (38.75→28.9938.75\\to 28.99), whereas either lowering the encoder learning rate to 2×10−62\\times 10^{-6} or raising teacher momentum to 0.99990.9999 shrinks that ten-pass DensePASS shift to 0.630.63 and 0.790.79 points (38.1238.12 and 37.9637.96) while slightly _improving_ SynPASS (36.34→36.5736.34\\to 36.57 and 36.7836.78). Thus, outdoor degradation stems from fast indoor-corpus drift rather than the ray-aligned predictive objective itself.

Table 86. Street-scene segmentation mIoU (%) across one- and ten-pass adaptation schedules. Passes count unlabeled 85k passes from the indicated initialization; each row evaluates one SynPASS-trained linear head on both test sets.

| Encoder | Passes | Encoder LR | Teacher EMA | SynPASS | DensePASS |
| --- | --- | --- | --- | --- | --- |
| MTPano-140k | 0 | – | – | 36.93 | 40.65 |
| MTPano-140k + 360°-JEPA-C | 1 | 2×10−62\\times 10^{-6} | 0.996 | 36.78 | 40.50 |
| DINOv3-L | 0 | – | – | 36.34 | 38.75 |
| DINOv3-L + 360°-JEPA-C (default) | 10 | 2×10−52\\times 10^{-5} | 0.996 | 32.48 | 28.99 |
| DINOv3-L + 360°-JEPA-C (low LR) | 10 | 2×10−62\\times 10^{-6} | 0.996 | 36.57 | 38.12 |
| DINOv3-L + 360°-JEPA-C (slow EMA) | 10 | 2×10−52\\times 10^{-5} | 0.9999 | 36.78 | 37.96 |

### K.4. Paired Results on MTPano-408k and Unified Comparison

We first benchmark released MTPano-408k on the three feature-only PanoEnhance-10K tracks alongside DINOv3-L 360°-JEPA-C (Table [87](https://arxiv.org/html/2612.22573#A11.T87 "Table 87 ‣ K.4. Paired Results on MTPano-408k and Unified Comparison ‣ Appendix K Continuation from Task-Distilled Panoramic Encoders ‣ 360°-JEPA: Latent Prediction Is All You Need")) and on the outdoor street protocol (37.09%37.09\\% SynPASS and 40.07%40.07\\% DensePASS mIoU vs. 35.72%35.72\\% and 36.41%36.41\\% for DINOv3-L 360°-JEPA-C). On feature-only restoration, annotation-free 360°-JEPA-C achieves higher PSNR and WS-PSNR than MTPano-408k across all three degradations (+0.19​dB+0.19\\,\\mathrm{dB} WS-PSNR and +0.0024+0.0024 WS-SSIM on dehazing), while MTPano-408k holds slightly higher WS-SSIM on rain and camera noise.

Table 87. Feature-only PanoEnhance-10K restoration comparing annotation-free DINOv3-L + 360°-JEPA-C and MTPano-408k host before/after 360°-JEPA-C. PSNR and WS-PSNR are in dB.

| Task | Encoder | PSNR | SSIM | WS-PSNR | WS-SSIM |
| --- | --- | --- | --- | --- | --- |
| Rain | DINOv3-L + 360°-JEPA-C | 21.48 | 0.7046 | 21.32 | 0.6656 |
|  | MTPano-408k (host) | 21.46 | 0.7064 | 21.28 | 0.6669 |
|  | \+ 360°-JEPA-C | 21.31 | 0.7052 | 21.14 | 0.6660 |
| Fog | DINOv3-L + 360°-JEPA-C | 20.41 | 0.6957 | 20.18 | 0.6558 |
|  | MTPano-408k (host) | 20.26 | 0.6933 | 19.99 | 0.6534 |
|  | \+ 360°-JEPA-C | 20.38 | 0.6954 | 20.15 | 0.6553 |
| Noise | DINOv3-L + 360°-JEPA-C | 21.81 | 0.7098 | 21.63 | 0.6704 |
|  | MTPano-408k (host) | 21.68 | 0.7101 | 21.50 | 0.6708 |
|  | \+ 360°-JEPA-C | 21.69 | 0.7102 | 21.54 | 0.6714 |

Table 88. Unified comparison across all 14 360RepBench tracks and two street-scene datasets.JEPA-P (360°-JEPA-P) and JEPA-C (360°-JEPA-C) adapt plain DINOv3-L for one 85k pass; +JEPA applies one unlabeled 85k pass of 360°-JEPA-C (LR 2×10−62\\times 10^{-6}) to released MTPano-140k and MTPano-408k hosts.

| Metric | JEPA-P | JEPA-C | 140k | 140k +JEPA | 408k | 408k +JEPA |
| --- | --- | --- | --- | --- | --- | --- |
| Upright mIoU | 52.12 | 51.80 | 52.68 | 53.19 | 52.86 | 53.08 |
| Rotated mIoU | 50.95 | 50.07 | 46.05 | 51.82 | 44.83 | 50.92 |
| Depth δ1\\delta\_{1} | 75.86 | 78.09 | 80.29 | 84.09 | 80.64 | 81.05 |
| Depth RMSE (m) | 0.3029 | 0.3043 | 0.2772 | 0.2617 | 0.2739 | 0.2647 |
| Depth AbsRel | 0.1755 | 0.1730 | 0.1485 | 0.1379 | 0.1456 | 0.1453 |
| Normal mean error (deg) | 27.73 | 26.83 | 25.00 | 24.76 | 25.32 | 24.61 |
| Room Top-1 | 86.33 | 85.79 | 87.13 | 86.86 | 86.33 | 85.79 |
| Deraining WS-PSNR | 21.27 | 21.32 | 21.22 | 21.11 | 21.28 | 21.14 |
| Deraining WS-SSIM | 0.6651 | 0.6656 | 0.6648 | 0.6653 | 0.6669 | 0.6660 |
| Dehazing WS-PSNR | 20.12 | 20.18 | 20.06 | 20.06 | 19.99 | 20.15 |
| Dehazing WS-SSIM | 0.6553 | 0.6558 | 0.6536 | 0.6541 | 0.6534 | 0.6553 |
| Denoising WS-PSNR | 21.63 | 21.63 | 21.55 | 21.48 | 21.50 | 21.54 |
| Denoising WS-SSIM | 0.6705 | 0.6704 | 0.6704 | 0.6709 | 0.6708 | 0.6714 |
| Box AP | 17.01 | 17.29 | 19.10 | 18.80 | 19.31 | 18.93 |
| Box AP50 | 32.14 | 32.39 | 35.94 | 34.89 | 36.26 | 35.53 |
| Box AP75 | 16.38 | 16.48 | 18.11 | 18.05 | 18.34 | 17.60 |
| Mask AP | 13.50 | 13.71 | 15.23 | 15.20 | 15.37 | 15.65 |
| Mask AP50 | 25.46 | 25.56 | 28.89 | 28.31 | 29.07 | 29.25 |
| Mask AP75 | 12.69 | 12.85 | 14.01 | 14.57 | 14.30 | 14.56 |
| Pose PCK@0.10 | 76.92 | 75.19 | 79.40 | 79.16 | 78.41 | 78.66 |
| Polar mIoU | 46.78 | 45.36 | 15.00 | 40.51 | 13.25 | 39.34 |
| Matching median (deg) | 29.76 | 26.99 | 42.01 | 28.57 | 46.10 | 29.34 |
| Heading mean (deg) | 2.93 | 3.17 | 3.38 | 3.34 | 2.89 | 2.92 |
| Room retrieval R@1 | 44.44 | 45.87 | 26.56 | 40.18 | 22.36 | 38.89 |
| SynPASS mIoU | 36.11 | 35.72 | 36.93 | 36.78 | 37.09 | 37.15 |
| DensePASS mIoU | 37.65 | 36.41 | 40.65 | 40.50 | 40.07 | 40.62 |

Table 89. Additional endpoint metrics from the frozen MTPano-408k + 360°-JEPA-C readouts.

| Metric | 408k +JEPA |
| --- | --- |
| Rel. rotation drop (%) | 4.07 |
| Depth δ2\\delta\_{2} / δ3\\delta\_{3} (%) | 95.56 / 98.41 |
| Depth MAE (m) | 0.1456 |
| Normal med / RMSE (∘) | 16.60 / 33.07 |
| Normal <11.25∘/22.5∘/30∘<\\!11.25^{\\circ}\\!/22.5^{\\circ}\\!/30^{\\circ} | 35.93 / 60.52 / 70.27 |
| Pose PCK@0.05 (%) | 51.36 |
| Derain PSNR / SSIM | 21.3106 / .7052 |
| Dehaze PSNR / SSIM | 20.3802 / .6954 |
| Denoise PSNR / SSIM | 21.6851 / .7102 |

Tables [89](https://arxiv.org/html/2612.22573#A11.T89 "Table 89 ‣ K.4. Paired Results on MTPano-408k and Unified Comparison ‣ Appendix K Continuation from Task-Distilled Panoramic Encoders ‣ 360°-JEPA: Latent Prediction Is All You Need") and [89](https://arxiv.org/html/2612.22573#A11.T89 "Table 89 ‣ K.4. Paired Results on MTPano-408k and Unified Comparison ‣ Appendix K Continuation from Task-Distilled Panoramic Encoders ‣ 360°-JEPA: Latent Prediction Is All You Need") synthesize all 14 360RepBench tracks plus SynPASS and DensePASS across annotation-free DINOv3-L adaptations (360°-JEPA-P, 360°-JEPA-C) and both MTPano host initializations before and after one unlabeled 85k pass of 360°-JEPA-C. On MTPano-408k, continuation improves rotated mIoU by +6.09+6.09 points (44.83→50.9244.83\\to 50.92, 4.07%4.07\\% relative drop), polar mIoU by +26.09+26.09 (13.25→39.3413.25\\to 39.34), directional matching by −16.76∘-16.76^{\\circ} (46.10∘→29.34∘46.10^{\\circ}\\to 29.34^{\\circ}), and tilted room retrieval by +16.53+16.53 (22.36→38.8922.36\\to 38.89). Simultaneously, it lowers mean surface-normal error from 25.32∘25.32^{\\circ} to 24.61∘24.61^{\\circ} (the lowest normal error of any ViT checkpoint in our study), raises upright mIoU (52.86→53.0852.86\\to 53.08), depth δ1\\delta\_{1} (80.64→81.0580.64\\to 81.05), periodic Mask AP (15.37→15.6515.37\\to 15.65), pose PCK@0.10 (78.41→78.6678.41\\to 78.66), dehazing and denoising WS-PSNR (19.99→20.1519.99\\to 20.15 and 21.50→21.54​dB21.50\\to 21.54\\,\\mathrm{dB}), _and_ both outdoor street benchmarks (SynPASS 37.09→37.1537.09\\to 37.15, DensePASS 40.07→40.6240.07\\to 40.62, +0.55+0.55). Comparing across initializations reveals a clean division of labor: pure planar-initialized 360°-JEPA-P and 360°-JEPA-C deliver the strongest spherical equivariance (46.7846.78 polar mIoU, 26.99∘26.99^{\\circ} matching, 45.87%45.87\\% retrieval) at 1.51.5 GPU-hours without external specialists, whereas one pass of 360°-JEPA on specialist-distilled hosts combines near-51–52 rotated mIoU with top upright depth (84.09%84.09\\% on 140k) and surface normals (24.61∘24.61^{\\circ} on 408k).
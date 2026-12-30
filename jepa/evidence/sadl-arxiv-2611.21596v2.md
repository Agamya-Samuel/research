# SADL: On the Demand-Supply Geometry   of Representation Collapse

Junhan Sun1  Yigui Feng2  Mingzhe Liu2  Haoyan Xu2  Lei Ye2Ziqi Han2  Hanru Bai3  Yanzhao Zhang3  Hao Zhao2,4,†  Guofeng Zhang1,5,†1State Key Laboratory of CAD&CG, Zhejiang University2RoboParty Lab   3Alibaba Group4AIR, Tsinghua University   5InSpatio   †Corresponding authors

###### Abstract

In Joint-Embedding Predictive Architectures (JEPAs), a well-constrained projector output does not by itself prevent representation collapse. We find that, from initialization, the encoder representation is dominated by a component shared by different inputs. A batch-normalized projector removes this component, so regularization after the projector cannot correct it, and the differences between representations shrink until they collapse. We propose SADL (Supply And Demand Loss), which keeps the original training objective and constrains the encoder directly when needed. SADL compares the representation differences that the projector output demands with the differences the encoder can retain and pass on to the projector, and adds a constraint on the encoder only when supply falls short of demand. It works with different Demand Regularizers and introduces no auxiliary networks, additional trainable parameters, or architectural changes. In single-task and jointly trained four-task LeWorldModel (LeWM) and INTACT experiments, SADL lowers the collapse rate over ten random seeds from 50% to 0%. After one epoch of training, encoder effective rank is 3.4–6.4×\\times that of the corresponding baseline without SADL, and latent prediction error falls to 1/20–1/303 of it. Without additional tuning, SADL stays robust as its loss weight spans orders of magnitude, and with several Demand Regularizers INTACT exceeds 95% mean search-free control success. On four image datasets, SADL also consistently improves accuracy and stability across random seeds. These results show that matching the representation differences a regularizer demands with the differences the encoder can supply leads to faster and more stable representation learning in control and image classification.

|     |
| --- |
|  |

## 1 Introduction

Joint-Embedding Predictive Architectures (JEPAs) learn from images and video by predicting latent targets instead of reconstructing every pixel ( [Assran et al., 2023](https://arxiv.org/html/2611.21596v2#bib.bib3 ""); [Bardes et al., 2024](https://arxiv.org/html/2611.21596v2#bib.bib10 "")). An encoder EθE\_{\\theta} maps inputs to a representation HH, which a projector PϕP\_{\\phi} maps to an endpoint ZZ; existing Demand Regularizers typically constrain the geometry at ZZ( [Zbontar et al., 2021](https://arxiv.org/html/2611.21596v2#bib.bib48 ""); [Bardes et al., 2022a](https://arxiv.org/html/2611.21596v2#bib.bib8 ""); [Balestriero & LeCun, 2025](https://arxiv.org/html/2611.21596v2#bib.bib7 "")). Yet an apparently regular ZZ does not, on its own, certify that HH retains sample variation, or that such variation survives the projection from HH to ZZ. Predictability alone does not ensure a useful representation: suppressing distinctions between samples can also make targets easier to predict, and in a world model, losing these distinctions can turn different states or action consequences into nearly indistinguishable control inputs.

We find that this gap is present from initialization. In LeWM and INTACT, the encoder representation HH is dominated by a component shared by all inputs: sample variation carries about 0.01%0.01\\% of its energy at initialization and only 33–5%5\\% after one epoch of training with a Demand Regularizer (Section [4.2](https://arxiv.org/html/2611.21596v2#S4.SS2 "4.2 Collapse and repair ‣ 4 Experiments ‣ SADL: On the Demand-Supply Geometryof Representation Collapse")). Two mechanisms keep it there. First, the batch normalization (BN) in the projector subtracts the batch mean, so the shared direction lies in the null space of the projector Jacobian, and the gradients of the Demand Regularizer and the task loss both vanish along it. Second, the remaining variation grows mainly through the task gradient and concentrates in a few directions, leaving an effective rank of about 1515 in HH; the endpoint gradient reaches these directions but does little to expand them. The projector can remix and amplify existing variation to meet the Demand Regularizer’s requirements, but cannot recover what HH has lost, so ZZ inherits the degradation in milder form (effective rank about 2020).

We find that the problem is not which Demand Regularizer is universally better, but _whether the demand capacity of the endpoint matches the supply capacity of the encoder representation_.
The answer changes over training and across Demand Regularizers.
Supply has two distinct limitations: the encoder may fail to excite sample-dependent directions, or the projector may fail to transmit them.
We therefore introduce SADL (Supply And Demand Loss), which adds a Supply Regularizer on HH to the Demand Regularizer on ZZ.
SADL reads the demand capacity qq from both the Demand Regularizer and the structure already attained at ZZ, measures the supply capacity kk as the weaker of the sample variation (excitation) in HH and its transmission to ZZ, and corrects HH only while k<qk<q.
On the shared direction, 𝒮\\mathcal{S} supplies the nonzero gradient that the other losses lack; on the remaining directions, it lets the weaker ones grow faster. Within a few hundred steps, sample variation exceeds 80%80\\% of the energy of HH and settles near 99%99\\%, and the effective ranks of HH and ZZ both rise to about 5353. The selected Demand Regularizer remains unchanged; SADL adds no auxiliary networks, learnable gates, or separate regularization schedule.

![Refer to caption](https://arxiv.org/html/2611.21596v2/sadl_overview.png)Figure 1: Overview of SADL. The Demand Regularizer 𝒟⁡(Z)\\mathcal{D}(Z) and qexc=Fexc​(sg⁡(Z))q\_{\\rm exc}=F\_{\\rm exc}(\\operatorname{sg}(Z)) jointly determine the demand capacity qq; excitation and transmission determine the supply capacity kk. Their mismatch is penalized by the one-sided Supply Regularizer 𝒮\\mathcal{S} alongside the task loss. The figure displays the scalar dependence on qq and kk; Section [3.4](https://arxiv.org/html/2611.21596v2#S3.SS4 "3.4 SADL ‣ 3 Method ‣ SADL: On the Demand-Supply Geometryof Representation Collapse") gives its gradient-routing arguments.

We evaluate SADL on LeWorldModel (LeWM) and INTACT with multiple Demand Regularizers in single-task and jointly trained four-task control, and examine its generalization to image classification. Across more than ten tested Demand Regularizers, one epoch of joint four-task INTACT training yields at least 92%92\\% mean search-free success under the reported evaluation protocols (Appendix Figure [5](https://arxiv.org/html/2611.21596v2#A7.F5 "Figure 5 ‣ G.2 Learned endpoint geometry and designable glyphs ‣ Appendix G Endpoint Distributions and Representation Geometry ‣ SADL: On the Demand-Supply Geometryof Representation Collapse")). By epoch three, the INTACT curves reach approximately 96%96\\% mean official Direct success (Appendix Figure [6](https://arxiv.org/html/2611.21596v2#A7.F6.fig1 "Figure 6 ‣ G.4 Asymptotic endpoint optimality and finite-training attainability ‣ Appendix G Endpoint Distributions and Representation Geometry ‣ SADL: On the Demand-Supply Geometryof Representation Collapse")). Across image self-supervised learning datasets, SADL also serves as a near-zero-overhead plug-in that accelerates convergence while yielding more stable and higher-quality representations.

Our contributions are:

- •


We find that the encoder representation of JEPA-style world models is dominated by a shared component from initialization, that a BN projector leaves this component unconstrained by the downstream task and the Demand Regularizer, and that the resulting degradation of HH carries over to ZZ. We cast it as a mismatch between the demand capacity of ZZ and the supply capacity of HH.

- •


We introduce SADL, a low-overhead, adaptive, one-sided Supply Regularizer that attaches to any Demand Regularizer satisfying the stated conditions and targets an observed supply deficit rather than imposing a fixed upstream distribution, and remains stable over orders of magnitude of its weight without extra tuning.

- •


Across more than ten Demand Regularizers, control and image tasks, SADL prevents collapse, speeds up convergence, and gives more stable representations; ablations of the attention backend, the supply terms, the gate, and the demand show that each component is needed.


## 2 Related Work

##### Predictive representations and control world models.

Latent-dynamics models learn compact states for planning or policy improvement ( [Hafner et al., 2019](https://arxiv.org/html/2611.21596v2#bib.bib21 ""); [Hafner et al., 2023](https://arxiv.org/html/2611.21596v2#bib.bib22 ""); [Hansen et al., 2024](https://arxiv.org/html/2611.21596v2#bib.bib23 "")); iCEM and self-predictive representations refine planning and predictive training ( [Pinneri et al., 2021](https://arxiv.org/html/2611.21596v2#bib.bib38 ""); [Schwarzer et al., 2021](https://arxiv.org/html/2611.21596v2#bib.bib41 "")). I-JEPA and V-JEPA predict in learned image/video feature spaces ( [Assran et al., 2023](https://arxiv.org/html/2611.21596v2#bib.bib3 ""); [Bardes et al., 2024](https://arxiv.org/html/2611.21596v2#bib.bib10 "")), with later video models extending toward planning and dense features ( [Assran et al., 2025](https://arxiv.org/html/2611.21596v2#bib.bib4 ""); [Mur-Labadia et al., 2026](https://arxiv.org/html/2611.21596v2#bib.bib33 "")). Other JEPA-style world models explore compact dynamics, object-level latent masking, and value-guided planning ( [Zhou et al., 2024](https://arxiv.org/html/2611.21596v2#bib.bib52 ""); [Nam et al., 2026](https://arxiv.org/html/2611.21596v2#bib.bib34 ""); [Destrade et al., 2026](https://arxiv.org/html/2611.21596v2#bib.bib17 "")). LeWM and INTACT provide the planning and search-free control interfaces studied here ( [Maes et al., 2026](https://arxiv.org/html/2611.21596v2#bib.bib31 ""); [Sun et al., 2026](https://arxiv.org/html/2611.21596v2#bib.bib42 "")); PhyLatent distinguishes statistical non-collapse from dynamics-relevant information ( [Zeng et al., 2026](https://arxiv.org/html/2611.21596v2#bib.bib49 "")). SADL focuses on whether the supply capacity of the encoder representation supports a chosen Demand Regularizer.

##### Self-supervised objectives and collapse.

Contrastive image learning uses pairwise or assignment relations ( [Chen et al., 2020](https://arxiv.org/html/2611.21596v2#bib.bib14 ""); [He et al., 2020](https://arxiv.org/html/2611.21596v2#bib.bib24 ""); [Caron et al., 2020](https://arxiv.org/html/2611.21596v2#bib.bib12 "")), whereas BYOL, SimSiam, and DINO learn without explicit negative pairs through architectural or optimization asymmetries ( [Grill et al., 2020](https://arxiv.org/html/2611.21596v2#bib.bib20 ""); [Chen & He, 2021](https://arxiv.org/html/2611.21596v2#bib.bib15 ""); [Caron et al., 2021](https://arxiv.org/html/2611.21596v2#bib.bib13 "")). Masked prediction and self-distillation provide other routes ( [He et al., 2022](https://arxiv.org/html/2611.21596v2#bib.bib25 ""); [Zhou et al., 2022](https://arxiv.org/html/2611.21596v2#bib.bib53 ""); [Assran et al., 2022](https://arxiv.org/html/2611.21596v2#bib.bib2 ""); [Baevski et al., 2022](https://arxiv.org/html/2611.21596v2#bib.bib6 ""); [Oquab et al., 2024](https://arxiv.org/html/2611.21596v2#bib.bib35 "")). These methods differ in their prediction targets and collapse-avoidance mechanisms; SADL instead studies whether the supply capacity of HH meets the demand capacity of ZZ.

##### Endpoint geometry and statistical regularization.

Alignment and uniformity, whitening, Barlow Twins, VICReg, and VICRegL constrain embedding geometry through distributional or moment statistics ( [Wang & Isola, 2020](https://arxiv.org/html/2611.21596v2#bib.bib44 ""); [Ermolov et al., 2021](https://arxiv.org/html/2611.21596v2#bib.bib18 ""); [Zbontar et al., 2021](https://arxiv.org/html/2611.21596v2#bib.bib48 ""); [Bardes et al., 2022a](https://arxiv.org/html/2611.21596v2#bib.bib8 ""); [Bardes et al., 2022b](https://arxiv.org/html/2611.21596v2#bib.bib9 ""); [Balestriero & LeCun, 2025](https://arxiv.org/html/2611.21596v2#bib.bib7 ""); [Zhao et al., 2026](https://arxiv.org/html/2611.21596v2#bib.bib51 "")). VISReg’s shape term uses sliced W22W\_{2}^{2} matching, while QQWorld’s quantile objective approximates one-dimensional W22W\_{2}^{2}( [Wu et al., 2026](https://arxiv.org/html/2611.21596v2#bib.bib45 ""); [Yu et al., 2026](https://arxiv.org/html/2611.21596v2#bib.bib47 "")). In the balanced setting, Earth Mover’s Distance corresponds to W1W\_{1} for normalized discrete measures with a metric ground cost ( [Peyré & Cuturi, 2019](https://arxiv.org/html/2611.21596v2#bib.bib37 ""); [Rubner et al., 2000](https://arxiv.org/html/2611.21596v2#bib.bib40 "")). Maximal coding rate reduction (MCR2) pursues representational diversity through a log-determinant expansion term ( [Yu et al., 2020](https://arxiv.org/html/2611.21596v2#bib.bib46 "")); its efficient variational form ( [Baek et al., 2022](https://arxiv.org/html/2611.21596v2#bib.bib5 "")), the total coding rate of EMP-SSL ( [Tong et al., 2023](https://arxiv.org/html/2611.21596v2#bib.bib43 "")), and CorInfoMax ( [Ozsoy et al., 2022](https://arxiv.org/html/2611.21596v2#bib.bib36 "")) further develop log-determinant objectives for self-supervised learning. SADL uses the normalized form of the MCR2 expansion term as its excitation function FexcF\_{\\rm exc}; the precise relation and the design differences are stated in Section [4.3](https://arxiv.org/html/2611.21596v2#S4.SS3 "4.3 Internal ablations ‣ 4 Experiments ‣ SADL: On the Demand-Supply Geometryof Representation Collapse"). These objectives constrain endpoint geometry; SADL retains the selected loss as its Demand Regularizer and compares the resulting demand capacity with the excitation and transmission of HH.

##### Projection interfaces and intermediate regularization.

DirectCLR and Guillotine Regularization show that projection and readout choices affect dimensional collapse and downstream utility ( [Jing et al., 2022](https://arxiv.org/html/2611.21596v2#bib.bib27 ""); [Bordes et al., 2023](https://arxiv.org/html/2611.21596v2#bib.bib11 "")). Under specific projector conditions, endpoint variance–covariance control can induce pre-projection independence; VCReg and Seq-VCR also constrain intermediate representations ( [Mialon et al., 2022](https://arxiv.org/html/2611.21596v2#bib.bib32 ""); [Zhu et al., 2023](https://arxiv.org/html/2611.21596v2#bib.bib54 ""); [Arefin et al., 2024](https://arxiv.org/html/2611.21596v2#bib.bib1 "")). Analyses of non-contrastive Siamese learning examine architectural and optimization routes around collapse ( [Zhang et al., 2022](https://arxiv.org/html/2611.21596v2#bib.bib50 ""); [Li et al., 2022](https://arxiv.org/html/2611.21596v2#bib.bib29 "")), while the contrastive–non-contrastive duality concerns relations between loss families under stated assumptions ( [Garrido et al., 2023](https://arxiv.org/html/2611.21596v2#bib.bib19 "")). Unlike fixed intermediate constraints, SADL conditions its correction on the demand capacity read from the selected Demand Regularizer.

## 3 Method

For NN aligned samples, an encoder EθE\_{\\theta} and a projector PϕP\_{\\phi}
produce H=Eθ​(X)∈ℝN×dHH=E\_{\\theta}(X)\\in\\mathbb{R}^{N\\times d\_{H}}
and Z=Pϕ​(H)∈ℝN×dZZ=P\_{\\phi}(H)\\in\\mathbb{R}^{N\\times d\_{Z}}; we call ZZ the endpoint.
We retain the task loss ℒtask\\mathcal{L}\_{\\mathrm{task}} and a
Demand Regularizer 𝒟⁡(Z)≥0\\mathcal{D}(Z)\\geq 0 on the endpoint, where lower values indicate
greater satisfaction and 0<𝒟⁡(0)<∞0<\\mathcal{D}(0)<\\infty.
SADL reads a detached demand capacity qq, measures the
supply capacity kk of HH, and corrects HH through a Supply Regularizer only when k<qk<q.
Figure [2](https://arxiv.org/html/2611.21596v2#S3.F2 "Figure 2 ‣ 3.1 Collapse Mechanism ‣ 3 Method ‣ SADL: On the Demand-Supply Geometryof Representation Collapse") summarizes the demand and supply terms and their gradient routes.

### 3.1 Collapse Mechanism

Let JP​(H)J\_{P}(H) denote the Jacobian of the batch-level projector Z=Pϕ​(H)Z=P\_{\\phi}(H).
Backpropagation gives
∇H𝒟​(Z)=JP​(H)⊤​∇Z𝒟​(Z)\\nabla\_{H}\\mathcal{D}(Z)=J\_{P}(H)^{\\top}\\nabla\_{Z}\\mathcal{D}(Z).
Thus, for any perturbation Δ​H\\Delta H,

|     |     |     |     |
| --- | --- | --- | --- |
|  | \|⟨∇H𝒟​(Z),Δ​H⟩F\|≤‖∇Z𝒟​(Z)‖F​‖JP​(H)​\[Δ​H\]‖F.\\left\|\\left\\langle\\nabla\_{H}\\mathcal{D}(Z),\\Delta H\\right\\rangle\_{F}\\right\|\\leq\\\|\\nabla\_{Z}\\mathcal{D}(Z)\\\|\_{F}\\left\\\|J\_{P}(H)\[\\Delta H\]\\right\\\|\_{F}. |  | (1) |

The corrective signal along a direction of HH is limited
by the projector’s local response and vanishes in the null space of JPJ\_{P}.
A BN projector gives a concrete instance. In training mode,
adding the same vector cc to every row of HH leaves ZZ unchanged, so
Δ​H=𝟏​c⊤\\Delta H=\\mathbf{1}c^{\\top} lies in the null space of JPJ\_{P} and the right-hand side
of Equation [1](https://arxiv.org/html/2611.21596v2#S3.E1 "In 3.1 Collapse Mechanism ‣ 3 Method ‣ SADL: On the Demand-Supply Geometryof Representation Collapse") is zero: neither the Demand
Regularizer nor any loss computed from ZZ acts on the shared component of HH
(Section [4.2](https://arxiv.org/html/2611.21596v2#S4.SS2 "4.2 Collapse and repair ‣ 4 Experiments ‣ SADL: On the Demand-Supply Geometryof Representation Collapse")). The share of this component in HH is therefore unconstrained,
the differences between samples are squeezed, and the representation degrades.
This motivates a direct constraint on HH,
coordinated with the structure formed at ZZ.
We characterize the supply capacity of HH with two measurement functions:
excitation FexcF\_{\\rm exc}, which measures sample-dependent variation, and
transmission FtrF\_{\\rm tr}, which measures its linear association with ZZ.
Likewise, we express the demand capacity of ZZ with FexcF\_{\\rm exc} and FregF\_{\\rm reg}:
the former measures the variation among endpoint samples, and the latter
how the endpoint is distributed under the Demand Regularizer.

Figure 2: Demand–supply mechanism. qregq\_{\\rm reg} and qexcq\_{\\rm exc}, computed from the detached endpoint, determine the demand capacity qq, while the weaker of excitation kexck\_{\\rm exc} and transmission ktrk\_{\\rm tr} determines the supply capacity kk. The Supply Regularizer acts only for k<qk<q and updates HH so that even the smaller supply term meets the demand; ordinary task and Demand Regularizer gradients remain in place.

### 3.2 Three Measurement Functions

For any matrix U∈ℝN×dUU\\in\\mathbb{R}^{N\\times d\_{U}} of NN samples and ϵ>0\\epsilon>0, let

|     |     |     |     |
| --- | --- | --- | --- |
|  | μU=1N​U⊤​𝟏,U¯=U−𝟏​μU⊤,ΣU=1N​U¯⊤​U¯,eU=max⁡{‖U‖F2N​dU,ϵ}.\\mu\_{U}=\\tfrac{1}{N}U^{\\top}\\mathbf{1},\\quad\\bar{U}=U-\\mathbf{1}\\mu\_{U}^{\\top},\\quad\\Sigma\_{U}=\\tfrac{1}{N}\\bar{U}^{\\top}\\bar{U},\\quad e\_{U}=\\max\\!\\left\\{\\tfrac{\\\|U\\\|\_{F}^{2}}{Nd\_{U}},\\epsilon\\right\\}. |  | (2) |

Here μU\\mu\_{U} is the sample mean, U¯\\bar{U} the centered features, ΣU\\Sigma\_{U} the sample covariance, and eUe\_{U} the uncentered mean energy per coordinate, floored at ϵ\\epsilon. These shared statistics underpin the three functions defined below.

##### Excitation Fexc​(U)F\_{\\rm exc}(U).

The goal is a single score that detects both a dominant shared component and spectral concentration, since either form of degradation limits sample variation; this lets the correction excite HH along the directions that are actually missing. Normalizing the log-determinant by the _uncentered_ energy eUe\_{U} (rather than the centered tr⁡(ΣU)\\operatorname{tr}(\\Sigma\_{U})) makes the score sensitive to a large batch-mean relative to sample variation. Formally,

|     |     |     |     |
| --- | --- | --- | --- |
|  | Fexc​(U)=logdet(I+γΣU/eU)mU​log⁡(1+γ​dU/mU),mU=min⁡(dU,N−1),γ>0.F\_{\\mathrm{exc}}(U)=\\frac{\\log\\det(I+\\gamma\\Sigma\_{U}/e\_{U})}{m\_{U}\\log(1+\\gamma d\_{U}/m\_{U})},\\qquad m\_{U}=\\min(d\_{U},N-1),\\quad\\gamma>0. |  | (3) |

This score lies in \[0,1\]\[0,1\] and equals one exactly when the batch is as isotropic as its rank mUm\_{U} permits (Appendix [A](https://arxiv.org/html/2611.21596v2#A1 "Appendix A Theoretical Derivations and Implementation Details ‣ SADL: On the Demand-Supply Geometryof Representation Collapse")). It is orthogonally invariant and scale invariant whenever the energy floor is inactive. With fU=tr⁡(ΣU)/(dU​eU)f\_{U}=\\operatorname{tr}(\\Sigma\_{U})/(d\_{U}e\_{U}) the fraction of energy in sample variation, Fexc​(U)≤log⁡(1+γ​dU​fU/mU)/log⁡(1+γ​dU/mU)F\_{\\mathrm{exc}}(U)\\leq\\log(1+\\gamma d\_{U}f\_{U}/m\_{U})/\\log(1+\\gamma d\_{U}/m\_{U}), with equality when all nonzero eigenvalues of ΣU\\Sigma\_{U} are equal. A dominant shared component lowers this bound; concentration in few directions keeps FexcF\_{\\mathrm{exc}} below it. One score therefore covers both failure modes.

##### Transmission Ftr​(H,Z)F\_{\\rm tr}(H,Z).

Excitation alone does not check whether the sample variation in HH actually reaches ZZ. The projector could, in principle, discard it. We measure alignment through regularized canonical correlation ( [Hotelling, 1936](https://arxiv.org/html/2611.21596v2#bib.bib26 "")). Let ΣH​Z=N−1​H¯⊤​Z¯\\Sigma\_{HZ}=N^{-1}\\bar{H}^{\\top}\\bar{Z} and define

|     |     |     |     |
| --- | --- | --- | --- |
|  | AH=ΣH+ρτHI,AZ=ΣZ+ρτZI,τU=max{tr⁡(ΣU)dU,ϵ},K=AH−1/2ΣH​ZAZ−1/2,A\_{H}=\\Sigma\_{H}+\\rho\\tau\_{H}I,\\quad A\_{Z}=\\Sigma\_{Z}+\\rho\\tau\_{Z}I,\\quad\\tau\_{U}=\\max\\!\\left\\{\\tfrac{\\operatorname{tr}(\\Sigma\_{U})}{d\_{U}},\\epsilon\\right\\},\\quad K=A\_{H}^{-1/2}\\Sigma\_{HZ}A\_{Z}^{-1/2}, |  | (4) |

Here τU\\tau\_{U} is the mean per-coordinate variance of UU, so the ridge ρ​τU​I\\rho\\tau\_{U}I with coefficient ρ>0\\rho>0 is relative to the scale of UU; AHA\_{H} and AZA\_{Z} are the regularized covariances, and KK is the whitened cross-covariance. We then set

|     |     |     |     |
| --- | --- | --- | --- |
|  | Ftr​(H,Z)=logdet(I+γK⊤K)m​log⁡(1+γ)=1m​∑i=1mlog⁡(1+γ​si2)log⁡(1+γ),m=min⁡(dH,dZ,N−1),F\_{\\mathrm{tr}}(H,Z)=\\frac{\\log\\det(I+\\gamma K^{\\top}K)}{m\\log(1+\\gamma)}=\\frac{1}{m}\\sum\_{i=1}^{m}\\frac{\\log(1+\\gamma s\_{i}^{2})}{\\log(1+\\gamma)},\\qquad m=\\min(d\_{H},d\_{Z},N-1), |  | (5) |

where s1≥⋯≥sms\_{1}\\geq\\cdots\\geq s\_{m} are the singular values of KK (the regularized canonical correlations). Normalizing over all mm interface modes distinguishes broad alignment from correlation in only a few directions. The relative ridge scale τU\\tau\_{U} on the HH side retains its gradient, which preserves forward and backward invariance of ktr=Ftr​(H,sg⁡(Z))k\_{\\rm tr}=F\_{\\rm tr}(H,\\operatorname{sg}(Z)) to global rescaling of HH when the floor is inactive. We need this invariance so that ktrk\_{\\rm tr} measures how the variation of HH is transmitted rather than its magnitude; otherwise the Supply Regularizer could raise ktrk\_{\\rm tr} merely by rescaling HH. This is a second-order association proxy; it does not capture nonlinear dependence, and both its value and gradient vanish at zero cross-covariance. In practice, transmission acts as a safeguard: it contributes no gradient while transmission keeps up with excitation and takes over when it falls behind (Section [4.3](https://arxiv.org/html/2611.21596v2#S4.SS3 "4.3 Internal ablations ‣ 4 Experiments ‣ SADL: On the Demand-Supply Geometryof Representation Collapse")).

##### Regularizer readout Freg​(Z)F\_{\\rm reg}(Z).

To read demand from both the endpoint and the chosen Demand Regularizer, we need a score of how well that regularizer is currently satisfied that is normalized across the scales of different Demand Regularizers. We define

|     |     |     |     |
| --- | --- | --- | --- |
|  | Freg​(Z)=clip⁡(1−𝒟⁡(Z)𝒟⁡(0),0,1).F\_{\\mathrm{reg}}(Z)=\\operatorname{clip}\\!\\left(1-\\frac{\\mathcal{D}(Z)}{\\mathcal{D}(0)},0,1\\right). |  | (6) |

FregF\_{\\rm reg} is zero when the Demand Regularizer is at its worst feasible value and rises toward one as it is satisfied. The normalization by 𝒟⁡(0)\\mathcal{D}(0) (the loss on a shape-matched zero input) makes the score invariant to common positive scaling of 𝒟⁡(Z)\\mathcal{D}(Z) and 𝒟⁡(0)\\mathcal{D}(0), but it depends on the prescribed loss zero point.

### 3.3 Demand and Supply Capacity

The demand capacity combines two terms from the detached endpoint:
qreg=Freg​(sg⁡(Z))q\_{\\mathrm{reg}}=F\_{\\mathrm{reg}}(\\operatorname{sg}(Z)) and
qexc=Fexc​(sg⁡(Z))q\_{\\mathrm{exc}}=F\_{\\mathrm{exc}}(\\operatorname{sg}(Z)).
Here qregq\_{\\mathrm{reg}} increases as the Demand Regularizer is satisfied,
while qexcq\_{\\mathrm{exc}} measures the current sample variation at the endpoint.
The demand capacity is the geometric mean of the two terms,

|     |     |     |     |
| --- | --- | --- | --- |
|  | q=qreg​qexc,q=\\sqrt{q\_{\\mathrm{reg}}\\,q\_{\\mathrm{exc}}}, |  | (7) |

so that qq is high only when both terms are high.
Appendix [A](https://arxiv.org/html/2611.21596v2#A1 "Appendix A Theoretical Derivations and Implementation Details ‣ SADL: On the Demand-Supply Geometryof Representation Collapse") treats the general interpolation
qreg1−α​qexcαq\_{\\mathrm{reg}}^{1-\\alpha}q\_{\\mathrm{exc}}^{\\alpha} and its ϵ\\epsilon-smoothed implementation;
we use α=1/2\\alpha=1/2 throughout.
Thus qq follows the endpoint during training without a learned coefficient, so the demand adapts by itself; a constant demand matches it only when tuned for each setting (Section [4.3](https://arxiv.org/html/2611.21596v2#S4.SS3 "4.3 Internal ablations ‣ 4 Experiments ‣ SADL: On the Demand-Supply Geometryof Representation Collapse"); Table [3](https://arxiv.org/html/2611.21596v2#S4.T3 "Table 3 ‣ Adaptive demand. ‣ 4.3 Internal ablations ‣ 4 Experiments ‣ SADL: On the Demand-Supply Geometryof Representation Collapse")).

The supply capacity is the weaker of the two supply terms:

|     |     |     |     |
| --- | --- | --- | --- |
|  | k=min⁡{kexc,ktr},kexc=Fexc​(H),ktr=Ftr​(H,sg⁡(Z)).k=\\min\\{k\_{\\mathrm{exc}},k\_{\\mathrm{tr}}\\},\\qquad k\_{\\mathrm{exc}}=F\_{\\mathrm{exc}}(H),\\qquad k\_{\\mathrm{tr}}=F\_{\\mathrm{tr}}(H,\\operatorname{sg}(Z)). |  | (8) |

Hence k≥qk\\geq q requires both terms to reach qq, so that even the smaller
supply term meets the demand.

### 3.4 SADL

We penalize insufficient supply capacity through the one-sided
Supply Regularizer

|     |     |     |     |
| --- | --- | --- | --- |
|  | 𝒮⁡(H,sg⁡(Z))=\[log⁡q+ϵk+ϵ\]+2,\[x\]+=max⁡(x,0).\\mathcal{S}\\bigl(H,\\operatorname{sg}(Z)\\bigr)=\\left\[\\log\\frac{q+\\epsilon}{k+\\epsilon}\\right\]\_{+}^{2},\\qquad\[x\]\_{+}=\\max(x,0). |  | (9) |

It covers both excitation and transmission and is zero by construction
whenever the supply capacity meets the demand capacity.

The complete objective is

|     |     |     |     |
| --- | --- | --- | --- |
|  | ℒ=ℒtask+λD​𝒟​(Z)+λS​𝒮​(H,sg⁡(Z)).\\mathcal{L}=\\mathcal{L}\_{\\mathrm{task}}+\\lambda\_{D}\\mathcal{D}(Z)+\\lambda\_{S}\\mathcal{S}\\bigl(H,\\operatorname{sg}(Z)\\bigr). |  | (10) |

Here λD\\lambda\_{D} weights the Demand Regularizer and λS\\lambda\_{S} weights the Supply Regularizer;
SADL denotes the pair. Setting λS=0\\lambda\_{S}=0 recovers the 𝒟\\mathcal{D}-only baseline.
The detached demand capacity and endpoint direct the correction
toward HH; the task loss and the Demand Regularizer retain their
normal gradients.
Because the Supply Regularizer remains active whenever a nonzero demand capacity exceeds
the supply capacity, it can also repair a near-collapsed checkpoint
(Appendix [D.6](https://arxiv.org/html/2611.21596v2#A4.SS6 "D.6 SADL Repairs Near-Collapsed Checkpoints ‣ Appendix D Collapse Phenomenology and Path Diagnosis ‣ SADL: On the Demand-Supply Geometryof Representation Collapse")).

The resulting encoder gradient, −a​JEθ⊤​∇Hk-aJ\_{E\_{\\theta}}^{\\top}\\nabla\_{H}k with aa set by the deficit, bypasses the projector Jacobian; when excitation is the smaller supply term it strengthens weak but nonzero spectral directions while preserving total feature energy (Appendix [A.6](https://arxiv.org/html/2611.21596v2#A1.SS6 "A.6 Gradient Paths and Boundary Behavior ‣ Appendix A Theoretical Derivations and Implementation Details ‣ SADL: On the Demand-Supply Geometryof Representation Collapse"), Proposition [1](https://arxiv.org/html/2611.21596v2#Thmproposition1 "Proposition 1 (Spectral equalization under excitation limitation). ‣ Spectral equalization. ‣ A.6 Gradient Paths and Boundary Behavior ‣ Appendix A Theoretical Derivations and Implementation Details ‣ SADL: On the Demand-Supply Geometryof Representation Collapse")).

Sequence features are aligned in batch–time order. Centering,
covariance, whitening, and log-determinant calculations use FP32
within each task’s local minibatch before shared-parameter
gradients are averaged across tasks. Excitation energy and
covariance-relative whitening scales retain their gradients,
while 𝒟⁡(0)\\mathcal{D}(0) is cached from a shape-matched zero input.
The architecture and endpoint computation paths remain unchanged.

## 4 Experiments

Experiments are organized in six parts: (1) setup, (2) collapse and repair, (3) internal ablations, (4) convergence and representation quality, (5) general adaptation across Demand Regularizers, and (6) generalization to image tasks. Extended benchmarks and per-task results appear in the appendix.

### 4.1 Experimental setup

We evaluate INTACT and LeWorldModel (LeWM) ( [Maes et al., 2026](https://arxiv.org/html/2611.21596v2#bib.bib31 ""); [Sun et al., 2026](https://arxiv.org/html/2611.21596v2#bib.bib42 "")) on PushT ( [Chi et al., 2023](https://arxiv.org/html/2611.21596v2#bib.bib16 "")), Cube, Reacher, and TwoRoom, both separately and under joint four-task training, with three Demand Regularizers: VISReg ( [Wu et al., 2026](https://arxiv.org/html/2611.21596v2#bib.bib45 "")), SIGReg ( [Balestriero & LeCun, 2025](https://arxiv.org/html/2611.21596v2#bib.bib7 "")), and QQWorld ( [Yu et al., 2026](https://arxiv.org/html/2611.21596v2#bib.bib47 "")). In the primary comparison, joint models share a ViT-Tiny encoder, projector, and BatchNorm; the independent Flash collapse diagnostic uses the same shared BatchNorm (Appendix [D](https://arxiv.org/html/2611.21596v2#A4 "Appendix D Collapse Phenomenology and Path Diagnosis ‣ SADL: On the Demand-Supply Geometryof Representation Collapse")). Unless noted otherwise, SADL uses α=0.5\\alpha=0.5 and λS=0.01\\lambda\_{S}=0.01, and control models use BF16. INTACT uses search-free Direct control, whereas LeWM uses Pure-CEM. All control scores below are four-task macro success on the official benchmark. The primary performance comparison uses three training seeds per configuration and evaluates 300 episodes per task at each checkpoint; we report the mean and sample standard deviation across training seeds. The independent collapse diagnostic uses ten training seeds, with its protocol specified in the table caption. Throughout, we classify each training seed at the end of training by the fraction fHf\_{H} of the energy of HH carried by sample variation on the fixed probe: _collapsed_ if fH<0.05f\_{H}<0.05, _degraded_ if 0.05≤fH<0.50.05\\leq f\_{H}<0.5, _over-regularized_ if fH≥0.5f\_{H}\\geq 0.5 but official SR falls below 30%30\\%, and _normal_ otherwise. Tables report these counts as N/O/D/C.

Both the single-task and joint four-task blocks of Table [4](https://arxiv.org/html/2611.21596v2#S4.T4 "Table 4 ‣ Adaptive demand. ‣ 4.3 Internal ablations ‣ 4 Experiments ‣ SADL: On the Demand-Supply Geometryof Representation Collapse") use the same training configuration and Demand Regularizer weights (SIGReg 0.030.03, VISReg 1.51.5, QQWorld 3.53.5; Appendix [C.1](https://arxiv.org/html/2611.21596v2#A3.SS1 "C.1 World-Model Training ‣ Appendix C Experimental Setup and Statistical Protocols ‣ SADL: On the Demand-Supply Geometryof Representation Collapse")). The joint block holds the encoder and predictor attention backends fixed between baseline and +SADL, whereas the single-task block uses the historical backend pairing (MATH baseline, Flash +SADL); per-task breakdowns, additional benchmarks, and multi-epoch results appear in Appendix [E](https://arxiv.org/html/2611.21596v2#A5 "Appendix E Additional Control Results ‣ SADL: On the Demand-Supply Geometryof Representation Collapse").

### 4.2 Collapse and repair

We compare 𝒟\\mathcal{D}-only and +SADL training by the official success rate, the seed outcomes, and fixed-probe statistics of HH and ZZ (Table [1](https://arxiv.org/html/2611.21596v2#S4.T1 "Table 1 ‣ 4.2 Collapse and repair ‣ 4 Experiments ‣ SADL: On the Demand-Supply Geometryof Representation Collapse")): the fraction of energy in sample variation f=tr⁡(Σ)/(d​e)f=\\operatorname{tr}(\\Sigma)/(d\\,e), the effective rank, the mean sample cosine, and the prediction loss. The results answer the two points of the introduction. _Shared component in the null space._ At initialization, sample variation carries about 0.01%0.01\\% of the energy of HH, and with a Demand Regularizer alone it is still 33–5%5\\% after one epoch, while ZZ already carries 3030–42%42\\%. Along the shared direction, the projector’s Jacobian–vector product is of order 10−1310^{-13}, and the gradient energy there is about 10−1010^{-10} for the Demand Regularizer and 10−910^{-9} for the task loss, but 4242–65%65\\% for 𝒮\\mathcal{S}. _Variation in few directions._ The remaining variation stays concentrated: erank⁡(H)\\operatorname{erank}(H) is 1515–1717 and the mean sample cosine of HH is about 0.960.96. Judged at the end of training (epoch 2), every 𝒟\\mathcal{D}-only seed is degraded, and with Flash part of them collapse: all ten without a Demand Regularizer and five of ten with SIGReg.

Every SADL seed is normal, and SADL roughly doubles LeWM success; within a quarter of an epoch sample variation exceeds 95%95\\% of the energy of HH, and after one epoch the effective ranks of HH and ZZ reach about 5353. Part of this correction goes through the bias β\\beta of the encoder’s final LayerNorm, which is added identically to every sample and so moves only the shared component: β\\beta grows to cancel the shared mean, and the norm of the batch mean of HH falls from 1313–14.714.7 to about 1.41.4. Because the Supply Regularizer stays active whenever demand exceeds supply, SADL also repairs near-collapsed checkpoints (Appendix [D.6](https://arxiv.org/html/2611.21596v2#A4.SS6 "D.6 SADL Repairs Near-Collapsed Checkpoints ‣ Appendix D Collapse Phenomenology and Path Diagnosis ‣ SADL: On the Demand-Supply Geometryof Representation Collapse")). The single-task 𝒟\\mathcal{D}-only baseline of Section [4.4](https://arxiv.org/html/2611.21596v2#S4.SS4 "4.4 Convergence and representation quality ‣ 4 Experiments ‣ SADL: On the Demand-Supply Geometryof Representation Collapse") uses MATH because 𝒟\\mathcal{D}-only training with Flash is collapse-prone; with matched backends and the same number of updates, +SADL reaches 96.3%96.3\\% with both on INTACT at epoch 2, and LeWM rises from 46.0%46.0\\% to 70.4%70.4\\% under MATH and from 31.4%31.4\\% to 69.1%69.1\\% under Flash (Appendix Table [40](https://arxiv.org/html/2611.21596v2#A9.T40 "Table 40 ‣ I.1 Matched Attention Backend and Training Budget ‣ Appendix I Matched Backends, Demand, Direct Regularizers, and Sensitivity ‣ SADL: On the Demand-Supply Geometryof Representation Collapse")). The gain of SADL is therefore not a backend effect.

Table 1: Collapse and repair in four-task SIGReg training, at epoch 1 unless noted. SR is official four-task success (%; mean ±\\pm SD over seeds; LeWM Pure-CEM, INTACT Direct). Probe columns are fixed-probe medians over tasks and training seeds (LeWM ten seeds, INTACT three seeds). N/O/D/C counts training seeds that end normal, over-regularized, degraded, or collapsed (Section [4](https://arxiv.org/html/2611.21596v2#S4 "4 Experiments ‣ SADL: On the Demand-Supply Geometryof Representation Collapse")); outcomes are judged at the end of training. ff is the fraction of energy in sample variation, cos¯\\overline{\\cos} the mean off-diagonal sample cosine, and LpredL\_{\\rm pred} the latent prediction loss. Ep. 0.25 is step 1,423 of 5,695 updates. ‡With f<10−6f<10^{-6} the centered covariance is at the numerical floor, so this effective rank reflects numerical noise rather than sample diversity.

| Model | Setting | SR | N/O/D/C | fHf\_{H} | fZf\_{Z} | erank⁡(H)\\operatorname{erank}(H) | erank⁡(Z)\\operatorname{erank}(Z) | cos¯H\\overline{\\cos}\_{H} | cos¯Z\\overline{\\cos}\_{Z} | LpredL\_{\\rm pred} |
| LeWM | initialization | 21.5±0.021.5\\pm 0.0 | – | .0001.0001 | .0001.0001 | 33.233.2 | 37.137.1 | .999.999 | .999.999 | .078.078 |
|  | MATH, 𝒟\\mathcal{D}-only | 32.0±1.632.0\\pm 1.6 | 0/0/10/00/0/10/0 | .039.039 | .343.343 | 17.317.3 | 21.421.4 | .961.961 | .662.662 | .744.744 |
|  | Flash, no 𝒟\\mathcal{D} | 24.1±1.224.1\\pm 1.2 | 0/0/0/100/0/0/10 | .0000.0000 | .0000.0000 | 69.4‡69.4^{\\ddagger} | 65.3‡65.3^{\\ddagger} | 1.0001.000 | 1.0001.000 | 6.3776.377 |
|  | Flash, 𝒟\\mathcal{D}-only | 31.9±5.731.9\\pm 5.7 | 0/0/5/50/0/5/5 | .033.033 | .355.355 | 14.514.5 | 18.518.5 | .967.967 | .660.660 | .995.995 |
|  | Flash, +SADL | 65.0±3.5\\bm{65.0\\pm 3.5} | 𝟏𝟎/𝟎/𝟎/𝟎\\mathbf{10/0/0/0} | .986\\mathbf{.986} | .990\\mathbf{.990} | 52.7\\mathbf{52.7} | 53.3\\mathbf{53.3} | .012\\mathbf{.012} | .008\\mathbf{.008} | .017\\mathbf{.017} |
| INTACT | initialization | 19.7±2.619.7\\pm 2.6 | – | .0001.0001 | .0001.0001 | 21.521.5 | 23.023.0 | .999.999 | .999.999 | .078.078 |
|  | MATH, 𝒟\\mathcal{D}-only | 40.5±8.540.5\\pm 8.5 | 0/0/3/00/0/3/0 | .033.033 | .304.304 | 17.017.0 | 19.719.7 | .967.967 | .703.703 | 1.1721.172 |
|  | Flash, 𝒟\\mathcal{D}-only | 45.8±2.645.8\\pm 2.6 | 0/0/2/10/0/2/1 | .046.046 | .415.415 | 14.814.8 | 19.919.9 | .954.954 | .593.593 | 1.0071.007 |
|  | MATH, +SADL, ep. 0.25 | 82.6±2.182.6\\pm 2.1 | – | .956.956 | .982.982 | 28.728.7 | 29.329.3 | .043.043 | .016.016 | .043.043 |
|  | MATH, +SADL | 94.9±0.494.9\\pm 0.4 | 𝟑/𝟎/𝟎/𝟎\\mathbf{3/0/0/0} | .983\\mathbf{.983} | .990\\mathbf{.990} | 52.4\\mathbf{52.4} | 52.9\\mathbf{52.9} | .015\\mathbf{.015} | .008\\mathbf{.008} | .019\\mathbf{.019} |
|  | Flash, +SADL | 95.4±0.2\\bm{95.4\\pm 0.2} | 𝟑/𝟎/𝟎/𝟎\\mathbf{3/0/0/0} | .983\\mathbf{.983} | .990\\mathbf{.990} | 52.5\\mathbf{52.5} | 52.8\\mathbf{52.8} | .016\\mathbf{.016} | .008\\mathbf{.008} | .017\\mathbf{.017} |

### 4.3 Internal ablations

We ablate the Supply Regularizer on HH and the adaptive demand. Table [2](https://arxiv.org/html/2611.21596v2#S4.T2 "Table 2 ‣ Supply Regularizer on 𝐻. ‣ 4.3 Internal ablations ‣ 4 Experiments ‣ SADL: On the Demand-Supply Geometryof Representation Collapse") lists one ablation cell per row, grouped by the component it tests. All cells are four-task INTACT with SIGReg; SR is reported at epoch 1, and seed outcomes use the N/O/D/C classification of Section [4](https://arxiv.org/html/2611.21596v2#S4 "4 Experiments ‣ SADL: On the Demand-Supply Geometryof Representation Collapse").

##### Supply Regularizer on HH.

_Supply term._ With tr-only, two of three seeds collapse. At the default λS=0.01\\lambda\_{S}=0.01, the correction is about 2%2\\% of the task gradient and ktrk\_{\\rm tr} is never the smaller term, so exc-only and SADL optimize the same objective. For larger λS\\lambda\_{S}, excitation catches up and SADL increasingly selects ktrk\_{\\rm tr} (up to 63%63\\% of TwoRoom training steps at λS=0.3\\lambda\_{S}=0.3); it then holds transmission at the level of excitation, whereas exc-only lets it fall lower (Appendix [I](https://arxiv.org/html/2611.21596v2#A9 "Appendix I Matched Backends, Demand, Direct Regularizers, and Sensitivity ‣ SADL: On the Demand-Supply Geometryof Representation Collapse"); controlled cases in Appendix Figure [4](https://arxiv.org/html/2611.21596v2#A6.F4 "Figure 4 ‣ F.3 Independent roles of the two supply capacities ‣ Appendix F Structural Ablations and Mechanism Diagnostics ‣ SADL: On the Demand-Supply Geometryof Representation Collapse")). Over λS∈\[0.3,1\]\\lambda\_{S}\\in\[0.3,1\], SADL is higher than exc-only in both its best weight and its worst seed. _Gate and potential._ The one-sided linear form is lower on both models (95.31%95.31\\% on INTACT; 58.458.4 versus 63.0%63.0\\% on LeWM). Without the direct gradient of the Demand Regularizer (𝒮\\mathcal{S}-only), two of three seeds degrade and success stays below 50%50\\% on INTACT and 23%23\\% on LeWM. _Regularizers on HH without gate or demand._ Under the same tuning budget, regularizing HH directly reaches the same best success rate, but only SADL stays stable over two orders of magnitude of its weight: the always-on coding rate, which is the same excitation score without gate and demand, degrades or collapses at small weights and is over-regularized at large ones. The MCR2 expansion term ( [Yu et al., 2020](https://arxiv.org/html/2611.21596v2#bib.bib46 ""); [Baek et al., 2022](https://arxiv.org/html/2611.21596v2#bib.bib5 "")) is the closest relative of FexcF\_{\\rm exc}; it computes the rate on uncentered, unit-normalized features, so the shared component and the sample differences enter the same log-determinant and are not separated (a constant representation still has a positive rate, whereas FexcF\_{\\rm exc} is zero). It therefore does not read how much of the energy of HH is sample variation, and five of its seeds are over-regularized.

Table 2: Internal ablations, four-task INTACT Direct with SIGReg, official SR (%) at epoch 1. Every row uses three training seeds per λ\\lambda value; Weights is the number of λ\\lambda values tried. N/O/D/C counts seeds over all λ\\lambda values; Best SR gives the best λ\\lambda in parentheses; Worst seed is the lowest single-seed SR over all λ\\lambda values, with its λ\\lambda in parentheses. SADL uses k=min⁡{kexc,ktr}k=\\min\\{k\_{\\rm exc},k\_{\\rm tr}\\}, exc-only k=kexck=k\_{\\rm exc}, and tr-only k=ktrk=k\_{\\rm tr}. At λS=.01\\lambda\_{S}=.01, ktrk\_{\\rm tr} is never the smaller term, so exc-only coincides with SADL and the two are compared for λS≥0.3\\lambda\_{S}\\geq 0.3, where ktrk\_{\\rm tr} is selected. Each SADL row comes from the same run batch as the rows it is compared with. Every weight is listed in Appendix Table [45](https://arxiv.org/html/2611.21596v2#A9.T45 "Table 45 ‣ I.3 Direct Regularizers on the Encoder Representation ‣ Appendix I Matched Backends, Demand, Direct Regularizers, and Sensitivity ‣ SADL: On the Demand-Supply Geometryof Representation Collapse").

|     |     |     |     |     |     |
| --- | --- | --- | --- | --- | --- |
| Ablation cell | Weight range | Weights | N/O/D/C | Best SR | Worst seed |
| Supply term |
| SADL | .01.01 | 1 | 𝟑/𝟎/𝟎/𝟎\\mathbf{3/0/0/0} | 95.58\\mathbf{95.58} | 95.42\\mathbf{95.42} |
| tr-only | .01.01 | 1 | 1/0/0/21/0/0/2 | 47.9447.94 | 23.3323.33 |
| SADL | .3.3–11 | 2 | 𝟔/𝟎/𝟎/𝟎\\mathbf{6/0/0/0} | 93.50\\mathbf{93.50} (11) | 92.50\\mathbf{92.50} (.3.3) |
| exc-only | .3.3–11 | 2 | 6/0/0/06/0/0/0 | 93.0893.08 (11) | 91.1791.17 (.3.3) |
| Gate and potential |
| SADL | .01.01 | 1 | 𝟑/𝟎/𝟎/𝟎\\mathbf{3/0/0/0} | 95.58\\mathbf{95.58} | 95.42\\mathbf{95.42} |
| Two-sided u2u^{2} (no gate) | .01.01 | 1 | 3/0/0/03/0/0/0 | 95.6495.64 | 88.4288.42 |
| One-sided linear \[u\]+\[u\]\_{+} | .01.01 | 1 | 3/0/0/03/0/0/0 | 95.3195.31 | 94.7594.75 |
| 𝒮\\mathcal{S}-only (no direct gradient of 𝒟\\mathcal{D}) | .01.01 | 1 | 1/0/2/01/0/2/0 | 45.6945.69 | 33.3333.33 |
| Regularizers on HH without gate or demand |
| SADL | .01.01–11 | 5 | 𝟏𝟓/𝟎/𝟎/𝟎\\mathbf{15/0/0/0} | 95.42\\mathbf{95.42} (.01.01) | 91.17\\mathbf{91.17} (11) |
| Always-on coding rate | .03.03–33 | 5 | 11/2/1/111/2/1/1 | 95.2895.28 (.1.1) | 25.0025.00 (.03.03) |
| MCR2 expansion | .03.03–1010 | 8 | 18/5/1/018/5/1/0 | 94.7594.75 (.3.3) | 13.3313.33 (.1.1) |
| VCReg | .01.01–11 | 5 | 15/0/0/015/0/0/0 | 94.7594.75 (.1.1) | 87.4287.42 (.01.01) |

##### Adaptive demand.

A constant demand matches the adaptive qq only when tuned for each setting: the best constant is 0.70.7 for SIGReg and 0.90.9 for VISReg in control, and 0.90.9, 0.680.68, and 0.50.5 on Imagenette, ImageNet-LT, and CIFAR-10, while the adaptive qq stays within seed variation of the best constant in all five (Table [3](https://arxiv.org/html/2611.21596v2#S4.T3 "Table 3 ‣ Adaptive demand. ‣ 4.3 Internal ablations ‣ 4 Experiments ‣ SADL: On the Demand-Supply Geometryof Representation Collapse")). A constant demand must therefore be re-tuned for each setting, whereas the adaptive qq needs no tuning.

Table 3: Constant demand qq versus adaptive demand. Control: four-task INTACT, official SR (%). Images: Imagenette online probe at epoch 800 (3 seeds), ImageNet-LT best online accuracy within 100 epochs (3 seeds), CIFAR-10 validation accuracy at epoch 100 (5 seeds).

|  | SIGReg control | VISReg control | Image accuracy |
| --- | --- | --- | --- |
| Demand | Ep. 1 | Ep. 2 | Ep. 1 | Ep. 2 | Imagenette | ImageNet-LT | CIFAR-10 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| baseline | – | – | – | – | 90.19±.2690.19\\pm.26 | 22.51±.4622.51\\pm.46 | 78.38±.1678.38\\pm.16 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| q=0.3q=0.3 | 94.1±.894.1\\pm.8 | 95.5±.895.5\\pm.8 | 94.4±.394.4\\pm.3 | 96.5±.296.5\\pm.2 | 90.32±.0390.32\\pm.03 | 22.20±.1522.20\\pm.15 | 78.91±.3578.91\\pm.35 |
| q=0.5q=0.5 | 95.0±.295.0\\pm.2 | 96.1±.296.1\\pm.2 | 95.3±.395.3\\pm.3 | 96.8±.296.8\\pm.2 | 90.49±.2390.49\\pm.23 | 22.60±.1922.60\\pm.19 | 79.06±.26\\bm{79.06\\pm.26} |
| q=0.68q=0.68 | 94.9±.294.9\\pm.2 | 96.3±.696.3\\pm.6 | 95.4±.795.4\\pm.7 | 97.1±.297.1\\pm.2 | 90.61±.4390.61\\pm.43 | 23.00±.06\\bm{23.00\\pm.06} | 78.77±.4278.77\\pm.42 |
| q=0.7q=0.7 | 95.4±.295.4\\pm.2 | 96.8±.096.8\\pm.0 | 95.8±.795.8\\pm.7 | 97.1±.397.1\\pm.3 | 90.57±.2390.57\\pm.23 | 22.74±.0922.74\\pm.09 | 78.90±.5578.90\\pm.55 |
| q=0.9q=0.9 | 95.1±.595.1\\pm.5 | 96.3±.296.3\\pm.2 | 95.5±.495.5\\pm.4 | 97.1±.297.1\\pm.2 | 90.66±.4690.66\\pm.46 | 22.68±.0822.68\\pm.08 | 78.75±.3878.75\\pm.38 |
| adaptive | 94.9±.8\\bm{94.9\\pm.8} | 96.5±.2\\bm{96.5\\pm.2} | 95.8±.6\\bm{95.8\\pm.6} | 97.1±.6\\bm{97.1\\pm.6} | 91.04±.22\\bm{91.04\\pm.22} | 22.92±.07\\bm{22.92\\pm.07} | 78.75±.47\\bm{78.75\\pm.47} |

Table 4: Epoch 1 official macro success rate (SR, %; mean ±\\pm SD over three seeds) and matched-stage fixed probes, for single-task training and joint four-task training. SR\\mathrm{SR}/SRSADL\\mathrm{SR}\_{\\rm SADL} are without/with SADL; erank is effective rank, cos is mean off-diagonal sample cosine, and subscripts H/ZH/Z indicate the representation. Probe entries show baseline →\\to +SADL (three-seed means).

|     |     |     |     |     |     |     |     |     |     |     |     |     |     |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Model | 𝒟\\mathcal{D} | SR\\mathrm{SR} | SRSADL\\mathrm{SR}\_{\\rm SADL} | erankH\\mathrm{erank}\_{H} | cosH\\mathrm{cos}\_{H} | erankZ\\mathrm{erank}\_{Z} | cosZ\\mathrm{cos}\_{Z} | LpredL\_{\\rm pred} |
| Single-task |
| LeWM | SIGReg | 45.25±6.5045.25\\pm 6.50 | 72.19±0.97\\mathbf{72.19\\pm 0.97} | 15.0815.08→{}\\to{} | 51.90\\mathbf{51.90} | .963.963→{}\\to{} | .013\\mathbf{.013} | 22.9722.97→{}\\to{} | 46.32\\mathbf{46.32} | .421.421→{}\\to{} | .007\\mathbf{.007} | 3.2473.247→{}\\to{} | .021\\mathbf{.021} |
|  | VISReg | 55.67±5.4655.67\\pm 5.46 | 76.31±1.23\\mathbf{76.31\\pm 1.23} | 13.3013.30→{}\\to{} | 45.60\\mathbf{45.60} | .943.943→{}\\to{} | .013\\mathbf{.013} | 21.3621.36→{}\\to{} | 34.59\\mathbf{34.59} | .214.214→{}\\to{} | .007\\mathbf{.007} | .586.586→{}\\to{} | .011\\mathbf{.011} |
|  | QQWorld | 51.19±6.9851.19\\pm 6.98 | 75.28±1.73\\mathbf{75.28\\pm 1.73} | 15.3315.33→{}\\to{} | 51.49\\mathbf{51.49} | .956.956→{}\\to{} | .013\\mathbf{.013} | 26.2526.25→{}\\to{} | 47.54\\mathbf{47.54} | .287.287→{}\\to{} | .007\\mathbf{.007} | .869.869→{}\\to{} | .018\\mathbf{.018} |
| INTACT | SIGReg | 58.64±8.1458.64\\pm 8.14 | 95.33±0.44\\mathbf{95.33\\pm 0.44} | 15.2815.28→{}\\to{} | 51.96\\mathbf{51.96} | .976.976→{}\\to{} | .011\\mathbf{.011} | 25.8625.86→{}\\to{} | 47.95\\mathbf{47.95} | .363.363→{}\\to{} | .007\\mathbf{.007} | 3.1603.160→{}\\to{} | .021\\mathbf{.021} |
|  | VISReg | 71.97±12.7971.97\\pm 12.79 | 95.75±0.08\\mathbf{95.75\\pm 0.08} | 13.7413.74→{}\\to{} | 46.07\\mathbf{46.07} | .963.963→{}\\to{} | .014\\mathbf{.014} | 23.7723.77→{}\\to{} | 37.39\\mathbf{37.39} | .264.264→{}\\to{} | .007\\mathbf{.007} | .620.620→{}\\to{} | .012\\mathbf{.012} |
|  | QQWorld | 61.56±8.6161.56\\pm 8.61 | 95.47±0.21\\mathbf{95.47\\pm 0.21} | 15.1615.16→{}\\to{} | 51.26\\mathbf{51.26} | .970.970→{}\\to{} | .013\\mathbf{.013} | 27.3527.35→{}\\to{} | 49.88\\mathbf{49.88} | .350.350→{}\\to{} | .006\\mathbf{.006} | 2.2792.279→{}\\to{} | .019\\mathbf{.019} |
| Joint four-task |
| LeWM | SIGReg | 37.2±8.337.2\\pm 8.3 | 63.0±1.3\\mathbf{63.0\\pm 1.3} | 15.715.7→{}\\to{} | 54.0\\mathbf{54.0} | .937.937→{}\\to{} | .013\\mathbf{.013} | 24.424.4→{}\\to{} | 50.9\\mathbf{50.9} | .419.419→{}\\to{} | .008\\mathbf{.008} | .651.651→{}\\to{} | .018\\mathbf{.018} |
|  | VISReg | 47.7±5.147.7\\pm 5.1 | 71.6±3.0\\mathbf{71.6\\pm 3.0} | 13.713.7→{}\\to{} | 48.0\\mathbf{48.0} | .853.853→{}\\to{} | .014\\mathbf{.014} | 22.722.7→{}\\to{} | 37.7\\mathbf{37.7} | .376.376→{}\\to{} | .009\\mathbf{.009} | .267.267→{}\\to{} | .014\\mathbf{.014} |
|  | QQWorld | 32.9±8.332.9\\pm 8.3 | 68.4±4.2\\mathbf{68.4\\pm 4.2} | 15.815.8→{}\\to{} | 54.5\\mathbf{54.5} | .944.944→{}\\to{} | .013\\mathbf{.013} | 21.721.7→{}\\to{} | 52.7\\mathbf{52.7} | .619.619→{}\\to{} | .008\\mathbf{.008} | 1.6431.643→{}\\to{} | .017\\mathbf{.017} |
| INTACT | SIGReg | 28.2±6.428.2\\pm 6.4 | 95.6±.2\\mathbf{95.6\\pm.2} | 8.38.3→{}\\to{} | 53.1\\mathbf{53.1} | .994.994→{}\\to{} | .014\\mathbf{.014} | 9.79.7→{}\\to{} | 53.1\\mathbf{53.1} | .744.744→{}\\to{} | .008\\mathbf{.008} | 5.3005.300→{}\\to{} | .017\\mathbf{.017} |
|  | VISReg | 54.4±2.954.4\\pm 2.9 | 95.4±.6\\mathbf{95.4\\pm.6} | 13.913.9→{}\\to{} | 48.2\\mathbf{48.2} | .912.912→{}\\to{} | .016\\mathbf{.016} | 21.821.8→{}\\to{} | 39.8\\mathbf{39.8} | .492.492→{}\\to{} | .010\\mathbf{.010} | .526.526→{}\\to{} | .016\\mathbf{.016} |
|  | QQWorld | 38.6±12.838.6\\pm 12.8 | 95.6±.3\\mathbf{95.6\\pm.3} | 12.912.9→{}\\to{} | 53.6\\mathbf{53.6} | .952.952→{}\\to{} | .014\\mathbf{.014} | 18.218.2→{}\\to{} | 54.4\\mathbf{54.4} | .661.661→{}\\to{} | .008\\mathbf{.008} | 2.0442.044→{}\\to{} | .019\\mathbf{.019} |

Table 5: Epoch 1 official joint control with eight Demand Regularizers and LeJEPA-related diagnostics. Entries are three-seed means (Macro: mean ±\\pm SD); LeWM uses Pure-CEM 300×\\times30, INTACT Direct, and λS=.01\\lambda\_{S}=.01. J^proj\\widehat{J}\_{\\rm proj} and b1024b\_{1024} are projected Fisher and finite-sample kNN-bias proxies; full definitions, uncertainty, and evaluation protocol appear in Appendix [G](https://arxiv.org/html/2611.21596v2#A7 "Appendix G Endpoint Distributions and Representation Geometry ‣ SADL: On the Demand-Supply Geometryof Representation Collapse"). Target: G, Gaussian; NG, non-Gaussian or density-free.

| Model | Target | 𝒟\\mathcal{D} | λD\\lambda\_{D} | PushT | Cube | Reacher | TwoRoom | Macro | J^proj\\widehat{J}\_{\\rm proj} | b1024b\_{1024} |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LeWM | G | SIGReg | 0.0114 | 56.00 | 67.11 | 82.33 | 80.78 | 71.56±1.2771.56\\pm 1.27 | 1.289 | .1772 |
|  |  | VISReg | 1.5000 | 47.33 | 68.44 | 81.00 | 89.56 | 71.58±4.6771.58\\pm 4.67 | 1.184 | .1717 |
|  |  | QQWorld | 1.2729 | 60.89 | 68.00 | 80.33 | 88.22 | 74.36±2.9074.36\\pm 2.90 | 1.179 | .1699 |
|  |  | Energy-Gaussian | 2.3383 | 49.44 | 61.56 | 79.44 | 90.56 | 70.25±2.3570.25\\pm 2.35 | 1.161 | .1712 |
|  | NG | VIC moments | 1.9130 | 35.56 | 62.00 | 79.67 | 92.89 | 67.53±6.0967.53\\pm 6.09 | 1.308 | .2228 |
|  |  | Sphere | 1.1318 | 73.11 | 59.56 | 81.89 | 86.78 | 75.33±1.3675.33\\pm 1.36 | 1.189 | .1660 |
|  |  | Student-t5t\_{5} | 1.2104 | 30.11 | 69.56 | 70.44 | 81.11 | 62.81±3.9962.81\\pm 3.99 | 1.591 | .2034 |
|  |  | GMM-Ring | 2.3345 | 51.00 | 63.33 | 79.78 | 88.89 | 70.75±1.2370.75\\pm 1.23 | 1.232 | .1756 |
| INTACT | G | SIGReg | 0.0117 | 85.44 | 100.00 | 96.89 | 100.00 | 95.58±0.0095.58\\pm 0.00 | 1.287 | .1762 |
|  |  | VISReg | 1.5000 | 83.00 | 99.89 | 97.44 | 100.00 | 95.08±0.1795.08\\pm 0.17 | 1.250 | .1716 |
|  |  | QQWorld | 1.2746 | 85.89 | 100.00 | 97.44 | 99.89 | 95.81±0.1395.81\\pm 0.13 | 1.213 | .1745 |
|  |  | Energy-Gaussian | 2.2074 | 86.33 | 100.00 | 95.11 | 99.89 | 95.33±0.6395.33\\pm 0.63 | 1.259 | .1683 |
|  | NG | VIC moments | 1.7339 | 83.78 | 100.00 | 96.33 | 100.00 | 95.03±0.9995.03\\pm 0.99 | 1.330 | .2287 |
|  |  | Sphere | 1.0725 | 86.33 | 100.00 | 95.89 | 99.56 | 95.44±0.8295.44\\pm 0.82 | 1.251 | .1590 |
|  |  | Student-t5t\_{5} | 1.0662 | 76.67 | 99.78 | 93.00 | 99.89 | 92.33±1.0492.33\\pm 1.04 | 1.660 | .2052 |
|  |  | GMM-Ring | 2.1996 | 84.89 | 100.00 | 95.67 | 99.89 | 95.11±0.3595.11\\pm 0.35 | 1.220 | .1661 |

### 4.4 Convergence and representation quality

Having established that SADL fixes the shared-component pathology, we quantify the downstream control and representation gains. We test whether the Supply Regularizer makes control-relevant representations available early in training. Each of PushT, Cube, Reacher, and TwoRoom is trained separately, and official success is macro-averaged across the four tasks. After one epoch, across all six pairs, SADL adds 20.620.6–36.736.7 points of SR, raises H/ZH/Z effective rank by 3.353.35–3.44×3.44\\times/1.571.57–2.02×2.02\\times, and lowers prediction loss by 4848–155×155\\times (Table [4](https://arxiv.org/html/2611.21596v2#S4.T4 "Table 4 ‣ Adaptive demand. ‣ 4.3 Internal ablations ‣ 4 Experiments ‣ SADL: On the Demand-Supply Geometryof Representation Collapse")).

Joint four-task training gives the same picture (Table [4](https://arxiv.org/html/2611.21596v2#S4.T4 "Table 4 ‣ Adaptive demand. ‣ 4.3 Internal ablations ‣ 4 Experiments ‣ SADL: On the Demand-Supply Geometryof Representation Collapse")): after one epoch, SADL raises official SR by 23.923.9–67.467.4 points, effective rank at HH by 3.43.4–6.4×6.4\\times, and lowers prediction loss by 2020–303×303\\times. The single-task baseline uses the MATH backend; matching the backend does not change the result (Section [4.2](https://arxiv.org/html/2611.21596v2#S4.SS2 "4.2 Collapse and repair ‣ 4 Experiments ‣ SADL: On the Demand-Supply Geometryof Representation Collapse")).

### 4.5 General adaptation across Demand Regularizers

We test SADL with eight Demand Regularizers rather than assuming a single Gaussian target. After one epoch, all eight give INTACT over 92%92\\% search-free Direct success (seven reach 95.03%95.03\\%–95.81%95.81\\%), while LeWM+SADL Pure-CEM reaches 62.81%62.81\\%–75.33%75.33\\% (Table [5](https://arxiv.org/html/2611.21596v2#S4.T5 "Table 5 ‣ Adaptive demand. ‣ 4.3 Internal ablations ‣ 4 Experiments ‣ SADL: On the Demand-Supply Geometryof Representation Collapse")). Against matched 𝒟\\mathcal{D}-only LeWM at 23.81%23.81\\%–47.69%47.69\\%, SADL gains 23.8923.89–46.9446.94 points (Appendix Table [37](https://arxiv.org/html/2611.21596v2#A7.T37 "Table 37 ‣ G.4 Asymptotic endpoint optimality and finite-training attainability ‣ Appendix G Endpoint Distributions and Representation Geometry ‣ SADL: On the Demand-Supply Geometryof Representation Collapse")). Appendix Figure [6](https://arxiv.org/html/2611.21596v2#A7.F6.fig1 "Figure 6 ‣ G.4 Asymptotic endpoint optimality and finite-training attainability ‣ Appendix G Endpoint Distributions and Representation Geometry ‣ SADL: On the Demand-Supply Geometryof Representation Collapse") shows the training curves for four of them. Student-t5t\_{5}, GMM-Ring, Sphere shell, and VIC moments further cover non-Gaussian or density-unspecified constraints. SADL therefore adapts across Demand Regularizers without implying that all geometries are equivalent.

### 4.6 Generalization to image tasks

Beyond control, SADL improves ImageNet-LT ( [Liu et al., 2019](https://arxiv.org/html/2611.21596v2#bib.bib30 "")), Galaxy10 ( [Leung & Bovy, 2024](https://arxiv.org/html/2611.21596v2#bib.bib28 "")), CIFAR-10, and Imagenette under matched budgets and Demand Regularizers (Figure [3](https://arxiv.org/html/2611.21596v2#S4.F3 "Figure 3 ‣ 4.6 Generalization to image tasks ‣ 4 Experiments ‣ SADL: On the Demand-Supply Geometryof Representation Collapse"); Appendix Figure [7](https://arxiv.org/html/2611.21596v2#A8.F7 "Figure 7 ‣ Appendix H Image Classification Evaluation ‣ SADL: On the Demand-Supply Geometryof Representation Collapse"), Table [38](https://arxiv.org/html/2611.21596v2#A8.T38 "Table 38 ‣ Appendix H Image Classification Evaluation ‣ SADL: On the Demand-Supply Geometryof Representation Collapse")). It adds no trainable parameters; implementation runtime and memory are reported in Appendix [J](https://arxiv.org/html/2611.21596v2#A10 "Appendix J Computational Cost and Inference Workload ‣ SADL: On the Demand-Supply Geometryof Representation Collapse"). Early paired gains span 1.56–8.91 points; SADL reaches the final baseline accuracy faster on Imagenette and ImageNet-LT across replication seeds (Appendix [I](https://arxiv.org/html/2611.21596v2#A9 "Appendix I Matched Backends, Demand, Direct Regularizers, and Sensitivity ‣ SADL: On the Demand-Supply Geometryof Representation Collapse")).

![Refer to caption](https://arxiv.org/html/2611.21596v2/image_classification_results.png)Figure 3: ImageNet-LT (top) and Galaxy10 (bottom): representative attention maps, shared three-dimensional feature geometry, and paired online-validation curves. The baseline remains vulnerable to representation degradation; SADL converges faster and more stably.

## 5 Conclusion

We introduce SADL, an adaptive one-sided Supply Regularizer that matches the geometric-mean demand capacity to the minimum supply capacity. Across JEPA-style world models with multiple Gaussian and non-Gaussian Demand Regularizers and in image experiments, it accelerates learning and yields more stable, useful representations. Ablations distinguish excitation-driven expansion from correction of transmission deficits; the one-sided gate keeps SADL stable across its weight, and the adaptive demand removes per-setting tuning. Together, these results support demand–supply matching as a low-overhead, general principle for stable representation learning: it coordinates the endpoint ZZ constrained by a Demand Regularizer with the encoder representation HH that must supply it, prevents collapse, and can repair near-collapsed checkpoints.

##### Limitations.

The null-space argument of Section [3.1](https://arxiv.org/html/2611.21596v2#S3.SS1 "3.1 Collapse Mechanism ‣ 3 Method ‣ SADL: On the Demand-Supply Geometryof Representation Collapse") is specific to BN projectors; projectors with other normalizations have different invariances, which we have not analyzed. ktrk\_{\\rm tr} measures second-order association only. Our models are ViT-Tiny and ViT-S, and on a small dataset whose baseline is already healthy (CIFAR-10) the gain is within seed noise.

##### Future work.

A natural next step is to generalize supply capacity to nonlinear, multimodal, and temporally structured transmission operators, and to develop online diagnostics that anticipate emerging collapse modes and trigger state-adaptive repair.

## References

- Arefin et al. (2024)
  Md Rifat Arefin, Gopeshh Subbaraj, Nicolas Gontier, Yann LeCun, Irina Rish,
  Ravid Shwartz-Ziv, and Christopher Pal.

  Seq-VCR: Preventing collapse in intermediate transformer
  representations for enhanced reasoning, 2024.

  URL [https://arxiv.org/abs/2411.02344](https://arxiv.org/abs/2411.02344 "").

- Assran et al. (2022)
  Mahmoud Assran, Mathilde Caron, Ishan Misra, Piotr Bojanowski, Florian Bordes,
  Pascal Vincent, Armand Joulin, Michael Rabbat, and Nicolas Ballas.

  Masked Siamese networks for label-efficient learning.

  In _European Conference on Computer Vision_, 2022.

  URL [https://arxiv.org/abs/2204.07141](https://arxiv.org/abs/2204.07141 "").

- Assran et al. (2023)
  Mahmoud Assran, Quentin Duval, Ishan Misra, Piotr Bojanowski, Pascal Vincent,
  Michael Rabbat, Yann LeCun, and Nicolas Ballas.

  Self-supervised learning from images with a joint-embedding
  predictive architecture.

  In _Proceedings of the IEEE/CVF Conference on Computer Vision_
  _and Pattern Recognition_, pp. 15619–15629, 2023.

  URL
  [https://openaccess.thecvf.com/content/CVPR2023/html/Assran\_Self-Supervised\_Learning\_From\_Images\_With\_a\_Joint-Embedding\_Predictive\_Architecture\_CVPR\_2023\_paper.html](https://openaccess.thecvf.com/content/CVPR2023/html/Assran_Self-Supervised_Learning_From_Images_With_a_Joint-Embedding_Predictive_Architecture_CVPR_2023_paper.html "").

- Assran et al. (2025)
  Mahmoud Assran, Adrien Bardes, David Fan, Quentin Garrido, Russell Howes,
  Mojtaba Komeili, Matthew Muckley, Ammar Rizvi, Claire Roberts, Koustuv Sinha,
  Artem Zholus, Sergio Arnaud, Abha Gejji, Ada Martin, Francois Robert Hogan,
  Daniel Dugas, Piotr Bojanowski, Vasil Khalidov, Patrick Labatut, Francisco
  Massa, Marc Szafraniec, Kapil Krishnakumar, Yong Li, Xiaodong Ma, Sarath
  Chandar, Franziska Meier, Yann LeCun, Michael Rabbat, and Nicolas Ballas.

  V-JEPA 2: Self-supervised video models enable understanding,
  prediction and planning, 2025.

  URL [https://arxiv.org/abs/2506.09985](https://arxiv.org/abs/2506.09985 "").

- Baek et al. (2022)
  Christina Baek, Ziyang Wu, Kwan Ho Ryan Chan, Tianjiao Ding, Yi Ma, and
  Benjamin D. Haeffele.

  Efficient maximal coding rate reduction by variational forms.

  In _Proceedings of the IEEE/CVF Conference on Computer Vision_
  _and Pattern Recognition_, 2022.

  URL
  [https://openaccess.thecvf.com/content/CVPR2022/html/Baek\_Efficient\_Maximal\_Coding\_Rate\_Reduction\_by\_Variational\_Forms\_CVPR\_2022\_paper.html](https://openaccess.thecvf.com/content/CVPR2022/html/Baek_Efficient_Maximal_Coding_Rate_Reduction_by_Variational_Forms_CVPR_2022_paper.html "").

- Baevski et al. (2022)
  Alexei Baevski, Wei-Ning Hsu, Qiantong Xu, Arun Babu, Jiatao Gu, and Michael
  Auli.

  data2vec: A general framework for self-supervised learning in speech,
  vision and language.

  In _International Conference on Machine Learning_, 2022.

  URL [https://arxiv.org/abs/2202.03555](https://arxiv.org/abs/2202.03555 "").

- Balestriero & LeCun (2025)
  Randall Balestriero and Yann LeCun.

  LeJEPA: Provable and scalable self-supervised learning without the
  heuristics, 2025.

  URL [https://arxiv.org/abs/2511.08544](https://arxiv.org/abs/2511.08544 "").

- Bardes et al. (2022a)
  Adrien Bardes, Jean Ponce, and Yann LeCun.

  VICReg: Variance-invariance-covariance regularization for
  self-supervised learning.

  In _International Conference on Learning Representations_,
  2022a.

  URL [https://openreview.net/forum?id=xm6YD62D1Ub](https://openreview.net/forum?id=xm6YD62D1Ub "").

- Bardes et al. (2022b)
  Adrien Bardes, Jean Ponce, and Yann LeCun.

  VICRegL: Self-supervised learning of local visual features.

  In _Advances in Neural Information Processing Systems_,
  2022b.

  URL [https://arxiv.org/abs/2210.01571](https://arxiv.org/abs/2210.01571 "").

- Bardes et al. (2024)
  Adrien Bardes, Quentin Garrido, Jean Ponce, Xinlei Chen, Michael Rabbat, Yann
  LeCun, Mahmoud Assran, and Nicolas Ballas.

  Revisiting feature prediction for learning visual representations
  from video.

  _Transactions on Machine Learning Research_, 2024.

  URL [https://openreview.net/forum?id=QaCCuDfBk2](https://openreview.net/forum?id=QaCCuDfBk2 "").

- Bordes et al. (2023)
  Florian Bordes, Randall Balestriero, Quentin Garrido, Adrien Bardes, and Pascal
  Vincent.

  Guillotine regularization: Why removing layers is needed to improve
  generalization in self-supervised learning.

  _Transactions on Machine Learning Research_, 2023.

  URL [https://openreview.net/forum?id=ZgXfXSz51n](https://openreview.net/forum?id=ZgXfXSz51n "").

- Caron et al. (2020)
  Mathilde Caron, Ishan Misra, Julien Mairal, Priya Goyal, Piotr Bojanowski, and
  Armand Joulin.

  Unsupervised learning of visual features by contrasting cluster
  assignments.

  In _Advances in Neural Information Processing Systems_, 2020.

  URL [https://arxiv.org/abs/2006.09882](https://arxiv.org/abs/2006.09882 "").

- Caron et al. (2021)
  Mathilde Caron, Hugo Touvron, Ishan Misra, Hervé Jégou, Julien Mairal,
  Piotr Bojanowski, and Armand Joulin.

  Emerging properties in self-supervised vision transformers.

  In _Proceedings of the IEEE/CVF International Conference on_
  _Computer Vision_, 2021.

  URL [https://arxiv.org/abs/2104.14294](https://arxiv.org/abs/2104.14294 "").

- Chen et al. (2020)
  Ting Chen, Simon Kornblith, Mohammad Norouzi, and Geoffrey Hinton.

  A simple framework for contrastive learning of visual
  representations.

  In _International Conference on Machine Learning_, 2020.

  URL [https://arxiv.org/abs/2002.05709](https://arxiv.org/abs/2002.05709 "").

- Chen & He (2021)
  Xinlei Chen and Kaiming He.

  Exploring simple Siamese representation learning.

  In _Proceedings of the IEEE/CVF Conference on Computer Vision_
  _and Pattern Recognition_, 2021.

  URL [https://arxiv.org/abs/2011.10566](https://arxiv.org/abs/2011.10566 "").

- Chi et al. (2023)
  Cheng Chi, Siyuan Feng, Yilun Du, Zhenjia Xu, Eric Cousineau, Benjamin C. M.
  Burchfiel, and Shuran Song.

  Diffusion policy: Visuomotor policy learning via action diffusion.

  In _Proceedings of Robotics: Science and Systems_, Daegu,
  Republic of Korea, July 2023.

  doi: 10.15607/RSS.2023.XIX.026.

  URL [https://roboticsproceedings.org/rss19/p026.html](https://roboticsproceedings.org/rss19/p026.html "").

- Destrade et al. (2026)
  Matthieu Destrade, Oumayma Bounou, Quentin Le Lidec, Jean Ponce, and Yann
  LeCun.

  Value-guided action planning with JEPA world models, 2026.

  URL [https://arxiv.org/abs/2601.00844](https://arxiv.org/abs/2601.00844 "").

- Ermolov et al. (2021)
  Aleksandr Ermolov, Aliaksandr Siarohin, Enver Sangineto, and Nicu Sebe.

  Whitening for self-supervised representation learning.

  In _International Conference on Machine Learning_, 2021.

  URL [https://arxiv.org/abs/2007.06346](https://arxiv.org/abs/2007.06346 "").

- Garrido et al. (2023)
  Quentin Garrido, Yubei Chen, Adrien Bardes, Laurent Najman, and Yann LeCun.

  On the duality between contrastive and non-contrastive
  self-supervised learning.

  In _International Conference on Learning Representations_, 2023.

  URL [https://arxiv.org/abs/2206.02574](https://arxiv.org/abs/2206.02574 "").

- Grill et al. (2020)
  Jean-Bastien Grill, Florian Strub, Florent Altché, Corentin Tallec,
  Pierre H. Richemond, Elena Buchatskaya, Carl Doersch, Bernardo Avila Pires,
  Zhaohan Daniel Guo, Mohammad Gheshlaghi Azar, Bilal Piot, Koray Kavukcuoglu,
  Rémi Munos, and Michal Valko.

  Bootstrap your own latent: A new approach to self-supervised
  learning.

  In _Advances in Neural Information Processing Systems_, 2020.

  URL [https://arxiv.org/abs/2006.07733](https://arxiv.org/abs/2006.07733 "").

- Hafner et al. (2019)
  Danijar Hafner, Timothy Lillicrap, Ian Fischer, Ruben Villegas, David Ha,
  Honglak Lee, and James Davidson.

  Learning latent dynamics for planning from pixels.

  In _International Conference on Machine Learning_, 2019.

  URL [https://arxiv.org/abs/1811.04551](https://arxiv.org/abs/1811.04551 "").

- Hafner et al. (2023)
  Danijar Hafner, Jurgis Pasukonis, Jimmy Ba, and Timothy Lillicrap.

  Mastering diverse domains through world models, 2023.

  URL [https://arxiv.org/abs/2301.04104](https://arxiv.org/abs/2301.04104 "").

- Hansen et al. (2024)
  Nicklas Hansen, Hao Su, and Xiaolong Wang.

  TD-MPC2: Scalable, robust world models for continuous control.

  In _International Conference on Learning Representations_, 2024.

  URL
  [https://proceedings.iclr.cc/paper\_files/paper/2024/hash/cf73d57b6dcda32b293df7c2d5341f49-Abstract-Conference.html](https://proceedings.iclr.cc/paper_files/paper/2024/hash/cf73d57b6dcda32b293df7c2d5341f49-Abstract-Conference.html "").

- He et al. (2020)
  Kaiming He, Haoqi Fan, Yuxin Wu, Saining Xie, and Ross Girshick.

  Momentum contrast for unsupervised visual representation learning.

  In _Proceedings of the IEEE/CVF Conference on Computer Vision_
  _and Pattern Recognition_, 2020.

  URL [https://arxiv.org/abs/1911.05722](https://arxiv.org/abs/1911.05722 "").

- He et al. (2022)
  Kaiming He, Xinlei Chen, Saining Xie, Yanghao Li, Piotr Dollár, and Ross
  Girshick.

  Masked autoencoders are scalable vision learners.

  In _Proceedings of the IEEE/CVF Conference on Computer Vision_
  _and Pattern Recognition_, 2022.

  URL [https://arxiv.org/abs/2111.06377](https://arxiv.org/abs/2111.06377 "").

- Hotelling (1936)
  Harold Hotelling.

  Relations between two sets of variates.

  _Biometrika_, 28(3–4):321–377, 1936.

  doi: 10.1093/biomet/28.3-4.321.

  URL [https://doi.org/10.1093/biomet/28.3-4.321](https://doi.org/10.1093/biomet/28.3-4.321 "").

- Jing et al. (2022)
  Li Jing, Pascal Vincent, Yann LeCun, and Yuandong Tian.

  Understanding dimensional collapse in contrastive self-supervised
  learning.

  In _International Conference on Learning Representations_, 2022.

  URL [https://openreview.net/forum?id=YevsQ05DEN7](https://openreview.net/forum?id=YevsQ05DEN7 "").

- Leung & Bovy (2024)
  W. Henry Leung and Jo Bovy.

  Galaxy10 DECaLS, 2024.

  URL [https://zenodo.org/records/10845026](https://zenodo.org/records/10845026 "").

- Li et al. (2022)
  Alexander C. Li, Alexei A. Efros, and Deepak Pathak.

  Understanding collapse in non-contrastive Siamese representation
  learning.

  In _European Conference on Computer Vision_, 2022.

  URL [https://arxiv.org/abs/2209.15007](https://arxiv.org/abs/2209.15007 "").

- Liu et al. (2019)
  Ziwei Liu, Zhongqi Miao, Xiaohang Zhan, Jiayun Wang, Boqing Gong, and Stella X.
  Yu.

  Large-scale long-tailed recognition in an open world.

  In _Proceedings of the IEEE/CVF Conference on Computer Vision_
  _and Pattern Recognition_, 2019.

  URL
  [https://openaccess.thecvf.com/content\_CVPR\_2019/html/Liu\_Large-Scale\_Long-Tailed\_Recognition\_in\_an\_Open\_World\_CVPR\_2019\_paper.html](https://openaccess.thecvf.com/content_CVPR_2019/html/Liu_Large-Scale_Long-Tailed_Recognition_in_an_Open_World_CVPR_2019_paper.html "").

- Maes et al. (2026)
  Lucas Maes, Quentin Le Lidec, Damien Scieur, Yann LeCun, and Randall
  Balestriero.

  LeWorldModel: Stable end-to-end joint-embedding predictive
  architecture from pixels, 2026.

  URL [https://arxiv.org/abs/2603.19312](https://arxiv.org/abs/2603.19312 "").

- Mialon et al. (2022)
  Grégoire Mialon, Randall Balestriero, and Yann LeCun.

  Variance covariance regularization enforces pairwise independence in
  self-supervised representations, 2022.

  URL [https://arxiv.org/abs/2209.14905](https://arxiv.org/abs/2209.14905 "").

- Mur-Labadia et al. (2026)
  Lorenzo Mur-Labadia, Matthew Muckley, Amir Bar, Mahmoud Assran, Koustuv Sinha,
  Mike Rabbat, Yann LeCun, Nicolas Ballas, and Adrien Bardes.

  V-JEPA 2.1: Unlocking dense features in video self-supervised
  learning, 2026.

  URL [https://arxiv.org/abs/2603.14482](https://arxiv.org/abs/2603.14482 "").

- Nam et al. (2026)
  Heejeong Nam, Quentin Le Lidec, Lucas Maes, Yann LeCun, and Randall
  Balestriero.

  Causal-JEPA: Learning world models through object-level latent
  masking.

  In _International Conference on Machine Learning_, 2026.

  URL [https://arxiv.org/abs/2602.11389](https://arxiv.org/abs/2602.11389 "").

- Oquab et al. (2024)
  Maxime Oquab, Timothée Darcet, Théo Moutakanni, Huy Vo, Marc
  Szafraniec, Vasil Khalidov, Pierre Fernandez, Daniel Haziza, Francisco Massa,
  Alaaeldin El-Nouby, Mahmoud Assran, Nicolas Ballas, Wojciech Galuba, Russell
  Howes, Po-Yao Huang, Shang-Wen Li, Ishan Misra, Michael Rabbat, Vasu Sharma,
  Gabriel Synnaeve, Hu Xu, Hervé Jegou, Julien Mairal, Patrick Labatut,
  Armand Joulin, and Piotr Bojanowski.

  DINOv2: Learning robust visual features without supervision.

  _Transactions on Machine Learning Research_, 2024.

  URL [https://arxiv.org/abs/2304.07193](https://arxiv.org/abs/2304.07193 "").

- Ozsoy et al. (2022)
  Serdar Ozsoy, Shadi Hamdan, Sercan Arik, Deniz Yuret, and Alper Erdogan.

  Self-supervised learning with an information maximization criterion.

  In _Advances in Neural Information Processing Systems_, 2022.

  URL
  [https://proceedings.neurips.cc/paper\_files/paper/2022/hash/e4cd50120b6d7e8daff1749d6bbaa889-Abstract-Conference.html](https://proceedings.neurips.cc/paper_files/paper/2022/hash/e4cd50120b6d7e8daff1749d6bbaa889-Abstract-Conference.html "").

- Peyré & Cuturi (2019)
  Gabriel Peyré and Marco Cuturi.

  Computational optimal transport: With applications to data science.

  _Foundations and Trends in Machine Learning_, 2019.

  doi: 10.1561/2200000073.

- Pinneri et al. (2021)
  Cristina Pinneri, Shambhuraj Sawant, Sebastian Blaes, Jan Achterhold, Joerg
  Stueckler, Michal Rolinek, and Georg Martius.

  Sample-efficient cross-entropy method for real-time planning.

  In _Proceedings of the 2020 Conference on Robot Learning_,
  volume 155 of _Proceedings of Machine Learning Research_, pp. 1049–1065. PMLR, 2021.

  URL [https://proceedings.mlr.press/v155/pinneri21a.html](https://proceedings.mlr.press/v155/pinneri21a.html "").

- Roy & Vetterli (2007)
  Olivier Roy and Martin Vetterli.

  The effective rank: A measure of effective dimensionality.

  In _15th European Signal Processing Conference (EUSIPCO)_, pp. 606–610, 2007.

  URL
  [https://eurasip.org/Proceedings/Eusipco/Eusipco2007/Papers/a5p-h05.pdf](https://eurasip.org/Proceedings/Eusipco/Eusipco2007/Papers/a5p-h05.pdf "").

- Rubner et al. (2000)
  Yossi Rubner, Carlo Tomasi, and Leonidas J. Guibas.

  The Earth Mover’s Distance as a metric for image retrieval.

  _International Journal of Computer Vision_, 40(2):99–121, 2000.

  doi: 10.1023/A:1026543900054.

- Schwarzer et al. (2021)
  Max Schwarzer, Ankesh Anand, Rishab Goel, R Devon Hjelm, Aaron Courville, and
  Philip Bachman.

  Data-efficient reinforcement learning with self-predictive
  representations.

  In _International Conference on Learning Representations_, 2021.

  URL [https://arxiv.org/abs/2007.05929](https://arxiv.org/abs/2007.05929 "").

- Sun et al. (2026)
  Junhan Sun, Hao Zhao, and Guofeng Zhang.

  INTACT: Isomorphic intent-to-action learning for search-free world
  models, 2026.

  URL [https://arxiv.org/abs/2607.26056](https://arxiv.org/abs/2607.26056 "").

- Tong et al. (2023)
  Shengbang Tong, Yubei Chen, Yi Ma, and Yann LeCun.

  EMP-SSL: Towards self-supervised learning in one training epoch,
  2023.

  URL [https://arxiv.org/abs/2304.03977](https://arxiv.org/abs/2304.03977 "").

- Wang & Isola (2020)
  Tongzhou Wang and Phillip Isola.

  Understanding contrastive representation learning through alignment
  and uniformity on the hypersphere.

  In _International Conference on Machine Learning_, 2020.

  URL [https://arxiv.org/abs/2005.10242](https://arxiv.org/abs/2005.10242 "").

- Wu et al. (2026)
  Haiyu Wu, Randall Balestriero, and Morgan Levine.

  VISReg: Variance-invariance-sketching regularization for JEPA
  training, 2026.

  URL [https://arxiv.org/abs/2606.02572](https://arxiv.org/abs/2606.02572 "").

- Yu et al. (2020)
  Yaodong Yu, Kwan Ho Ryan Chan, Chong You, Chaobing Song, and Yi Ma.

  Learning diverse and discriminative representations via the principle
  of maximal coding rate reduction.

  In _Advances in Neural Information Processing Systems_, 2020.

  URL
  [https://proceedings.neurips.cc/paper\_files/paper/2020/hash/6ad4174eba19ecb5fed17411a34ff5e6-Abstract.html](https://proceedings.neurips.cc/paper_files/paper/2020/hash/6ad4174eba19ecb5fed17411a34ff5e6-Abstract.html "").

- Yu et al. (2026)
  Zhoushun Yu, Xiaoyu Hu, and Xiangyu Xu.

  QQWorld: Quantile-quantile matching for world model regularization,
  2026.

  URL [https://arxiv.org/abs/2607.28415](https://arxiv.org/abs/2607.28415 "").

- Zbontar et al. (2021)
  Jure Zbontar, Li Jing, Ishan Misra, Yann LeCun, and Stéphane Deny.

  Barlow Twins: Self-supervised learning via redundancy reduction.

  In _Proceedings of the 38th International Conference on Machine_
  _Learning_, volume 139 of _Proceedings of Machine Learning Research_,
  pp. 12310–12320. PMLR, 2021.

  URL [https://proceedings.mlr.press/v139/zbontar21a.html](https://proceedings.mlr.press/v139/zbontar21a.html "").

- Zeng et al. (2026)
  Xi Zeng, Haojie Ren, Ziying Song, Yuanbo Nie, and Ross Drummond.

  PhyLatent: Learning dynamics-relevant representations for JEPA
  world models, 2026.

  URL [https://arxiv.org/abs/2608.05720](https://arxiv.org/abs/2608.05720 "").

- Zhang et al. (2022)
  Chaoning Zhang, Kang Zhang, Chenshuang Zhang, Trung X. Pham, Chang D. Yoo, and
  In So Kweon.

  How does SimSiam avoid collapse without negative samples? A
  unified understanding with self-supervised contrastive learning.

  In _International Conference on Learning Representations_, 2022.

  URL [https://arxiv.org/abs/2203.16262](https://arxiv.org/abs/2203.16262 "").

- Zhao et al. (2026)
  Kai Zhao, Dongliang Nie, Yuchen Lin, Zhehan Luo, Yixiao Gu, Deng-Ping Fan, and
  Dan Zeng.

  Sub-JEPA: Subspace Gaussian regularization for stable end-to-end
  world models, 2026.

  URL [https://arxiv.org/abs/2605.09241](https://arxiv.org/abs/2605.09241 "").

- Zhou et al. (2024)
  Gaoyue Zhou, Hengkai Pan, Yann LeCun, and Lerrel Pinto.

  DINO-WM: World models on pre-trained visual features enable
  zero-shot planning, 2024.

  URL [https://arxiv.org/abs/2411.04983](https://arxiv.org/abs/2411.04983 "").

- Zhou et al. (2022)
  Jinghao Zhou, Chen Wei, Huiyu Wang, Wei Shen, Cihang Xie, Alan Yuille, and Tao
  Kong.

  iBOT: Image BERT pre-training with online tokenizer.

  In _International Conference on Learning Representations_, 2022.

  URL [https://arxiv.org/abs/2111.07832](https://arxiv.org/abs/2111.07832 "").

- Zhu et al. (2023)
  Jiachen Zhu, Katrina Evtimova, Yubei Chen, Ravid Shwartz-Ziv, and Yann LeCun.

  Variance-covariance regularization improves representation learning,
  2023.

  URL [https://arxiv.org/abs/2306.13292](https://arxiv.org/abs/2306.13292 "").


## Appendix

This appendix gives the theoretical derivations, numerical implementation,
training and evaluation protocols, collapse diagnosis, complete control
results, mechanism ablations, alternative Demand Regularizers, image
experiments, and computational costs. Unless stated otherwise, control
comparisons use three training seeds; each task is evaluated with three
evaluation seeds and 100 episodes per seed. Other sample counts are stated
with their respective results.

Table 6: Notation and experimental labels used throughout the appendix.

| Symbol | Meaning |
| --- | --- |
| XX; Eθ,PϕE\_{\\theta},P\_{\\phi} | Input batch of NN aligned samples; encoder and projector. |
| H=Eθ​(X)H=E\_{\\theta}(X), Z=Pϕ​(H)Z=P\_{\\phi}(H) | Encoder representation and endpoint (the projector output), H∈ℝN×dHH\\in\\mathbb{R}^{N\\times d\_{H}}, Z∈ℝN×dZZ\\in\\mathbb{R}^{N\\times d\_{Z}}; hi,zih\_{i},z\_{i} are their sample rows. |
| JPJ\_{P}, JEθJ\_{E\_{\\theta}} | Jacobians of the projector and of the encoder. |
| Z^\\hat{Z} | Endpoint predicted by the forward model. |
| μU,U¯,ΣU,eU\\mu\_{U},\\bar{U},\\Sigma\_{U},e\_{U} | Mean, centered features, centered covariance, and uncentered mean energy max⁡{‖U‖F2/(N​dU),ϵ}\\max\\{\\\|U\\\|\_{F}^{2}/(Nd\_{U}),\\epsilon\\} of UU. |
| fUf\_{U} | Fraction of energy carried by sample variation, tr⁡(ΣU)/(dU​eU)\\operatorname{tr}(\\Sigma\_{U})/(d\_{U}e\_{U}). |
| ℒtask\\mathcal{L}\_{\\rm task} | Task loss. |
| 𝒟⁡(Z)\\mathcal{D}(Z), 𝒟⁡(0)\\mathcal{D}(0) | Demand Regularizer (any existing Demand Regularizer, unchanged by SADL) and its value at the all-zero endpoint. |
| 𝒮⁡(H,sg⁡(Z))\\mathcal{S}(H,\\operatorname{sg}(Z)) | Supply Regularizer \[log⁡((q+ϵ)/(k+ϵ))\]+2\[\\log((q+\\epsilon)/(k+\\epsilon))\]\_{+}^{2}. |
| λD,λS\\lambda\_{D},\\lambda\_{S} | Weights of the Demand and Supply Regularizers; ℒ=ℒtask+λD​𝒟+λS​𝒮\\mathcal{L}=\\mathcal{L}\_{\\rm task}+\\lambda\_{D}\\mathcal{D}+\\lambda\_{S}\\mathcal{S}. |
| Fexc,Ftr,FregF\_{\\rm exc},F\_{\\rm tr},F\_{\\rm reg} | Excitation, transmission, and regularizer functions, each with values in \[0,1\]\[0,1\]. |
| kexc,ktr,kk\_{\\rm exc},k\_{\\rm tr},k | Supply terms Fexc​(H)F\_{\\rm exc}(H), Ftr​(H,sg⁡(Z))F\_{\\rm tr}(H,\\operatorname{sg}(Z)), and supply capacity k=min⁡{kexc,ktr}k=\\min\\{k\_{\\rm exc},k\_{\\rm tr}\\}. |
| qreg,qexc,qq\_{\\rm reg},q\_{\\rm exc},q | Demand terms Freg​(sg⁡(Z))F\_{\\rm reg}(\\operatorname{sg}(Z)), Fexc​(sg⁡(Z))F\_{\\rm exc}(\\operatorname{sg}(Z)), and demand capacity q=qreg​qexcq=\\sqrt{q\_{\\rm reg}q\_{\\rm exc}}. |
| α\\alpha, qα⋆q\_{\\alpha}^{\\star}, q~α,ϵ\\widetilde{q}\_{\\alpha,\\epsilon} | Demand interpolation coefficient (default 1/21/2), ideal interpolation qreg1−α​qexcαq\_{\\rm reg}^{1-\\alpha}q\_{\\rm exc}^{\\alpha}, and its ϵ\\epsilon-smoothed implementation. |
| τU,ρ,AU,K,si\\tau\_{U},\\rho,A\_{U},K,s\_{i} | Relative ridge scale and coefficient, regularized covariances, whitened cross-covariance, and its singular values (regularized canonical correlations). |
| γ\\gamma, mUm\_{U}, mm | SNR coefficient; normalization dimensions mU=min⁡(dU,N−1)m\_{U}=\\min(d\_{U},N-1) and m=min⁡(dH,dZ,N−1)m=\\min(d\_{H},d\_{Z},N-1). |
| νi\\nu\_{i} | Relative eigenvalues λi​(ΣU)/eU\\lambda\_{i}(\\Sigma\_{U})/e\_{U}. |
| aa | Correction strength in ∇H(λS​𝒮)=−a​∇Hk\\nabla\_{H}(\\lambda\_{S}\\mathcal{S})=-a\\nabla\_{H}k. |
| sg,ϵ\\operatorname{sg},\\epsilon | Stop-gradient and numerical floor. |
| erank,cos,η1,κ¯\\operatorname{erank},\\cos,\\eta\_{1},\\bar{\\kappa} | Effective rank, mean off-diagonal sample cosine, leading-eigenvalue share, and mean absolute standardized excess kurtosis. |
| J^proj\\widehat{J}\_{\\rm proj}, b1024b\_{1024} | Smoothed projected Fisher proxy and finite-sample kNN-bias proxy (Appendix [G](https://arxiv.org/html/2611.21596v2#A7 "Appendix G Endpoint Distributions and Representation Geometry ‣ SADL: On the Demand-Supply Geometryof Representation Collapse")). |
| Ep. 1/2/5/10, official | Epoch-1/2/5/10 checkpoints and the control-evaluation protocol defined below. |
| 𝒟\\mathcal{D}-only; SADL; exc-only; tr-only | λS=0\\lambda\_{S}=0; the full method; kk replaced by kexck\_{\\rm exc}; kk replaced by ktrk\_{\\rm tr}. |
| MATH, Flash | Explicit versus fused memory-efficient encoder-attention backends, not distinct regularization objectives. |
| Direct; Pure-CEM | Search-free INTACT control; LeWM control with 300 candidates and 30 iterations. |
| THT\_{H}, RHR\_{H} | Planning horizon and execution horizon (actions executed before replanning), both measured in steps. |
| N/O/D/C | Normal, over-regularized, degraded, and collapsed; outcomes are judged at the end of training (Ep. 2) using fHf\_{H} and official SR. |

## Appendix A Theoretical Derivations and Implementation Details

This appendix provides the proofs, gradient expressions, and
numerical details for Section [3](https://arxiv.org/html/2611.21596v2#S3 "3 Method ‣ SADL: On the Demand-Supply Geometryof Representation Collapse").

### A.1 Notation and Basic Setup

Let
H∈ℝN×dHH\\in\\mathbb{R}^{N\\times d\_{H}} and
Z∈ℝN×dZZ\\in\\mathbb{R}^{N\\times d\_{Z}}
contain encoder and projected representations of the same samples
in the same row order.

For any representation matrix
U∈ℝN×dUU\\in\\mathbb{R}^{N\\times d\_{U}}, write

|     |     |     |
| --- | --- | --- |
|  | μU=1N​U⊤​𝟏,U¯=U−𝟏​μU⊤,ΣU=1N​U¯⊤​U¯,\\mu\_{U}=\\frac{1}{N}U^{\\top}\\mathbf{1},\\qquad\\bar{U}=U-\\mathbf{1}\\mu\_{U}^{\\top},\\qquad\\Sigma\_{U}=\\frac{1}{N}\\bar{U}^{\\top}\\bar{U}, |  |

|     |     |     |
| --- | --- | --- |
|  | eUraw=‖U‖F2N​dU,eU=max⁡{eUraw,ϵ},e\_{U}^{\\mathrm{raw}}=\\frac{\\\|U\\\|\_{F}^{2}}{Nd\_{U}},\\qquad e\_{U}=\\max\\{e\_{U}^{\\mathrm{raw}},\\epsilon\\}, |  |

where ϵ>0\\epsilon>0 is a numerical floor.
The total energy decomposes as

|     |     |     |
| --- | --- | --- |
|  | dU​eUraw=tr⁡(ΣU)+‖μU‖22.d\_{U}e\_{U}^{\\mathrm{raw}}=\\operatorname{tr}(\\Sigma\_{U})+\\\|\\mu\_{U}\\\|\_{2}^{2}. |  |

Consequently, the centered-energy fraction

|     |     |     |
| --- | --- | --- |
|  | fU=tr⁡(ΣU)dU​eUf\_{U}=\\frac{\\operatorname{tr}(\\Sigma\_{U})}{d\_{U}e\_{U}} |  |

satisfies 0≤fU≤10\\leq f\_{U}\\leq 1.
When the energy floor is inactive,

|     |     |     |
| --- | --- | --- |
|  | fU=1−‖μU‖22dU​eU.f\_{U}=1-\\frac{\\\|\\mu\_{U}\\\|\_{2}^{2}}{d\_{U}e\_{U}}. |  |

All results below concern finite-batch empirical statistics.
They require neither Gaussian representations nor independence
between samples within the batch.

### A.2 Properties of the Excitation Function

Recall that

|     |     |     |
| --- | --- | --- |
|  | Fexc​(U)=logdet(I+γΣU/eU)mU​log⁡(1+γ​dU/mU),mU=min⁡(dU,N−1),γ>0.F\_{\\mathrm{exc}}(U)=\\frac{\\log\\det\\left(I+\\gamma\\Sigma\_{U}/e\_{U}\\right)}{m\_{U}\\log(1+\\gamma d\_{U}/m\_{U})},\\qquad m\_{U}=\\min(d\_{U},N-1),\\quad\\gamma>0. |  |

Let νi=λi​(ΣU)/eU\\nu\_{i}=\\lambda\_{i}(\\Sigma\_{U})/e\_{U}.
Then

|     |     |     |
| --- | --- | --- |
|  | Fexc​(U)=∑i=1dUlog⁡(1+γ​νi)mU​log⁡(1+γ​dU/mU),1dU​∑i=1dUνi=fU.F\_{\\mathrm{exc}}(U)=\\frac{\\sum\_{i=1}^{d\_{U}}\\log(1+\\gamma\\nu\_{i})}{m\_{U}\\log(1+\\gamma d\_{U}/m\_{U})},\\qquad\\frac{1}{d\_{U}}\\sum\_{i=1}^{d\_{U}}\\nu\_{i}=f\_{U}. |  |

##### Range and equality conditions.

Each logarithmic term is nonnegative because νi≥0\\nu\_{i}\\geq 0.
Since rank⁡(ΣU)≤min⁡(dU,N−1)=mU\\operatorname{rank}(\\Sigma\_{U})\\leq\\min(d\_{U},N-1)=m\_{U}, at most
mUm\_{U} relative eigenvalues are nonzero, and their sum is dU​fUd\_{U}f\_{U}.
By the strict concavity of log⁡(1+γ​ν)\\log(1+\\gamma\\nu) over these terms,

|     |     |     |     |
| --- | --- | --- | --- |
|  | ∑i=1dUlog⁡(1+γ​νi)\\displaystyle\\sum\_{i=1}^{d\_{U}}\\log(1+\\gamma\\nu\_{i}) | ≤mU​log⁡(1+γ​dU​fUmU)\\displaystyle\\leq m\_{U}\\log\\left(1+\\frac{\\gamma d\_{U}f\_{U}}{m\_{U}}\\right) |  |
|  |  | ≤mU​log⁡(1+γ​dUmU).\\displaystyle\\leq m\_{U}\\log\\left(1+\\frac{\\gamma d\_{U}}{m\_{U}}\\right). |  |

Therefore,

|     |     |     |
| --- | --- | --- |
|  | 0≤Fexc​(U)≤1.0\\leq F\_{\\mathrm{exc}}(U)\\leq 1. |  |

The lower bound is attained if and only if ΣU=0\\Sigma\_{U}=0.
Equality at the upper bound requires fU=1f\_{U}=1 and mUm\_{U} equal nonzero
relative eigenvalues, equivalently

|     |     |     |
| --- | --- | --- |
|  | μU=0,rank(ΣU)=mU,λi(ΣU)=dUmUeU(λi>0),eUraw=eU.\\mu\_{U}=0,\\qquad\\operatorname{rank}(\\Sigma\_{U})=m\_{U},\\qquad\\lambda\_{i}(\\Sigma\_{U})=\\frac{d\_{U}}{m\_{U}}e\_{U}\ \ (\\lambda\_{i}>0),\\qquad e\_{U}^{\\mathrm{raw}}=e\_{U}. |  |

The upper bound is thus attainable for every batch size.

##### Coordinate and scale properties.

For any orthogonal matrix QQ, the transformation U↦U​QU\\mapsto UQ
preserves total energy and orthogonally conjugates the covariance.
Hence

|     |     |     |
| --- | --- | --- |
|  | Fexc​(U​Q)=Fexc​(U).F\_{\\mathrm{exc}}(UQ)=F\_{\\mathrm{exc}}(U). |  |

Now consider U↦c​U​QU\\mapsto cUQ, where c≠0c\\neq 0.
If the energy floor is inactive before and after the transformation,
then

|     |     |     |
| --- | --- | --- |
|  | Σc​U​Q=c2​Q⊤​ΣU​Q,ec​U​Q=c2​eU.\\Sigma\_{cUQ}=c^{2}Q^{\\top}\\Sigma\_{U}Q,\\qquad e\_{cUQ}=c^{2}e\_{U}. |  |

The normalized covariance changes only by orthogonal conjugation,
which gives

|     |     |     |
| --- | --- | --- |
|  | Fexc​(c​U​Q)=Fexc​(U).F\_{\\mathrm{exc}}(cUQ)=F\_{\\mathrm{exc}}(U). |  |

The normalization retains sensitivity to the common feature mean.
At fixed centered covariance, increasing the mean energy increases
eUe\_{U} and decreases the relative covariance spectrum.

##### Rank–energy bound.

Assume rank⁡(ΣU)>0\\operatorname{rank}(\\Sigma\_{U})>0.
Only rank⁡(ΣU)\\operatorname{rank}(\\Sigma\_{U}) relative eigenvalues are nonzero, and their sum is
dU​fUd\_{U}f\_{U}.
Applying Jensen’s inequality to these nonzero terms gives

|     |     |     |
| --- | --- | --- |
|  | ∑i=1rank⁡(ΣU)log⁡(1+γ​νi)≤rank⁡(ΣU)​log⁡(1+γ​dU​fUrank⁡(ΣU)).\\sum\_{i=1}^{\\operatorname{rank}(\\Sigma\_{U})}\\log(1+\\gamma\\nu\_{i})\\leq\\operatorname{rank}(\\Sigma\_{U})\\log\\left(1+\\frac{\\gamma d\_{U}f\_{U}}{\\operatorname{rank}(\\Sigma\_{U})}\\right). |  |

Thus,

|     |     |     |     |
| --- | --- | --- | --- |
|  | Fexc​(U)≤rank⁡(ΣU)mU​log⁡(1+γ​dU​fU/rank⁡(ΣU))log⁡(1+γ​dU/mU).F\_{\\mathrm{exc}}(U)\\leq\\frac{\\operatorname{rank}(\\Sigma\_{U})}{m\_{U}}\\frac{\\log\\left(1+\\gamma d\_{U}f\_{U}/\\operatorname{rank}(\\Sigma\_{U})\\right)}{\\log(1+\\gamma d\_{U}/m\_{U})}. |  | (11) |

Equality holds if and only if all positive covariance eigenvalues
are equal.
If rank⁡(ΣU)=0\\operatorname{rank}(\\Sigma\_{U})=0, the excitation is zero.

This bound captures both the number of available representation
directions and the fraction of total energy devoted to
sample-dependent variation.
At fixed rank and centered energy, a uniform nonzero spectrum
maximizes excitation.

### A.3 Transmission Function and the Supply-Capacity Bound

Define

|     |     |     |
| --- | --- | --- |
|  | ΣH​Z=1N​H¯⊤​Z¯,\\Sigma\_{HZ}=\\frac{1}{N}\\bar{H}^{\\top}\\bar{Z}, |  |

|     |     |     |
| --- | --- | --- |
|  | τH=max⁡{tr⁡(ΣH)dH,ϵ},τZ=max⁡{tr⁡(ΣZ)dZ,ϵ},\\tau\_{H}=\\max\\left\\{\\frac{\\operatorname{tr}(\\Sigma\_{H})}{d\_{H}},\\epsilon\\right\\},\\qquad\\tau\_{Z}=\\max\\left\\{\\frac{\\operatorname{tr}(\\Sigma\_{Z})}{d\_{Z}},\\epsilon\\right\\}, |  |

and

|     |     |     |
| --- | --- | --- |
|  | AH=ΣH+ρ​τH​I,AZ=ΣZ+ρ​τZ​I,ρ>0.A\_{H}=\\Sigma\_{H}+\\rho\\tau\_{H}I,\\qquad A\_{Z}=\\Sigma\_{Z}+\\rho\\tau\_{Z}I,\\qquad\\rho>0. |  |

The regularized whitened cross-covariance is

|     |     |     |
| --- | --- | --- |
|  | K=AH−1/2ΣH​ZAZ−1/2.K=A\_{H}^{-1/2}\\Sigma\_{HZ}A\_{Z}^{-1/2}. |  |

Let m=min⁡(dH,dZ,N−1)m=\\min(d\_{H},d\_{Z},N-1), and let
s1,…,smin⁡(dH,dZ)s\_{1},\\ldots,s\_{\\min(d\_{H},d\_{Z})} denote the singular values of KK.
The transmission can be written as

|     |     |     |
| --- | --- | --- |
|  | ktr=∑ilog⁡(1+γ​si2)m​log⁡(1+γ).k\_{\\mathrm{tr}}=\\frac{\\sum\_{i}\\log(1+\\gamma s\_{i}^{2})}{m\\log(1+\\gamma)}. |  |

##### Singular-value bound.

The joint empirical covariance is positive semidefinite:

|     |     |     |
| --- | --- | --- |
|  | (ΣHΣH​ZΣH​Z⊤ΣZ)=1N​(H¯⊤Z¯⊤)​(H¯Z¯)⪰0.\\begin{pmatrix}\\Sigma\_{H}&\\Sigma\_{HZ}\\\<br>\\Sigma\_{HZ}^{\\top}&\\Sigma\_{Z}\\end{pmatrix}=\\frac{1}{N}\\begin{pmatrix}\\bar{H}^{\\top}\\\<br>\\bar{Z}^{\\top}\\end{pmatrix}\\begin{pmatrix}\\bar{H}&\\bar{Z}\\end{pmatrix}\\succeq 0. |  |

Adding the two positive ridge terms yields

|     |     |     |
| --- | --- | --- |
|  | (AHΣH​ZΣH​Z⊤AZ)≻0.\\begin{pmatrix}A\_{H}&\\Sigma\_{HZ}\\\<br>\\Sigma\_{HZ}^{\\top}&A\_{Z}\\end{pmatrix}\\succ 0. |  |

Its Schur complement satisfies

|     |     |     |
| --- | --- | --- |
|  | AZ−ΣH​Z⊤​AH−1​ΣH​Z≻0.A\_{Z}-\\Sigma\_{HZ}^{\\top}A\_{H}^{-1}\\Sigma\_{HZ}\\succ 0. |  |

Congruence by AZ−1/2A\_{Z}^{-1/2} then gives

|     |     |     |
| --- | --- | --- |
|  | I−K⊤​K≻0.I-K^{\\top}K\\succ 0. |  |

Therefore, 0≤si<10\\leq s\_{i}<1 for every ii.

Note that rank⁡(ΣH​Z)≤m\\operatorname{rank}(\\Sigma\_{HZ})\\leq m.
Both whitening matrices are invertible, so KK has exactly rank⁡(ΣH​Z)\\operatorname{rank}(\\Sigma\_{HZ})
nonzero singular values.
It follows that

|     |     |     |     |
| --- | --- | --- | --- |
|  | 0≤ktr≤rank⁡(ΣH​Z)m≤1.0\\leq k\_{\\mathrm{tr}}\\leq\\frac{\\operatorname{rank}(\\Sigma\_{HZ})}{m}\\leq 1. |  | (12) |

For ρ>0\\rho>0 and rank⁡(ΣH​Z)>0\\operatorname{rank}(\\Sigma\_{HZ})>0, the middle inequality is strict.
Transmission capacity is zero if and only if the cross-covariance
is zero.

The denominator counts all interface modes that the batch can support.
Strong transmission within a small active subspace therefore
retains a capacity deficit associated with the missing directions.

##### Finite ridge and invariance.

Transmission capacity is invariant to translations and independent
orthogonal transformations at the two endpoints.
When the corresponding scale floors are inactive, it is also
invariant to independent nonzero global rescalings.

A finite ridge contracts the whitened correlation strengths.
For example, if H=ZH=Z, the covariance is isotropic, and the scale
floor is inactive, then

|     |     |     |
| --- | --- | --- |
|  | K=11+ρ​IK=\\frac{1}{1+\\rho}I |  |

and

|     |     |     |
| --- | --- | --- |
|  | ktr=log⁡(1+γ/(1+ρ)2)log⁡(1+γ)<1.k\_{\\mathrm{tr}}=\\frac{\\log\\left(1+\\gamma/(1+\\rho)^{2}\\right)}{\\log(1+\\gamma)}<1. |  |

The normalization thus refers to ideal transmission in the
vanishing-ridge limit.

The ridge is relative to the current covariance scale and remains
on the automatic-differentiation path. In particular, under
H↦a​HH\\mapsto aH with an inactive floor,
ΣH↦a2​ΣH\\Sigma\_{H}\\mapsto a^{2}\\Sigma\_{H},
τH↦a2​τH\\tau\_{H}\\mapsto a^{2}\\tau\_{H}, and
ΣH​Z↦a​ΣH​Z\\Sigma\_{HZ}\\mapsto a\\Sigma\_{HZ}, so the channel score and its
radial directional derivative are invariant. Detaching τH\\tau\_{H}
would leave the forward value unchanged at the current point but
would break this backward invariance, creating a spurious radial
gradient whenever transmission is the smaller supply term.

FtrF\_{\\mathrm{tr}} measures second-order transmission.
Zero cross-covariance does not exclude nonlinear dependence
between the representations.

###### Supply-bound derivation.

By definition,

|     |     |     |
| --- | --- | --- |
|  | k⁡(H,sg⁡(Z))=min⁡{kexc,ktr}.k(H,\\operatorname{sg}(Z))=\\min\\left\\{k\_{\\mathrm{exc}},k\_{\\mathrm{tr}}\\right\\}. |  |

Combining
Equation [11](https://arxiv.org/html/2611.21596v2#A1.E11 "In Rank–energy bound. ‣ A.2 Properties of the Excitation Function ‣ Appendix A Theoretical Derivations and Implementation Details ‣ SADL: On the Demand-Supply Geometryof Representation Collapse")
with
Equation [12](https://arxiv.org/html/2611.21596v2#A1.E12 "In Singular-value bound. ‣ A.3 Transmission Function and the Supply-Capacity Bound ‣ Appendix A Theoretical Derivations and Implementation Details ‣ SADL: On the Demand-Supply Geometryof Representation Collapse")
gives

|     |     |     |
| --- | --- | --- |
|  | k⁡(H,sg⁡(Z))≤min⁡{rank⁡(ΣH)mH​log⁡(1+γ​dH​fH/rank⁡(ΣH))log⁡(1+γ​dH/mH),rank⁡(ΣH​Z)m}.k(H,\\operatorname{sg}(Z))\\leq\\min\\left\\{\\frac{\\operatorname{rank}(\\Sigma\_{H})}{m\_{H}}\\frac{\\log\\left(1+\\gamma d\_{H}f\_{H}/\\operatorname{rank}(\\Sigma\_{H})\\right)}{\\log(1+\\gamma d\_{H}/m\_{H})},\\frac{\\operatorname{rank}(\\Sigma\_{HZ})}{m}\\right\\}. |  |

If rank⁡(ΣH)=0\\operatorname{rank}(\\Sigma\_{H})=0, then kexc=0k\_{\\mathrm{exc}}=0 and hence k⁡(H,sg⁡(Z))=0k(H,\\operatorname{sg}(Z))=0.

The minimum corresponds to simultaneous support by both
supply terms:

|     |     |     |
| --- | --- | --- |
|  | k≥q⟺kexc≥qandktr≥q.k\\geq q\\quad\\Longleftrightarrow\\quad k\_{\\mathrm{exc}}\\geq q\ \\text{and}\ k\_{\\mathrm{tr}}\\geq q. |  |

This is the joint support criterion used in the construction.
∎

### A.4 Demand Calibration and Log-Space Interpolation

Assume that 𝒟⁡(Z)≥0\\mathcal{D}(Z)\\geq 0 and that the zero-representation
reference is finite and positive:

|     |     |     |
| --- | --- | --- |
|  | 𝒟⁡(0N×dZ)>0.\\mathcal{D}(0\_{N\\times d\_{Z}})>0. |  |

##### Reference calibration.

Consider an affine calibration of the Demand Regularizer value satisfying

|     |     |     |
| --- | --- | --- |
|  | 𝒟⁡(Z)=0↦qreg=1,𝒟⁡(Z)=𝒟⁡(0)↦qreg=0.\\mathcal{D}(Z)=0\\mapsto q\_{\\mathrm{reg}}=1,\\qquad\\mathcal{D}(Z)=\\mathcal{D}(0)\\mapsto q\_{\\mathrm{reg}}=0. |  |

These conditions uniquely determine the affine map
1−𝒟⁡(Z)/𝒟⁡(0)1-\\mathcal{D}(Z)/\\mathcal{D}(0).
Restricting its range to the unit interval gives

|     |     |     |
| --- | --- | --- |
|  | qreg=clip⁡(1−𝒟⁡(Z)𝒟⁡(0),0,1).q\_{\\mathrm{reg}}=\\operatorname{clip}\\left(1-\\frac{\\mathcal{D}(Z)}{\\mathcal{D}(0)},0,1\\right). |  |

For any constant c>0c>0,

|     |     |     |
| --- | --- | --- |
|  | 1−c​𝒟​(Z)c​𝒟​(0)=1−𝒟⁡(Z)𝒟⁡(0).1-\\frac{c\\mathcal{D}(Z)}{c\\mathcal{D}(0)}=1-\\frac{\\mathcal{D}(Z)}{\\mathcal{D}(0)}. |  |

The calibrated demand is therefore invariant to the overall
units of 𝒟\\mathcal{D}.

The second demand term is

|     |     |     |
| --- | --- | --- |
|  | qexc=Fexc​(sg⁡(Z)).q\_{\\mathrm{exc}}=F\_{\\mathrm{exc}}(\\operatorname{sg}(Z)). |  |

It uses the relative covariance structure already formed at the
endpoint to complement qregq\_{\\mathrm{reg}}.
Excitation and transmission have different spectral
normalizations, so their values need not obey a fixed ordering.

##### Log-space barycenter.

For qreg,qexc>0q\_{\\mathrm{reg}},q\_{\\mathrm{exc}}>0, consider

|     |     |     |
| --- | --- | --- |
|  | Fα​(q)=(1−α)​(log⁡q−log⁡qreg)2+α​(log⁡q−log⁡qexc)2,α∈\[0,1\].F\_{\\alpha}(q)=(1-\\alpha)(\\log q-\\log q\_{\\mathrm{reg}})^{2}+\\alpha(\\log q-\\log q\_{\\mathrm{exc}})^{2},\\qquad\\alpha\\in\[0,1\]. |  |

Let y=log⁡qy=\\log q, a=log⁡qrega=\\log q\_{\\mathrm{reg}}, and b=log⁡qexcb=\\log q\_{\\mathrm{exc}}.
Completing the square gives

|     |     |     |
| --- | --- | --- |
|  | Fα​(q)=(y−\[(1−α)​a+α​b\])2+α⁡(1−α)​(a−b)2.F\_{\\alpha}(q)=\\left(y-\[(1-\\alpha)a+\\alpha b\]\\right)^{2}+\\alpha(1-\\alpha)(a-b)^{2}. |  |

The second term is independent of qq.
The unique minimizer therefore satisfies

|     |     |     |
| --- | --- | --- |
|  | log⁡qα⋆=(1−α)​log⁡qreg+α​log⁡qexc,\\log q\_{\\alpha}^{\\star}=(1-\\alpha)\\log q\_{\\mathrm{reg}}+\\alpha\\log q\_{\\mathrm{exc}}, |  |

or equivalently,

|     |     |     |
| --- | --- | --- |
|  | qα⋆=qreg1−α​qexcα.q\_{\\alpha}^{\\star}=q\_{\\mathrm{reg}}^{1-\\alpha}q\_{\\mathrm{exc}}^{\\alpha}. |  |

Under the metric
d​ℓ2=(d​q/q)2\\mathrm{d}\\ell^{2}=(\\mathrm{d}q/q)^{2}
on the positive half-line, this interpolation is a geodesic
between qregq\_{\\mathrm{reg}} and qexcq\_{\\mathrm{exc}}.
It also satisfies

|     |     |     |
| --- | --- | --- |
|  | min⁡(qreg,qexc)≤qα⋆≤max⁡(qreg,qexc).\\min(q\_{\\mathrm{reg}},q\_{\\mathrm{exc}})\\leq q\_{\\alpha}^{\\star}\\leq\\max(q\_{\\mathrm{reg}},q\_{\\mathrm{exc}}). |  |

The two terms qregq\_{\\mathrm{reg}} and qexcq\_{\\mathrm{exc}} are recovered at
α=0\\alpha=0 and α=1\\alpha=1, respectively.

##### Minimax interpretation of the symmetric choice.

For any y∈ℝy\\in\\mathbb{R},

|     |     |     |
| --- | --- | --- |
|  | \|a−b\|≤\|a−y\|+\|y−b\|≤2​max⁡{\|a−y\|,\|y−b\|}.\|a-b\|\\leq\|a-y\|+\|y-b\|\\leq 2\\max\\{\|a-y\|,\|y-b\|\\}. |  |

The largest deviation is thus at least \|a−b\|/2\|a-b\|/2,
with equality only at y=(a+b)/2y=(a+b)/2.
Consequently,

|     |     |     |
| --- | --- | --- |
|  | qreg​qexc=argminq>0​max⁡{\|log⁡qqreg\|,\|log⁡qqexc\|}.\\sqrt{q\_{\\mathrm{reg}}q\_{\\mathrm{exc}}}=\\underset{q>0}{\\operatorname{argmin}}\\;\\max\\left\\{\\left\|\\log\\frac{q}{q\_{\\mathrm{reg}}}\\right\|,\\left\|\\log\\frac{q}{q\_{\\mathrm{exc}}}\\right\|\\right\\}. |  |

The choice α=12\\alpha=\\tfrac{1}{2} is therefore the symmetric center of
the two demand terms in log space.
Adaptation follows from changes in 𝒟⁡(Z)\\mathcal{D}(Z) and in the
endpoint geometry, without learning the interpolation weight.

##### Zero-demand boundaries.

For fixed 0<α<10<\\alpha<1, the geometric demand has a continuous
extension to the nonnegative quadrant:

|     |     |     |
| --- | --- | --- |
|  | qα⋆=0wheneverqreg​qexc=0.q\_{\\alpha}^{\\star}=0\\qquad\\text{whenever}\\qquad q\_{\\mathrm{reg}}q\_{\\mathrm{exc}}=0. |  |

The two boundary methods are defined separately by
q0=qregq\_{0}=q\_{\\mathrm{reg}} and q1=qexcq\_{1}=q\_{\\mathrm{exc}}.

For numerical evaluation at the boundary, the implementation uses
Equation [7](https://arxiv.org/html/2611.21596v2#S3.E7 "In 3.3 Demand and Supply Capacity ‣ 3 Method ‣ SADL: On the Demand-Supply Geometryof Representation Collapse"). Thus
q~α,ϵ>0\\widetilde{q}\_{\\alpha,\\epsilon}>0 for ϵ>0\\epsilon>0, while
q~α,ϵ→qα⋆\\widetilde{q}\_{\\alpha,\\epsilon}\\to q\_{\\alpha}^{\\star} as
ϵ→0\\epsilon\\to 0 wherever the ideal demand is positive. This
distinguishes the geometric object from its finite-precision
realization. For the symmetric default, ϵ≤q≤1+ϵ\\epsilon\\leq q\\leq 1+\\epsilon: qreg=qexc=1q\_{\\mathrm{reg}}=q\_{\\mathrm{exc}}=1 gives q=1+ϵq=1+\\epsilon, qreg=0q\_{\\mathrm{reg}}=0 and qexc=c>0q\_{\\mathrm{exc}}=c>0 give q=ϵ⁡(c+ϵ)=O⁡(ϵ)q=\\sqrt{\\epsilon(c+\\epsilon)}=O(\\sqrt{\\epsilon}), and qreg=qexc=0q\_{\\mathrm{reg}}=q\_{\\mathrm{exc}}=0 gives q=ϵq=\\epsilon. At this last corner, k=0k=0 yields 𝒮=(log⁡2)2\\mathcal{S}=(\\log 2)^{2}; an exactly constant HH still has zero first-order capacity gradient, as shown below.

### A.5 Geometric Derivation of the One-Sided Supply Regularizer

Fix a demand q≥0q\\geq 0 and write

|     |     |     |
| --- | --- | --- |
|  | c1=kexc,c2=ktr,k=min⁡(c1,c2).c\_{1}=k\_{\\mathrm{exc}},\\qquad c\_{2}=k\_{\\mathrm{tr}},\\qquad k=\\min(c\_{1},c\_{2}). |  |

Introduce log-supply coordinates

|     |     |     |
| --- | --- | --- |
|  | ui=log⁡(ci+ϵ),bq=log⁡(q+ϵ).u\_{i}=\\log(c\_{i}+\\epsilon),\\qquad b\_{q}=\\log(q+\\epsilon). |  |

The two support conditions define the region

|     |     |     |
| --- | --- | --- |
|  | 𝒞q=\[bq,∞)2.\\mathcal{C}\_{q}=\[b\_{q},\\infty)^{2}. |  |

For any v∈𝒞qv\\in\\mathcal{C}\_{q},

|     |     |     |
| --- | --- | --- |
|  | ‖u−v‖∞≥maxi=1,2⁡\[bq−ui\]+.\\\|u-v\\\|\_{\\infty}\\geq\\max\_{i=1,2}\[b\_{q}-u\_{i}\]\_{+}. |  |

The choice vi=max⁡(ui,bq)v\_{i}=\\max(u\_{i},b\_{q}) attains this lower bound.
Therefore,

|     |     |     |     |
| --- | --- | --- | --- |
|  | dist∞ 2⁡(u,𝒞q)\\displaystyle\\operatorname{dist}\_{\\infty}^{\\,2}(u,\\mathcal{C}\_{q}) | =maxi=1,2⁡\[bq−ui\]+2\\displaystyle=\\max\_{i=1,2}\[b\_{q}-u\_{i}\]\_{+}^{2} |  |
|  |  | =\[bq−min⁡(u1,u2)\]+2\\displaystyle=\[b\_{q}-\\min(u\_{1},u\_{2})\]\_{+}^{2} |  |
|  |  | =\[log⁡q+ϵk+ϵ\]+2.\\displaystyle=\\left\[\\log\\frac{q+\\epsilon}{k+\\epsilon}\\right\]\_{+}^{2}. |  |

This proves the distance representation in
Equation [9](https://arxiv.org/html/2611.21596v2#S3.E9 "In 3.4 SADL ‣ 3 Method ‣ SADL: On the Demand-Supply Geometryof Representation Collapse").

Hence, the Supply Regularizer equals the largest squared log-violation of the two
supply constraints and satisfies

|     |     |     |
| --- | --- | --- |
|  | 𝒮=0⟺c1≥qandc2≥q.\\mathcal{S}=0\\quad\\Longleftrightarrow\\quad c\_{1}\\geq q\ \\text{and}\ c\_{2}\\geq q. |  |

It exerts no additional geometric pressure once both support
conditions hold.
Otherwise, its correction is determined by the smaller supply term.

The distance is defined in capacity coordinates.
The network parameterization determines how these coordinates
change under parameter updates.

### A.6 Gradient Paths and Boundary Behavior

##### Response to insufficient supply.

For fixed demand, let

|     |     |     |
| --- | --- | --- |
|  | Δ⁡(k)=\[log⁡q+ϵk+ϵ\]+.\\Delta(k)=\\left\[\\log\\frac{q+\\epsilon}{k+\\epsilon}\\right\]\_{+}. |  |

Then

|     |     |     |
| --- | --- | --- |
|  | ∂𝒮∂k=−2​Δ​(k)k+ϵ.\\frac{\\partial\\mathcal{S}}{\\partial k}=-\\frac{2\\Delta(k)}{k+\\epsilon}. |  |

Within the active region k<qk<q,

|     |     |     |
| --- | --- | --- |
|  | ∂2𝒮∂k2=2​(1+log⁡q+ϵk+ϵ)(k+ϵ)2>0.\\frac{\\partial^{2}\\mathcal{S}}{\\partial k^{2}}=\\frac{2\\left(1+\\log\\frac{q+\\epsilon}{k+\\epsilon}\\right)}{(k+\\epsilon)^{2}}>0. |  |

At fixed demand, the magnitude of the negative scalar derivative
therefore increases as supply decreases.
The first derivative is zero for k≥qk\\geq q and is continuous at
k=qk=q.

When the two capacities differ,

|     |     |     |
| --- | --- | --- |
|  | ∇H𝒮=−2​Δ​(k)k+ϵ​{∇Hkexc,kexc<ktr,∇Hktr,ktr<kexc.\\nabla\_{H}\\mathcal{S}=-\\frac{2\\Delta(k)}{k+\\epsilon}\\begin{cases}\\nabla\_{H}k\_{\\mathrm{exc}},&k\_{\\mathrm{exc}}<k\_{\\mathrm{tr}},\\\\[3.0pt\]<br>\\nabla\_{H}k\_{\\mathrm{tr}},&k\_{\\mathrm{tr}}<k\_{\\mathrm{exc}}.\\end{cases} |  |

At a tie, a generalized gradient is selected from the convex hull
of the active branch gradients.

##### Detached references and endpoint roles.

The Supply Regularizer uses a stopped endpoint and a stopped demand capacity:

|     |     |     |
| --- | --- | --- |
|  | 𝒮⁡(H,sg⁡(Z))=\[log⁡q+ϵk+ϵ\]+2.\\mathcal{S}\\bigl(H,\\operatorname{sg}(Z)\\bigr)=\\left\[\\log\\frac{q+\\epsilon}{k+\\epsilon}\\right\]\_{+}^{2}. |  |

The endpoint tensor and demand are fixed references during the
current backward pass. The covariance-relative ridge scale derived
from HH remains differentiable; the ZZ side receives no gradient
because the endpoint tensor has already been stopped.

With separate encoder and projector parameters θ\\theta and ϕ\\phi,
the Supply Regularizer’s automatic-differentiation gradients satisfy

|     |     |     |
| --- | --- | --- |
|  | ∇ϕAD𝒮=0,∇θAD𝒮=JEθ⊤​∇H𝒮.\\nabla\_{\\phi}^{\\mathrm{AD}}\\mathcal{S}=0,\\qquad\\nabla\_{\\theta}^{\\mathrm{AD}}\\mathcal{S}=J\_{E\_{\\theta}}^{\\top}\\nabla\_{H}\\mathcal{S}. |  |

The same loss decomposition as Equation [10](https://arxiv.org/html/2611.21596v2#S3.E10 "In 3.4 SADL ‣ 3 Method ‣ SADL: On the Demand-Supply Geometryof Representation Collapse") remains valid in automatic differentiation:

|     |     |     |
| --- | --- | --- |
|  | ℒ=ℒtask+λD​𝒟​(Z)+λS​𝒮​(H,sg⁡(Z)).\\mathcal{L}=\\mathcal{L}\_{\\mathrm{task}}+\\lambda\_{D}\\mathcal{D}(Z)+\\lambda\_{S}\\mathcal{S}\\bigl(H,\\operatorname{sg}(Z)\\bigr). |  |

The task objective and Demand Regularizer retain their normal
gradients.
Stopping the references directs the Supply Regularizer toward the current
supply capacity, rather than directly reducing demand to eliminate
the mismatch.

##### Feature gradient of excitation.

Assume that the energy floor is inactive, with
eHraw>ϵe\_{H}^{\\mathrm{raw}}>\\epsilon.
Define

|     |     |     |
| --- | --- | --- |
|  | M=I+γ​ΣH/eH,aH=1dH​tr⁡(ΣHeH​M−1).M=I+\\gamma\\Sigma\_{H}/e\_{H},\\qquad a\_{H}=\\frac{1}{d\_{H}}\\operatorname{tr}\\left(\\frac{\\Sigma\_{H}}{e\_{H}}M^{-1}\\right). |  |

Differentiating excitation gives

|     |     |     |
| --- | --- | --- |
|  | d​kexc=γmH​log⁡(1+γ​dH/mH)​\[tr⁡(M−1​d​ΣH)eH−tr⁡(M−1​ΣH)eH2​d​eH\].\\mathrm{d}k\_{\\mathrm{exc}}=\\frac{\\gamma}{m\_{H}\\log(1+\\gamma d\_{H}/m\_{H})}\\left\[\\frac{\\operatorname{tr}(M^{-1}\\mathrm{d}\\Sigma\_{H})}{e\_{H}}-\\frac{\\operatorname{tr}(M^{-1}\\Sigma\_{H})}{e\_{H}^{2}}\\,\\mathrm{d}e\_{H}\\right\]. |  |

Substituting the covariance and energy differentials yields

|     |     |     |     |
| --- | --- | --- | --- |
|  | ∇Hkexc=2​γN​eH​mH​log⁡(1+γ​dH/mH)​(H¯​M−1−aH​H).\\nabla\_{H}k\_{\\mathrm{exc}}=\\frac{2\\gamma}{Ne\_{H}m\_{H}\\log(1+\\gamma d\_{H}/m\_{H})}\\left(\\bar{H}M^{-1}-a\_{H}H\\right). |  | (13) |

Along a relative covariance eigenmode νi\\nu\_{i}, the spectral response
of M−1M^{-1} is

|     |     |     |
| --- | --- | --- |
|  | 11+γ​νi.\\frac{1}{1+\\gamma\\nu\_{i}}. |  |

Weaker directions therefore receive larger spectral response
weights.
The second term compensates for changes along the global scaling
direction, giving

|     |     |     |
| --- | --- | --- |
|  | ⟨H,∇Hkexc⟩F=0.\\left\\langle H,\\nabla\_{H}k\_{\\mathrm{exc}}\\right\\rangle\_{F}=0. |  |

This identity describes the local scale property of excitation
capacity itself in representation space.

##### Gradient action.

Let ∇Hk\\nabla\_{H}k denote the supply gradient
under the stated stop-gradient conventions. Where the selected
term is differentiable,

|     |     |     |     |
| --- | --- | --- | --- |
|  | ∇H(λS​𝒮)=−a​∇Hk,a=2​λSk+ϵ​\[log⁡q+ϵk+ϵ\]+.\\nabla\_{H}\\bigl(\\lambda\_{S}\\mathcal{S}\\bigr)=-a\\,\\nabla\_{H}k,\\qquad a=\\frac{2\\lambda\_{S}}{k+\\epsilon}\\left\[\\log\\frac{q+\\epsilon}{k+\\epsilon}\\right\]\_{+}. |  | (14) |

The deficit sets the correction strength aa, and the smaller supply
term selects its direction: excitation or transmission. Once k≥qk\\geq q, a=0a=0.
The encoder gradient is
−a​JEθ⊤​∇Hk-aJ\_{E\_{\\theta}}^{\\top}\\nabla\_{H}k, bypassing the projector Jacobian
while retaining dependence on the encoder Jacobian and the supply
gradient. The Supply Regularizer has no direct gradient on
projector parameters.

##### Spectral equalization.

To characterize the excitation term, treat HH as a directly
optimized variable and define νi=λi​(ΣH)/eH\\nu\_{i}=\\lambda\_{i}(\\Sigma\_{H})/e\_{H}.

###### Proposition 1(Spectral equalization under excitation limitation).

Assume λS>0\\lambda\_{S}>0, an inactive energy floor, and
0<kexc<min⁡{q,ktr}0<k\_{\\mathrm{exc}}<\\min\\{q,k\_{\\mathrm{tr}}\\}
throughout the interval considered. The correction-only feature
flow H˙=a​∇Hkexc\\dot{H}=a\\nabla\_{H}k\_{\\mathrm{exc}}, with a>0a>0, preserves
total feature energy, makes the common-mean norm non-increasing,
and satisfies

|     |     |     |     |
| --- | --- | --- | --- |
|  | dd​t​log⁡νiνj=4​a​γN​eH​mH​log⁡(1+γ​dH/mH)​(11+γ​νi−11+γ​νj)≤0\\frac{\\mathrm{d}}{\\mathrm{d}t}\\log\\frac{\\nu\_{i}}{\\nu\_{j}}=\\frac{4a\\gamma}{Ne\_{H}\\,m\_{H}\\log(1+\\gamma d\_{H}/m\_{H})}\\left(\\frac{1}{1+\\gamma\\nu\_{i}}-\\frac{1}{1+\\gamma\\nu\_{j}}\\right)\\leq 0 |  | (15) |

for positive relative eigenvalues νi≥νj>0\\nu\_{i}\\geq\\nu\_{j}>0.

Thus, weaker positive directions receive larger relative growth
rates, making the positive-spectrum condition number
non-increasing while preserving total energy. Exact zero modes
remain zero. When excitation is the smaller supply term, SADL preferentially strengthens weak but nonzero spectral directions, counteracting incipient collapse before sample variation is completely lost.

##### Zero-demand limit and exact degeneracy.

The ideal and implemented demands are, respectively,

|     |     |     |
| --- | --- | --- |
|  | q⋆=qreg1−α​qexcα,q=exp⁡((1−α)​log⁡(qreg+ϵ)+α​log⁡(qexc+ϵ)),q^{\\star}=q\_{\\mathrm{reg}}^{1-\\alpha}q\_{\\mathrm{exc}}^{\\alpha},\\qquad q=\\exp\\!\\left((1-\\alpha)\\log(q\_{\\mathrm{reg}}+\\epsilon)+\\alpha\\log(q\_{\\mathrm{exc}}+\\epsilon)\\right), |  |

and the Supply Regularizer uses

|     |     |     |
| --- | --- | --- |
|  | 𝒮=\[log⁡(q+ϵ)−log⁡(k+ϵ)\]+2.\\mathcal{S}=\[\\log(q+\\epsilon)-\\log(k+\\epsilon)\]\_{+}^{2}. |  |

If either reference is zero, then q⋆=0q^{\\star}=0 for an interior
interpolation weight, but the implemented qq remains at an
ϵ\\epsilon-controlled positive scale. Exact Supply Regularizer deactivation is
therefore determined by k≥qk\\geq q in the smoothed implementation,
not by substituting the ideal boundary value into the code.

An exactly constant encoder representation has a separate
boundary behavior.
If H=𝟏​h0⊤H=\\mathbf{1}h\_{0}^{\\top}, then

|     |     |     |
| --- | --- | --- |
|  | H¯=0,ΣH=0,ΣH​Z=0.\\bar{H}=0,\\qquad\\Sigma\_{H}=0,\\qquad\\Sigma\_{HZ}=0. |  |

Both supply terms have zero first-order gradients with respect
to HH at this point.
The scalar supply response and the resulting feature gradient
must therefore be distinguished.
The original task objective and Demand Regularizer remain in
the complete objective, while the Supply Regularizer responds to the nonzero
demand and structure formed during training.

## Appendix B Numerical Implementation

##### Sample alignment and statistical precision.

Sequence representations are flattened in the same batch–time
order before computing cross-covariance.
If the encoder representation has shape
B×S×dHB\\times S\\times d\_{H} and the projected output has shape
S×B×dZS\\times B\\times d\_{Z}, the first two projected dimensions are
exchanged before both tensors are flattened into N=B​SN=BS samples.

Centering, covariance estimation, whitening, and log-determinant
operations within the Supply Regularizer are performed in FP32 with autocast
disabled.
Demand Regularizers retain their respective computation paths.

##### Cholesky whitening.

The implementation uses Cholesky factorizations and triangular
solves instead of explicitly forming inverse square roots.
Let

|     |     |     |
| --- | --- | --- |
|  | A=LH​LH⊤,B=LZ​LZ⊤,A=L\_{H}L\_{H}^{\\top},\\qquad B=L\_{Z}L\_{Z}^{\\top}, |  |

and compute

|     |     |     |
| --- | --- | --- |
|  | K~=LH−1​ΣH​Z​LZ−⁣⊤.\\widetilde{K}=L\_{H}^{-1}\\Sigma\_{HZ}L\_{Z}^{-\\top}. |  |

The matrices K~\\widetilde{K} and KK differ only by orthogonal
transformations on the left and right, and therefore have the
same singular values.

Using

|     |     |     |
| --- | --- | --- |
|  | det(I+γ​K~⊤​K~)=det(I+γ​K~​K~⊤),\\det\\left(I+\\gamma\\widetilde{K}^{\\top}\\widetilde{K}\\right)=\\det\\left(I+\\gamma\\widetilde{K}\\widetilde{K}^{\\top}\\right), |  |

the log-determinant can be computed from the smaller Gram matrix,
whose dimension is min⁡(dH,dZ)\\min(d\_{H},d\_{Z}).

The ridge scales are computed from differentiable mean covariance
energies:

|     |     |     |
| --- | --- | --- |
|  | τU=max⁡{tr⁡(ΣU)dU,ϵ}.\\tau\_{U}=\\max\\left\\{\\frac{\\operatorname{tr}(\\Sigma\_{U})}{d\_{U}},\\epsilon\\right\\}. |  |

Both this relative ridge scale and the total energy in excitation
capacity retain their gradients, subject to their numerical floors.

##### Gradient-semantic audit.

The implementation used for the reported experiments keeps the relative ridge scale
differentiable. An earlier control implementation detached this scalar,
which preserves the forward score but can create a radial gradient
when transmission is the smaller supply term.
A matched epoch 1 replay produced identical values for all 204
common diagnostics through step 5,650 of 5,695, excluding wall time.
Thus the audited headline configurations are unchanged, while the
released implementation follows the scale-invariant gradient
semantics stated above.

##### Reference energy and smoothing.

The reference energy 𝒟⁡(0)\\mathcal{D}(0) is evaluated on an all-zero tensor with
the same shape as the endpoint representation and cached for the
current configuration.
The evaluation does not update model parameters.
Its random-number state is saved and restored so that reference
calibration does not alter the subsequent training random sequence.

The energy floors and logarithmic smoothing serve different
numerical roles.
The former define stable capacity normalizations, while the latter
keep the comparison finite at zero supply.
Equation [7](https://arxiv.org/html/2611.21596v2#S3.E7 "In 3.3 Demand and Supply Capacity ‣ 3 Method ‣ SADL: On the Demand-Supply Geometryof Representation Collapse") also places ϵ\\epsilon
inside the implemented interpolation. This is a numerical
regularization of the ideal demand, not a change to the ideal
log-geodesic definition.

Algorithm 1 Single-batch computation of SADL

1:


Aligned representations H,ZH,Z;
task loss ℒtask\\mathcal{L}\_{\\mathrm{task}};
Demand Regularizer 𝒟\\mathcal{D}

2:


Reference 𝒟⁡(0)\\mathcal{D}(0);
weights λD,λS\\lambda\_{D},\\lambda\_{S};
smoothing ϵ\\epsilon

3:


Total loss ℒ\\mathcal{L}

4:


Evaluate 𝒟⁡(Z)\\mathcal{D}(Z) with its endpoint gradient retained

5:qreg←clip⁡(1−𝒟⁡(Z)/𝒟⁡(0),0,1)q\_{\\mathrm{reg}}\\leftarrow\\operatorname{clip}(1-\\mathcal{D}(Z)/\\mathcal{D}(0),0,1)

6:qexc←Fexc​(sg⁡(Z))q\_{\\mathrm{exc}}\\leftarrow F\_{\\mathrm{exc}}(\\operatorname{sg}(Z))

7:q←sg⁡(exp⁡{\[log⁡(qreg+ϵ)+log⁡(qexc+ϵ)\]/2})q\\leftarrow\\operatorname{sg}\\!\\left(\\exp\\{\[\\log(q\_{\\mathrm{reg}}+\\epsilon)+\\log(q\_{\\mathrm{exc}}+\\epsilon)\]/2\\}\\right)

8:kexc←Fexc​(H)k\_{\\mathrm{exc}}\\leftarrow F\_{\\mathrm{exc}}(H), ktr←Ftr​(H,sg⁡(Z))k\_{\\mathrm{tr}}\\leftarrow F\_{\\mathrm{tr}}(H,\\operatorname{sg}(Z))

9:k←min⁡{kexc,ktr}k\\leftarrow\\min\\left\\{k\_{\\mathrm{exc}},k\_{\\mathrm{tr}}\\right\\}

10:𝒮←\[log⁡(q+ϵ)−log⁡(k+ϵ)\]+2\\mathcal{S}\\leftarrow\[\\log(q+\\epsilon)-\\log(k+\\epsilon)\]\_{+}^{2}

11:returnℒtask+λD​𝒟​(Z)+λS​𝒮\\mathcal{L}\_{\\mathrm{task}}+\\lambda\_{D}\\mathcal{D}(Z)+\\lambda\_{S}\\mathcal{S}

12:Capacity statistics and matrix factorizations
use FP32 with autocast disabled.

##### Configuration in the robotic control experiments.

Table [7](https://arxiv.org/html/2611.21596v2#A2.T7 "Table 7 ‣ Configuration in the robotic control experiments. ‣ Appendix B Numerical Implementation ‣ SADL: On the Demand-Supply Geometryof Representation Collapse") lists the Supply Regularizer settings
used in the robotic control experiments.
All three Demand Regularizers share the same SADL parameters.

Table 7:
SADL configuration in the robotic control experiments.
Endpoint weights multiply the corresponding raw
regularizer implementations.

| Parameter | Value |
| --- | --- |
| Demand interpolation weight α\\alpha | 0.50.5 |
| Capacity parameter γ\\gamma | 99 |
| Ridge coefficient ρ\\rho | 10−310^{-3} |
| Numerical floor and log smoothing ϵ\\epsilon | 10−610^{-6} |
| Supply Regularizer weight λS\\lambda\_{S} | 0.010.01 |
| SIGReg λD\\lambda\_{D} | 0.030.03 |
| VISReg λD\\lambda\_{D} | 1.51.5 |
| QQWorld λD\\lambda\_{D} | 3.53.5 |

## Appendix C Experimental Setup and Statistical Protocols

### C.1 World-Model Training

Single-task and joint four-task experiments share the same
training loop, optimizer settings, constant learning rate,
and Demand Regularizer weights
(Tables [7](https://arxiv.org/html/2611.21596v2#A2.T7 "Table 7 ‣ Configuration in the robotic control experiments. ‣ Appendix B Numerical Implementation ‣ SADL: On the Demand-Supply Geometryof Representation Collapse") and [8](https://arxiv.org/html/2611.21596v2#A3.T8 "Table 8 ‣ C.1 World-Model Training ‣ Appendix C Experimental Setup and Statistical Protocols ‣ SADL: On the Demand-Supply Geometryof Representation Collapse")).
Single-task runs train one model per task on a single worker,
whereas joint runs share the encoder and projector across
four task workers while retaining task-specific prediction
and control modules; BatchNorm running buffers and
shared-parameter gradients are averaged across workers.

Capacity statistics are computed from each task’s local batch
before gradient aggregation.
The Supply Regularizer therefore acts on within-task statistics,
rather than a covariance pooled across tasks.
Across 25,396 audited capacity records, excitation was the bottleneck
in every case.

Table 8: Core world-model training configuration.

| Configuration | Setting |
| --- | --- |
| Tasks | PushT, Cube, Reacher, TwoRoom |
| Training seeds | 0, 42, 3072 |
| Encoder | ViT-Tiny, trained from scratch |
| Encoder representation dimension | 192 |
| Input image size | 224×224224\\times 224 |
| Patch size | 14×1414\\times 14 |
| Projector | MLP with BatchNorm; hidden dimension 2,048 |
| Projected dimension | 192 |
| Predictor | Six transformer blocks |
| Training clip length | Eight frames |
| Conditioning history | Three steps |
| Numerical precision | BF16 mixed precision |
| Batch size per task | 256 clips |
| Joint batch size | 1,024 clips across four workers |
| Optimizer | AdamW |
| Learning rate | 5×10−45\\times 10^{-4} (constant; no warmup or decay) |
| Weight decay | 10−310^{-3} |
| Gradient clipping | Max norm 1.01.0 (shared and head parameter groups) |
| 𝒟\\mathcal{D}-only encoder backend | MATH |
| SADL and structural-ablation encoder backend | Flash |
| Predictor backend | MATH |

INTACT retains its forward-prediction, inverse-action,
and goal-displacement objectives with weights
1.01.0, 0.10.1, and 0.050.05, respectively.
LeWM uses forward prediction without the INTACT
inverse-action and goal-action objectives.
The shared Supply Regularizer parameters are given in
Table [7](https://arxiv.org/html/2611.21596v2#A2.T7 "Table 7 ‣ Configuration in the robotic control experiments. ‣ Appendix B Numerical Implementation ‣ SADL: On the Demand-Supply Geometryof Representation Collapse").

Joint 𝒟\\mathcal{D}-only runs extend to ten epochs.
SADL and exc-only runs extend to five epochs.
The tr-only, two-sided, one-sided-linear,
and 𝒮\\mathcal{S}-only comparisons use two-epoch runs.
Single-task comparisons use the fixed first-epoch checkpoint.

### C.2 Control Interfaces and Success Criteria

##### Control execution.

Let THT\_{H} denote the planning horizon and RHR\_{H} the number of actions executed before replanning.
INTACT uses Direct control with TH=RH=5T\_{H}=R\_{H}=5.
Each replanning step executes five distinct predicted actions.
The initial context contains the actual actions preceding
the evaluation start, with zero padding only before a true
episode boundary.
Subsequent context entries contain executed actions.

LeWM uses Pure-CEM with 300 candidate sequences per iteration,
30 iterations, and 30 retained candidates.
Both horizons are five, and no actor warm start is used.
The initialization rows in Table [1](https://arxiv.org/html/2611.21596v2#S4.T1 "Table 1 ‣ 4.2 Collapse and repair ‣ 4 Experiments ‣ SADL: On the Demand-Supply Geometryof Representation Collapse") use these same
Direct and Pure-CEM interfaces. LeWM gives the same initialization SR
for its three seeds because the nearly constant latent makes the
Pure-CEM cost essentially flat.

##### CLEAR-LeWM.

Moderate and Strict evaluation use a goal offset of 25
primitive steps and an evaluation budget of 50 primitive actions.
Sampling is episode-balanced over the all split,
and initially successful pairs are excluded.
These evaluations are not held-out-episode tests.
TwoRoom additionally uses cross-room pairs, clean source windows,
and swept-collision handling.

Table 9:
Task-level CLEAR-LeWM success predicates.
“Hold” gives the number of consecutive primitive steps
satisfying the predicate.
Thresholds use the respective environment coordinate systems.

| Task | Moderate | Strict |
| --- | --- | --- |
| PushT | Joint agent-and-block position error <20<20 native pixel units;<br>block angle error <20∘<20^{\\circ}; hold one step. | Block position error <10<10; block angle error <10∘<10^{\\circ};<br>hold three steps. |
| Cube | Position error ≤0.04\\leq 0.04 m; no orientation constraint;<br>hold one step. | Position error ≤0.03\\leq 0.03 m and cube-symmetry-aware orientation<br>error ≤15∘\\leq 15^{\\circ}; hold three steps. |
| Reacher | Maximum joint error <0.05<0.05 rad; periodic shoulder and<br>unwrapped elbow error; hold one step. | End-effector distance ≤0.01\\leq 0.01 m; hold two steps. |
| TwoRoom | Goal distance <16<16 native units; hold one step. | Goal distance <8<8, valid collision-free route,<br>doorway crossing, and correct goal room; hold one step. |

##### Official.

Official retains the upstream evaluator’s row-uniform
sampling, initially successful pairs, and first-hit success semantics.
Its base thresholds are 2020 position units and 20∘20^{\\circ}
for PushT, 0.040.04 m without an orientation condition for Cube,
0.050.05 rad using raw joint errors for Reacher, and
1616 native units for TwoRoom.
The configured goal offset and evaluation budget are
25 and 50, respectively.
The evaluator retains its historical action-loop compatibility
convention.
Official and CLEAR results are reported separately.

### C.3 Aggregation and Pairing

For each training seed and task, evaluation uses seeds
00, 11, and 4242, with 100 episodes per evaluation seed.
Let sk,t,es\_{k,t,e} denote the corresponding success percentage.
We compute

|     |     |     |
| --- | --- | --- |
|  | sk,t=13​∑e=13sk,t,e,mk=14​∑t=14sk,t,s\_{k,t}=\\frac{1}{3}\\sum\_{e=1}^{3}s\_{k,t,e},\\qquad m\_{k}=\\frac{1}{4}\\sum\_{t=1}^{4}s\_{k,t}, |  |

and report

|     |     |     |
| --- | --- | --- |
|  | m¯=13​∑k=13mk,SD⁡(m)=12​∑k=13(mk−m¯)2.\\bar{m}=\\frac{1}{3}\\sum\_{k=1}^{3}m\_{k},\\qquad\\operatorname{SD}(m)=\\sqrt{\\frac{1}{2}\\sum\_{k=1}^{3}(m\_{k}-\\bar{m})^{2}}. |  |

Task-level standard deviations use the same training-seed
aggregation.
Evaluation episodes are not treated as independent
training replicates.

For paired comparisons, differences are computed before aggregation:

|     |     |     |
| --- | --- | --- |
|  | Δk=mkA−mkB.\\Delta\_{k}=m\_{k}^{A}-m\_{k}^{B}. |  |

We report the mean and sample standard deviation of Δk\\Delta\_{k}.
Rounding is applied only after aggregation.

A complete four-task result contains all 36
task–training-seed–evaluation-seed records.
Checkpoint identity, training epoch, control interface,
and success criterion are checked before aggregation.

## Appendix D Collapse Phenomenology and Path Diagnosis

This appendix follows the same sequence as Sections [3.1](https://arxiv.org/html/2611.21596v2#S3.SS1 "3.1 Collapse Mechanism ‣ 3 Method ‣ SADL: On the Demand-Supply Geometryof Representation Collapse") and [4.2](https://arxiv.org/html/2611.21596v2#S4.SS2 "4.2 Collapse and repair ‣ 4 Experiments ‣ SADL: On the Demand-Supply Geometryof Representation Collapse"). At initialization, sample variation carries about 0.01%0.01\\% of the energy of the encoder representation HH in both LeWM and INTACT (Table [1](https://arxiv.org/html/2611.21596v2#S4.T1 "Table 1 ‣ 4.2 Collapse and repair ‣ 4 Experiments ‣ SADL: On the Demand-Supply Geometryof Representation Collapse")). A BatchNorm projector removes the batch mean and scale of HH, so the Demand Regularizer and the task loss, which reach HH only through the projector, have essentially no gradient along this shared component (Equation [1](https://arxiv.org/html/2611.21596v2#S3.E1 "In 3.1 Collapse Mechanism ‣ 3 Method ‣ SADL: On the Demand-Supply Geometryof Representation Collapse")). With 𝒟\\mathcal{D}-only training the encoder therefore stays dominated by it: with MATH every training seed ends _degraded_ (0.05≤fH<0.50.05\\leq f\_{H}<0.5), and with Flash part of the seeds _collapse_ (fH<0.05f\_{H}<0.05), five of ten LeWM seeds with SIGReg and all ten without a Demand Regularizer (Table [14](https://arxiv.org/html/2611.21596v2#A4.T14 "Table 14 ‣ D.5 Matching demand capacity to supply capacity ‣ Appendix D Collapse Phenomenology and Path Diagnosis ‣ SADL: On the Demand-Supply Geometryof Representation Collapse")). Over training, the encoder drops below a fraction of its peak before or together with ZZ, never after it (Table [15](https://arxiv.org/html/2611.21596v2#A4.T15 "Table 15 ‣ D.5 Matching demand capacity to supply capacity ‣ Appendix D Collapse Phenomenology and Path Diagnosis ‣ SADL: On the Demand-Supply Geometryof Representation Collapse")). With SADL every training seed ends _normal_, and continuing a near-collapsed checkpoint with SADL can repair it (Appendix [D.6](https://arxiv.org/html/2611.21596v2#A4.SS6 "D.6 SADL Repairs Near-Collapsed Checkpoints ‣ Appendix D Collapse Phenomenology and Path Diagnosis ‣ SADL: On the Demand-Supply Geometryof Representation Collapse")).

We proceed from the observed failure through controlled component and
constraint-placement tests to an operational definition and a supply capacity
explanation. Fixed probes identify where variation is lost; a paired ten-seed
study estimates paired rank-drop events.

### D.1 Observed failure: Demand Regularizers do not certify the encoder representation

In one jointly trained four-task INTACT–VISReg run, official Direct success
decreases from 55.67%55.67\\% at epoch 1 to 24.75%24.75\\% at epoch 5. At the same checkpoints,
erank⁡(H)\\operatorname{erank}(H) decreases from 13.7413.74 to 6.646.64, while the mean
inter-sample cosine cHc\_{H} increases from .910.910 to .997.997. The control failure
coincides with increasingly indistinguishable encoder representations; endpoint
regularization loss alone does not establish representation utility.

The layer-wise audit fixes 256 trajectories per task and eight frames per
trajectory. At matched observation indices we probe successive visual-encoder
layers, H=hclsH=h\_{\\rm cls}, projected ZZ, and predicted Z^\\hat{Z}, centering
within each task before comparison. Across 37 runs, the cross-run correlation
between effective ranks of HH and ZZ is .993.993. In all 13 observed severe
low-rank runs, the earliest abnormal boundary is already in the visual
encoder; we find no case in which HH remains healthy while ZZ or the
predictor alone first becomes low-rank.

### D.2 Controlled localization of the first numerical divergence

##### Component swap.

We clone each initialization, input sequence, random state, and optimizer,
changing only the attention backend of the visual encoder or latent
predictor. Keeping predictor Flash while switching the encoder to MATH gives
bitwise agreement for all three seeds over 100 steps; the reverse swap
diverges on step one in all three. In one seed, the first detected difference
is an encoder backward-gradient perturbation of 1.49×10−81.49\\times 10^{-8}, which
is amplified over subsequent parameter updates. This locates the first
measurable numerical perturbation; long-run training separately establishes
the representation outcome.

Table 10: Paired 100-step component swaps from identical initialization,
input order, random state, and optimizer. Seeds: 3072, 3073, 3074. The first
divergence is a numerical trajectory event, not itself a paired rank-drop event.

| Visual encoder | Latent predictor | Bitwise match | First divergence | Max. parameter gap at step 100 |
| --- | --- | --- | --- | --- |
| MATH | Flash | 3/33/3 | Not observed | 00 |
| Flash | MATH | 0/30/3 | Step 1, 3/33/3 | .0556.0556–.0671.0671 |

##### Visual-encoder layer position.

With predictor MATH and endpoint SIGReg weight .03.03, we vary which encoder
layers use MATH. In independent run A, protecting the final six layers
preserves substantially more variation in H/Z/Z^H/Z/\\hat{Z} than protecting the
first six. In run B, MATH in layers 10–12 approaches the all-MATH reference,
whereas changing only layers 7–9 does not recover it. Late attention is
thus a sensitive location under this architecture and protocol.

Table 11: Encoder-layer backend ablation. Runs A and B are independently
trained four-task INTACT models with seed 3072, SIGReg(Z)(Z) weight .03.03,
MATH predictor, and the same fixed PushT probe.

| Run | Encoder MATH layers | erank⁡(H)\\operatorname{erank}(H) | erank⁡(Z)\\operatorname{erank}(Z) | erank⁡(Z^)\\operatorname{erank}(\\hat{Z}) |
| --- | --- | --- | --- | --- |
| A | All 12 | 21.13 | 50.18 | 49.14 |
| A | None (all Flash) | 4.65 | 7.65 | 7.74 |
| A | 1–6 | 10.58 | 20.72 | 23.00 |
| A | 7–12 | 20.62 | 51.22 | 51.32 |
| B | All 12 | 26.84 | 66.63 | 64.78 |
| B | None (all Flash) | 13.80 | 14.86 | 4.73 |
| B | 7–9 | 7.53 | 12.08 | 2.64 |
| B | 10–12 | 27.09 | 64.61 | 64.39 |

##### Constraint location.

Taking the MATH encoder as a healthy reference, we compare 𝒟\\mathcal{D}-only
SIGReg, a fixed variance/spectral barrier on HH alone, and their direct
sum with Flash encoder and MATH predictor. The HH-only barrier raises
erank⁡(H)\\operatorname{erank}(H) to 27.9027.90, but Z/Z^Z/\\hat{Z} reach only 9.67/2.969.67/2.96;
SIGReg(Z)(Z) alone gives 4.65/7.65/7.744.65/7.65/7.74. Directly stacking the two
constraints does not automatically repair HH and ZZ together. Neither
_expanding HH alone_ nor _matching the marginal distribution of_
_ZZ alone_ guarantees a usable readout.

Table 12: Fixed-threshold HH barrier and endpoint SIGReg placement. Four-task
INTACT, seed 3072, epoch 2 fixed PushT probe; predictor MATH throughout. The
HH barrier penalizes mean standard deviation below .10.10 or leading
eigenvalue share above .35.35.

| Encoder | Constraint | erank⁡(H)\\operatorname{erank}(H) | erank⁡(Z)\\operatorname{erank}(Z) | erank⁡(Z^)\\operatorname{erank}(\\hat{Z}) |
| --- | --- | --- | --- | --- |
| MATH | SIGReg(Z)(Z).03.03 | 21.13 | 50.18 | 49.14 |
| Flash | SIGReg(Z)(Z).03.03 | 4.65 | 7.65 | 7.74 |
| Flash | HH barrier .01.01, no ZZ constraint | 27.90 | 9.67 | 2.96 |
| Flash | HH barrier .01.01 \+ SIGReg(Z)(Z).03.03 | 2.12 | 6.14 | 3.33 |

### D.3 Numerical trigger versus representational bottleneck

The component swap identifies the first perturbation in visual-encoder
Flash-SDPA backward. Shared four-task optimization, BF16, and a relatively
large learning rate can amplify this small difference into distinct
non-convex training trajectories. Predictor Flash alone remains bitwise
reproducible. Conversely, enabling deterministic algorithms while retaining
Flash still yields a low-rank phase in a single-seed run (mean four-task
epoch 1 rank 7.367.36, versus 25.4225.42 with MATH). Short-run divergence and
long-run rank loss together connect a numerical trigger to the loss of
sample variation in the representation.

Once the encoder has erased distinctions between samples, a deterministic
downstream map cannot restore them from identical inputs. Moreover, an
endpoint gradient reaches HH through the projector Jacobian,

|     |     |     |
| --- | --- | --- |
|  | ∇H𝒟​(Z)=JP​(H)⊤​∇Z𝒟​(Z).\\nabla\_{H}\\mathcal{D}(Z)=J\_{P}(H)^{\\top}\\nabla\_{Z}\\mathcal{D}(Z). |  |

A Demand Regularizer may therefore produce a gradient at ZZ without
sufficiently exciting or transmitting useful differences in HH. Conversely,
expanding HH alone does not ensure a useful endpoint or predictive readout.

### D.4 Operational definition of collapse and degradation

For a fixed probe U∈ℝN×dUU\\in\\mathbb{R}^{N\\times d\_{U}}, define the centered sample
covariance ΣU=U¯⊤​U¯/(N−1)\\Sigma\_{U}=\\bar{U}^{\\top}\\bar{U}/(N-1). An exactly constant
representation has rank⁡(ΣU)=0\\operatorname{rank}(\\Sigma\_{U})=0. Training more often
produces a concentrated spectrum, nearly vanishing scale, or deteriorated
predictive readout, rather than exact rank zero. We therefore report
effective rank, mean inter-sample cosine, scale, and prediction error.
For the earlier exploratory layer-wise audit, we flagged the 13 runs whose
effective rank fell below half of the healthy same-epoch reference. This
screening is separate from the four-way training outcome used throughout the
paper: at the end of training (Ep. 2), a training seed is _collapsed_ if
fH<0.05f\_{H}<0.05, _degraded_ if 0.05≤fH<0.50.05\\leq f\_{H}<0.5, _over-regularized_ if
fH≥0.5f\_{H}\\geq 0.5 but official SR falls below 30%30\\% at Ep. 1 or Ep. 2, and
_normal_ otherwise (Section [4](https://arxiv.org/html/2611.21596v2#S4 "4 Experiments ‣ SADL: On the Demand-Supply Geometryof Representation Collapse"); per-seed values in
Table [14](https://arxiv.org/html/2611.21596v2#A4.T14 "Table 14 ‣ D.5 Matching demand capacity to supply capacity ‣ Appendix D Collapse Phenomenology and Path Diagnosis ‣ SADL: On the Demand-Supply Geometryof Representation Collapse")).

On the fixed probe, let the smaller normalized effective rank of HH and ZZ be

|     |     |     |
| --- | --- | --- |
|  | erank¯min=min⁡{erank⁡(H)min⁡(N−1,dH),erank⁡(Z)min⁡(N−1,dZ)}.\\overline{\\operatorname{erank}}\_{\\min}=\\min\\!\\left\\{\\frac{\\operatorname{erank}(H)}{\\min(N-1,d\_{H})},\\frac{\\operatorname{erank}(Z)}{\\min(N-1,d\_{Z})}\\right\\}. |  |

This is an external diagnostic, distinct from the training-time supply kk.
In the formal paired ten-seed audit, each candidate is compared with a
same-seed, same-epoch MATH reference. We bootstrap trajectories 10,000
times and record a _paired rank-drop event_ only when the
upper endpoint of the one-sided 95% confidence interval of
log⁡(erank¯mincand/erank¯minref)\\log(\\overline{\\operatorname{erank}}\_{\\min}^{\\rm cand}/\\overline{\\operatorname{erank}}\_{\\min}^{\\rm ref}) is below zero.
The event does not require exact rank zero or a loss of task success.

### D.5 Matching demand capacity to supply capacity

The central remedy is not to force latents onto a fixed manifold,
but to ensure that excitation in HH and transmission from HH to ZZ
can meet the demand capacity of the endpoint. The Demand Regularizer
𝒟⁡(Z)\\mathcal{D}(Z) enters the demand capacity qq. HH must both preserve sample
differences (kexck\_{\\mathrm{exc}}) and transmit them to ZZ
(ktrk\_{\\mathrm{tr}}), giving the supply capacity k=min⁡(kexc,ktr)k=\\min(k\_{\\mathrm{exc}},k\_{\\mathrm{tr}}).
If q>kq>k, the request remains unsupported; if k≥qk\\geq q, an auxiliary Supply Regularizer
should not continue forcing HH to expand. Excess supply is not itself
noise: task readout determines which directions are relevant.

SADL implements this principle with a 𝒮\\mathcal{S} active only at a deficit,

|     |     |     |
| --- | --- | --- |
|  | 𝒮=\[log⁡(q+ϵ)−log⁡(k+ϵ)\]+2.\\mathcal{S}=\\bigl\[\\log(q+\\epsilon)-\\log(k+\\epsilon)\\bigr\]\_{+}^{2}. |  |

Unlike 𝒟\\mathcal{D}-only training, it acts on HH; unlike
a fixed HH-expansion term, it switches off when supply suffices. In an
independent paired ten-seed four-task LeWM audit, Flash+SIGReg has 5/105/10
paired rank-drop events, versus 0/100/10 after adding SADL.
erank¯min\\overline{\\operatorname{erank}}\_{\\min} rises from .032.032 to .373.373, prediction loss falls from
1.85861.8586 to .0173.0173, and official Pure-CEM macro success rises from
31.92%31.92\\% to 64.97%64.97\\%.

Table 13: Paired ten-training-seed epoch 1 four-task LeWM audit. A paired
rank-drop event is defined relative to the same-seed MATH reference by the fixed-probe
bootstrap criterion above; it is not an exact rank-zero event. Success is
official Pure-CEM macro SR (%).

| Training condition | Paired rank-drop events | erank¯min\\overline{\\operatorname{erank}}\_{\\min} | Prediction loss | Official SR |
| --- | --- | --- | --- | --- |
| MATH + SIGReg (reference) | – | .031.031 | .7767.7767 | 32.0232.02 |
| Flash, no Demand Regularizer | 10/1010/10 | .005.005 | 27.089627.0896 | 24.1124.11 |
| Flash + SIGReg | 5/105/10 | .032.032 | 1.85861.8586 | 31.9231.92 |
| Flash + SIGReg + exc-only SADL | 0/100/10 | .370.370 | .0174.0174 | 66.6766.67 |
| Flash + SIGReg + SADL | 0/100/10 | .373.373 | .0173.0173 | 64.9764.97 |

Table 14: Per-seed Ep. 2 fHf\_{H} values for the collapse diagnostic cohorts.
Seeds are listed in the order 0,1,123,21,3072,3407,42,7,77,88880,1,123,21,3072,3407,42,7,77,8888 for
LeWM and 0,3072,420,3072,42 for INTACT. The N/O/D/C count uses the Ep. 2
four-way definition. For LeWM, the archived ten-seed audit stores cohort
SR aggregates; for INTACT, the paired Ep. 1/Ep. 2 SR values are listed
by training seed below, in the seed order stated above.

| Setting | Ep. 1/Ep. 2 SR | Ep. 2 fHf\_{H} by seed | N/O/D/C |
| --- | --- | --- | --- |
| LeWM, MATH, 𝒟\\mathcal{D}-only | 32.02/48.85 (cohort) | .168, .157, .0933, .168, .220, .177, .126, .219, .0949, .118 | 0/0/10/00/0/10/0 |
| LeWM, Flash, no 𝒟\\mathcal{D} | 24.11/23.03 (cohort) | ×10−72.29\\!\\times\\!10^{-7}, ×10−84.76\\!\\times\\!10^{-8}, ×10−71.39\\!\\times\\!10^{-7}, .00138, ×10−86.42\\!\\times\\!10^{-8}, ×10−71.33\\!\\times\\!10^{-7}, ×10−87.22\\!\\times\\!10^{-8}, ×10−71.30\\!\\times\\!10^{-7}, ×10−87.85\\!\\times\\!10^{-8}, ×10−53.91\\!\\times\\!10^{-5} | 0/0/0/100/0/0/10 |
| LeWM, Flash, 𝒟\\mathcal{D}-only | 31.92/39.96 (cohort) | .000239, .149, ×10−57.98\\!\\times\\!10^{-5}, .000395, .0177, .139, .0283, .287, .0984, .0928 | 0/0/5/50/0/5/5 |
| LeWM, Flash, +SADL | 64.97/69.20 (cohort) | .990, .990, .989, .990, .990, .986, .989, .990, .989, .989 | 10/0/0/010/0/0/0 |
| INTACT, MATH, 𝒟\\mathcal{D}-only | 49.50/76.92; 39.17/67.17; 32.75/65.83 | .074, .0767, .114 | 0/0/3/00/0/3/0 |
| INTACT, Flash, 𝒟\\mathcal{D}-only | 43.42/92.33; 48.50/79.00; 45.33/27.00 | .0532, .0714, .00193 | 0/0/2/10/0/2/1 |
| INTACT, MATH, +SADL | 94.75/96.83; 94.58/95.75; 95.33/96.42 | .988, .985, .986 | 3/0/0/03/0/0/0 |
| INTACT, Flash, +SADL | 95.58/96.33; 95.42/96.17; 95.25/96.42 | .987, .984, .986 | 3/0/0/03/0/0/0 |

Table 15: Timing of the drop below 50%50\\% (or 25%25\\%) of its own peak in the deep encoder layers relative to ZZ, in the ten-seed LeWM audit with SIGReg (40 run–task pairs per condition, one log every 569 steps). The measured quantity is the normalized effective rank of each layer on the fixed probe. A layer has dropped at the first log where it falls below the threshold. Columns give the run–task pairs in which ZZ dropped, the encoder timing relative to ZZ in those pairs, and the pairs in which the encoder dropped while ZZ never did (encoder only).

| Condition | Threshold | ZZ dropped | Encoder earlier / same / later / from start | Encoder only |
| --- | --- | --- | --- | --- |
| SIGReg (𝒟\\mathcal{D}-only), Flash | 50%50\\% | 16 | 5 / 7 / 0 / 4 | 5 |
| SIGReg (𝒟\\mathcal{D}-only), Flash | 25%25\\% | 4 | 0 / 3 / 0 / 1 | 9 |
| SIGReg with MATH; exc-only; SADL | both | 0 | – | 0 |

For C1, the nominal effective ranks of H/ZH/Z are 69.4/65.369.4/65.3 when
computed from a covariance at the numerical floor. Since fH<10−6f\_{H}<10^{-6},
these values reflect numerical noise rather than sample diversity.

exc-only also reaches 0/100/10 in this training regime; interventions in which
transmission limits supply are given in Section [F.3](https://arxiv.org/html/2611.21596v2#A6.SS3 "F.3 Independent roles of the two supply capacities ‣ Appendix F Structural Ablations and Mechanism Diagnostics ‣ SADL: On the Demand-Supply Geometryof Representation Collapse").
The paired audit shows that SADL reduces paired rank-drop events under
Flash from 5/105/10 to 0/100/10, retaining the faster and lower-memory fused
attention implementation rather than reverting to MATH
( [FlashAttention](https://arxiv.org/abs/2205.14135 "")).
The Supply Regularizer adds no model parameters;
implementation runtime and memory are reported in Table [51](https://arxiv.org/html/2611.21596v2#A10.T51 "Table 51 ‣ J.1 Training Runtime and Memory ‣ Appendix J Computational Cost and Inference Workload ‣ SADL: On the Demand-Supply Geometryof Representation Collapse").
SADL also accelerates representation formation and improves epoch 1
erank¯min\\overline{\\operatorname{erank}}\_{\\min}, predictive quality, and control success.

### D.6 SADL Repairs Near-Collapsed Checkpoints

We next ask whether SADL can repair a representation that has already lost its
sample variation, rather than only prevent this loss from the beginning of training. Starting from fixed
near-collapsed checkpoints, we resume training with either the original
Demand Regularizer or the same objective augmented by SADL. Each reported
control value averages four tasks and evaluation seeds {0,1,42}\\{0,1,42\\}, with
100 episodes per task–seed cell. LeWM uses official Pure-CEM (300×30300\\times 30,
TH=RH=5T\_{H}=R\_{H}=5), whereas INTACT uses official Direct control (TH=RH=5T\_{H}=R\_{H}=5). Within
each row, the checkpoint, continuation protocol, training host, and evaluation
seeds are matched; rows from different training hosts are not pooled.

Table 16: Post-collapse rescue and Supply Regularizer-strength sensitivity. Panel (a)
describes the two seed-42 source checkpoints before continuation using
task-averaged fixed probes; rH,rZr\_{H},r\_{Z} are effective ranks, cH,cZc\_{H},c\_{Z} are mean
off-diagonal cosines, and ℒpred\\mathcal{L}\_{\\rm pred} is latent prediction loss.
Both states retain nonzero numerical rank and are therefore termed
_near-collapsed_, not exact rank-zero. Panel (b) reports matched officialmacro success rates. Native denotes λS=.01\\lambda\_{S}=.01. Exploratory doses are
reported to expose non-monotone rescue rather than to select a best result. The Pro6000D and H200 labels identify the training hosts for the corresponding continuation rows.

(a) Pre-rescue checkpoint diagnostics

FamilySeed / staterHr\_{H}cHc\_{H}rZr\_{Z}cZc\_{Z}ℒpred\\mathcal{L}\_{\\rm pred}DiagnosisLeWM42 / C2 Ep. 215.01.97233.65.128.346low-rank, highly aligned HHINTACT42 / Ep. 118.14.94523.62.5991.126low-rank HH and poor readout

(b) Matched continuation and dose response

FamilyTrain seed / startContinuation groupλS\\lambda\_{S}Control SRSADL SRΔ\\Delta (pp)OutcomeLeWM21 / Ep. 2→\\toEp. 4matched native.0125.25046.917+21.667clear rescueLeWM7 / Ep. 2→\\toEp. 4matched native.0161.00072.167+11.167clear rescueLeWM3072 / Ep. 3→\\toEp. 5matched native.0121.50023.083+1.583small positiveLeWM42 / Ep. 2→\\toEp. 4matched native.0124.16722.500-1.667not rescuedLeWM42 / Ep. 2→\\toEp. 4same source.0324.16728.333+4.167rescuedLeWM42 / Ep. 2→\\toEp. 4post-hoc dose.0524.16723.167-1.000not rescuedLeWM42 / Ep. 2→\\toEp. 4post-hoc dose.0724.16725.667+1.500marginalLeWM42 / Ep. 2→\\toEp. 4same source.1024.16729.083+4.917rescuedLeWM42 / Ep. 2→\\toEp. 4same source.1524.16721.917-2.250not rescuedLeWM42 / Ep. 2→\\toEp. 4same source.2024.16724.167+0.000neutralLeWM42 / Ep. 2→\\toEp. 4hardware replicate.3024.16722.250-1.917not rescuedLeWM42 / Ep. 2→\\toEp. 4hardware replicate1.0024.16720.250-3.917not rescuedINTACT0 / Ep. 1→\\toEp. 2matched native.0128.91726.500-2.417not rescuedINTACT3072 / Ep. 1→\\toEp. 2matched native.0124.41753.917+29.500clear rescueINTACT42 / Ep. 1→\\toEp. 2Pro6000D native.0118.91768.333+49.417clear rescueINTACT42 / Ep. 1→\\toEp. 2Pro6000D matched.0318.91739.500+20.583weakenedINTACT42 / Ep. 1→\\toEp. 2Pro6000D matched.1018.91729.750+10.833weakenedINTACT42 / Ep. 1→\\toEp. 2Pro6000D matched.1518.91727.000+8.083weakenedINTACT42 / Ep. 1→\\toEp. 2Pro6000D matched.2018.91727.667+8.750weakenedINTACT42 / Ep. 1→\\toEp. 2H200 replicate.0123.08369.083+46.000clear rescueINTACT42 / Ep. 1→\\toEp. 2H200 replicate.0323.08355.833+32.750weakenedINTACT42 / Ep. 1→\\toEp. 2H200 replicate.1023.08328.917+5.834weakenedINTACT42 / Ep. 1→\\toEp. 2H200 replicate.1523.08374.583+51.500reboundINTACT42 / Ep. 1→\\toEp. 2H200 replicate.2023.08327.583+4.500weakened

The native Supply Regularizer rescues three of four LeWM checkpoints only weakly or
strongly, but fails on seed 42. For that same LeWM state, moderate increases
to .03.03 or .10.10 make the macro improvement positive, whereas larger or
intermediate doses can again fail. INTACT is similarly checkpoint-dependent:
seed 0 is not robustly rescued, while seeds 3072 and 42 improve substantially.
For seed 42, the Pro6000D matched group is strongest at the native weight and
every larger tested dose weakens recovery. The H200 replication confirms a
non-monotone response—.15.15 rebounds above native, while .10.10 and .20.20
largely erase the gain—so absolute scores are not combined across hosts.

SADL therefore has genuine post-collapse repair capability, but
recovery depends on the checkpoint state and Supply Regularizer strength; increasing
λS\\lambda\_{S} is not monotonically beneficial. This is more informative than
a binary “can rescue” claim: a deficit-triggered correction can reopen a
damaged representation, yet the intervention must remain commensurate
with the attainable supply capacity.

## Appendix E Additional Control Results

We separate official from CLEAR-LeWM v0.8 so that success rates are compared only within the same evaluation protocol. The tables report single-task and jointly trained four-task results for LeWM and INTACT under SIGReg, VISReg, and QQWorld. Each task value is the mean ±\\pm sample SD across three training seeds after averaging the complete three-evaluation-seed triplet; the macro is first averaged over the four tasks within each training seed and then summarized across training seeds. Epoch 1 and epoch 5 are equal-budget comparisons, while 𝒟\\mathcal{D}-only epoch 10 is a longer-budget reference. The additional tables here retain the original backend protocol: 𝒟\\mathcal{D}-only uses a MATH encoder, +SADL uses a Flash encoder, and both use MATH predictors. The joint epoch 1 Flash-matched comparison appears in Table [4](https://arxiv.org/html/2611.21596v2#S4.T4 "Table 4 ‣ Adaptive demand. ‣ 4.3 Internal ablations ‣ 4 Experiments ‣ SADL: On the Demand-Supply Geometryof Representation Collapse").

### E.1 Joint four-task control and fixed probes

Joint four-task training tests one shared encoder and projector across all tasks. Table [17](https://arxiv.org/html/2611.21596v2#A5.T17 "Table 17 ‣ E.1 Joint four-task control and fixed probes ‣ Appendix E Additional Control Results ‣ SADL: On the Demand-Supply Geometryof Representation Collapse") pairs six low-diversity Flash epoch 1 runs with same-seed +SADL runs, and Table [4](https://arxiv.org/html/2611.21596v2#S4.T4 "Table 4 ‣ Adaptive demand. ‣ 4.3 Internal ablations ‣ 4 Experiments ‣ SADL: On the Demand-Supply Geometryof Representation Collapse") reports the three-seed comparison. Across the six Flash-matched model–Demand Regularizer pairs in Table [4](https://arxiv.org/html/2611.21596v2#S4.T4 "Table 4 ‣ Adaptive demand. ‣ 4.3 Internal ablations ‣ 4 Experiments ‣ SADL: On the Demand-Supply Geometryof Representation Collapse"), SADL raises epoch 1 official SR by 23.923.9–67.467.4 percentage points: LeWM reaches 63.063.0–71.6%71.6\\% and INTACT 95.495.4–95.6%95.6\\%. Effective rank at H/ZH/Z rises 3.43.4–6.46.4/1.61.6–5.55.5 times, mean sample cosine falls 5757–7171/4141–9393 times, and prediction loss falls 2020–303303 times. Both single-task and joint four-task training yield more useful control policies and more discriminative representations after only one epoch. Per-task results are in Appendix [E](https://arxiv.org/html/2611.21596v2#A5 "Appendix E Additional Control Results ‣ SADL: On the Demand-Supply Geometryof Representation Collapse").

Table 17: Six matched single-seed low-diversity Flash examples of joint four-task training at epoch 1, with same-seed +SADL runs. SR\\mathrm{SR}/SRSADL\\mathrm{SR}\_{\\rm SADL} are without/with SADL; arrows show the corresponding probe changes. The three-seed comparison is in Table [4](https://arxiv.org/html/2611.21596v2#S4.T4 "Table 4 ‣ Adaptive demand. ‣ 4.3 Internal ablations ‣ 4 Experiments ‣ SADL: On the Demand-Supply Geometryof Representation Collapse").

| Model | 𝒟\\mathcal{D} | SR\\mathrm{SR} | SRSADL\\mathrm{SR}\_{\\rm SADL} | erankH\\mathrm{erank}\_{H} | cosH\\mathrm{cos}\_{H} | erankZ\\mathrm{erank}\_{Z} | cosZ\\mathrm{cos}\_{Z} | LpredL\_{\\rm pred} |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LeWM | SIGReg s42 | 31.331.3 | 61.8\\mathbf{61.8} | 17.417.4→{}\\to{} | 54.0\\mathbf{54.0} | .926.926→{}\\to{} | .012\\mathbf{.012} | 23.523.5→{}\\to{} | 50.4\\mathbf{50.4} | .601.601→{}\\to{} | .007\\mathbf{.007} | .912.912→{}\\to{} | .017\\mathbf{.017} |
|  | SIGReg s3072 | 46.746.7 | 62.9\\mathbf{62.9} | 12.312.3→{}\\to{} | 53.8\\mathbf{53.8} | .960.960→{}\\to{} | .014\\mathbf{.014} | 24.924.9→{}\\to{} | 51.1\\mathbf{51.1} | .103.103→{}\\to{} | .008\\mathbf{.008} | .301.301→{}\\to{} | .018\\mathbf{.018} |
|  | QQWorld s3072 | 23.923.9 | 64.0\\mathbf{64.0} | 14.114.1→{}\\to{} | 55.2\\mathbf{55.2} | .992.992→{}\\to{} | .014\\mathbf{.014} | 13.013.0→{}\\to{} | 53.5\\mathbf{53.5} | .864.864→{}\\to{} | .009\\mathbf{.009} | 3.7523.752→{}\\to{} | .018\\mathbf{.018} |
| INTACT | SIGReg s0 | 26.926.9 | 95.8\\mathbf{95.8} | 5.45.4→{}\\to{} | 53.5\\mathbf{53.5} | .995.995→{}\\to{} | .013\\mathbf{.013} | 9.49.4→{}\\to{} | 53.3\\mathbf{53.3} | .795.795→{}\\to{} | .007\\mathbf{.007} | 4.4304.430→{}\\to{} | .017\\mathbf{.017} |
|  | SIGReg s3072 | 22.522.5 | 95.6\\mathbf{95.6} | 8.18.1→{}\\to{} | 52.8\\mathbf{52.8} | .991.991→{}\\to{} | .015\\mathbf{.015} | 7.27.2→{}\\to{} | 53.4\\mathbf{53.4} | .885.885→{}\\to{} | .009\\mathbf{.009} | 10.04110.041→{}\\to{} | .018\\mathbf{.018} |
|  | QQWorld s3072 | 24.224.2 | 96.0\\mathbf{96.0} | 4.64.6→{}\\to{} | 53.7\\mathbf{53.7} | 1.0001.000→{}\\to{} | .015\\mathbf{.015} | 7.97.9→{}\\to{} | 54.9\\mathbf{54.9} | .833.833→{}\\to{} | .009\\mathbf{.009} | 4.4954.495→{}\\to{} | .019\\mathbf{.019} |

### E.2 Official

Table 18: Single-task LeWM official success (%). All rows are evaluated after one epoch. LeWM uses Pure-CEM with TH=RH=5T\_{H}=R\_{H}=5. 𝒟\\mathcal{D}-only uses a MATH encoder; +SADL uses a Flash encoder; both predictors use MATH. Values are mean ±\\pm sample SD over three training seeds.

| 𝒟\\mathcal{D} | Method | Epoch | PushT | Cube | Reacher | TwoRoom | Macro |
| --- | --- | --- | --- | --- | --- | --- | --- |
| SIGReg | 𝒟\\mathcal{D}-only | Ep. 1 | 67.00±13.0267.00\\pm 13.02 | 61.78±1.6461.78\\pm 1.64 | 26.44±12.7026.44\\pm 12.70 | 25.78±8.1525.78\\pm 8.15 | 45.25±6.5045.25\\pm 6.50 |
| SIGReg | +SADL | Ep. 1 | 65.22±3.8665.22\\pm 3.86 | 58.89±1.8458.89\\pm 1.84 | 79.44±1.7179.44\\pm 1.71 | 85.22±4.8285.22\\pm 4.82 | 72.19±0.97\\bm{72.19\\pm 0.97} |
| VISReg | 𝒟\\mathcal{D}-only | Ep. 1 | 74.11±4.6274.11\\pm 4.62 | 63.22±6.4563.22\\pm 6.45 | 32.56±2.7132.56\\pm 2.71 | 52.78±23.4052.78\\pm 23.40 | 55.67±5.4655.67\\pm 5.46 |
| VISReg | +SADL | Ep. 1 | 76.22±2.1776.22\\pm 2.17 | 58.22±0.5158.22\\pm 0.51 | 80.89±2.0480.89\\pm 2.04 | 89.89±2.5589.89\\pm 2.55 | 76.31±1.23\\bm{76.31\\pm 1.23} |
| QQWorld | 𝒟\\mathcal{D}-only | Ep. 1 | 72.22±5.3272.22\\pm 5.32 | 64.56±4.8664.56\\pm 4.86 | 34.33±16.5034.33\\pm 16.50 | 33.67±5.3633.67\\pm 5.36 | 51.19±6.9851.19\\pm 6.98 |
| QQWorld | +SADL | Ep. 1 | 71.78±2.1771.78\\pm 2.17 | 61.00±4.6361.00\\pm 4.63 | 81.44±1.1781.44\\pm 1.17 | 86.89±1.2686.89\\pm 1.26 | 75.28±1.73\\bm{75.28\\pm 1.73} |

Table 19: Single-task INTACT official success (%). All rows are evaluated after one epoch. INTACT uses search-free Direct control. 𝒟\\mathcal{D}-only uses a MATH encoder; +SADL uses a Flash encoder; both predictors use MATH. Values are mean ±\\pm sample SD over three training seeds.

| 𝒟\\mathcal{D} | Method | Epoch | PushT | Cube | Reacher | TwoRoom | Macro |
| --- | --- | --- | --- | --- | --- | --- | --- |
| SIGReg | 𝒟\\mathcal{D}-only | Ep. 1 | 80.89±4.3580.89\\pm 4.35 | 97.67±2.0397.67\\pm 2.03 | 28.78±22.5228.78\\pm 22.52 | 27.22±8.9827.22\\pm 8.98 | 58.64±8.1458.64\\pm 8.14 |
| SIGReg | +SADL | Ep. 1 | 85.67±1.4585.67\\pm 1.45 | 100.00±0.00100.00\\pm 0.00 | 96.89±2.1496.89\\pm 2.14 | 98.78±1.0798.78\\pm 1.07 | 95.33±0.44\\bm{95.33\\pm 0.44} |
| VISReg | 𝒟\\mathcal{D}-only | Ep. 1 | 84.22±2.5084.22\\pm 2.50 | 97.67±1.1597.67\\pm 1.15 | 51.89±40.5051.89\\pm 40.50 | 54.11±14.9954.11\\pm 14.99 | 71.97±12.7971.97\\pm 12.79 |
| VISReg | +SADL | Ep. 1 | 86.89±0.1986.89\\pm 0.19 | 100.00±0.00100.00\\pm 0.00 | 97.00±0.5897.00\\pm 0.58 | 99.11±0.1999.11\\pm 0.19 | 95.75±0.08\\bm{95.75\\pm 0.08} |
| QQWorld | 𝒟\\mathcal{D}-only | Ep. 1 | 82.67±1.2082.67\\pm 1.20 | 97.22±3.1097.22\\pm 3.10 | 37.33±30.5537.33\\pm 30.55 | 29.00±6.1729.00\\pm 6.17 | 61.56±8.6161.56\\pm 8.61 |
| QQWorld | +SADL | Ep. 1 | 87.11±1.3987.11\\pm 1.39 | 100.00±0.00100.00\\pm 0.00 | 95.22±1.5895.22\\pm 1.58 | 99.56±0.1999.56\\pm 0.19 | 95.47±0.21\\bm{95.47\\pm 0.21} |

Table 20: Joint four-task LeWM official success (%). Epoch 1 and epoch 5 compare equal training budgets; 𝒟\\mathcal{D}-only epoch 10 is a longer-budget reference. LeWM uses Pure-CEM with TH=RH=5T\_{H}=R\_{H}=5. 𝒟\\mathcal{D}-only uses a MATH encoder; +SADL uses a Flash encoder; both predictors use MATH. Values are mean ±\\pm sample SD over three training seeds.

| 𝒟\\mathcal{D} | Method | Epoch | PushT | Cube | Reacher | TwoRoom | Macro |
| --- | --- | --- | --- | --- | --- | --- | --- |
| SIGReg | 𝒟\\mathcal{D}-only | Ep. 1 | 13.00±1.8613.00\\pm 1.86 | 53.11±2.2253.11\\pm 2.22 | 26.22±4.1126.22\\pm 4.11 | 35.67±7.4235.67\\pm 7.42 | 32.00±2.5232.00\\pm 2.52 |
| SIGReg | +SADL | Ep. 1 | 28.78±5.3228.78\\pm 5.32 | 70.22±3.0270.22\\pm 3.02 | 79.89±0.7779.89\\pm 0.77 | 73.00±1.4573.00\\pm 1.45 | 62.97±1.25\\bm{62.97\\pm 1.25} |
| SIGReg | 𝒟\\mathcal{D}-only | Ep. 5 | 75.67±3.7175.67\\pm 3.71 | 67.89±2.2267.89\\pm 2.22 | 82.00±1.5382.00\\pm 1.53 | 35.11±14.4235.11\\pm 14.42 | 65.17±2.2165.17\\pm 2.21 |
| SIGReg | +SADL | Ep. 5 | 67.00±1.7667.00\\pm 1.76 | 67.56±2.5067.56\\pm 2.50 | 83.33±1.6783.33\\pm 1.67 | 64.67±1.7664.67\\pm 1.76 | 70.64±0.77\\bm{70.64\\pm 0.77} |
| SIGReg | 𝒟\\mathcal{D}-only | Ep. 10 | 78.78±3.0278.78\\pm 3.02 | 67.44±1.9567.44\\pm 1.95 | 83.11±1.7183.11\\pm 1.71 | 44.78±8.1944.78\\pm 8.19 | 68.53±0.7568.53\\pm 0.75 |
| VISReg | 𝒟\\mathcal{D}-only | Ep. 1 | 53.00±4.8453.00\\pm 4.84 | 53.67±0.3353.67\\pm 0.33 | 31.56±8.6931.56\\pm 8.69 | 55.44±12.6255.44\\pm 12.62 | 48.42±3.7648.42\\pm 3.76 |
| VISReg | +SADL | Ep. 1 | 53.56±11.6453.56\\pm 11.64 | 66.44±2.4166.44\\pm 2.41 | 78.44±0.8478.44\\pm 0.84 | 88.11±1.0788.11\\pm 1.07 | 71.64±2.96\\bm{71.64\\pm 2.96} |
| VISReg | 𝒟\\mathcal{D}-only | Ep. 5 | 83.78±1.3983.78\\pm 1.39 | 60.00±1.2060.00\\pm 1.20 | 83.56±3.1083.56\\pm 3.10 | 61.44±7.2061.44\\pm 7.20 | 72.19±1.8972.19\\pm 1.89 |
| VISReg | +SADL | Ep. 5 | 81.44±2.0181.44\\pm 2.01 | 66.11±2.5566.11\\pm 2.55 | 84.56±2.2784.56\\pm 2.27 | 82.22±1.6482.22\\pm 1.64 | 78.58±0.98\\bm{78.58\\pm 0.98} |
| VISReg | 𝒟\\mathcal{D}-only | Ep. 10 | 86.33±2.0886.33\\pm 2.08 | 58.78±1.2658.78\\pm 1.26 | 85.89±0.5185.89\\pm 0.51 | 65.00±4.3365.00\\pm 4.33 | 74.00±1.0874.00\\pm 1.08 |
| QQWorld | 𝒟\\mathcal{D}-only | Ep. 1 | 16.67±5.1316.67\\pm 5.13 | 55.33±4.1055.33\\pm 4.10 | 28.44±3.7928.44\\pm 3.79 | 41.78±5.8541.78\\pm 5.85 | 35.56±3.9735.56\\pm 3.97 |
| QQWorld | +SADL | Ep. 1 | 45.67±11.1545.67\\pm 11.15 | 67.44±2.8767.44\\pm 2.87 | 78.00±3.5378.00\\pm 3.53 | 82.56±0.6982.56\\pm 0.69 | 68.42±4.19\\bm{68.42\\pm 4.19} |
| QQWorld | 𝒟\\mathcal{D}-only | Ep. 5 | 80.89±3.8680.89\\pm 3.86 | 67.11±4.5067.11\\pm 4.50 | 85.00±3.5385.00\\pm 3.53 | 52.22±12.2952.22\\pm 12.29 | 71.31±4.1871.31\\pm 4.18 |
| QQWorld | +SADL | Ep. 5 | 76.89±2.4676.89\\pm 2.46 | 68.00±0.3368.00\\pm 0.33 | 83.67±0.8883.67\\pm 0.88 | 71.89±2.3671.89\\pm 2.36 | 75.11±1.34\\bm{75.11\\pm 1.34} |
| QQWorld | 𝒟\\mathcal{D}-only | Ep. 10 | 86.11±1.1786.11\\pm 1.17 | 65.78±2.5065.78\\pm 2.50 | 82.78±1.0782.78\\pm 1.07 | 56.00±4.5156.00\\pm 4.51 | 72.67±0.6572.67\\pm 0.65 |

Table 21: Joint four-task INTACT official success (%). Epoch 1 and epoch 5 compare equal training budgets; 𝒟\\mathcal{D}-only epoch 10 is a longer-budget reference. INTACT uses search-free Direct control. 𝒟\\mathcal{D}-only uses a MATH encoder; +SADL uses a Flash encoder; both predictors use MATH. Values are mean ±\\pm sample SD over three training seeds.

| 𝒟\\mathcal{D} | Method | Epoch | PushT | Cube | Reacher | TwoRoom | Macro |
| --- | --- | --- | --- | --- | --- | --- | --- |
| SIGReg | 𝒟\\mathcal{D}-only | Ep. 1 | 37.67±9.2937.67\\pm 9.29 | 71.67±6.5171.67\\pm 6.51 | 13.89±4.4813.89\\pm 4.48 | 55.00±8.9955.00\\pm 8.99 | 44.56±2.8044.56\\pm 2.80 |
| SIGReg | +SADL | Ep. 1 | 85.22±0.7785.22\\pm 0.77 | 100.00±0.00100.00\\pm 0.00 | 97.11±0.3897.11\\pm 0.38 | 100.00±0.00100.00\\pm 0.00 | 95.58±0.17\\bm{95.58\\pm 0.17} |
| SIGReg | 𝒟\\mathcal{D}-only | Ep. 5 | 85.78±3.8385.78\\pm 3.83 | 99.89±0.1999.89\\pm 0.19 | 95.33±0.5895.33\\pm 0.58 | 66.00±16.2966.00\\pm 16.29 | 86.75±3.2086.75\\pm 3.20 |
| SIGReg | +SADL | Ep. 5 | 90.78±1.6890.78\\pm 1.68 | 100.00±0.00100.00\\pm 0.00 | 98.22±0.5198.22\\pm 0.51 | 99.78±0.1999.78\\pm 0.19 | 97.19±0.51\\bm{97.19\\pm 0.51} |
| SIGReg | 𝒟\\mathcal{D}-only | Ep. 10 | 89.44±3.7989.44\\pm 3.79 | 100.00±0.00100.00\\pm 0.00 | 96.00±0.5896.00\\pm 0.58 | 80.89±11.1980.89\\pm 11.19 | 91.58±2.0191.58\\pm 2.01 |
| VISReg | 𝒟\\mathcal{D}-only | Ep. 1 | 54.67±3.2854.67\\pm 3.28 | 81.33±9.8581.33\\pm 9.85 | 34.78±11.6534.78\\pm 11.65 | 64.11±6.3564.11\\pm 6.35 | 58.72±4.7958.72\\pm 4.79 |
| VISReg | +SADL | Ep. 1 | 83.78±2.0483.78\\pm 2.04 | 100.00±0.00100.00\\pm 0.00 | 97.78±1.1797.78\\pm 1.17 | 100.00±0.00100.00\\pm 0.00 | 95.39±0.65\\bm{95.39\\pm 0.65} |
| VISReg | 𝒟\\mathcal{D}-only | Ep. 5 | 89.67±1.7689.67\\pm 1.76 | 99.33±0.3399.33\\pm 0.33 | 97.67±0.8897.67\\pm 0.88 | 76.44±1.9576.44\\pm 1.95 | 90.78±0.3890.78\\pm 0.38 |
| VISReg | +SADL | Ep. 5 | 90.89±1.5090.89\\pm 1.50 | 100.00±0.00100.00\\pm 0.00 | 99.33±0.3399.33\\pm 0.33 | 99.89±0.1999.89\\pm 0.19 | 97.53±0.25\\bm{97.53\\pm 0.25} |
| VISReg | 𝒟\\mathcal{D}-only | Ep. 10 | 91.00±0.5891.00\\pm 0.58 | 100.00±0.00100.00\\pm 0.00 | 97.11±0.1997.11\\pm 0.19 | 88.56±5.9888.56\\pm 5.98 | 94.17±1.4594.17\\pm 1.45 |
| QQWorld | 𝒟\\mathcal{D}-only | Ep. 1 | 36.89±11.6536.89\\pm 11.65 | 74.22±2.5074.22\\pm 2.50 | 21.00±6.7721.00\\pm 6.77 | 50.78±9.5050.78\\pm 9.50 | 45.72±4.3345.72\\pm 4.33 |
| QQWorld | +SADL | Ep. 1 | 86.00±0.8886.00\\pm 0.88 | 100.00±0.00100.00\\pm 0.00 | 96.56±0.5196.56\\pm 0.51 | 100.00±0.00100.00\\pm 0.00 | 95.64±0.32\\bm{95.64\\pm 0.32} |
| QQWorld | 𝒟\\mathcal{D}-only | Ep. 5 | 89.11±1.6889.11\\pm 1.68 | 99.89±0.1999.89\\pm 0.19 | 97.44±0.8497.44\\pm 0.84 | 82.56±14.2082.56\\pm 14.20 | 92.25±3.2092.25\\pm 3.20 |
| QQWorld | +SADL | Ep. 5 | 91.67±0.8891.67\\pm 0.88 | 100.00±0.00100.00\\pm 0.00 | 98.56±0.1998.56\\pm 0.19 | 100.00±0.00100.00\\pm 0.00 | 97.56±0.17\\bm{97.56\\pm 0.17} |
| QQWorld | 𝒟\\mathcal{D}-only | Ep. 10 | 89.56±2.2289.56\\pm 2.22 | 100.00±0.00100.00\\pm 0.00 | 97.22±1.5497.22\\pm 1.54 | 87.11±16.2887.11\\pm 16.28 | 93.47±4.6993.47\\pm 4.69 |

### E.3 CLEAR-LeWM v0.8

#### E.3.1 Single-task Moderate and Strict

Table 22: Single-task LeWM CLEAR-LeWM v0.8 success (%) at epoch 1 under Moderate and Strict criteria. LeWM uses Pure-CEM with TH=RH=5T\_{H}=R\_{H}=5; entries are mean ±\\pm sample SD over three training seeds.

| Criterion | 𝒟\\mathcal{D} | Method | Epoch | PushT | Cube | Reacher | TwoRoom | Macro |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Moderate | SIGReg | 𝒟\\mathcal{D}-only | Ep. 1 | 70.22±15.3270.22\\pm 15.32 | 41.33±3.8441.33\\pm 3.84 | 14.56±7.9014.56\\pm 7.90 | 10.44±5.8010.44\\pm 5.80 | 34.14±6.5534.14\\pm 6.55 |
|  | SIGReg | +SADL | Ep. 1 | 67.89±4.2267.89\\pm 4.22 | 38.78±0.5138.78\\pm 0.51 | 76.89±6.3676.89\\pm 6.36 | 81.67±14.6281.67\\pm 14.62 | 66.31±2.38\\bm{66.31\\pm 2.38} |
|  | VISReg | 𝒟\\mathcal{D}-only | Ep. 1 | 78.67±3.8478.67\\pm 3.84 | 43.33±7.2643.33\\pm 7.26 | 18.78±2.8718.78\\pm 2.87 | 45.67±32.3045.67\\pm 32.30 | 46.61±7.9446.61\\pm 7.94 |
|  | VISReg | +SADL | Ep. 1 | 77.11±4.1977.11\\pm 4.19 | 37.67±1.2037.67\\pm 1.20 | 77.78±1.5477.78\\pm 1.54 | 83.00±5.2083.00\\pm 5.20 | 68.89±0.61\\bm{68.89\\pm 0.61} |
|  | QQWorld | 𝒟\\mathcal{D}-only | Ep. 1 | 74.33±3.7674.33\\pm 3.76 | 42.33±3.9342.33\\pm 3.93 | 27.44±16.8827.44\\pm 16.88 | 18.33±13.1718.33\\pm 13.17 | 40.61±8.5940.61\\pm 8.59 |
|  | QQWorld | +SADL | Ep. 1 | 71.44±3.2471.44\\pm 3.24 | 42.33±7.2342.33\\pm 7.23 | 75.78±0.6975.78\\pm 0.69 | 79.67±3.5179.67\\pm 3.51 | 67.31±2.56\\bm{67.31\\pm 2.56} |
| Strict | SIGReg | 𝒟\\mathcal{D}-only | Ep. 1 | 50.67±12.9150.67\\pm 12.91 | 18.44±2.0118.44\\pm 2.01 | 18.00±7.8818.00\\pm 7.88 | 3.89±2.363.89\\pm 2.36 | 22.75±5.4022.75\\pm 5.40 |
|  | SIGReg | +SADL | Ep. 1 | 51.22±0.1951.22\\pm 0.19 | 19.00±0.5819.00\\pm 0.58 | 82.33±1.1582.33\\pm 1.15 | 73.11±9.9073.11\\pm 9.90 | 56.42±2.43\\bm{56.42\\pm 2.43} |
|  | VISReg | 𝒟\\mathcal{D}-only | Ep. 1 | 55.11±3.0255.11\\pm 3.02 | 22.22±5.0122.22\\pm 5.01 | 26.22±1.9026.22\\pm 1.90 | 30.56±26.3430.56\\pm 26.34 | 33.53±6.4433.53\\pm 6.44 |
|  | VISReg | +SADL | Ep. 1 | 57.78±2.7157.78\\pm 2.71 | 17.67±2.7317.67\\pm 2.73 | 80.11±2.8780.11\\pm 2.87 | 73.78±2.9173.78\\pm 2.91 | 57.33±1.01\\bm{57.33\\pm 1.01} |
|  | QQWorld | 𝒟\\mathcal{D}-only | Ep. 1 | 56.22±6.0556.22\\pm 6.05 | 19.33±6.0819.33\\pm 6.08 | 36.78±20.3536.78\\pm 20.35 | 11.22±12.2811.22\\pm 12.28 | 30.89±9.6430.89\\pm 9.64 |
|  | QQWorld | +SADL | Ep. 1 | 58.44±1.0258.44\\pm 1.02 | 22.67±4.3622.67\\pm 4.36 | 78.78±3.8978.78\\pm 3.89 | 71.22±3.6671.22\\pm 3.66 | 57.78±3.08\\bm{57.78\\pm 3.08} |

Table 23: Single-task INTACT CLEAR-LeWM v0.8 success (%) at epoch 1 under Moderate and Strict criteria with search-free Direct control; entries are mean ±\\pm sample SD over three training seeds.

| Criterion | 𝒟\\mathcal{D} | Method | Epoch | PushT | Cube | Reacher | TwoRoom | Macro |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Moderate | SIGReg | 𝒟\\mathcal{D}-only | Ep. 1 | 80.89±6.9580.89\\pm 6.95 | 95.00±5.0395.00\\pm 5.03 | 25.11±20.9725.11\\pm 20.97 | 10.78±4.6710.78\\pm 4.67 | 52.94±7.1952.94\\pm 7.19 |
|  | SIGReg | +SADL | Ep. 1 | 86.67±2.9186.67\\pm 2.91 | 100.00±0.00100.00\\pm 0.00 | 97.00±0.8897.00\\pm 0.88 | 97.22±2.3697.22\\pm 2.36 | 95.22±1.02\\bm{95.22\\pm 1.02} |
|  | VISReg | 𝒟\\mathcal{D}-only | Ep. 1 | 86.56±3.6786.56\\pm 3.67 | 96.22±2.8396.22\\pm 2.83 | 47.00±39.4047.00\\pm 39.40 | 37.00±41.0137.00\\pm 41.01 | 66.69±19.7266.69\\pm 19.72 |
|  | VISReg | +SADL | Ep. 1 | 87.56±2.0187.56\\pm 2.01 | 100.00±0.00100.00\\pm 0.00 | 97.22±1.0297.22\\pm 1.02 | 98.00±1.2098.00\\pm 1.20 | 95.69±0.97\\bm{95.69\\pm 0.97} |
|  | QQWorld | 𝒟\\mathcal{D}-only | Ep. 1 | 85.00±2.3385.00\\pm 2.33 | 96.67±4.3696.67\\pm 4.36 | 35.78±31.6235.78\\pm 31.62 | 9.11±5.329.11\\pm 5.32 | 56.64±6.1656.64\\pm 6.16 |
|  | QQWorld | +SADL | Ep. 1 | 89.00±0.5889.00\\pm 0.58 | 100.00±0.00100.00\\pm 0.00 | 97.11±1.5097.11\\pm 1.50 | 98.89±1.3598.89\\pm 1.35 | 96.25±0.55\\bm{96.25\\pm 0.55} |
| Strict | SIGReg | 𝒟\\mathcal{D}-only | Ep. 1 | 70.67±3.9370.67\\pm 3.93 | 80.78±6.3880.78\\pm 6.38 | 40.22±29.9240.22\\pm 29.92 | 3.00±1.733.00\\pm 1.73 | 48.67±7.9148.67\\pm 7.91 |
|  | SIGReg | +SADL | Ep. 1 | 76.00±2.6776.00\\pm 2.67 | 86.33±0.6786.33\\pm 0.67 | 98.67±0.8898.67\\pm 0.88 | 92.89±1.9592.89\\pm 1.95 | 88.47±0.84\\bm{88.47\\pm 0.84} |
|  | VISReg | 𝒟\\mathcal{D}-only | Ep. 1 | 73.56±0.5173.56\\pm 0.51 | 80.11±5.3280.11\\pm 5.32 | 58.67±38.2358.67\\pm 38.23 | 23.67±33.5023.67\\pm 33.50 | 59.00±16.0759.00\\pm 16.07 |
|  | VISReg | +SADL | Ep. 1 | 78.00±2.7378.00\\pm 2.73 | 86.56±0.1986.56\\pm 0.19 | 98.22±0.8498.22\\pm 0.84 | 93.33±2.8993.33\\pm 2.89 | 89.03±1.25\\bm{89.03\\pm 1.25} |
|  | QQWorld | 𝒟\\mathcal{D}-only | Ep. 1 | 74.22±1.5074.22\\pm 1.50 | 82.33±6.6682.33\\pm 6.66 | 51.78±33.0151.78\\pm 33.01 | 3.67±4.933.67\\pm 4.93 | 53.00±6.0753.00\\pm 6.07 |
|  | QQWorld | +SADL | Ep. 1 | 79.89±1.2679.89\\pm 1.26 | 86.67±1.7686.67\\pm 1.76 | 98.11±0.1998.11\\pm 0.19 | 92.44±3.9192.44\\pm 3.91 | 89.28±1.64\\bm{89.28\\pm 1.64} |

#### E.3.2 Joint Moderate

Table 24: Joint four-task LeWM Moderate success (%). Epoch 1 and epoch 5 compare equal training budgets; 𝒟\\mathcal{D}-only epoch 10 provides a longer-budget reference. LeWM uses Pure-CEM with TH=RH=5T\_{H}=R\_{H}=5. 𝒟\\mathcal{D}-only uses a MATH encoder; +SADL uses a Flash encoder; both predictors use MATH. All entries are mean ±\\pm sample SD over three training seeds.

| 𝒟\\mathcal{D} | Method | Epoch | PushT | Cube | Reacher | TwoRoom | Macro |
| --- | --- | --- | --- | --- | --- | --- | --- |
| SIGReg | 𝒟\\mathcal{D}-only | Ep. 1 | 12.89±3.3412.89\\pm 3.34 | 29.89±1.3529.89\\pm 1.35 | 14.67±5.7814.67\\pm 5.78 | 20.33±9.2620.33\\pm 9.26 | 19.44±3.5919.44\\pm 3.59 |
| SIGReg | +SADL | Ep. 1 | 69.00±2.9669.00\\pm 2.96 | 49.00±2.0049.00\\pm 2.00 | 81.44±2.0181.44\\pm 2.01 | 58.11±1.5858.11\\pm 1.58 | 64.39±1.44\\bm{64.39\\pm 1.44} |
| SIGReg | 𝒟\\mathcal{D}-only | Ep. 5 | 79.00±3.4879.00\\pm 3.48 | 50.44±4.5050.44\\pm 4.50 | 61.56±16.7861.56\\pm 16.78 | 22.33±18.0522.33\\pm 18.05 | 53.33±3.6353.33\\pm 3.63 |
| SIGReg | +SADL | Ep. 5 | 68.33±2.7368.33\\pm 2.73 | 49.00±2.0049.00\\pm 2.00 | 67.67±13.8667.67\\pm 13.86 | 58.11±1.5858.11\\pm 1.58 | 60.78±3.63\\bm{60.78\\pm 3.63} |
| SIGReg | 𝒟\\mathcal{D}-only | Ep. 10 | 76.67±3.7676.67\\pm 3.76 | 50.78±1.3550.78\\pm 1.35 | 70.44±18.0370.44\\pm 18.03 | 28.56±11.0328.56\\pm 11.03 | 56.61±6.4956.61\\pm 6.49 |
| VISReg | 𝒟\\mathcal{D}-only | Ep. 1 | 52.67±8.1752.67\\pm 8.17 | 32.56±3.1032.56\\pm 3.10 | 21.11±6.3021.11\\pm 6.30 | 32.22±15.8732.22\\pm 15.87 | 34.64±3.6734.64\\pm 3.67 |
| VISReg | +SADL | Ep. 1 | 62.56±21.9162.56\\pm 21.91 | 45.89±7.3445.89\\pm 7.34 | 79.56±3.2979.56\\pm 3.29 | 80.00±8.9780.00\\pm 8.97 | 67.00±3.67\\bm{67.00\\pm 3.67} |
| VISReg | 𝒟\\mathcal{D}-only | Ep. 5 | 84.78±0.5184.78\\pm 0.51 | 39.67±3.8439.67\\pm 3.84 | 79.89±0.6979.89\\pm 0.69 | 40.56±10.2140.56\\pm 10.21 | 61.22±2.9461.22\\pm 2.94 |
| VISReg | +SADL | Ep. 5 | 83.22±2.2783.22\\pm 2.27 | 47.67±3.4847.67\\pm 3.48 | 82.56±1.3582.56\\pm 1.35 | 68.00±4.0668.00\\pm 4.06 | 70.36±0.53\\bm{70.36\\pm 0.53} |
| VISReg | 𝒟\\mathcal{D}-only | Ep. 10 | 86.33±2.1986.33\\pm 2.19 | 39.33±1.5339.33\\pm 1.53 | 70.56±20.6970.56\\pm 20.69 | 47.44±6.1647.44\\pm 6.16 | 60.92±4.7960.92\\pm 4.79 |
| QQWorld | 𝒟\\mathcal{D}-only | Ep. 1 | 14.56±4.8614.56\\pm 4.86 | 31.89±6.5531.89\\pm 6.55 | 19.89±3.6919.89\\pm 3.69 | 26.22±10.8726.22\\pm 10.87 | 23.14±5.3223.14\\pm 5.32 |
| QQWorld | +SADL | Ep. 1 | 71.44±9.3171.44\\pm 9.31 | 50.78±1.3550.78\\pm 1.35 | 79.44±3.5379.44\\pm 3.53 | 67.67±14.4767.67\\pm 14.47 | 67.33±1.04\\bm{67.33\\pm 1.04} |
| QQWorld | 𝒟\\mathcal{D}-only | Ep. 5 | 80.67±5.4980.67\\pm 5.49 | 49.67±3.1849.67\\pm 3.18 | 68.78±21.1768.78\\pm 21.17 | 35.11±14.2635.11\\pm 14.26 | 58.56±10.6058.56\\pm 10.60 |
| QQWorld | +SADL | Ep. 5 | 76.78±3.6776.78\\pm 3.67 | 52.11±1.1752.11\\pm 1.17 | 80.33±0.8880.33\\pm 0.88 | 58.56±1.6858.56\\pm 1.68 | 66.94±0.97\\bm{66.94\\pm 0.97} |
| QQWorld | 𝒟\\mathcal{D}-only | Ep. 10 | 87.33±1.6787.33\\pm 1.67 | 49.00±5.0349.00\\pm 5.03 | 68.67±13.8968.67\\pm 13.89 | 38.44±7.1238.44\\pm 7.12 | 60.86±3.5760.86\\pm 3.57 |

Table 25: Joint four-task INTACT Moderate success (%) with search-free Direct control. Epoch 1 and epoch 5 compare equal training budgets; 𝒟\\mathcal{D}-only epoch 10 provides a longer-budget reference. 𝒟\\mathcal{D}-only uses a MATH encoder; +SADL uses a Flash encoder; both predictors use MATH. All entries are mean ±\\pm sample SD over three training seeds.

| 𝒟\\mathcal{D} | Method | Epoch | PushT | Cube | Reacher | TwoRoom | Macro |
| --- | --- | --- | --- | --- | --- | --- | --- |
| SIGReg | 𝒟\\mathcal{D}-only | Ep. 1 | 39.11±9.1439.11\\pm 9.14 | 54.11±12.0454.11\\pm 12.04 | 9.89±4.179.89\\pm 4.17 | 41.33±8.2141.33\\pm 8.21 | 36.11±5.2836.11\\pm 5.28 |
| SIGReg | +SADL | Ep. 1 | 86.22±0.3886.22\\pm 0.38 | 100.00±0.00100.00\\pm 0.00 | 97.00±0.5897.00\\pm 0.58 | 99.67±0.0099.67\\pm 0.00 | 95.72±0.05\\bm{95.72\\pm 0.05} |
| SIGReg | 𝒟\\mathcal{D}-only | Ep. 5 | 87.56±5.5987.56\\pm 5.59 | 99.67±0.5899.67\\pm 0.58 | 97.00±1.4597.00\\pm 1.45 | 58.89±20.4258.89\\pm 20.42 | 85.78±3.7885.78\\pm 3.78 |
| SIGReg | +SADL | Ep. 5 | 92.89±0.3892.89\\pm 0.38 | 100.00±0.00100.00\\pm 0.00 | 99.44±0.6999.44\\pm 0.69 | 99.78±0.1999.78\\pm 0.19 | 98.03±0.13\\bm{98.03\\pm 0.13} |
| SIGReg | 𝒟\\mathcal{D}-only | Ep. 10 | 91.00±3.1891.00\\pm 3.18 | 100.00±0.00100.00\\pm 0.00 | 96.89±0.6996.89\\pm 0.69 | 73.89±15.0873.89\\pm 15.08 | 90.44±3.1490.44\\pm 3.14 |
| VISReg | 𝒟\\mathcal{D}-only | Ep. 1 | 55.78±3.8355.78\\pm 3.83 | 69.78±13.6269.78\\pm 13.62 | 31.11±9.6731.11\\pm 9.67 | 55.00±11.3255.00\\pm 11.32 | 52.92±4.0852.92\\pm 4.08 |
| VISReg | +SADL | Ep. 1 | 86.78±1.8486.78\\pm 1.84 | 100.00±0.00100.00\\pm 0.00 | 97.56±0.8497.56\\pm 0.84 | 99.67±0.0099.67\\pm 0.00 | 96.00±0.46\\bm{96.00\\pm 0.46} |
| VISReg | 𝒟\\mathcal{D}-only | Ep. 5 | 91.89±1.8491.89\\pm 1.84 | 98.56±0.5198.56\\pm 0.51 | 97.67±0.5897.67\\pm 0.58 | 69.22±3.9169.22\\pm 3.91 | 89.33±0.9289.33\\pm 0.92 |
| VISReg | +SADL | Ep. 5 | 93.22±0.3893.22\\pm 0.38 | 100.00±0.00100.00\\pm 0.00 | 98.89±0.7798.89\\pm 0.77 | 99.78±0.3899.78\\pm 0.38 | 97.97±0.10\\bm{97.97\\pm 0.10} |
| VISReg | 𝒟\\mathcal{D}-only | Ep. 10 | 93.78±1.6493.78\\pm 1.64 | 100.00±0.00100.00\\pm 0.00 | 97.78±0.8497.78\\pm 0.84 | 89.11±5.3089.11\\pm 5.30 | 95.17±1.1095.17\\pm 1.10 |
| QQWorld | 𝒟\\mathcal{D}-only | Ep. 1 | 37.78±10.6737.78\\pm 10.67 | 60.78±3.1560.78\\pm 3.15 | 16.56±7.0716.56\\pm 7.07 | 30.89±15.1230.89\\pm 15.12 | 36.50±4.5936.50\\pm 4.59 |
| QQWorld | +SADL | Ep. 1 | 88.78±0.8488.78\\pm 0.84 | 100.00±0.00100.00\\pm 0.00 | 97.44±0.3897.44\\pm 0.38 | 99.44±0.1999.44\\pm 0.19 | 96.42±0.22\\bm{96.42\\pm 0.22} |
| QQWorld | 𝒟\\mathcal{D}-only | Ep. 5 | 90.11±1.2690.11\\pm 1.26 | 99.89±0.1999.89\\pm 0.19 | 97.67±0.5897.67\\pm 0.58 | 77.11±22.0477.11\\pm 22.04 | 91.19±5.2291.19\\pm 5.22 |
| QQWorld | +SADL | Ep. 5 | 92.00±1.1592.00\\pm 1.15 | 100.00±0.00100.00\\pm 0.00 | 99.00±0.5899.00\\pm 0.58 | 99.67±0.3399.67\\pm 0.33 | 97.67±0.08\\bm{97.67\\pm 0.08} |
| QQWorld | 𝒟\\mathcal{D}-only | Ep. 10 | 92.56±1.1792.56\\pm 1.17 | 100.00±0.00100.00\\pm 0.00 | 97.33±0.5897.33\\pm 0.58 | 85.22±22.1385.22\\pm 22.13 | 93.78±5.3893.78\\pm 5.38 |

#### E.3.3 Joint Strict

Table 26: Joint four-task LeWM CLEAR-LeWM v0.8 Strict success (%). Epoch 1 and epoch 5 compare equal training budgets; 𝒟\\mathcal{D}-only epoch 10 is a longer-budget reference. LeWM uses Pure-CEM with TH=RH=5T\_{H}=R\_{H}=5. 𝒟\\mathcal{D}-only uses a MATH encoder; +SADL uses a Flash encoder; both predictors use MATH. Values are mean ±\\pm sample SD over three training seeds.

| 𝒟\\mathcal{D} | Method | Epoch | PushT | Cube | Reacher | TwoRoom | Macro |
| --- | --- | --- | --- | --- | --- | --- | --- |
| SIGReg | 𝒟\\mathcal{D}-only | Ep. 1 | 16.00±4.9316.00\\pm 4.93 | 9.56±0.199.56\\pm 0.19 | 21.11±3.5621.11\\pm 3.56 | 10.33±7.0910.33\\pm 7.09 | 14.25±3.4414.25\\pm 3.44 |
| SIGReg | +SADL | Ep. 1 | 61.78±1.9061.78\\pm 1.90 | 24.56±2.5224.56\\pm 2.52 | 82.67±1.7682.67\\pm 1.76 | 40.00±1.4540.00\\pm 1.45 | 52.25±0.30\\bm{52.25\\pm 0.30} |
| SIGReg | 𝒟\\mathcal{D}-only | Ep. 5 | 63.00±3.6163.00\\pm 3.61 | 26.67±2.9626.67\\pm 2.96 | 64.22±19.3364.22\\pm 19.33 | 11.78±11.2111.78\\pm 11.21 | 41.42±4.5041.42\\pm 4.50 |
| SIGReg | +SADL | Ep. 5 | 62.22±2.1462.22\\pm 2.14 | 24.56±2.5224.56\\pm 2.52 | 72.44±7.7172.44\\pm 7.71 | 40.00±1.4540.00\\pm 1.45 | 49.81±2.14\\bm{49.81\\pm 2.14} |
| SIGReg | 𝒟\\mathcal{D}-only | Ep. 10 | 62.44±7.3262.44\\pm 7.32 | 26.33±3.6126.33\\pm 3.61 | 69.00±24.2969.00\\pm 24.29 | 17.22±5.7417.22\\pm 5.74 | 43.75±6.9443.75\\pm 6.94 |
| VISReg | 𝒟\\mathcal{D}-only | Ep. 1 | 35.56±5.6035.56\\pm 5.60 | 12.22±2.5912.22\\pm 2.59 | 30.00±11.6230.00\\pm 11.62 | 18.00±6.6618.00\\pm 6.66 | 23.94±4.1523.94\\pm 4.15 |
| VISReg | +SADL | Ep. 1 | 54.11±15.3554.11\\pm 15.35 | 25.22±6.3625.22\\pm 6.36 | 81.67±2.7381.67\\pm 2.73 | 64.56±15.9164.56\\pm 15.91 | 56.39±1.55\\bm{56.39\\pm 1.55} |
| VISReg | 𝒟\\mathcal{D}-only | Ep. 5 | 73.78±4.9173.78\\pm 4.91 | 20.78±0.7720.78\\pm 0.77 | 82.22±0.1982.22\\pm 0.19 | 23.11±7.6323.11\\pm 7.63 | 49.97±1.6349.97\\pm 1.63 |
| VISReg | +SADL | Ep. 5 | 71.78±1.1771.78\\pm 1.17 | 28.44±1.3528.44\\pm 1.35 | 83.22±2.2283.22\\pm 2.22 | 46.33±0.3346.33\\pm 0.33 | 57.44±1.04\\bm{57.44\\pm 1.04} |
| VISReg | 𝒟\\mathcal{D}-only | Ep. 10 | 76.11±2.6976.11\\pm 2.69 | 22.11±0.8422.11\\pm 0.84 | 68.89±26.6968.89\\pm 26.69 | 24.11±1.5024.11\\pm 1.50 | 47.81±6.0647.81\\pm 6.06 |
| QQWorld | 𝒟\\mathcal{D}-only | Ep. 1 | 21.11±6.1921.11\\pm 6.19 | 13.00±3.1813.00\\pm 3.18 | 26.33±4.7326.33\\pm 4.73 | 14.56±8.4414.56\\pm 8.44 | 18.75±5.2818.75\\pm 5.28 |
| QQWorld | +SADL | Ep. 1 | 61.78±11.4861.78\\pm 11.48 | 30.33±3.0630.33\\pm 3.06 | 84.11±2.4684.11\\pm 2.46 | 47.89±17.4447.89\\pm 17.44 | 56.03±1.74\\bm{56.03\\pm 1.74} |
| QQWorld | 𝒟\\mathcal{D}-only | Ep. 5 | 66.22±6.2766.22\\pm 6.27 | 29.22±3.2929.22\\pm 3.29 | 79.56±6.5879.56\\pm 6.58 | 19.56±9.2219.56\\pm 9.22 | 48.64±5.9848.64\\pm 5.98 |
| QQWorld | +SADL | Ep. 5 | 69.00±2.0069.00\\pm 2.00 | 29.44±1.6829.44\\pm 1.68 | 85.11±0.8485.11\\pm 0.84 | 37.78±0.8437.78\\pm 0.84 | 55.33±0.71\\bm{55.33\\pm 0.71} |
| QQWorld | 𝒟\\mathcal{D}-only | Ep. 10 | 72.22±4.2972.22\\pm 4.29 | 28.33±2.4028.33\\pm 2.40 | 74.11±9.7174.11\\pm 9.71 | 21.89±3.9521.89\\pm 3.95 | 49.14±3.7449.14\\pm 3.74 |

Table 27: Joint four-task INTACT CLEAR-LeWM v0.8 Strict success (%). Epoch 1 and epoch 5 compare equal training budgets; 𝒟\\mathcal{D}-only epoch 10 is a longer-budget reference. INTACT uses search-free Direct control. 𝒟\\mathcal{D}-only uses a MATH encoder; +SADL uses a Flash encoder; both predictors use MATH. Values are mean ±\\pm sample SD over three training seeds.

| 𝒟\\mathcal{D} | Method | Epoch | PushT | Cube | Reacher | TwoRoom | Macro |
| --- | --- | --- | --- | --- | --- | --- | --- |
| SIGReg | 𝒟\\mathcal{D}-only | Ep. 1 | 36.00±7.2336.00\\pm 7.23 | 43.33±8.9543.33\\pm 8.95 | 20.67±7.5420.67\\pm 7.54 | 24.33±10.7924.33\\pm 10.79 | 31.08±2.0431.08\\pm 2.04 |
| SIGReg | +SADL | Ep. 1 | 77.56±0.5177.56\\pm 0.51 | 88.89±1.1788.89\\pm 1.17 | 98.00±0.8898.00\\pm 0.88 | 97.33±0.6797.33\\pm 0.67 | 90.44±0.55\\bm{90.44\\pm 0.55} |
| SIGReg | 𝒟\\mathcal{D}-only | Ep. 5 | 74.78±4.0274.78\\pm 4.02 | 89.44±1.0789.44\\pm 1.07 | 98.22±0.5198.22\\pm 0.51 | 37.33±20.8037.33\\pm 20.80 | 74.94±3.8174.94\\pm 3.81 |
| SIGReg | +SADL | Ep. 5 | 84.33±1.2084.33\\pm 1.20 | 96.67±5.2096.67\\pm 5.20 | 98.56±0.3898.56\\pm 0.38 | 97.44±0.9697.44\\pm 0.96 | 94.25±1.42\\bm{94.25\\pm 1.42} |
| SIGReg | 𝒟\\mathcal{D}-only | Ep. 10 | 81.00±2.1981.00\\pm 2.19 | 88.67±0.5888.67\\pm 0.58 | 98.44±0.1998.44\\pm 0.19 | 59.33±19.7859.33\\pm 19.78 | 81.86±4.3281.86\\pm 4.32 |
| VISReg | 𝒟\\mathcal{D}-only | Ep. 1 | 42.56±3.5342.56\\pm 3.53 | 55.33±12.5555.33\\pm 12.55 | 54.78±14.2854.78\\pm 14.28 | 32.11±14.0532.11\\pm 14.05 | 46.19±3.4446.19\\pm 3.44 |
| VISReg | +SADL | Ep. 1 | 74.89±2.0174.89\\pm 2.01 | 87.67±1.2087.67\\pm 1.20 | 97.89±0.7797.89\\pm 0.77 | 95.22±1.0295.22\\pm 1.02 | 88.92±0.22\\bm{88.92\\pm 0.22} |
| VISReg | 𝒟\\mathcal{D}-only | Ep. 5 | 78.11±1.6478.11\\pm 1.64 | 86.56±1.1786.56\\pm 1.17 | 99.44±0.3899.44\\pm 0.38 | 52.56±7.0752.56\\pm 7.07 | 79.17±1.8379.17\\pm 1.83 |
| VISReg | +SADL | Ep. 5 | 83.56±0.3883.56\\pm 0.38 | 89.56±0.1989.56\\pm 0.19 | 98.44±0.6998.44\\pm 0.69 | 96.22±1.1796.22\\pm 1.17 | 91.94±0.29\\bm{91.94\\pm 0.29} |
| VISReg | 𝒟\\mathcal{D}-only | Ep. 10 | 81.78±2.5981.78\\pm 2.59 | 88.56±0.5188.56\\pm 0.51 | 98.56±1.1798.56\\pm 1.17 | 74.78±6.0674.78\\pm 6.06 | 85.92±2.0885.92\\pm 2.08 |
| QQWorld | 𝒟\\mathcal{D}-only | Ep. 1 | 40.56±5.4240.56\\pm 5.42 | 47.11±6.1147.11\\pm 6.11 | 33.89±12.8533.89\\pm 12.85 | 11.00±4.1011.00\\pm 4.10 | 33.14±1.8833.14\\pm 1.88 |
| QQWorld | +SADL | Ep. 1 | 76.67±2.0376.67\\pm 2.03 | 88.22±1.2688.22\\pm 1.26 | 97.89±0.6997.89\\pm 0.69 | 96.11±1.1796.11\\pm 1.17 | 89.72±0.96\\bm{89.72\\pm 0.96} |
| QQWorld | 𝒟\\mathcal{D}-only | Ep. 5 | 79.11±2.9179.11\\pm 2.91 | 89.56±0.6989.56\\pm 0.69 | 99.00±0.3399.00\\pm 0.33 | 59.22±28.5559.22\\pm 28.55 | 81.72±7.3981.72\\pm 7.39 |
| QQWorld | +SADL | Ep. 5 | 83.56±2.6983.56\\pm 2.69 | 96.89±5.1096.89\\pm 5.10 | 98.44±0.5198.44\\pm 0.51 | 96.22±0.1996.22\\pm 0.19 | 93.78±1.25\\bm{93.78\\pm 1.25} |
| QQWorld | 𝒟\\mathcal{D}-only | Ep. 10 | 81.33±1.7381.33\\pm 1.73 | 92.00±0.5892.00\\pm 0.58 | 98.56±0.1998.56\\pm 0.19 | 73.89±27.3573.89\\pm 27.35 | 86.44±7.0086.44\\pm 7.00 |

## Appendix F Structural Ablations and Mechanism Diagnostics

### F.1 Supply branches and Supply Regularizer potentials

All structural ablations use Flash, SIGReg weight .03.03,
λS=.01\\lambda\_{S}=.01, and α=.5\\alpha=.5. exc-only and tr-only
replace kk by kexck\_{\\mathrm{exc}} or ktrk\_{\\mathrm{tr}}, respectively. Potential
variants compare \[u\]+2\[u\]\_{+}^{2}, u2u^{2}, and \[u\]+\[u\]\_{+} for
u=log⁡(q+ϵ)−log⁡(k+ϵ)u=\\log(q+\\epsilon)-\\log(k+\\epsilon). 𝒮\\mathcal{S}-only still evaluates
detached demand but removes the Demand Regularizer’s direct training
gradient.

Table 28: Epoch 2 supply-branch and endpoint-gradient ablations under SIGReg. Entries are four-task CLEAR-LeWM v0.8 macro success, mean ±\\pm sample SD (%) over three training seeds, with three evaluation seeds per task. All use Flash.

| Configuration | INTACT Mod. | INTACT Strict | LeWM Mod. | LeWM Strict |
| --- | --- | --- | --- | --- |
| exc-only | 97.14±0.1797.14\\pm 0.17 | 91.03±0.6191.03\\pm 0.61 | 62.78±2.0062.78\\pm 2.00 | 50.94±3.2650.94\\pm 3.26 |
| tr-only | 42.94±45.4542.94\\pm 45.45 | 38.33±41.6438.33\\pm 41.64 | 35.28±27.3035.28\\pm 27.30 | 26.97±20.6326.97\\pm 20.63 |
| 𝒮\\mathcal{S}-only | 47.00±5.5947.00\\pm 5.59 | 35.33±1.8635.33\\pm 1.86 | 11.72±1.8011.72\\pm 1.80 | 7.81±0.497.81\\pm 0.49 |
| SADL | 97.14±0.17\\bm{97.14\\pm 0.17} | 92.06±1.04\\bm{92.06\\pm 1.04} | 65.50±0.85\\bm{65.50\\pm 0.85} | 53.03±1.42\\bm{53.03\\pm 1.42} |

The exc-only branch matches SADL’s INTACT epoch 2 Moderate
macro success (97.14%97.14\\%) and trails it by 2.722.72 percentage points
in LeWM (62.78%62.78\\% versus 65.50%65.50\\%). tr-only is markedly
weaker and more seed-variable in both models. 𝒮\\mathcal{S}-only falls to
47.00%47.00\\% in INTACT and 11.72%11.72\\% in LeWM on Moderate, showing that the
Supply Regularizer complements rather than replaces the direct gradient
of the Demand Regularizer. In the independently
constructed transmission-deficit setting of
Table [32](https://arxiv.org/html/2611.21596v2#A6.T32 "Table 32 ‣ F.3 Independent roles of the two supply capacities ‣ Appendix F Structural Ablations and Mechanism Diagnostics ‣ SADL: On the Demand-Supply Geometryof Representation Collapse")(B), SADL raises ktrk\_{\\mathrm{tr}}
from .180.180 to .746.746 and held-out R2R^{2} from −.018-.018 to .535.535,
whereas exc-only leaves both essentially unchanged.

Table 29: Complete A2 Supply Regularizer-potential ablation under SIGReg on four-task CLEAR-LeWM v0.8. Within each model and epoch, the canonical one-sided square \[u\]+2\[u\]\_{+}^{2}, two-sided square u2u^{2}, and one-sided linear \[u\]+\[u\]\_{+} use matched training and evaluation protocols. Entries are macro success mean ±\\pm sample SD (%) over three training seeds, with three evaluation seeds per task. LeWM uses Pure-CEM; INTACT uses Direct control.

| Potential | Epoch | Moderate | Strict |
| --- | --- | --- | --- |
| LeWM |
| --- |
| Canonical \[u\]+2\[u\]\_{+}^{2} | Ep. 1 | 64.39±1.44\\bm{64.39\\pm 1.44} | 52.25±0.30\\bm{52.25\\pm 0.30} |
| Two-sided u2u^{2} | Ep. 1 | 59.58±4.3859.58\\pm 4.38 | 52.11±2.6652.11\\pm 2.66 |
| Linear \[u\]+\[u\]\_{+} | Ep. 1 | 47.17±5.5547.17\\pm 5.55 | 39.92±6.4539.92\\pm 6.45 |
| Canonical \[u\]+2\[u\]\_{+}^{2} | Ep. 2 | 65.50±0.85\\bm{65.50\\pm 0.85} | 53.03±1.42\\bm{53.03\\pm 1.42} |
| Two-sided u2u^{2} | Ep. 2 | 61.00±4.8661.00\\pm 4.86 | 47.44±6.2247.44\\pm 6.22 |
| Linear \[u\]+\[u\]\_{+} | Ep. 2 | 53.53±4.1953.53\\pm 4.19 | 42.03±6.6542.03\\pm 6.65 |
| INTACT |
| Canonical \[u\]+2\[u\]\_{+}^{2} | Ep. 1 | 95.72±0.0595.72\\pm 0.05 | 90.44±0.55\\bm{90.44\\pm 0.55} |
| Two-sided u2u^{2} | Ep. 1 | 95.61±0.4795.61\\pm 0.47 | 89.97±1.8089.97\\pm 1.80 |
| Linear \[u\]+\[u\]\_{+} | Ep. 1 | 96.06±0.34\\bm{96.06\\pm 0.34} | 89.44±0.5989.44\\pm 0.59 |
| Canonical \[u\]+2\[u\]\_{+}^{2} | Ep. 2 | 97.14±0.17\\bm{97.14\\pm 0.17} | 92.06±1.04\\bm{92.06\\pm 1.04} |
| Two-sided u2u^{2} | Ep. 2 | 93.97±5.7693.97\\pm 5.76 | 88.03±7.9088.03\\pm 7.90 |
| Linear \[u\]+\[u\]\_{+} | Ep. 2 | 97.14±0.43\\bm{97.14\\pm 0.43} | 90.86±0.6790.86\\pm 0.67 |

Table [29](https://arxiv.org/html/2611.21596v2#A6.T29 "Table 29 ‣ F.1 Supply branches and Supply Regularizer potentials ‣ Appendix F Structural Ablations and Mechanism Diagnostics ‣ SADL: On the Demand-Supply Geometryof Representation Collapse") isolates potential shape. The
canonical and two-sided squares have identical values and gradients
for u>0u>0; only the two-sided potential continues to penalize the
already-sufficient regime u<0u<0, while the canonical Supply Regularizer is zero
there by construction. At equal epochs 1/2 budgets, canonical exceeds
two-sided in LeWM Moderate macro success by 4.81/4.504.81/4.50 percentage
points; the epoch 1 gain is positive for all three paired training seeds.
INTACT is nearly tied at epoch 1 (95.72%95.72\\% versus 95.61%95.61\\%), but canonical
leads by 3.173.17 points at epoch 2 (97.14%97.14\\% versus 93.97%93.97\\%). The large
two-sided epoch 2 seed SD in INTACT means this last mean difference is a
robustness signal, not a uniform gain across seeds. The one-sided
linear form remains competitive in INTACT but loses 17.22/11.9717.22/11.97
points to canonical in LeWM Moderate success at epochs 1/2. Together, the
matched A2 results support the practical value of a one-sided gate
and the squared potential across the two control models.

Persistent
excitation growth explains the early expansion and convergence improvement.
tr-only has high seed-level variance due to bimodal seed failures,
not episode noise. Its epoch 2 Moderate macro results by training seed are

|     |     |     |
| --- | --- | --- |
|  | INTACT:95.42%, 17.33%, 16.08%,LeWM:65.67%, 12.83%, 27.33%.\\begin{array}\[\]{ll}\\text{INTACT:}&95.42\\%,\ 17.33\\%,\ 16.08\\%,\\\<br>\\text{LeWM:}&65.67\\%,\ 12.83\\%,\ 27.33\\%.\\end{array} |  |

Section [F.3](https://arxiv.org/html/2611.21596v2#A6.SS3 "F.3 Independent roles of the two supply capacities ‣ Appendix F Structural Ablations and Mechanism Diagnostics ‣ SADL: On the Demand-Supply Geometryof Representation Collapse") gives independent transmission-limited tests.

### F.2 Demand, supply, and gradients at fixed checkpoints

The audit contains 168 observations: two model families, seven
configurations, three training seeds, and four tasks. Within each
model–seed–task group, configurations use the same deterministic
64-sample probe; statistics are computed task-locally. Define deficit,
active rate, and transmission-active rate by

|     |     |     |
| --- | --- | --- |
|  | Δ=\[log⁡q+ϵk+ϵ\]+,pact=Pr⁡(k<q),ptr,act=Pr⁡(ktr<kexc,k<q).\\Delta=\\left\[\\log\\frac{q+\\epsilon}{k+\\epsilon}\\right\]\_{+},\\quad p\_{\\rm act}=\\Pr(k<q),\\quad p\_{\\rm tr,act}=\\Pr(k\_{\\mathrm{tr}}<k\_{\\mathrm{exc}},\ k<q). |  |

The fixed-checkpoint diagnostics use epochs 10/5/2; 𝒟\\mathcal{D}-only Supply Regularizer
gradients are computed post hoc as counterfactuals. Tables
[30](https://arxiv.org/html/2611.21596v2#A6.T30 "Table 30 ‣ F.2 Demand, supply, and gradients at fixed checkpoints ‣ Appendix F Structural Ablations and Mechanism Diagnostics ‣ SADL: On the Demand-Supply Geometryof Representation Collapse") and
[31](https://arxiv.org/html/2611.21596v2#A6.T31 "Table 31 ‣ F.2 Demand, supply, and gradients at fixed checkpoints ‣ Appendix F Structural Ablations and Mechanism Diagnostics ‣ SADL: On the Demand-Supply Geometryof Representation Collapse") report the observed states,
whereas Table [28](https://arxiv.org/html/2611.21596v2#A6.T28 "Table 28 ‣ F.1 Supply branches and Supply Regularizer potentials ‣ Appendix F Structural Ablations and Mechanism Diagnostics ‣ SADL: On the Demand-Supply Geometryof Representation Collapse") reports the equal-budget
epoch 2 control ablation. All 24 SADL
snapshots have an active Supply Regularizer.

Table 30: Demand, supply, and control success at fixed checkpoints. EE is the audited epoch; capacity entries average 12 task–seed cells. pact=Pr⁡(q>k)p\_{\\rm act}=\\Pr(q>k). SR is independently evaluated four-task CLEAR-LeWM v0.8 Moderate macro success (%; mean ±\\pm sample SD over three training seeds, with three evaluation seeds per task) at the listed epoch. The rows have different training budgets and are not an equal-budget SR comparison. † denotes a counterfactual Supply Regularizer diagnostic on 𝒟\\mathcal{D}-only checkpoints; its SR is the actual 𝒟\\mathcal{D}-only result. Exc./Trans./Two-sided/Linear denote exc-only, tr-only, two-sided squared, and one-sided linear variants.

|     |     |     |     |     |     |     |     |     |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Setting | E | qregq\_{\\mathrm{reg}} | qexcq\_{\\mathrm{exc}} | qq | kexck\_{\\mathrm{exc}} | ktrk\_{\\mathrm{tr}} | pactp\_{\\rm act} (%) | SR (%) |
| LeWM |
| Endpoint† | 10 | .8049 | .6541 | .7174 | .3177 | .6948 | 100.0 | 56.61±6.4956.61\\pm 6.49 |
| 𝒮\\mathcal{S}-only | 2 | .0000 | .0781 | .0000 | .0439 | .1858 | 0.0 | 11.72±1.8011.72\\pm 1.80 |
| Trans. | 2 | .5416 | .3150 | .3886 | .2578 | .5062 | 41.7 | 35.28±27.3035.28\\pm 27.30 |
| Two-sided | 2 | .9496 | .5307 | .7098 | .5882 | .6944 | 100.0 | 61.00±4.8661.00\\pm 4.86 |
| Linear | 2 | .9479 | .5439 | .7179 | .6640 | .7287 | 100.0 | 53.53±4.1953.53\\pm 4.19 |
| Exc. | 5 | .9517 | .6127 | .7632 | .6426 | .7510 | 100.0 | 63.72±0.9263.72\\pm 0.92 |
| SADL | 5 | .9521 | .6133 | .7637 | .6430 | .7509 | 100.0 | 60.78±3.6360.78\\pm 3.63 |
| INTACT |
| Endpoint† | 10 | .7381 | .6366 | .6789 | .2622 | .6918 | 100.0 | 90.44±3.1490.44\\pm 3.14 |
| 𝒮\\mathcal{S}-only | 2 | .0000 | .0791 | .0000 | .1196 | .3486 | 0.0 | 47.00±5.5947.00\\pm 5.59 |
| Trans. | 2 | .2947 | .2171 | .2225 | .2687 | .5673 | 25.0 | 42.94±45.4542.94\\pm 45.45 |
| Two-sided | 2 | .9343 | .5392 | .7096 | .5697 | .7246 | 100.0 | 93.97±5.7693.97\\pm 5.76 |
| Linear | 2 | .9497 | .5591 | .7286 | .6710 | .7539 | 100.0 | 97.14±0.4397.14\\pm 0.43 |
| Exc. | 5 | .9524 | .6411 | .7812 | .6384 | .7964 | 100.0 | 97.50±0.2297.50\\pm 0.22 |
| SADL | 5 | .9529 | .6362 | .7784 | .6331 | .7918 | 100.0 | 98.03±0.1398.03\\pm 0.13 |

Table 31: Supply Regularizer deficit and encoder-parameter gradients on the same fixed probe. Epoch identities and independently evaluated CLEAR-LeWM v0.8 Moderate SR (%; mean ±\\pm sample SD over three training seeds) match Table [30](https://arxiv.org/html/2611.21596v2#A6.T30 "Table 30 ‣ F.2 Demand, supply, and gradients at fixed checkpoints ‣ Appendix F Structural Ablations and Mechanism Diagnostics ‣ SADL: On the Demand-Supply Geometryof Representation Collapse"); different rows have different training budgets. GT,GBG\_{T},G\_{B} are task and Supply Regularizer gradient norms; GB/GTG\_{B}/G\_{T} averages per-cell ratios. 𝒮\\mathcal{S}-only has zero Supply Regularizer gradient, so its cosine is undefined (n/a). † denotes a counterfactual Supply Regularizer diagnostic.

|     |     |     |     |     |     |     |
| --- | --- | --- | --- | --- | --- | --- |
| Configuration | Δ\\Delta | GTG\_{T} | GBG\_{B} | GB/GTG\_{B}/G\_{T} (%) | cos⁡(GT,GB)\\cos(G\_{T},G\_{B}) | SR (%) |
| LeWM |
| Endpoint† | .8180 | .25432 | .00756 | 3.843 | -.0251 | 56.61±6.4956.61\\pm 6.49 |
| 𝒮\\mathcal{S}-only | .0000 | .00092 | .00000 | .000 | n/a | 11.72±1.8011.72\\pm 1.80 |
| Trans. | .0233 | 15.74698 | .00023 | .017 | .0987 | 35.28±27.3035.28\\pm 27.30 |
| Two-sided | .1886 | .16440 | .00196 | 1.763 | .0815 | 61.00±4.8661.00\\pm 4.86 |
| Linear | .0790 | .14240 | .00408 | 3.697 | .1885 | 53.53±4.1953.53\\pm 4.19 |
| Exc. | .1740 | .05307 | .00080 | 1.852 | .0588 | 63.72±0.9263.72\\pm 0.92 |
| SADL | .1739 | .05342 | .00081 | 1.946 | .0592 | 60.78±3.6360.78\\pm 3.63 |
| INTACT |
| Endpoint† | .9730 | .69619 | .01579 | 2.393 | .1254 | 90.44±3.1490.44\\pm 3.14 |
| 𝒮\\mathcal{S}-only | .0000 | 1.10121 | .00000 | .000 | n/a | 47.00±5.5947.00\\pm 5.59 |
| Trans. | .0053 | 314.61248 | .00003 | .003 | .0966 | 42.94±45.4542.94\\pm 45.45 |
| Two-sided | .2223 | .97499 | .00455 | .948 | .2988 | 93.97±5.7693.97\\pm 5.76 |
| Linear | .0829 | .24236 | .00472 | 2.123 | .1361 | 97.14±0.4397.14\\pm 0.43 |
| Exc. | .2032 | .12964 | .00110 | .916 | .0648 | 97.50±0.2297.50\\pm 0.22 |
| SADL | .2083 | .15412 | .00119 | .887 | .0416 | 98.03±0.1398.03\\pm 0.13 |

The average Supply Regularizer-to-task encoder-gradient norm ratio is
1.946±1.205%1.946\\pm 1.205\\% for LeWM and 0.887±0.310%0.887\\pm 0.310\\% for INTACT.
These are pre-update parameter gradients on the same probe,
GT=‖∇θℒtask‖2G\_{T}=\\\|\\nabla\_{\\theta}\\mathcal{L}\_{\\rm task}\\\|\_{2} and
GB=‖∇θ(λS​𝒮)‖2G\_{B}=\\\|\\nabla\_{\\theta}(\\lambda\_{S}\\mathcal{S})\\\|\_{2}; the INTACT task
term also contains action negative log-likelihood. For SADL,
task–Supply Regularizer cosine is 0.059±0.1730.059\\pm 0.173 in LeWM and
0.042±0.1310.042\\pm 0.131 in INTACT; Supply Regularizer–endpoint cosine is
0.338±0.1970.338\\pm 0.197 and 0.320±0.1640.320\\pm 0.164, respectively, with SD across
12 task–seed cells. A small correction on HH thus changes representation
geometry without overwhelming the task gradient. All 𝒮\\mathcal{S}-only
snapshots have qreg=0q\_{\\mathrm{reg}}=0 and zero ideal demand; smoothed demand stays below
available supply despite nonzero endpoint excitation, so the Supply Regularizer
gradient is zero.

### F.3 Independent roles of the two supply capacities

Table [32](https://arxiv.org/html/2611.21596v2#A6.T32 "Table 32 ‣ F.3 Independent roles of the two supply capacities ‣ Appendix F Structural Ablations and Mechanism Diagnostics ‣ SADL: On the Demand-Supply Geometryof Representation Collapse")(A) compares two initial capacity
deficits. In separate paired ten-seed, 200-step tests, panels B/C construct
ktr<q<kexck\_{\\mathrm{tr}}<q<k\_{\\mathrm{exc}} and kexc<q<ktrk\_{\\mathrm{exc}}<q<k\_{\\mathrm{tr}}, respectively.
Each runs 𝒟\\mathcal{D}-only, exc-only, tr-only, and SADL;
the table displays the ineffective single branch and SADL, since the
unshown paired arms coincide seed by seed in the corresponding controlled
deficit. The three setups respectively optimize HH, encoder weights,
and a shared bias with fixed informative weights. B measures held-out
readout; C holds the information channel fixed and reports HH RMS.
SADL uses k=min⁡(kexc,ktr)k=\\min(k\_{\\mathrm{exc}},k\_{\\mathrm{tr}}); each single-branch variant
uses one capacity alone.

Table 32: Paired mechanism tests of two capacity deficits with fixed demand q=.70q=.70. (A) Direct optimization of HH with 20 seeds. (B) Training encoder weights under a transmission deficit with held-out readout. (C) Training only a shared bias, with the informative weight channel fixed, under an excitation deficit. B/C use ten paired seeds each and display the ineffective single branch and SADL. Entries are initial →\\to final mean ±\\pm seed SD.

| (A) Controlled capacity optimization, 20 seeds |
| --- |
| Initial deficit | Supply Regularizer target | kexck\_{\\mathrm{exc}}, 0→\\to200 | ktrk\_{\\mathrm{tr}}, 0→\\to200 | 𝒮\\mathcal{S}, 0→\\to200 |
| Excitation | tr-only | .494→.494±.002.494\\to.494\\pm.002 | .999→.999±.000.999\\to.999\\pm.000 | .000→.000.000\\to.000 |
| Excitation | SADL | .494→.713±.001.494\\to\\bm{.713\\pm.001} | .999→.975±.001.999\\to.975\\pm.001 | .122→.000.122\\to.000 |
| Transmission | exc-only | .976→.976±.001.976\\to.976\\pm.001 | .314→.314±.009.314\\to.314\\pm.009 | .000→.000.000\\to.000 |
| Transmission | SADL | .976→.978±.001.976\\to.978\\pm.001 | .314→.789±.003.314\\to\\bm{.789\\pm.003} | .646→.000.646\\to.000 |

|     |     |     |     |
| --- | --- | --- | --- |
| (B) Transmission deficit, independent held-out readout, 10 seeds |
| Supply Regularizer target | kexck\_{\\mathrm{exc}}, initial→\\tofinal | ktrk\_{\\mathrm{tr}}, initial→\\tofinal | Held-out R2R^{2}, initial→\\tofinal |
| exc-only | .779→.779±.003.779\\to.779\\pm.003 | .180→.180±.005.180\\to.180\\pm.005 | −0.018→−0.018±.002-0.018\\to-0.018\\pm.002 |
| SADL | .779→.861±.003.779\\to.861\\pm.003 | .180→.746±.011.180\\to\\bm{.746\\pm.011} | −0.018→.535±.018-0.018\\to.535\\pm.018 |

|     |     |     |     |
| --- | --- | --- | --- |
| (C) Excitation deficit, fixed weights/shared-bias training, 10 seeds |
| Supply Regularizer target | kexck\_{\\mathrm{exc}}, initial→\\tofinal | ktrk\_{\\mathrm{tr}}, initial→\\tofinal | HH RMS, initial→\\tofinal |
| tr-only | .442→.442±.002.442\\to.442\\pm.002 | .999→.999±.000.999\\to.999\\pm.000 | 2.234→2.234±.0042.234\\to 2.234\\pm.004 |
| SADL | .442→.710±.002.442\\to\\bm{.710\\pm.002} | .999→.999±.000.999\\to.999\\pm.000 | 2.234→1.459±.0032.234\\to 1.459\\pm.003 |

Figure [4](https://arxiv.org/html/2611.21596v2#A6.F4 "Figure 4 ‣ F.3 Independent roles of the two supply capacities ‣ Appendix F Structural Ablations and Mechanism Diagnostics ‣ SADL: On the Demand-Supply Geometryof Representation Collapse") juxtaposes the controlled deficits with a
forward intervention on a real visual checkpoint. The former tests whether
each capacity can independently become limiting; the latter tests whether
the Supply Regularizer still responds when transmission falls below demand.

Figure 4: Independent capacity deficits and the transmission branch.
(a) Matched-initialization controlled optimization of HH: blue denotes
excitation deficit, red transmission deficit; solid curves are SADL,
dashed curves lack the needed branch. Curves show mean ±\\pm seed SD over
20 seeds; the horizontal dashed line marks capacity equal to demand.
(b–c) Independent forward replay of an ImageNet-LT epoch 100 checkpoint:
endpoint and image mean are fixed while view-residual multiplier rr varies.
Pale dots show the same eight batches; filled dots and error bars show
mean ±\\pm batch SD. The hollow blue squares in (c) are same-state
tr-only counterfactual penalties, shifted horizontally only to
separate overlapping error bars. At r≥1.5r\\geq 1.5,
ktr<q<kexck\_{\\mathrm{tr}}<q<k\_{\\mathrm{exc}}: SADL and tr-only penalties coincide,
whereas exc-only is zero. Panels (b–c) are forward-replay mechanism
readouts, not retrained downstream success.

The same-state calculation shows why raising excitation alone cannot
guarantee that the Supply Regularizer has switched off: once transmission falls below
demand, ktrk\_{\\mathrm{tr}} still sets the minimum capacity kk.

### F.4 Demand interpolation coefficient α\\alpha

α=0\\alpha=0 emphasizes qregq\_{\\mathrm{reg}} and is generally more aggressive;
α=1\\alpha=1 emphasizes qexcq\_{\\mathrm{exc}} and is more conservative.
Table [33](https://arxiv.org/html/2611.21596v2#A6.T33 "Table 33 ‣ F.4 Demand interpolation coefficient 𝛼 ‣ Appendix F Structural Ablations and Mechanism Diagnostics ‣ SADL: On the Demand-Supply Geometryof Representation Collapse") gives the resulting demand capacity and outcome for
the same ImageNet-LT seed.

Table 33: Single-seed development ablation of demand interpolation α\\alpha on ImageNet-LT (seed 42). qq is the epoch 20 demand capacity; online accuracy is at epoch 100. α=0\\alpha=0 favors the more aggressive qregq\_{\\mathrm{reg}}, whereas α=1\\alpha=1 favors the more conservative qexcq\_{\\mathrm{exc}}. In this setting, the highest observed result is at α=.5\\alpha=.5.

| Configuration | Ep. 20 demand qq | Ep. 100 Top-1 (%) | vs. baseline (pp) |
| --- | --- | --- | --- |
| VISReg baseline | n/a | 22.034 | 0.000 |
| SADL α=0\\alpha=0 | .772 | 22.904 | +0.870+0.870 |
| SADL α=.25\\alpha=.25 | .772 | 22.348 | +0.314+0.314 |
| SADL α=.5\\alpha=.5 | .667 | 23.026 | +0.992\\bm{+0.992} |
| SADL α=.75\\alpha=.75 | .554 | 22.144 | +0.110+0.110 |
| SADL α=1\\alpha=1 | .460 | 22.064 | +0.030+0.030 |

### F.5 Demand–Supply Geometry and Dual Regularization

We compare a simple HH-side barrier, dual regularization (the same regularizer
on HH and ZZ), and SADL. For centered HH covariance ΣH\\Sigma\_{H}, the
barrier penalizes low average feature standard deviation or excessive
spectral concentration:

|     |     |     |     |
| --- | --- | --- | --- |
|  | ℛbar​(H)=\[.10−σ¯​(H)\]+2+\[λmax​(ΣH)/tr⁡(ΣH)−.35\]+2.\\mathcal{R}\_{\\rm bar}(H)=\[.10-\\overline{\\sigma}(H)\]\_{+}^{2}+\[\\lambda\_{\\max}(\\Sigma\_{H})/\\operatorname{tr}(\\Sigma\_{H})-.35\]\_{+}^{2}. |  | (16) |

The tested barrier configuration retains SIGReg(Z)(Z) at weight .03.03;
its HH weight is .03.03 in epoch 1 and .003.003 thereafter. It is therefore
an HH-side regularizer added to a Demand Regularizer, not an
HH-only training objective. The dual recipe instead applies the same
distributional penalty ℛ\\mathcal{R} at HH and ZZ, together with the
tested scale floors FγF\_{\\gamma}:

|     |     |     |     |
| --- | --- | --- | --- |
|  | ℒdual=ℒtask+λR​\[ℛ⁡(H)+ℛ⁡(Z)\]+0.02​\[F0.5​(H)+F1.0​(Z)\].\\mathcal{L}\_{\\rm dual}=\\mathcal{L}\_{\\rm task}+\\lambda\_{R}\[\\mathcal{R}(H)+\\mathcal{R}(Z)\]+0.02\[F\_{0.5}(H)+F\_{1.0}(Z)\]. |  | (17) |

Here ℛ\\mathcal{R} is SIGReg, VISReg, or QQWorld; FγF\_{\\gamma} is the
fixed scale-floor term with threshold γ\\gamma. The three tested
λR\\lambda\_{R} values are .02.02, 1.51.5, and 3.53.5, respectively. This is a
_dual-plus-floor_ control, not a pure two-endpoint penalty. SADL
instead retains the selected Demand Regularizer λD​𝒟​(Z)\\lambda\_{D}\\mathcal{D}(Z)
and applies the one-sided Supply Regularizer
λS​𝒮​(H,sg⁡(Z))\\lambda\_{S}\\mathcal{S}(H,\\operatorname{sg}(Z)) only for a
measured demand–supply deficit (Section [3](https://arxiv.org/html/2611.21596v2#S3 "3 Method ‣ SADL: On the Demand-Supply Geometryof Representation Collapse")).

Table [34](https://arxiv.org/html/2611.21596v2#A6.T34 "Table 34 ‣ F.5 Demand–Supply Geometry and Dual Regularization ‣ Appendix F Structural Ablations and Mechanism Diagnostics ‣ SADL: On the Demand-Supply Geometryof Representation Collapse") reports four-task official control success
for three training seeds per recipe. LeWM uses Pure-CEM and INTACT uses Direct;
each task score is averaged over three evaluation seeds. The late
checkpoint is epoch 2 for dual LeWM and epoch 5 for SADL LeWM and both INTACT
recipes; LeWM late scores therefore are not equal-budget comparisons.
The barrier, dual-plus-floor, and SADL recipes were trained in separate
experimental matrices. The table reports the observed recipes with their
training and evaluation protocols.

Table 34: Simple HH-side barrier, dual regularization with scale floors, and SADL in jointly trained four-task control. Official success rates are percentages; macro entries are mean ±\\pm sample SD over three training seeds. Superscripts in the late column give the checkpoint epoch.

| Model | 𝒟\\mathcal{D} | Recipe | Ep. 1 PushT | Ep. 1 Cube | Ep. 1 Reacher | Ep. 1 TwoRoom | Ep. 1 Macro | Late Macro |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LeWM | SIGReg | Dual+floor | 7.567.56 | 61.0061.00 | 80.6780.67 | 74.6774.67 | 55.97±.1755.97\\pm.17 | 58.06±.89Ep​. 258.06\\pm.89^{\\rm Ep.\\,2} |
|  |  | SADL | 28.7828.78 | 70.2270.22 | 79.8979.89 | 73.0073.00 | 62.97±1.25\\mathbf{62.97\\pm 1.25} | 70.64±.77Ep​. 570.64\\pm.77^{\\rm Ep.\\,5} |
|  | VISReg | Dual+floor | 8.898.89 | 65.3365.33 | 77.6777.67 | 81.4481.44 | 58.33±1.0958.33\\pm 1.09 | 59.56±.35Ep​. 259.56\\pm.35^{\\rm Ep.\\,2} |
|  |  | SADL | 53.5653.56 | 66.4466.44 | 78.4478.44 | 88.1188.11 | 71.64±2.96\\mathbf{71.64\\pm 2.96} | 78.58±.98Ep​. 578.58\\pm.98^{\\rm Ep.\\,5} |
|  | QQWorld | Dual+floor | 7.227.22 | 64.4464.44 | 78.8978.89 | 71.6771.67 | 55.56±1.6555.56\\pm 1.65 | 56.31±2.12Ep​. 256.31\\pm 2.12^{\\rm Ep.\\,2} |
|  |  | SADL | 45.6745.67 | 67.4467.44 | 78.0078.00 | 82.5682.56 | 68.42±4.19\\mathbf{68.42\\pm 4.19} | 75.11±1.34Ep​. 575.11\\pm 1.34^{\\rm Ep.\\,5} |
| INTACT | SIGReg | HH barrier | 26.5626.56 | 70.7870.78 | 11.2211.22 | 48.4448.44 | 39.25±12.7439.25\\pm 12.74 | 48.00±41.68Ep​. 548.00\\pm 41.68^{\\rm Ep.\\,5} |
| INTACT | SIGReg | Dual+floor | 42.1142.11 | 99.1199.11 | 94.7894.78 | 98.0098.00 | 83.50±1.9983.50\\pm 1.99 | 95.81±.43Ep​. 595.81\\pm.43^{\\rm Ep.\\,5} |
|  |  | SADL | 85.2285.22 | 100.00100.00 | 97.1197.11 | 100.00100.00 | 95.58±.17\\mathbf{95.58\\pm.17} | 97.19±.51Ep​. 597.19\\pm.51^{\\rm Ep.\\,5} |
|  | VISReg | Dual+floor | 61.1161.11 | 99.4499.44 | 96.6796.67 | 97.5697.56 | 88.69±3.5888.69\\pm 3.58 | 96.67±.36Ep​. 596.67\\pm.36^{\\rm Ep.\\,5} |
|  |  | SADL | 83.7883.78 | 100.00100.00 | 97.7897.78 | 100.00100.00 | 95.39±.65\\mathbf{95.39\\pm.65} | 97.53±.25Ep​. 597.53\\pm.25^{\\rm Ep.\\,5} |
|  | QQWorld | Dual+floor | 50.0050.00 | 99.6799.67 | 95.8995.89 | 96.4596.45 | 85.50±1.3885.50\\pm 1.38 | 95.28±.46Ep​. 595.28\\pm.46^{\\rm Ep.\\,5} |
|  |  | SADL | 86.0086.00 | 100.00100.00 | 96.5696.56 | 100.00100.00 | 95.64±.32\\mathbf{95.64\\pm.32} | 97.56±.17Ep​. 597.56\\pm.17^{\\rm Ep.\\,5} |

The simple barrier is not uniformly ineffective: its three epoch 5
training-seed macros are 28.6728.67, 19.5019.50, and 95.83%95.83\\%, but the
aggregate remains 48.00±41.68%48.00\\pm 41.68\\%. At epoch 2 its macro is
62.00±28.10%62.00\\pm 28.10\\%, compared with 96.56±.17%96.56\\pm.17\\% for three-seed
SIGReg+SADL at epoch 2 of the mechanism audit behind the gate and
potential rows of Table [2](https://arxiv.org/html/2611.21596v2#S4.T2 "Table 2 ‣ Supply Regularizer on 𝐻. ‣ 4.3 Internal ablations ‣ 4 Experiments ‣ SADL: On the Demand-Supply Geometryof Representation Collapse"). Dual regularization is also a
viable control: at epoch 5 it attains 95.2895.28–96.67%96.67\\% INTACT Direct
success. However, SADL is higher for all six model–endpoint pairs at
epoch 1, with the largest early gap on INTACT–SIGReg (83.50%83.50\\% versus
95.58%95.58\\%). The gain is most visible on PushT. At the matched INTACT
epoch 5 checkpoint, SADL remains higher by .86.86–2.282.28 percentage
points; the margin has narrowed, but is not restricted to epoch 1. These
observations are consistent with adapting a
correction on HH to the measured demand and supply capacities rather than
enforcing a fixed geometry at both ends. Fixed-probe
effective-rank, cosine, and prediction-loss evidence for SADL is in
Table [4](https://arxiv.org/html/2611.21596v2#S4.T4 "Table 4 ‣ Adaptive demand. ‣ 4.3 Internal ablations ‣ 4 Experiments ‣ SADL: On the Demand-Supply Geometryof Representation Collapse"); the dual-plus-floor runs do not have an audited
matched fixed-probe readout.

## Appendix G Endpoint Distributions and Representation Geometry

### G.1 Eight Demand Regularizers and designable two-dimensional geometry

Let Z∈ℝT×B×dZ\\in\\mathbb{R}^{T\\times B\\times d} and let vjv\_{j} be random unit projection directions. Define Qν​(Z)Q\_{\\nu}(Z) by sorting each projected batch against the quantiles of a reference distribution ν\\nu:

|     |     |     |
| --- | --- | --- |
|  | Qν​(Z)=1T​B​K​∑t=1T∑j=1K∑i=1B((Zt​vj)(i)−Fν−1​(i−1/2B))2.Q\_{\\nu}(Z)=\\frac{1}{TBK}\\sum\_{t=1}^{T}\\sum\_{j=1}^{K}\\sum\_{i=1}^{B}\\left((Z\_{t}v\_{j})\_{(i)}-F\_{\\nu}^{-1}\\!\\left(\\frac{i-1/2}{B}\\right)\\right)^{2}. |  |

For independent reference samples y,y′∼νy,y^{\\prime}\\sim\\nu, the empirical energy distance is

|     |     |     |
| --- | --- | --- |
|  | Eν​(Z)=1d​\[2​𝔼​‖z−y‖2−𝔼​‖z−z′‖2−𝔼​‖y−y′‖2\]+.E\_{\\nu}(Z)=\\frac{1}{\\sqrt{d}}\\left\[2\\mathbb{E}\\\|z-y\\\|\_{2}-\\mathbb{E}\\\|z-z^{\\prime}\\\|\_{2}-\\mathbb{E}\\\|y-y^{\\prime}\\\|\_{2}\\right\]\_{+}. |  |

At most 96 samples per temporal position are used to compute the energy distance.

##### Four Gaussian Demand Regularizers.

Write νG=𝒩⁡(0,I)\\nu\_{G}=\\mathcal{N}(0,I), let φ^Z\\widehat{\\varphi}\_{Z} be the empirical characteristic function, and let μj,σj\\mu\_{j},\\sigma\_{j} denote coordinate-wise means and standard deviations. Set Z~=(Z−μ)/sg⁡(σ)\\widetilde{Z}=(Z-\\mu)/\\operatorname{sg}(\\sigma). The four Demand Regularizers are

|     |     |     |     |     |     |
| --- | --- | --- | --- | --- | --- |
|  | 𝒟SIG​(Z)\\displaystyle\\mathcal{D}\_{\\rm SIG}(Z) | ∝⟨\|φ^Z(ω)−e−∥ω∥2/2\|2⟩ω,\\displaystyle\\propto\\big\\langle\|\\widehat{\\varphi}\_{Z}(\\omega)-e^{-\\\|\\omega\\\|^{2}/2}\|^{2}\\big\\rangle\_{\\omega}, | 𝒟QQ​(Z)\\displaystyle\\mathcal{D}\_{\\rm QQ}(Z) | =QνG​(Z),\\displaystyle=Q\_{\\nu\_{G}}(Z), |  |
|  | 𝒟VIS​(Z)\\displaystyle\\mathcal{D}\_{\\rm VIS}(Z) | =⟨(σj−1)2+μj2⟩j+QνG​(Z~),\\displaystyle=\\big\\langle(\\sigma\_{j}-1)^{2}+\\mu\_{j}^{2}\\big\\rangle\_{j}+Q\_{\\nu\_{G}}(\\widetilde{Z}), | 𝒟EG​(Z)\\displaystyle\\mathcal{D}\_{\\rm EG}(Z) | =EνG​(Z).\\displaystyle=E\_{\\nu\_{G}}(Z). |  |

All share a Gaussian reference, but respectively constrain the characteristic function, separated scale and shape, raw sorted projections, and sample distances; their gradients and finite-sample behavior differ.

##### Four non-Gaussian or partially specified Demand Regularizers.

Let CC be the sample covariance of the T​BTB endpoint samples and u=z/‖z‖2u=z/\\\|z\\\|\_{2}. VIC moments specifies no full probability density:

|     |     |     |
| --- | --- | --- |
|  | 𝒟VIC​(Z)=⟨\[1−Var⁡(Zj)+10−4\]+⟩j+⟨Ci​j2⟩i≠j+⟨μj2⟩j.\\mathcal{D}\_{\\rm VIC}(Z)=\\left\\langle\\left\[1-\\sqrt{\\operatorname{Var}(Z\_{j})+10^{-4}}\\right\]\_{+}\\right\\rangle\_{j}+\\left\\langle C\_{ij}^{2}\\right\\rangle\_{i\\neq j}+\\left\\langle\\mu\_{j}^{2}\\right\\rangle\_{j}. |  |

Sphere, Student-t5t\_{5}, and GMM-Ring use, respectively,

|     |     |     |     |
| --- | --- | --- | --- |
|  | 𝒟Sphere​(Z)\\displaystyle\\mathcal{D}\_{\\rm Sphere}(Z) | =⟨(‖z‖2/d−1)2⟩z+⟨e−2​‖ui−uj‖22⟩t,i≠j,\\displaystyle=\\left\\langle\\bigl(\\\|z\\\|\_{2}/\\sqrt{d}-1\\bigr)^{2}\\right\\rangle\_{z}+\\left\\langle e^{-2\\\|u\_{i}-u\_{j}\\\|\_{2}^{2}}\\right\\rangle\_{t,i\\neq j}, |  |
|  | 𝒟t5​(Z)\\displaystyle\\mathcal{D}\_{t\_{5}}(Z) | =Qνt5​(Z),Fνt5−1​(p)=3/5​Ft5−1​(p),\\displaystyle=Q\_{\\nu\_{t\_{5}}}(Z),\\qquad F\_{\\nu\_{t\_{5}}}^{-1}(p)=\\sqrt{3/5}\\,F\_{t\_{5}}^{-1}(p), |  |
|  | 𝒟Ring​(Z)\\displaystyle\\mathcal{D}\_{\\rm Ring}(Z) | =EνRing​(Z),νRing=W#​\[116​∑ℓ=015𝒩⁡(2.5​mℓ, 0.352​I)\],\\displaystyle=E\_{\\nu\_{\\rm Ring}}(Z),\\qquad\\nu\_{\\rm Ring}=W\_{\\#}\\!\\left\[\\frac{1}{16}\\sum\_{\\ell=0}^{15}\\mathcal{N}\\!\\left(2.5m\_{\\ell},\\,0.35^{2}I\\right)\\right\], |  |
|  | mℓ\\displaystyle m\_{\\ell} | =cos⁡2​π​ℓ16​u1+sin⁡2​π​ℓ16​u2.\\displaystyle=\\cos\\frac{2\\pi\\ell}{16}u\_{1}+\\sin\\frac{2\\pi\\ell}{16}u\_{2}. |  |

Here W#W\_{\\#} analytically whitens the two-dimensional ring subspace and u1,u2u\_{1},u\_{2} form an orthonormal basis. The two Sphere terms are added directly; Student-t5t\_{5} uses 128 projection directions. At Z=0Z=0, Sphere sets u=0u=0 through its positive norm floor, and VISReg sets Z~=0\\widetilde{Z}=0 through its positive standard-deviation floor; the cached 𝒟⁡(0)\\mathcal{D}(0) is evaluated with the same conventions.

### G.2 Learned endpoint geometry and designable glyphs

The control results for the eight Demand Regularizers are reported in Table [5](https://arxiv.org/html/2611.21596v2#S4.T5 "Table 5 ‣ Adaptive demand. ‣ 4.3 Internal ablations ‣ 4 Experiments ‣ SADL: On the Demand-Supply Geometryof Representation Collapse") in the main text. For SIGReg and QQWorld, the first-step encoder-gradient calibration was performed separately for LeWM and INTACT, with VISReg anchored at λD=1.5\\lambda\_{D}=1.5; the five additional Demand Regularizers were likewise calibrated at the first step of seed 0. Each model-specific endpoint weight was then held fixed during training.

Figure [5](https://arxiv.org/html/2611.21596v2#A7.F5 "Figure 5 ‣ G.2 Learned endpoint geometry and designable glyphs ‣ Appendix G Endpoint Distributions and Representation Geometry ‣ SADL: On the Demand-Supply Geometryof Representation Collapse") displays the corresponding epoch 1 representations on held-out clips. Its first two rows show learned endpoint geometries under eight Demand Regularizers; the third row is a separate demonstration of designable two-dimensional glyph endpoints. The learned representations have no visually obvious collapse in these visualizations, although neither a low-dimensional projection nor control SR alone establishes a zero incidence of strict collapse.

![Refer to caption](https://arxiv.org/html/2611.21596v2/intact_representation_geometry.png)Figure 5: Real epoch 1 representations with four-task color coding; all particles are vector objects. The first two rows show independent 3-D PCA projections of INTACT+SADL zz on a fixed probe; blue SR values are three-seed official Direct means. The third row shows independently trained raw 2-D glyph representations; blue SR values are single-seed Direct macro success, evaluated with 100 episodes per task, and are therefore not directly comparable to those above. The image illustrates learned local geometry, not the original high-dimensional density.

### G.3 Latent-geometry diagnostic for the eight Demand Regularizers

The diagnostic uses epoch 1 INTACT checkpoints from three training seeds (0, 42, 3072); official success is the corresponding three-seed aggregate. For each task, 128 segments with eight positions yield 4,096 pooled observations. A reference subset of 1,024 fits whitening, and the remaining 3,072 observations are analyzed. With nonzero covariance spectrum, we adapt the entropy-based effective rank of [Roy & Vetterli (2007)](https://arxiv.org/html/2611.21596v2#bib.bib39 "") to covariance eigenvalues:

|     |     |     |
| --- | --- | --- |
|  | erank(U)=exp(−∑ipilogpi),pi=λi​(ΣU)tr⁡(ΣU),\\operatorname{erank}(U)=\\exp\\!\\left(-\\sum\_{i}p\_{i}\\log p\_{i}\\right),\\qquad p\_{i}=\\frac{\\lambda\_{i}(\\Sigma\_{U})}{\\operatorname{tr}(\\Sigma\_{U})}, |  |

where 0​log⁡0=00\\log 0=0; raw effective rank is computed before whitening. We also report leading-eigenvalue share and average absolute excess kurtosis across random standardized projections:

|     |     |     |
| --- | --- | --- |
|  | η1=λmax​(ΣZ)tr⁡(ΣZ),κ¯=⟨\|kurt⁡(Z​v)\|⟩v.\\eta\_{1}=\\frac{\\lambda\_{\\max}(\\Sigma\_{Z})}{\\operatorname{tr}(\\Sigma\_{Z})},\\qquad\\bar{\\kappa}=\\langle\|\\operatorname{kurt}(Zv)\|\\rangle\_{v}. |  |

Each checkpoint fits its own whitening transform, while observation indices, 32 random projection directions, and the split are shared. Four-task observations are pooled within each seed before reporting mean and sample standard deviation across seeds. Training uses within-task covariance, whereas pooled covariance obeys

|     |     |     |
| --- | --- | --- |
|  | Cov⁡(Z)=𝔼T​\[Cov⁡(Z∣T)\]+CovT⁡(𝔼⁡\[Z∣T\]).\\operatorname{Cov}(Z)=\\mathbb{E}\_{T}\[\\operatorname{Cov}(Z\\mid T)\]+\\operatorname{Cov}\_{T}(\\mathbb{E}\[Z\\mid T\]). |  |

Function readout uses 32 smooth random Fourier functions fj​(x)=sin⁡(aj​ωj⊤​x+bj)f\_{j}(x)=\\sin(a\_{j}\\omega\_{j}^{\\top}x+b\_{j}) in each checkpoint’s whitened coordinates. Directions, frequencies, and phases are shared, while xx changes with the representation; these are isomorphic coordinate-defined function classes, not a shared physical-state target. For 128 fixed queries, N=128N=128 or 1,024 training samples, and eight independent resamples, kNN with nnbr=15n\_{\\rm nbr}=15 and fixed-bandwidth RBF predictions are averaged before integrated squared bias is computed. Table [35](https://arxiv.org/html/2611.21596v2#A7.T35 "Table 35 ‣ G.4 Asymptotic endpoint optimality and finite-training attainability ‣ Appendix G Endpoint Distributions and Representation Geometry ‣ SADL: On the Demand-Supply Geometryof Representation Collapse") gathers the epoch 1 geometry of the eight Demand Regularizers, projected Fisher proxy, kNN bias, and control outcomes.

### G.4 Asymptotic endpoint optimality and finite-training attainability

[LeJEPA](https://arxiv.org/abs/2511.08544 "") analyzes linear and nonlinear probe risk under fixed covariance scale, smooth full-dimensional densities, and unknown downstream tasks. Its Fisher-information argument selects an _isotropic Gaussian_ endpoint, not an arbitrary anisotropic Gaussian. SADL does not dispute this endpoint choice; it asks whether the encoder and projector can produce and transmit enough sample variation to attain it within a training budget TT. Conceptually, the evaluation levels can be separated as

|     |     |     |
| --- | --- | --- |
|  | RT​(p,ℱ)≈Rasymptotic​probe​(p)+Δoptimization,T​(p)+Δtask​(p,ℱ),p∈𝒫T.R\_{T}(p;\\mathcal{F})\\;\\approx\\;R\_{\\mathrm{asymptotic\ probe}}(p)+\\Delta\_{\\mathrm{optimization},T}(p)+\\Delta\_{\\mathrm{task}}(p;\\mathcal{F}),\\qquad p\\in\\mathcal{P}\_{T}. |  |

Here 𝒫T\\mathcal{P}\_{T} is the set of endpoints attainable in TT steps and ℱ\\mathcal{F} is the task family. The expression distinguishes asymptotic probing, finite-training optimization effects, and task fit, with interactions assigned to the final term. Consequently, asymptotic, task-unknown Gaussian optimality does not automatically imply system-level optimality for a restricted architecture, finite budget, and specific control tasks.

We first calibrate synthetic distributions at matched total covariance, observation indices, smooth function family, and kNN-15 readout, then examine learned epoch 1 endpoints. For synthetic Student-t5t\_{5}, the full-dimensional Fisher ratio has the closed-form benchmark

|     |     |     |
| --- | --- | --- |
|  | J⁡(tν)J⁡(𝒩⁡(0,Id))=ν⁡(ν+d)(ν−2)​(ν+d+2)=1.650(d=192,ν=5).\\frac{J(t\_{\\nu})}{J(\\mathcal{N}(0,I\_{d}))}=\\frac{\\nu(\\nu+d)}{(\\nu-2)(\\nu+d+2)}=1.650\\quad(d=192,\\,\\nu=5). |  |

Synthetic full Fisher ratios are 1.0001.000 for Gaussian, 1.6501.650 for Student-t5t\_{5}, and 2.2832.283 for a two-scale full-dimensional Gaussian mixture, consistent with LeJEPA’s theorem. Sphere lies on a singular lower-dimensional manifold outside its full-density assumptions.

The three-seed epoch 1 experiment with eight Demand Regularizers reveals a distinct finite-time perspective (Table [35](https://arxiv.org/html/2611.21596v2#A7.T35 "Table 35 ‣ G.4 Asymptotic endpoint optimality and finite-training attainability ‣ Appendix G Endpoint Distributions and Representation Geometry ‣ SADL: On the Demand-Supply Geometryof Representation Collapse")): the mean projected Fisher proxy is 1.220±.0831.220\\pm.083 for GMM-Ring versus 1.287±.0531.287\\pm.053 for SIGReg; finite-sample b1024b\_{1024} is .1590±.0025.1590\\pm.0025 for Sphere versus .1762±.0049.1762\\pm.0049 for SIGReg, and is lower in all three paired seeds. Together with Table [5](https://arxiv.org/html/2611.21596v2#S4.T5 "Table 5 ‣ Adaptive demand. ‣ 4.3 Internal ablations ‣ 4 Experiments ‣ SADL: On the Demand-Supply Geometryof Representation Collapse"), this shows that SADL’s anti-collapse behavior and high control success do not depend on a Gaussian endpoint. LeJEPA’s asymptotic Fisher conclusion remains applicable under its stated conditions. All geometry entries are epoch 1 measurements; epoch 5 appears only for control success.

Figure 6: Four-task official success across four Demand Regularizers: INTACT+SADL (blue), LeWM+SADL (red), and 𝒟\\mathcal{D}-only LeWM (gray). 𝒟\\mathcal{D}-only training is collapse-prone and unstable across seeds; with SADL, diverse endpoint geometries yield stable, high-quality representations.Table 35: Three-training-seed epoch 1 geometry, finite-sample readout, and official Direct control across eight Demand Regularizers. All models are jointly trained four-task INTACT+SADL; each seed pools 4,096 positions from the same fixed four-task observations. Geometry and bias are mean ±\\pm sample seed SD; epochs 1/5 SR also aggregates three training seeds. The two panels use identical row order. 103​SW210^{3}\\mathrm{SW}^{2} denotes squared sliced-Wasserstein distance to a Gaussian reference, multiplied by 10310^{3}. Geometry and readout are measured at epoch 1; the epoch 5 column contains only control SR from epoch 5 checkpoints.

| A. Representation geometry: mean ±\\pm seed SD |
| --- |
| 𝒟\\mathcal{D} | erank⁡(H)\\operatorname{erank}(H) | erank⁡(Z)\\operatorname{erank}(Z) | η1\\eta\_{1} (%) | κ¯\\bar{\\kappa} | J^proj\\widehat{J}\_{\\rm proj} |
| --- | --- | --- | --- | --- | --- |
| SIGReg | 118.85±1.19118.85\\pm 1.19 | 58.68±1.7758.68\\pm 1.77 | 3.45±0.223.45\\pm 0.22 | .573±.103.573\\pm.103 | 1.287±.0531.287\\pm.053 |
| VISReg | 122.11±1.09122.11\\pm 1.09 | 60.44±1.2660.44\\pm 1.26 | 3.34±0.063.34\\pm 0.06 | .473±.074.473\\pm.074 | 1.250±.0771.250\\pm.077 |
| QQWorld | 120.25±0.90120.25\\pm 0.90 | 58.82±0.7658.82\\pm 0.76 | 3.47±0.113.47\\pm 0.11 | .604±.063.604\\pm.063 | 1.213±.0041.213\\pm.004 |
| Energy-Gaussian | 112.86±1.69112.86\\pm 1.69 | 48.10±0.5648.10\\pm 0.56 | 4.26±0.084.26\\pm 0.08 | .677±.098.677\\pm.098 | 1.259±.0771.259\\pm.077 |
| VIC moments | 106.17±1.53106.17\\pm 1.53 | 66.42±0.3566.42\\pm 0.35 | 3.01±0.223.01\\pm 0.22 | 1.035±.1581.035\\pm.158 | 1.330±.0661.330\\pm.066 |
| Sphere | 102.61±1.29102.61\\pm 1.29 | 42.30±0.6042.30\\pm 0.60 | 4.96±0.154.96\\pm 0.15 | .920±.062.920\\pm.062 | 1.251±.0811.251\\pm.081 |
| Student-t5t\_{5} | 89.91±3.0389.91\\pm 3.03 | 35.11±1.2735.11\\pm 1.27 | 6.38±0.476.38\\pm 0.47 | 2.840±.3192.840\\pm.319 | 1.660±.1351.660\\pm.135 |
| GMM-Ring | 112.46±0.34112.46\\pm 0.34 | 48.29±0.5748.29\\pm 0.57 | 4.20±0.104.20\\pm 0.10 | .657±.066.657\\pm.066 | 1.220±.0831.220\\pm.083 |

| B. Distribution distance, function readout, and control: mean ±\\pm seed SD |
| --- |
| 𝒟\\mathcal{D} | 103​SW210^{3}\\mathrm{SW}^{2} | b128b\_{128} | b1024b\_{1024} | Ep. 1 SR (%) | Ep. 5 SR (%) |
| SIGReg | 5.19±0.975.19\\pm 0.97 | .2558±.0056.2558\\pm.0056 | .1762±.0049.1762\\pm.0049 | 95.58±.0095.58\\pm.00 | 97.19±.5197.19\\pm.51 |
| VISReg | 4.02±0.464.02\\pm 0.46 | .2505±.0049.2505\\pm.0049 | .1716±.0044.1716\\pm.0044 | 95.08±.1795.08\\pm.17 | 97.53±.2597.53\\pm.25 |
| QQWorld | 5.37±0.985.37\\pm 0.98 | .2552±.0045.2552\\pm.0045 | .1745±.0035.1745\\pm.0035 | 95.81±.1395.81\\pm.13 | 97.56±.1797.56\\pm.17 |
| Energy-Gaussian | 5.88±0.585.88\\pm 0.58 | .2483±.0020.2483\\pm.0020 | .1683±.0012.1683\\pm.0012 | 95.33±.6395.33\\pm.63 | 97.39±.4297.39\\pm.42 |
| VIC moments | 9.43±1.589.43\\pm 1.58 | .2836±.0182.2836\\pm.0182 | .2287±.0167.2287\\pm.0167 | 95.03±.9995.03\\pm.99 | 96.97±.1996.97\\pm.19 |
| Sphere | 8.35±0.778.35\\pm 0.77 | .2399±.0085.2399\\pm.0085 | .1590±.0025.1590\\pm.0025 | 95.44±.8295.44\\pm.82 | 97.44±.1097.44\\pm.10 |
| Student-t5t\_{5} | 29.76±3.3329.76\\pm 3.33 | .2804±.0052.2804\\pm.0052 | .2052±.0043.2052\\pm.0043 | 92.33±1.0492.33\\pm 1.04 | 96.56±.5596.56\\pm.55 |
| GMM-Ring | 5.57±0.325.57\\pm 0.32 | .2403±.0061.2403\\pm.0061 | .1661±.0037.1661\\pm.0037 | 95.11±.3595.11\\pm.35 | 97.81±.3897.81\\pm.38 |

Table 36: LeWM+SADL epoch 1 representation diagnostics underlying the upper half of Table [5](https://arxiv.org/html/2611.21596v2#S4.T5 "Table 5 ‣ Adaptive demand. ‣ 4.3 Internal ablations ‣ 4 Experiments ‣ SADL: On the Demand-Supply Geometryof Representation Collapse"). Each training seed pools 4,096 positions from the same fixed four-task observations as the INTACT probe in Table [35](https://arxiv.org/html/2611.21596v2#A7.T35 "Table 35 ‣ G.4 Asymptotic endpoint optimality and finite-training attainability ‣ Appendix G Endpoint Distributions and Representation Geometry ‣ SADL: On the Demand-Supply Geometryof Representation Collapse"). Entries are mean ±\\pm sample SD across three training seeds. J^proj\\widehat{J}\_{\\rm proj} is a projected Fisher proxy, not the full-dimensional asymptotic functional; b1024b\_{1024} is finite-sample kNN integrated squared bias after per-checkpoint whitening.

| 𝒟\\mathcal{D} | erank⁡(H)\\operatorname{erank}(H) | erank⁡(Z)\\operatorname{erank}(Z) | J^proj\\widehat{J}\_{\\rm proj} | b1024b\_{1024} |
| --- | --- | --- | --- | --- |
| SIGReg | 116.71±2.84116.71\\pm 2.84 | 48.84±2.2348.84\\pm 2.23 | 1.289±.0491.289\\pm.049 | .1772±.0075.1772\\pm.0075 |
| VISReg | 123.62±2.15123.62\\pm 2.15 | 55.24±2.6555.24\\pm 2.65 | 1.184±.0201.184\\pm.020 | .1717±.0027.1717\\pm.0027 |
| QQWorld | 114.11±9.39114.11\\pm 9.39 | 48.18±3.5248.18\\pm 3.52 | 1.179±.0311.179\\pm.031 | .1699±.0020.1699\\pm.0020 |
| Energy-Gaussian | 103.69±10.34103.69\\pm 10.34 | 40.40±2.3140.40\\pm 2.31 | 1.161±.0371.161\\pm.037 | .1712±.0019.1712\\pm.0019 |
| VIC moments | 105.05±2.75105.05\\pm 2.75 | 64.58±2.0064.58\\pm 2.00 | 1.308±.1171.308\\pm.117 | .2228±.0157.2228\\pm.0157 |
| Sphere | 95.48±2.1495.48\\pm 2.14 | 33.57±.9333.57\\pm.93 | 1.189±.0251.189\\pm.025 | .1660±.0022.1660\\pm.0022 |
| Student-t5t\_{5} | 84.26±1.0684.26\\pm 1.06 | 30.48±1.2930.48\\pm 1.29 | 1.591±.0931.591\\pm.093 | .2034±.0184.2034\\pm.0184 |
| GMM-Ring | 106.73±2.29106.73\\pm 2.29 | 39.83±1.8639.83\\pm 1.86 | 1.232±.0631.232\\pm.063 | .1756±.0042.1756\\pm.0042 |

Table 37: LeWM epoch 1 𝒟\\mathcal{D}-only versus +SADL under the same official Pure-CEM protocol. Both configurations use a Flash encoder, MATH predictor, shared four-task training, and the same λD\\lambda\_{D} for each Demand Regularizer. Pure-CEM uses 300 samples, 30 iterations, TH=5T\_{H}=5, and RH=5R\_{H}=5 without actor warm-start. Task columns show 𝒟\\mathcal{D}-only success rates (%); macro columns are mean ±\\pm sample SD across three training seeds, each averaged over three evaluation seeds of 100 episodes per task. Δ\\Delta is the difference of the two macro means in percentage points.

| 𝒟\\mathcal{D} | PushT0 | Cube0 | Reacher0 | TwoRoom0 | Macro0 | MacroSADL | Δ\\Delta pp |
| --- | --- | --- | --- | --- | --- | --- | --- |
| SIGReg | 3.44 | 49.89 | 20.00 | 36.44 | 27.44±3.4427.44\\pm 3.44 | 71.56±1.2771.56\\pm 1.27 | +44.12+44.12 |
| VISReg | 53.00 | 55.11 | 27.33 | 55.33 | 47.69±5.1447.69\\pm 5.14 | 71.58±4.6771.58\\pm 4.67 | +23.89+23.89 |
| QQWorld | 19.22 | 52.56 | 18.78 | 40.33 | 32.72±11.2332.72\\pm 11.23 | 74.36±2.9074.36\\pm 2.90 | +41.64+41.64 |
| Energy-Gaussian | 3.78 | 45.11 | 14.78 | 36.89 | 25.14±0.6725.14\\pm 0.67 | 70.25±2.3570.25\\pm 2.35 | +45.11+45.11 |
| VIC moments | 5.67 | 47.44 | 15.56 | 29.56 | 24.56±4.2124.56\\pm 4.21 | 67.53±6.0967.53\\pm 6.09 | +42.97+42.97 |
| Sphere | 34.33 | 54.33 | 23.22 | 47.11 | 39.75±3.5439.75\\pm 3.54 | 75.33±1.3675.33\\pm 1.36 | +35.58+35.58 |
| Student-t5t\_{5} | 3.11 | 45.78 | 13.44 | 36.00 | 24.58±1.7824.58\\pm 1.78 | 62.81±3.9962.81\\pm 3.99 | +38.23+38.23 |
| GMM-Ring | 3.00 | 43.44 | 12.78 | 36.00 | 23.81±3.7123.81\\pm 3.71 | 70.75±1.2370.75\\pm 1.23 | +46.94+46.94 |

## Appendix H Image Classification Evaluation

We test whether the same supply capacity correction helps image representations across long-tailed natural images (ImageNet-LT), galaxies (Galaxy10), small natural images (CIFAR-10), and the Imagenette subset of ImageNet. Each comparison pairs the 𝒟\\mathcal{D}-only baseline with the same model plus SADL, holding the data, architecture, optimization, and evaluation protocol fixed. SADL computes kexck\_{\\mathrm{exc}} and qexcq\_{\\mathrm{exc}} from the mean representation of each image’s augmented views (the _image-mean_ variant) in all four datasets. Table [38](https://arxiv.org/html/2611.21596v2#A8.T38 "Table 38 ‣ Appendix H Image Classification Evaluation ‣ SADL: On the Demand-Supply Geometryof Representation Collapse") reports fixed-epoch classification accuracy: an online head for ImageNet-LT, Galaxy10, and Imagenette, and a held-out ridge readout for CIFAR-10. Each mean and standard deviation is over independent training seeds; the last column counts seeds improved by SADL.

Figure 7: Training trajectories and paired accuracy gains across four image-classification datasets. Top: classification accuracy; bottom: SADL minus the paired baseline, in percentage points. Lines and bands show means and standard deviations over paired training seeds (3, 3, 10, and 7, respectively). ImageNet-LT, Galaxy10, and Imagenette use online heads; CIFAR-10 uses a held-out ridge readout.Table 38: Image-classification accuracy (%). Baseline and SADL use matched training seeds and the same Demand Regularizer. Δ\\Delta is the mean paired gain in percentage points; “wins” counts positive seed-wise differences.

| Dataset (nn) | 𝒟\\mathcal{D} | Epoch | Baseline | +SADL | Δ\\Delta | Wins |
| --- | --- | --- | --- | --- | --- | --- |
| ImageNet-LT (3) | VISReg | 100 | 22.02±0.4122.02\\pm 0.41 | 22.81±0.20\\mathbf{22.81\\pm 0.20} | +0.794+0.794 | 3/3 |
| Galaxy10 (3) | VISReg | 400 | 76.89±0.4576.89\\pm 0.45 | 77.23±0.53\\mathbf{77.23\\pm 0.53} | +0.348+0.348 | 3/3 |
| CIFAR-10 (10) | SIGReg | 1 | 50.81±0.7350.81\\pm 0.73 | 52.64±0.80\\mathbf{52.64\\pm 0.80} | +1.830+1.830 | 10/10 |
|  |  | 10 | 66.87±0.4066.87\\pm 0.40 | 67.76±0.67\\mathbf{67.76\\pm 0.67} | +0.894+0.894 | 9/10 |
|  |  | 50 | 75.16±0.3675.16\\pm 0.36 | 75.84±0.36\\mathbf{75.84\\pm 0.36} | +0.680+0.680 | 9/10 |
|  |  | 100 | 78.50±0.3078.50\\pm 0.30 | 78.52±0.3278.52\\pm 0.32 | +0.026+0.026 | 4/10 |
| Imagenette (7) | SIGReg | 5 | 24.23±1.4924.23\\pm 1.49 | 27.68±1.43\\mathbf{27.68\\pm 1.43} | +3.450+3.450 | 7/7 |
|  |  | 20 | 35.60±4.4835.60\\pm 4.48 | 44.51±3.13\\mathbf{44.51\\pm 3.13} | +8.906+8.906 | 7/7 |
|  |  | 100 | 69.34±1.9969.34\\pm 1.99 | 73.15±1.89\\mathbf{73.15\\pm 1.89} | +3.807+3.807 | 7/7 |
|  |  | 800 | 90.25±0.1790.25\\pm 0.17 | 90.69±0.31\\mathbf{90.69\\pm 0.31} | +0.444+0.444 | 6/7 |

##### ImageNet-LT and Galaxy10.

On ImageNet-LT, ViT-S/8 with VISReg is trained for 100 epochs using a global batch of 256, four 128×128128\\times 128 global crops, and 4,096 projection directions. At epoch 100, SADL improves the matched three-seed online accuracy by 0.7940.794 points. Galaxy10 uses the same backbone and Demand Regularizer; its three-seed gain is 2.2072.207 points at epoch 100 and remains positive at epoch 400 (Table [38](https://arxiv.org/html/2611.21596v2#A8.T38 "Table 38 ‣ Appendix H Image Classification Evaluation ‣ SADL: On the Demand-Supply Geometryof Representation Collapse")). The fixed epoch 400 comparison uses each arm’s own epoch 100 model and optimizer state.

##### CIFAR-10 and Imagenette.

CIFAR-10 pairs a ResNet-18 SIGReg baseline with image-mean SADL and the same held-out ridge readout over ten seeds. The epoch 1 gain is 1.8301.830 points, and nine of ten seeds still improve at epoch 50; by epoch 100 the mean accuracies are nearly equal. The Imagenette baseline follows the LeJEPA ViT-S/8 SIGReg recipe ( [Balestriero & LeCun, 2025](https://arxiv.org/html/2611.21596v2#bib.bib7 "")), with four global views and a global batch of 256. Seven paired seeds show the largest gain at epoch 20 (+8.906+8.906 points), and the gain remains positive at epoch 800 (+0.444+0.444 points). These results show the clearest and most consistent advantage in the early training regime, with improvements also present at the fixed final checkpoint on ImageNet-LT, Galaxy10, and Imagenette.

##### Image-mean statistics.

SADL computes kexck\_{\\mathrm{exc}} and qexcq\_{\\mathrm{exc}} from the mean representation of each image’s augmented views. With nn image means and encoder width dHd\_{H}, the covariance rank is at most

mH=min⁡(n−1,dH)m\_{H}=\\min(n-1,d\_{H}), so the normalization of Equation [3](https://arxiv.org/html/2611.21596v2#S3.E3 "In Excitation 𝐹_exc⁢(𝑈). ‣ 3.2 Three Measurement Functions ‣ 3 Method ‣ SADL: On the Demand-Supply Geometryof Representation Collapse") is active: for ImageNet-LT, n=256n=256, dH=384d\_{H}=384, and γ=9\\gamma=9, giving mH=255m\_{H}=255. The demand capacity and the Supply Regularizer are otherwise exactly those of Section [3](https://arxiv.org/html/2611.21596v2#S3 "3 Method ‣ SADL: On the Demand-Supply Geometryof Representation Collapse"), with ϵ=10−6\\epsilon=10^{-6} and the demand detached. In the matched five-point interpolation sweep, α=0.5\\alpha=0.5 gives the highest epoch 100 online accuracy.

##### Which supply term limits the image representation?

In the ImageNet-LT epoch 100 view-residual replay, transmission can become the smaller supply term (ktr<q<kexck\_{\\mathrm{tr}}<q<k\_{\\mathrm{exc}}; Figure [4](https://arxiv.org/html/2611.21596v2#A6.F4 "Figure 4 ‣ F.3 Independent roles of the two supply capacities ‣ Appendix F Structural Ablations and Mechanism Diagnostics ‣ SADL: On the Demand-Supply Geometryof Representation Collapse")). This motivates retaining both terms in kk; the classification comparisons above use the image-mean protocol.

## Appendix I Matched Backends, Demand, Direct Regularizers, and Sensitivity

Control runs use four-task joint training with three training seeds
(0/42/3072); official evaluation uses seeds 0/1/42 and 100 episodes
per task and evaluation seed. Entries are mean ±\\pm sample SD over
training seeds unless stated otherwise. Original- and optimized-backend
comparisons are reported separately below. Encoder–endpoint
diagnostics are in Appendix [D](https://arxiv.org/html/2611.21596v2#A4 "Appendix D Collapse Phenomenology and Path Diagnosis ‣ SADL: On the Demand-Supply Geometryof Representation Collapse"),
transmission ablations in Appendix [F.3](https://arxiv.org/html/2611.21596v2#A6.SS3 "F.3 Independent roles of the two supply capacities ‣ Appendix F Structural Ablations and Mechanism Diagnostics ‣ SADL: On the Demand-Supply Geometryof Representation Collapse"),
image time-to-target in Appendix [H](https://arxiv.org/html/2611.21596v2#A8 "Appendix H Image Classification Evaluation ‣ SADL: On the Demand-Supply Geometryof Representation Collapse"), and
training cost in Appendix [J](https://arxiv.org/html/2611.21596v2#A10 "Appendix J Computational Cost and Inference Workload ‣ SADL: On the Demand-Supply Geometryof Representation Collapse").

Table 39: Run batches used by the appendix comparisons. Rows from different
batches are not pooled; each comparison is interpreted within its stated batch.

| Batch | Backend and path | λD\\lambda\_{D} | Results using the batch |
| --- | --- | --- | --- |
| Matched backend | MATH/Flash, original INTACT backend | .03 | Table [40](https://arxiv.org/html/2611.21596v2#A9.T40 "Table 40 ‣ I.1 Matched Attention Backend and Training Budget ‣ Appendix I Matched Backends, Demand, Direct Regularizers, and Sensitivity ‣ SADL: On the Demand-Supply Geometryof Representation Collapse"); direct regularizer scan |
| Fast ablation | Flash, optimized attention backend | .03 | transmission sweep and sensitivity tables |
| Ten-seed audit | Flash/MATH LeWM diagnostic recipe | .03 | paired rank-drop, H/ZH/Z, and temporal diagnostics |
| Mechanism audit | Flash, mechanism-audit configuration | .03 | tr-only, gate and potential rows of Table [2](https://arxiv.org/html/2611.21596v2#S4.T2 "Table 2 ‣ Supply Regularizer on 𝐻. ‣ 4.3 Internal ablations ‣ 4 Experiments ‣ SADL: On the Demand-Supply Geometryof Representation Collapse"); Table [46](https://arxiv.org/html/2611.21596v2#A9.T46 "Table 46 ‣ I.3 Direct Regularizers on the Encoder Representation ‣ Appendix I Matched Backends, Demand, Direct Regularizers, and Sensitivity ‣ SADL: On the Demand-Supply Geometryof Representation Collapse") |
| Historical control | MATH 𝒟\\mathcal{D}-only, Flash +SADL | .03 | Appendix [E](https://arxiv.org/html/2611.21596v2#A5 "Appendix E Additional Control Results ‣ SADL: On the Demand-Supply Geometryof Representation Collapse"); long-training reference |

### I.1 Matched Attention Backend and Training Budget

We matched the attention backend and number of updates to check
whether the gains survive under the same training conditions.
Within each model, the four cells share the code path, data order
and evaluation, and only the encoder’s attention backend and the
presence of SADL change. INTACT uses its original attention backend;
LeWM uses the ten-seed-audit recipe, with the three seeds listed
above. Both methods receive the same number of updates. INTACT
uses Direct control and LeWM uses Pure-CEM.

Table 40: Four-task macro success (%), SIGReg as the Demand
Regularizer, three training seeds. Official evaluation uses seeds
0, 1, and 42 and 100 episodes per task and evaluation seed.

| Model | Backend | 𝒟\\mathcal{D}-only Ep. 1 | SADL Ep. 1 | 𝒟\\mathcal{D}-only Ep. 2 | SADL Ep. 2 |
| --- | --- | --- | --- | --- | --- |
| INTACT | MATH | 40.5±8.540.5\\pm 8.5 | 94.9±0.494.9\\pm 0.4 | 70.0±6.170.0\\pm 6.1 | 96.3±0.696.3\\pm 0.6 |
|  | Flash | 45.8±2.645.8\\pm 2.6 | 95.4±0.295.4\\pm 0.2 | 66.1±34.566.1\\pm 34.5 | 96.3±0.196.3\\pm 0.1 |
| LeWM | MATH | 30.9±0.830.9\\pm 0.8 | 63.9±1.263.9\\pm 1.2 | 46.0±6.046.0\\pm 6.0 | 70.4±1.670.4\\pm 1.6 |
|  | Flash | 32.1±4.932.1\\pm 4.9 | 63.4±5.763.4\\pm 5.7 | 31.4±15.831.4\\pm 15.8 | 69.1±2.969.1\\pm 2.9 |

Table 41: Supplemental LeWM MATH, +SADL fixed-probe record. This
run uses three training seeds (0, 42, 3072), whereas the other LeWM rows
in the collapse audit use ten seeds. The row is the MATH-encoder companion
to the Flash+SADL backend comparison.

| Setting | SR (Ep. 1) | N/O/D/C | fHf\_{H} | fZf\_{Z} | erank⁡(H)\\operatorname{erank}(H) | erank⁡(Z)\\operatorname{erank}(Z) | cos¯H\\overline{\\cos}\_{H} | cos¯Z\\overline{\\cos}\_{Z} | LpredL\_{\\rm pred} |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LeWM, MATH, +SADL | 63.9±1.263.9\\pm 1.2 | 3/0/0/03/0/0/0 | .985.985 | .991.991 | 51.751.7 | 51.751.7 | .012.012 | .007.007 | .019.019 |

In every model and backend, SADL at epoch 1 already exceeds
𝒟\\mathcal{D}-only training at epoch 2, reaching a higher success
with half the updates (5,695 vs. 11,390 for INTACT). At epoch 2
the gap is still 24.424.4 to 37.737.7 points. The historical control
results in Appendix [E](https://arxiv.org/html/2611.21596v2#A5 "Appendix E Additional Control Results ‣ SADL: On the Demand-Supply Geometryof Representation Collapse") are separate runs.
For INTACT, SADL’s epoch 1 success with either backend
(94.994.9–95.4%95.4\\%) also exceeds the historical 𝒟\\mathcal{D}-only
MATH result at epoch 10 (91.58%91.58\\%;
Table [21](https://arxiv.org/html/2611.21596v2#A5.T21 "Table 21 ‣ E.2 Official ‣ Appendix E Additional Control Results ‣ SADL: On the Demand-Supply Geometryof Representation Collapse")), with one tenth of
the updates. On the same machine, the SADL+Flash run reaches
95.4%95.4\\% in about 4,4004{,}400 seconds for one epoch, whereas the
𝒟\\mathcal{D}-only MATH run reaches only 70.0%70.0\\% after 16,82016{,}820
seconds for two epochs; the historical epoch-10 result would take
about 84,10084{,}100 seconds by the same timing, roughly 1919 times as
long. These are checkpoint-budget estimates, not measured times to
first reach a common target. Appendix [J](https://arxiv.org/html/2611.21596v2#A10 "Appendix J Computational Cost and Inference Workload ‣ SADL: On the Demand-Supply Geometryof Representation Collapse") gives the
portable-release timing table, separate from these historical
checkpoint-budget estimates.

Table 42: Fixed-probe transmission margins ktr−kexck\_{\\rm tr}-k\_{\\rm exc}
for SADL and exc-only across Supply Regularizer weights. These runs use
INTACT with the optimized attention backend, SIGReg weight 0.030.03, the default BatchNorm
projector, and three training seeds (0, 42, 3072). Entries are
SADL / exc-only; each margin is measured on the held-out probe.

| λS\\lambda\_{S} | Ep. 1 Reacher | Ep. 1 TwoRoom | Ep. 2 Reacher | Ep. 2 TwoRoom |
| --- | --- | --- | --- | --- |
| 0.01 | +.141/+.142+.141/+.142 | +.115/+.115+.115/+.115 | +.119/+.120+.119/+.120 | +.089/+.093+.089/+.093 |
| 0.1 | +.064/+.056+.064/+.056 | +.032/+.017+.032/+.017 | +.060/+.041+.060/+.041 | +.032/+.005+.032/+.005 |
| 0.3 | +.059/+.044+.059/+.044 | +.030/+.010+.030/+.010 | +.056/+.031+.056/+.031 | +.028/−.003+.028/-.003 |
| 1.0 | +.057/+.038+.057/+.038 | +.029/+.002+.029/+.002 | +.055/+.028+.055/+.028 | +.028/−.006+.028/-.006 |

The transmission margin is positive for both methods at most weights.
At λS=0.3\\lambda\_{S}=0.3 and 11, the exc-only TwoRoom margin becomes slightly
negative at epoch 2, while SADL remains positive. This is the same
transmission branch that is selected on a larger fraction of training
minibatches as the Supply Regularizer weight increases.

##### When transmission is the smaller supply term.

Table [43](https://arxiv.org/html/2611.21596v2#A9.T43 "Table 43 ‣ When transmission is the smaller supply term. ‣ I.1 Matched Attention Backend and Training Budget ‣ Appendix I Matched Backends, Demand, Direct Regularizers, and Sensitivity ‣ SADL: On the Demand-Supply Geometryof Representation Collapse") counts, on the training minibatches of SADL runs with λS=0.3\\lambda\_{S}=0.3, how often ktr<kexck\_{\\rm tr}<k\_{\\rm exc}. In the matched exc-only runs, ktr−kexck\_{\\rm tr}-k\_{\\rm exc} on TwoRoom falls to −0.048-0.048 by the end of epoch 2, while SADL keeps it at 0.0000.000. Across seeds 0/42/3072 and two reruns with λS≥0.3\\lambda\_{S}\\geq 0.3, SADL has the higher transmission margin in every run.

Table 43: Fraction of training minibatches on which SADL selects ktrk\_{\\rm tr} (λS=0.3\\lambda\_{S}=0.3; mean over seeds 0/42/3072).

| Stage | PushT | Cube | Reacher | TwoRoom |
| --- | --- | --- | --- | --- |
| Ep. 1, steps 0–2k | 0%0\\% | 0%0\\% | 0%0\\% | 0%0\\% |
| Ep. 1, steps 4k–6k | 14%14\\% | 4%4\\% | 25%25\\% | 45%45\\% |
| Ep. 2, steps 4k–6k | 27%27\\% | 16%16\\% | 44%44\\% | 63%63\\% |

### I.2 Constant versus Adaptive Demand

To isolate the role of adaptive demand, everything except the
demand is identical to SADL: the same supply terms, the same
one-sided Supply Regularizer and the same weight; only the demand
capacity qq is replaced by a constant. For control, INTACT uses
Flash and the fast training path.
The control table is reported in Table [3](https://arxiv.org/html/2611.21596v2#S4.T3 "Table 3 ‣ Adaptive demand. ‣ 4.3 Internal ablations ‣ 4 Experiments ‣ SADL: On the Demand-Supply Geometryof Representation Collapse") in the
main text. The image results are reported separately below because
their evaluation protocols and training-seed counts differ.

Table 44: Image classification accuracy (%), mean ±\\pm SD.
Imagenette uses the online probe at epoch 800 (3 seeds),
ImageNet-LT uses best online accuracy within 100 epochs (3 seeds),
and CIFAR-10 uses validation accuracy at epoch 100 (5 seeds).

| Demand | Imagenette | ImageNet-LT | CIFAR-10 |
| --- | --- | --- | --- |
| Baseline (no SADL) | 90.19±0.2690.19\\pm 0.26 | 22.51±0.4622.51\\pm 0.46 | 78.38±0.1678.38\\pm 0.16 |
| Constant q=0.3q=0.3 | 90.32±0.0390.32\\pm 0.03 | 22.20±0.1522.20\\pm 0.15 | 78.91±0.3578.91\\pm 0.35 |
| Constant q=0.5q=0.5 | 90.49±0.2390.49\\pm 0.23 | 22.60±0.1922.60\\pm 0.19 | 79.06±0.2679.06\\pm 0.26 |
| Constant q=0.68q=0.68 | 90.61±0.4390.61\\pm 0.43 | 23.00±0.0623.00\\pm 0.06 | 78.77±0.4278.77\\pm 0.42 |
| Constant q=0.7q=0.7 | 90.57±0.2390.57\\pm 0.23 | 22.74±0.0922.74\\pm 0.09 | 78.90±0.5578.90\\pm 0.55 |
| Constant q=0.9q=0.9 | 90.66±0.4690.66\\pm 0.46 | 22.68±0.0822.68\\pm 0.08 | 78.75±0.3878.75\\pm 0.38 |
| Adaptive (default, not tuned) | 91.04±0.2291.04\\pm 0.22 | 22.92±0.0722.92\\pm 0.07 | 78.75±0.4778.75\\pm 0.47 |

A tuned constant can match adaptive demand, but the best constant
ranges from 0.50.5 to 0.90.9 across settings: 0.70.7 for SIGReg control,
0.90.9 for VISReg control, 0.90.9 on Imagenette, 0.680.68 on ImageNet-LT,
and 0.50.5 on CIFAR-10. A poor choice gives no gain, as q=0.3q=0.3 on ImageNet-LT (22.20%22.20\\% vs. 22.51%22.51\\%). Adaptive demand needs no separate
threshold search; we do not claim that it always exceeds the best
tuned constant.

### I.3 Direct Regularizers on the Encoder Representation

We compared SADL with three regularizers applied directly to HH,
sweeping the weight of each. The first is the MCR2 expansion
term, maximized with a fixed weight on unit-normalized, uncentered
rows of HH. The second is the always-on coding rate, which maximizes the
same Fexc​(H)F\_{\\rm exc}(H) as SADL with a fixed weight, without demand
and without the one-sided gate. The third is VCReg applied to HH.
All runs use INTACT with Flash, the original attention backend, SIGReg
with weight 0.030.03, and three training seeds. Table [45](https://arxiv.org/html/2611.21596v2#A9.T45 "Table 45 ‣ I.3 Direct Regularizers on the Encoder Representation ‣ Appendix I Matched Backends, Demand, Direct Regularizers, and Sensitivity ‣ SADL: On the Demand-Supply Geometryof Representation Collapse")
gives the complete epoch-1 sweep for this comparison. The separate
mechanism audit in Table [46](https://arxiv.org/html/2611.21596v2#A9.T46 "Table 46 ‣ I.3 Direct Regularizers on the Encoder Representation ‣ Appendix I Matched Backends, Demand, Direct Regularizers, and Sensitivity ‣ SADL: On the Demand-Supply Geometryof Representation Collapse") reports the
exc-only, tr-only, two-sided, one-sided-linear, and 𝒮\\mathcal{S}-only
variants with the four-way outcome of Section [4](https://arxiv.org/html/2611.21596v2#S4 "4 Experiments ‣ SADL: On the Demand-Supply Geometryof Representation Collapse").

Table 45: Epoch 1 four-task macro success (%) for regularizers on
HH, by weight. Parentheses give the worst seed. Outcome counts for the complete scans are given in
Table [46](https://arxiv.org/html/2611.21596v2#A9.T46 "Table 46 ‣ I.3 Direct Regularizers on the Encoder Representation ‣ Appendix I Matched Backends, Demand, Direct Regularizers, and Sensitivity ‣ SADL: On the Demand-Supply Geometryof Representation Collapse").

| Term on HH | Weight | Ep. 1 SR |
| --- | --- | --- |
| SADL, λS​𝒮\\lambda\_{S}\\mathcal{S} | 0.01 (default) | 95.42±0.1795.42\\pm 0.17 (95.25) |
|  | 0.03 | 94.72±0.3494.72\\pm 0.34 (94.33) |
|  | 0.1 | 93.64±0.4693.64\\pm 0.46 (93.17) |
|  | 0.3 | 93.75±0.3793.75\\pm 0.37 (93.50) |
|  | 1 | 93.31±1.9393.31\\pm 1.93 (91.17) |
| MCR2 expansion | 0.03 | 63.47±36.6963.47\\pm 36.69 (23.17) |
|  | 0.1 | 64.69±44.6464.69\\pm 44.64 (13.33) |
|  | 0.2 | 72.36±40.0172.36\\pm 40.01 (26.17) |
|  | 0.3 | 94.75±0.4394.75\\pm 0.43 (94.50) |
|  | 0.5 | 93.61±1.2893.61\\pm 1.28 (92.75) |
|  | 1 | 93.47±0.5493.47\\pm 0.54 (93.08) |
|  | 3 | 90.72±1.1890.72\\pm 1.18 (89.67) |
|  | 10 | 27.30±0.4627.30\\pm 0.46 (27.00) |
| Always-on coding rate | 0.03 | 61.95±34.9361.95\\pm 34.93 (25.00) |
|  | 0.1 | 95.28±0.6295.28\\pm 0.62 (94.92) |
|  | 0.3 | 94.45±0.2194.45\\pm 0.21 (94.25) |
|  | 1 | 91.47±0.5391.47\\pm 0.53 (91.17) |
|  | 3 | 58.83±29.2358.83\\pm 29.23 (28.58) |
| VCReg on HH | 0.01 | 92.33±4.2892.33\\pm 4.28 (87.42) |
|  | 0.03 | 94.56±0.4994.56\\pm 0.49 (94.00) |
|  | 0.1 | 94.75±1.0994.75\\pm 1.09 (93.58) |
|  | 0.3 | 94.19±0.7394.19\\pm 0.73 (93.58) |
|  | 1 | 91.72±1.2291.72\\pm 1.22 (90.58) |

At their best epoch-1 weights, SADL reaches 95.42%95.42\\% and the three direct terms 94.75%94.75\\% to 95.28%95.28\\%.
Regularizing HH directly works when the weight is right, which
supports the diagnosis that the missing correction lies upstream of
ZZ. The difference is how much the result depends on the weight.
Across SADL’s 100-fold range, the worst observed seed is 91.17%91.17\\%;
MCR2 and the always-on coding rate show low-success seeds at the ends of
their ranges, while VCReg remains above 87.42%87.42\\% in this scan.

The default λS=0.01\\lambda\_{S}=0.01 used throughout the control experiments
is also the best of the five SADL weights in this sweep. On the same
machine, SADL adds 0.8%0.8\\% to step time with MATH and 0.5%0.5\\% with
Flash (2%2\\% in the faster ablation path), without a measurable
peak-memory change.

The always-on coding rate uses exactly SADL’s excitation function, so
this pair isolates the demand and the one-sided gate. The correction
strength in Equation [14](https://arxiv.org/html/2611.21596v2#A1.E14 "In Gradient action. ‣ A.6 Gradient Paths and Boundary Behavior ‣ Appendix A Theoretical Derivations and Implementation Details ‣ SADL: On the Demand-Supply Geometryof Representation Collapse") is large when
supply is far below demand and falls to zero once supply reaches
it. A fixed-weight term pushes with the same weight in both states.
The matched one-sided versus two-sided comparison is in
Table [29](https://arxiv.org/html/2611.21596v2#A6.T29 "Table 29 ‣ F.1 Supply branches and Supply Regularizer potentials ‣ Appendix F Structural Ablations and Mechanism Diagnostics ‣ SADL: On the Demand-Supply Geometryof Representation Collapse"): at Ep. 2, CLEAR-LeWM Moderate success is
65.50±0.85%65.50\\pm 0.85\\% versus 61.00±4.86%61.00\\pm 4.86\\% for LeWM and
97.14±0.17%97.14\\pm 0.17\\% versus 93.97±5.76%93.97\\pm 5.76\\% for INTACT.

Table 46: Additional direct-regularizer and mechanism scans. As in Table [2](https://arxiv.org/html/2611.21596v2#S4.T2 "Table 2 ‣ Supply Regularizer on 𝐻. ‣ 4.3 Internal ablations ‣ 4 Experiments ‣ SADL: On the Demand-Supply Geometryof Representation Collapse"), best is the best per-weight mean and
worst is the lowest single seed. N/O/D/C
counts are aggregated over the seeds and weights in each scan and use
the Ep. 2 four-way outcome definition.

| Variant | Weight or audit setting | Ep. 1 SR (best / worst) | N/O/D/C |
| --- | --- | --- | --- |
| SADL | λS=0.01\\lambda\_{S}=0.01–11 | 95.42/91.1795.42/91.17 | 15/0/0/015/0/0/0 |
| exc-only | λS=0.3,1\\lambda\_{S}=0.3,1 | 93.08/91.1793.08/91.17 | 6/0/0/06/0/0/0 |
| tr-only | mechanism audit, λS=0.01\\lambda\_{S}=0.01 | 47.94/23.3347.94/23.33 | 1/0/0/21/0/0/2 |
| Two-sided u2u^{2} (no gate) | mechanism audit | 95.64/88.4295.64/88.42 | 3/0/0/03/0/0/0 |
| One-sided linear \[u\]+\[u\]\_{+} | mechanism audit | 95.31/94.7595.31/94.75 | 3/0/0/03/0/0/0 |
| 𝒮\\mathcal{S}-only | mechanism audit | 45.69/33.3345.69/33.33 | 1/0/2/01/0/2/0 |
| Always-on coding rate | full scan | – | 11/2/1/111/2/1/1 |
| MCR2 expansion | full scan | – | 18/5/1/018/5/1/0 |
| VCReg on HH | full scan | – | 15/0/0/015/0/0/0 |

### I.4 Sensitivity of Performance and Bottleneck Diagnosis

We varied the ridge coefficient ρ\\rho over two orders of
magnitude and the SNR coefficient γ\\gamma over one. We did this
at the default weight and at λS=0.3\\lambda\_{S}=0.3, where the
transmission term is active (INTACT, SIGReg, optimized attention backend, three
training seeds). For each setting we report success, how often
ktrk\_{\\rm tr} is selected, and the demand capacity reached.

Table 47: Sensitivity at the default weight λS=0.01\\lambda\_{S}=0.01.
Selection entries are fractions, not percentages. At
ρ=10−2\\rho=10^{-2}, TwoRoom selection fractions are 0.76/0.81 at
epochs 1/2. The last column gives the range across four tasks.

| Setting | Ep. 1 SR | Ep. 2 SR | ktrk\_{\\rm tr} selected, Ep. 1/2 | qq, Ep. 2 |
| --- | --- | --- | --- | --- |
| Default (ρ=10−3,γ=9\\rho=10^{-3},\\gamma=9) | 94.9±0.894.9\\pm 0.8 | 96.5±0.296.5\\pm 0.2 | 0 / 0 | .736–.752 |
| ρ=10−4\\rho=10^{-4} | 95.0±0.295.0\\pm 0.2 | 96.5±0.196.5\\pm 0.1 | 0 / 0 | .735–.751 |
| ρ=10−2\\rho=10^{-2} | 95.1±1.195.1\\pm 1.1 | 96.1±0.596.1\\pm 0.5 | .37 / .43 | .733–.753 |
| γ=3\\gamma=3 | 94.9±0.294.9\\pm 0.2 | 96.3±0.496.3\\pm 0.4 | 0 / 0 | .771–.781 |
| γ=27\\gamma=27 | 95.3±0.495.3\\pm 0.4 | 96.6±0.696.6\\pm 0.6 | 0 / 0 | .718–.740 |

Table 48: Sensitivity to ρ\\rho at λS=0.3\\lambda\_{S}=0.3, where the
transmission term is active. Selection entries are fractions.

| Ridge ρ\\rho | Ep. 1 SR | Ep. 2 SR | ktrk\_{\\rm tr} selected, Ep. 1/2 |
| --- | --- | --- | --- |
| 10−410^{-4} | 93.56±0.6193.56\\pm 0.61 | 95.67±0.6395.67\\pm 0.63 | 0 / .01 |
| 10−310^{-3} (default) | 93.11±0.6793.11\\pm 0.67 | 95.81±0.3295.81\\pm 0.32 | .33 / .35 |
| 10−210^{-2} | 93.47±1.0193.47\\pm 1.01 | 95.72±0.4195.72\\pm 0.41 | 1.00 / .97 |

Final success changes little with either coefficient: across these
eight settings, epoch 2 success stays between 95.67%95.67\\% and
96.6%96.6\\%. The bottleneck diagnosis does depend on ρ\\rho.
At λS=0.3\\lambda\_{S}=0.3, ktrk\_{\\rm tr} is selected on almost no
minibatches, on a third of them, or on almost all of them for
ρ=10−4\\rho=10^{-4}, 10−310^{-3}, and 10−210^{-2}. The ridge sets how
small the variance of a direction can be before it stops counting
as transmitted, so a larger ρ\\rho makes FtrF\_{\\rm tr} stricter.
The direction of the update therefore changes with ρ\\rho,
while final success changes little. These are retrained
configurations.

### I.5 Finite-Batch Capacity Normalization

The capacity normalization matters when N−1N-1 is smaller than the
feature dimension. The original implementation divided the excitation function
by dU​log⁡(1+γ)d\_{U}\\log(1+\\gamma). At most N−1N-1 directions can vary in a
batch of NN samples, so we use
mU​log⁡(1+γ​dU/mU)m\_{U}\\log(1+\\gamma d\_{U}/m\_{U}) with mU=min⁡(dU,N−1)m\_{U}=\\min(d\_{U},N-1), and the
analogous dimension m=min⁡(dH,dZ,N−1)m=\\min(d\_{H},d\_{Z},N-1) for FtrF\_{\\rm tr}.
In control, N−1N-1 exceeds the feature dimensions, so the two
normalizations are identical and none of the control results
change. In the image-mean variant they differ: on ImageNet-LT,
for example, a batch has 256 image means and dH=384d\_{H}=384.
Table [49](https://arxiv.org/html/2611.21596v2#A9.T49 "Table 49 ‣ I.5 Finite-Batch Capacity Normalization ‣ Appendix I Matched Backends, Demand, Direct Regularizers, and Sensitivity ‣ SADL: On the Demand-Supply Geometryof Representation Collapse") compares the paired gains over
the baseline under both normalizations.

Table 49: Paired gain of SADL over the baseline (accuracy points)
under the two normalizations. Parentheses count seeds with a
positive gain where available. ImageNet-LT uses the online probe.

| Normalization | ImageNet-LT | Galaxy10, epoch 400 | CIFAR-10 | Imagenette, epoch 800 |
| --- | --- | --- | --- | --- |
| Original: dU​log⁡(1+γ)d\_{U}\\log(1+\\gamma) | +.794 (3/3) | +.348 (3/3) | +.026 (4/10) | +.444 (6/7) |
| Finite batch: mU​log⁡(1+γ​dU/mU)m\_{U}\\log(1+\\gamma d\_{U}/m\_{U}) | +.694 | +.470 (2/3) | +.186 (7/10) | +.401 (6/7) |

The mean gain keeps its sign on all four datasets, and its size
changes by at most 0.160.16 points. The fixed-epoch image table
(Table [38](https://arxiv.org/html/2611.21596v2#A8.T38 "Table 38 ‣ Appendix H Image Classification Evaluation ‣ SADL: On the Demand-Supply Geometryof Representation Collapse")) retains the original
normalization; Table [49](https://arxiv.org/html/2611.21596v2#A9.T49 "Table 49 ‣ I.5 Finite-Batch Capacity Normalization ‣ Appendix I Matched Backends, Demand, Direct Regularizers, and Sensitivity ‣ SADL: On the Demand-Supply Geometryof Representation Collapse") reports the
normalization comparison separately. For CIFAR-10, nine of ten seeds
are ahead by epoch 50 (+1.830+1.830, +0.894+0.894, and +0.680+0.680 points at
epochs 1, 10, and 50; Table [38](https://arxiv.org/html/2611.21596v2#A8.T38 "Table 38 ‣ Appendix H Image Classification Evaluation ‣ SADL: On the Demand-Supply Geometryof Representation Collapse")), and the
finite-batch normalization leaves a +0.19+0.19-point gain at epoch 100
on seven of ten seeds.

##### Time to target accuracy.

Table [50](https://arxiv.org/html/2611.21596v2#A9.T50 "Table 50 ‣ Time to target accuracy. ‣ I.5 Finite-Batch Capacity Normalization ‣ Appendix I Matched Backends, Demand, Direct Regularizers, and Sensitivity ‣ SADL: On the Demand-Supply Geometryof Representation Collapse") gives the number of updates needed to reach a fraction of the final baseline accuracy (median over seeds). On CIFAR-10, SADL reaches the 80%80\\% target with about 17%17\\% fewer updates but does not reach the final baseline accuracy sooner in these five-seed runs.

Table 50: Updates (thousands) to reach a given fraction of the final baseline accuracy (median over seeds: 3 on Imagenette and ImageNet-LT, 5 on CIFAR-10), and the speed-up of SADL (baseline updates / SADL updates). One epoch is 36 updates on Imagenette, 452 on ImageNet-LT, and 195 on CIFAR-10.

| Dataset |  | 50%50\\% | 80%80\\% | 90%90\\% | 100%100\\% |
| --- | --- | --- | --- | --- | --- |
| Imagenette | baseline | 0.90.9 | 3.83.8 | 7.07.0 | 23.223.2 |
|  | SADL | 0.8\\mathbf{0.8} | 3.2\\mathbf{3.2} | 5.8\\mathbf{5.8} | 17.8\\mathbf{17.8} |
|  | speed-up | 1.1×1.1\\times | 1.2×1.2\\times | 1.2×1.2\\times | 1.3×1.3\\times |
| ImageNet-LT | baseline | 11.311.3 | 27.127.1 | 34.834.8 | reached by 2 of 3 seeds |
|  | SADL | 9.9\\mathbf{9.9} | 23.5\\mathbf{23.5} | 31.2\\mathbf{31.2} | 42.9\\mathbf{42.9} (3 of 3 seeds) |
|  | speed-up | 1.1×1.1\\times | 1.2×1.2\\times | 1.1×1.1\\times | only SADL reaches it on every seed |
| CIFAR-10 | baseline | 0.20.2 | 1.21.2 | 3.73.7 | 16.616.6 |
|  | SADL | 0.20.2 | 1.0\\mathbf{1.0} | 3.5\\mathbf{3.5} | 17.017.0 |
|  | speed-up | 1.0×1.0\\times | 1.2×1.2\\times | 1.1×1.1\\times | 1.0×1.0\\times |

### I.6 Encoder and Endpoint Ranks after Ten Epochs

We also checked whether the encoder–endpoint gap persists after
longer training. With joint training and SIGReg, 𝒟\\mathcal{D}-only LeWM reaches
erank⁡(Z)=83.8\\operatorname{erank}(Z)=83.8 at epoch 10 while
erank⁡(H)=31.8\\operatorname{erank}(H)=31.8; with SADL they are 86.286.2 and
81.381.3. For INTACT the values are 79.379.3 and 30.030.0 without and
87.787.7 and 74.874.8 with SADL. These historical joint runs use a
MATH encoder for 𝒟\\mathcal{D}-only and Flash for SADL.
Table [40](https://arxiv.org/html/2611.21596v2#A9.T40 "Table 40 ‣ I.1 Matched Attention Backend and Training Budget ‣ Appendix I Matched Backends, Demand, Direct Regularizers, and Sensitivity ‣ SADL: On the Demand-Supply Geometryof Representation Collapse") provides
the matched-backend test.

## Appendix J Computational Cost and Inference Workload

### J.1 Training Runtime and Memory

We measure native and portable implementations of LeWM and INTACT on H20-3e and H200 GPUs. Native implementations use MATH attention for both encoder and predictor. All arms use SIGReg 0.030.03; SADL uses weight 0.010.01 when enabled. Each reported cell uses three independent 40-update runs, BF16, batch size 256 per task, history 3, eight frames, seed 42, and 10 workers per task. PushT uses one GPU and four-task training uses one GPU per task with Gloo; both use a constant learning rate of 5×10−45\\times 10^{-4}. Both implementations use the original data without a decoded-image dataset cache. Software is PyTorch 2.7.1+cu128, Triton 3.3.1, and Lightning 2.6.4; driver versions are 550.127.08 on H20/H200.

Table 51: Training time and peak device memory. B: native SIGReg-only; N: native SIGReg+SADL; P: portable SIGReg+SADL. Step time is mean ±\\pm sample SD in ms; peak memory is the mean in GiB/card. Each entry uses three independent launches.

|     |     |     |     |     |
| --- | --- | --- | --- | --- |
| Model / workload | Step B | Step N | Step P | Peak B/N/P |
| H20 (H20-3e) |
| LeWM / PushT | ±48.561351.01\\!\\pm\\!48.56 | ±16.561415.10\\!\\pm\\!16.56 | ±11.95350.79\\!\\pm\\!11.95 | 21.49/21.65/12.10 |
| LeWM / 4 tasks | ±297.751751.89\\!\\pm\\!297.75 | ±64.751569.79\\!\\pm\\!64.75 | ±16.90417.44\\!\\pm\\!16.90 | 22.16/22.17/12.35 |
| INTACT / PushT | ±203.111487.99\\!\\pm\\!203.11 | ±130.031455.16\\!\\pm\\!130.03 | ±18.88355.99\\!\\pm\\!18.88 | 21.51/21.67/12.73 |
| INTACT / 4 tasks | ±259.331620.28\\!\\pm\\!259.33 | ±89.541468.83\\!\\pm\\!89.54 | ±358.90625.43\\!\\pm\\!358.90 | 22.57/22.58/12.62 |
| H200 |
| LeWM / PushT | ±18.03931.77\\!\\pm\\!18.03 | ±42.26934.92\\!\\pm\\!42.26 | ±0.09149.01\\!\\pm\\!0.09 | 21.72/21.88/12.42 |
| LeWM / 4 tasks | ±68.801154.90\\!\\pm\\!68.80 | ±114.641108.45\\!\\pm\\!114.64 | ±0.80205.58\\!\\pm\\!0.80 | 22.39/22.40/12.58 |
| INTACT / PushT | ±23.07929.10\\!\\pm\\!23.07 | ±4.36933.92\\!\\pm\\!4.36 | ±43.64198.10\\!\\pm\\!43.64 | 21.74/21.90/12.42 |
| INTACT / 4 tasks | ±45.011211.28\\!\\pm\\!45.01 | ±50.771048.06\\!\\pm\\!50.77 | ±5.43207.34\\!\\pm\\!5.43 | 22.80/22.80/12.85 |

Step time is (t30−t10)/20(t\_{30}-t\_{10})/20, using the slowest rank for four tasks. Device memory is sampled every 500 ms; we take each run’s maximum over participating GPUs, then average across launches. Comparisons use the same GPU model and host; concurrent blocks have separate GPUs but share CPU/storage resources. One H20 single-task INTACT repetition changed GPU index between arms. Incomplete or GPU-contaminated H20/H200 runs are excluded.

B/N comparisons keep the attention backend fixed. N/P comparisons hold the objective fixed and include attention-backend and execution changes; the portable path omits native diagnostic probes. B/P comparisons measure the overall implementation difference. Startup, compilation before step 10, and checkpoint writing outside the interval are excluded. These short runs do not measure full-epoch time or establish equal final task performance.

### J.2 Search Workload of the Control Interfaces

INTACT’s Direct interface performs no candidate-action search.
The official records for the alternative endpoint
experiments contain zero candidate-action evaluations
and zero planning-cost calls.
LeWM Pure-CEM uses 300 candidates per iteration and
30 iterations, corresponding to 9,000 candidate evaluations
per planning invocation.

SADL adds a training-only objective and retains these
existing control interfaces.
It introduces no additional inference network or
candidate-search procedure.
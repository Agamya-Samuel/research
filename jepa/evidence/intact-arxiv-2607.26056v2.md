# INTACT: Isomorphic Intent-to-Action Learning   for Search-Free World Models

Junhan SunQizhao Geng
Jiawei Du
Haoyan Xu
Yuchen Wang
Mingzhe Liu
Qiaozhi Wang
Guangxin Yang
Zengxiang Huang
Haoyang Luo
Jianjie Chen
Haifeng Zhang
Zhengdong Hong
Jingjing Wang
Yuke Zhu
Yigui Feng
Zhexiong Wang
Fanrong Dong
Hao Zhao
Guofeng Zhang
Affiliation: State Key Laboratory of CAD&CG, Zhejiang University RoboParty Lab AIR, Tsinghua University InSpatio \*Joint second authors †Corresponding authors

###### Abstract

Latent world models learn how actions change the world, while goal-conditioned
control typically requires solving the inverse problem at deployment: sample
candidate actions, predict their outcomes, and search for those that reach the
goal. We ask whether this expensive online search is necessary, or whether the
inverse can instead be learned during world-model training. We introduce
INTACT (INtent-To-ACTion), which learns an executable
latent intent space from reward-free, action-labeled trajectories. Each
demonstrated action is paired with two complementary intents: a physically
grounded local transition and a future goal available before acting. A single
shared intent-to-action operator is trained on both, allowing local inverse
supervision to shape action-relevant representations while transferring the
same action semantics to goal-conditioned control. In _Direct_ mode, the operator maps a visual goal to an action plan without search. Across four visual-control tasks, INTACT achieves 95.61% macro success
with search-free control after only one epoch of end-to-end training, while
reducing planner-side latency by about 𝟑𝟎𝟎×\\bm{300\\times} relative to CEM-based
control. Optional local verification raises success to 96.58% using only 384
candidates instead of 9,000. Ablations show that neither local nor goal
supervision alone matches the shared construction, and representation
diagnostics strongly correlate learned action structure with control success.
Without real-world fine-tuning, simulation-trained INTACT further achieves
60% success on unseen real-robot scenes.

††aftertitle: ![[Uncaptioned image]](https://arxiv.org/html/2607.26056v2/teaser_geometry_c024.png)Fig. 1: INTACT turns latent intent into direct control. The teaser
compares search-first LeWM control with INTACT’s shared intent-to-action
interface across four visual domains. Direct mode produces a plan without search; a plan-centered verifier uses 384 candidate slots compared with
9,000 in the ×30300\\!\\times\\!30 baseline. The Cube inset shows a
shared-encoder E5 example, while the right-hand comparison uses task-specific
models. Tables [IV](https://arxiv.org/html/2607.26056v2#S4 "IV Experiments ‣ INTACT: Isomorphic Intent-to-Action Learningfor Search-Free World Models")– [IV-C](https://arxiv.org/html/2607.26056v2#S4.SS3 "IV-C RQ2: Does the Shared Construction Matter? ‣ IV Experiments ‣ INTACT: Isomorphic Intent-to-Action Learningfor Search-Free World Models") report the quantitative results.

## I Introduction

Latent world models learn a forward conditional: given a visual state and an
action, predict what happens next. Goal-conditioned control then numerically
inverts this map by proposing action sequences, rolling them through the
model, and retaining those that approach a goal
\[ [1](https://arxiv.org/html/2607.26056v2#bib.bib1 ""), [2](https://arxiv.org/html/2607.26056v2#bib.bib2 ""), [3](https://arxiv.org/html/2607.26056v2#bib.bib3 ""), [4](https://arxiv.org/html/2607.26056v2#bib.bib4 "")\]. The
cross-entropy method (CEM) and model predictive path integral (MPPI) control
both begin deployment from generic action distributions and become
task-directed only after repeated rollout, scoring, and refitting
\[ [5](https://arxiv.org/html/2607.26056v2#bib.bib5 ""), [6](https://arxiv.org/html/2607.26056v2#bib.bib6 "")\]. The model learns what a supplied action
will do, but not which action should realize a requested latent change.

The missing supervision already exists in offline trajectories. Even without
rewards or ordered task labels, every action-labeled transition reveals a
state-conditioned motion intent and an action that realizes it. We use that
observation to jointly train the visual representation, forward predictor, and
an intent-conditioned action distribution. The same intent construction is
available from a goal image at deployment, so the learned latent becomes an
action-intent generation space rather than only a
trajectory-scoring space.

![Refer to caption](https://arxiv.org/html/2607.26056v2/multitask_panel_c033_rgb_frames_pdf14.png)Fig. 2: INTACT training and proposal generation. Four visual domains
share one encoder and retain task-specific predictor pairs. Within each
domain, local intent zt+1−ztz\_{t+1}-z\_{t} and detached goal intent
sg⁡(zg)−zt\\operatorname{sg}(z\_{g})-z\_{t} enter the same four-slot INTACT action operator and supervise the
same action block. At deployment, the goal-conditioned mean produces the
first block in Direct mode before any Forward call. Forward recurrence
constructs later blocks, a configured prefix of which may execute before
replanning, and supports optional verification.

INTACT trains attached local and detached goal intents through one shared
action operator (Fig. [2](https://arxiv.org/html/2607.26056v2#S1.F2 "Fig. 2 ‣ I Introduction ‣ INTACT: Isomorphic Intent-to-Action Learningfor Search-Free World Models")). At deployment, the operator emits
the first action block before any Forward call; Forward recurrence begins only
after that block, constructs later blocks executed according to the receding
horizon, and supports the optional verifier. The key asymmetry is that the physical successor
zt+1z\_{t+1} is a valid inverse condition but is unavailable before acting,
whereas a future goal zgz\_{g} is available but is not a one-step physical
successor. INTACT uses one nonlinear action operator for both condition
families and routes endpoint gradients according to their physical and
deployment roles. The two calls are structurally isomorphic: they share the
typed input graph, parameters, and action-law codomain, while their endpoint
coordinates need not coincide.

Joint training lets action likelihood preserve controllable distinctions in
the RGB latent. At deployment, the current goal-conditioned mean produces the
first action block directly. Subsequent actor calls use Forward-predicted
latents to construct the rest of the plan, whose configured prefix is executed
before replanning. The same rollout supports a small optional verification
budget.

Our contributions are:

- •


We train one action model on attached one-step and detached goal
intents through structurally identical inputs and asymmetric endpoint
gradients. Shared action supervision promotes action-aligned latent
structure without requiring endpoint coordinates to coincide.

- •


We provide zero-candidate Direct control and an optional 384-slot
local-search mode for higher task-specific success. Their planner-side
latencies are approximately 1/3001/300 and 1/71/7 of actor-on CEM, respectively.

- •


Our end-to-end isomorphic-input training supports both task-specific
and task-unified models, jointly improving the representation and action map
without a separate frozen-encoder stage. With only 1/101/10 of LeWM’s
training epochs, INTACT-Guarded A reaches 96.58% macro success on the
four-task LeWM suite (Table [IV](https://arxiv.org/html/2607.26056v2#S4 "IV Experiments ‣ INTACT: Isomorphic Intent-to-Action Learningfor Search-Free World Models")).


## II Related Work

Latent world models.
PlaNet learns a compact belief state for online planning, Dreamer improves a
policy through imagined trajectories, and TD-MPC2 combines latent consistency
with value and policy learning
\[ [1](https://arxiv.org/html/2607.26056v2#bib.bib1 ""), [7](https://arxiv.org/html/2607.26056v2#bib.bib7 ""), [2](https://arxiv.org/html/2607.26056v2#bib.bib2 "")\].
Reconstruction-free models instead predict future embeddings. DINO-WM and
V-JEPA 2-AC plan over frozen pretrained visual features, while LeWorldModel
(LeWM) trains its encoder and predictor end-to-end with Gaussian regularization
\[ [3](https://arxiv.org/html/2607.26056v2#bib.bib3 ""), [8](https://arxiv.org/html/2607.26056v2#bib.bib8 ""), [9](https://arxiv.org/html/2607.26056v2#bib.bib9 ""), [4](https://arxiv.org/html/2607.26056v2#bib.bib4 "")\].
PLDM studies reward-free latent planning; C-JEPA exposes compact object-level
state through object-level masking; and Fast-LeWM predicts action-prefix futures in
parallel \[ [10](https://arxiv.org/html/2607.26056v2#bib.bib10 ""), [11](https://arxiv.org/html/2607.26056v2#bib.bib11 ""), [12](https://arxiv.org/html/2607.26056v2#bib.bib12 "")\]. Qantara unifies
latent planning, behavior cloning, and video-inverse control, whereas FF-JEPA
uses an action-free latent planner to propose subgoals
\[ [13](https://arxiv.org/html/2607.26056v2#bib.bib13 ""), [14](https://arxiv.org/html/2607.26056v2#bib.bib14 "")\]. Progress-JEPA learns directed temporal
progress, and Traj-LeWM augments endpoint distance with a trajectory-level cost
\[ [15](https://arxiv.org/html/2607.26056v2#bib.bib15 ""), [16](https://arxiv.org/html/2607.26056v2#bib.bib16 "")\]. INTACT instead learns the inverse
execution interface jointly with the world model: its goal call emits the
next action block without CEM-style search.

Action-aligned and goal-conditioned representations.
Inverse-dynamics objectives can focus visual representations on controllable
structure, while invariance, bisimulation, and exogenous-noise filtering
provide complementary state abstractions
\[ [17](https://arxiv.org/html/2607.26056v2#bib.bib17 ""), [18](https://arxiv.org/html/2607.26056v2#bib.bib18 ""), [19](https://arxiv.org/html/2607.26056v2#bib.bib19 ""), [20](https://arxiv.org/html/2607.26056v2#bib.bib20 ""), [21](https://arxiv.org/html/2607.26056v2#bib.bib21 ""), [22](https://arxiv.org/html/2607.26056v2#bib.bib22 "")\].
SMWM and Delta-JEPA co-train local inverse decoders with JEPA predictors: the
former decodes adjacent endpoints, while the latter decodes their displacement.
PSG-JEPA instead adds training-only grounding of individual latents in physical
state and latent pairs in state change
\[ [23](https://arxiv.org/html/2607.26056v2#bib.bib23 ""), [24](https://arxiv.org/html/2607.26056v2#bib.bib24 ""), [25](https://arxiv.org/html/2607.26056v2#bib.bib25 "")\]. RIG imagines visual
goals and GCSL hindsight-relabels achieved futures for goal-conditioned policies
\[ [26](https://arxiv.org/html/2607.26056v2#bib.bib26 ""), [27](https://arxiv.org/html/2607.26056v2#bib.bib27 "")\]. Unified World Models jointly diffuse video
and action, whereas DreamGen infers pseudo-actions from generated video for
policy learning \[ [28](https://arxiv.org/html/2607.26056v2#bib.bib28 ""), [29](https://arxiv.org/html/2607.26056v2#bib.bib29 "")\]. INTACT makes this
connection internal to the world model: one shared operator uses an attached
one-step endpoint to shape the encoder and a detached future endpoint as the
same operator’s deployable request.

Amortized and hierarchical planning.
UPN differentiates through latent plans, while Diffuser and BESO use iterative
generative inference \[ [30](https://arxiv.org/html/2607.26056v2#bib.bib30 ""), [31](https://arxiv.org/html/2607.26056v2#bib.bib31 ""), [32](https://arxiv.org/html/2607.26056v2#bib.bib32 "")\].
iCEM improves sample reuse but remains an online trajectory optimizer. MBOP,
GLAMOR, Biased-MPPI, and PRISM instead guide online candidates with learned
policies, inverse models, ancillary controllers, or state-conditioned priors
\[ [33](https://arxiv.org/html/2607.26056v2#bib.bib33 ""), [34](https://arxiv.org/html/2607.26056v2#bib.bib34 ""), [35](https://arxiv.org/html/2607.26056v2#bib.bib35 ""), [36](https://arxiv.org/html/2607.26056v2#bib.bib36 ""), [37](https://arxiv.org/html/2607.26056v2#bib.bib37 "")\]. GC-IDM decodes frozen LeWM embeddings
directly, whereas LePlanner iteratively refines action sequences through a
frozen predictor \[ [38](https://arxiv.org/html/2607.26056v2#bib.bib38 ""), [39](https://arxiv.org/html/2607.26056v2#bib.bib39 "")\]. Structured 4D and
HWM reduce long-horizon search with learned subgoals or temporal hierarchy
\[ [40](https://arxiv.org/html/2607.26056v2#bib.bib40 ""), [41](https://arxiv.org/html/2607.26056v2#bib.bib41 "")\]. INTACT instead amortizes control into
the end-to-end world-model objective itself: Direct uses no candidates, while
Guarded adds optional local verification.

## III Method

### III-AProblem Setting and Window Protocol

Figure [2](https://arxiv.org/html/2607.26056v2#S1.F2 "Fig. 2 ‣ I Introduction ‣ INTACT: Isomorphic Intent-to-Action Learningfor Search-Free World Models") gives the complete training/deployment map. For
domain τ\\tau, let the offline data contain pixel–action trajectories
𝒟τ={(𝒐i,sτ,𝒖i,sτ)}\\mathcal{D}^{\\tau}=\\{(\\bm{o}\_{i,s}^{\\tau},\\bm{u}\_{i,s}^{\\tau})\\}. We group
B=5B=5 primitive controls into
𝒂s=\[𝒖B​s;…;𝒖B​s+B−1\]\\bm{a}\_{s}=\[\\bm{u}\_{Bs};\\ldots;\\bm{u}\_{Bs+B-1}\] and encode
zs=Eθ​(os)∈ℝdz\_{s}=E\_{\\theta}(o\_{s})\\in\\mathbb{R}^{d}.

Training uses eight-frame clips zt:t+Tz\_{t:t+T} with T=7T=7. Every clip supplies
all seven adjacent Forward targets. At each j∈{0,…,T−1}j\\in\\{0,\\ldots,T-1\\}, the same
demonstrated block at+ja\_{t+j} also supervises one local and one fixed-terminal
goal call, with zg=zt+Tz\_{g}=z\_{t+T}. Thus both action objectives use all seven
transitions (the 7/7 protocol). Let as−a\_{s}^{-} denote the block preceding the
actor target. For j>0j>0, at+j−=at+j−1a\_{t+j}^{-}=a\_{t+j-1}; at j=0j=0, an interior clip
uses its true preceding block. At an episode boundary, only unavailable
primitive-action history is filled with raw zeros before normalization.

The causal Forward Predictor uses a maximum history of N=3N=3. With
nj=min⁡{N,j+1}n\_{j}=\\min\\{N,j+1\\}, latent prediction and sketched isotropic Gaussian
regularization (SIGReg) give

|     |     |     |     |     |
| --- | --- | --- | --- | --- |
|  | z^t+j+1\\displaystyle\\widehat{z}\_{t+j+1} | =Fϕτ(zt+j−nj+1:t+j,Aωτ(at+j−nj+1:t+j)),\\displaystyle=F\_{\\phi\_{\\tau}}\\!\\left(z\_{t+j-n\_{j}+1:t+j},A\_{\\omega\_{\\tau}}(a\_{t+j-n\_{j}+1:t+j})\\right), |  |
|  | ℒworldτ\\displaystyle\\mathcal{L}\_{\\rm world}^{\\tau} | =1T​∑j=0T−1𝔼⁡\[‖z^t+j+1−zt+j+1‖22/d\]+λsigτ​ℛSIGτ.\\displaystyle=\\frac{1}{T}\\sum\_{j=0}^{T-1}\\mathbb{E}\\!\\left\[\\\|\\widehat{z}\_{t+j+1}-z\_{t+j+1}\\\|\_{2}^{2}/d\\right\]+\\lambda\_{\\rm sig}^{\\tau}\\mathcal{R}\_{\\rm SIG}^{\\tau}. |  | (1) |

The first two transitions therefore use the available one and two
latent–action pairs; later transitions use the latest three. Missing latent
history is neither repeated nor padded. This objective models how a supplied
action changes the latent, but does not infer an action from a goal request.

### III-BLocal and Goal Intent

At a fixed current latent zz, let pE⋆​(a∣z,y)p\_{E}^{\\star}(a\\mid z,y) be the expert
one-block action law for a supported endpoint yy. We call yy and y′y^{\\prime}
action-equivalent at zz when

|     |     |     |
| --- | --- | --- |
|  | y∼zy′⟺pE⋆(⋅∣z,y)=pE⋆(⋅∣z,y′).y\\sim\_{z}y^{\\prime}\\quad\\Longleftrightarrow\\quad p\_{E}^{\\star}(\\,\\cdot\\mid z,y)=p\_{E}^{\\star}(\\,\\cdot\\mid z,y^{\\prime}). |  |

Action equivalence concerns the conditional action law: equivalent endpoints
need not coincide in latent space. For example, two distant goals may require
the same first action before a doorway and diverge only after a junction. We
use mz​(y)=y−zm\_{z}(y)=y-z as an endpoint coordinate and
instantiate the two roles as

|     |     |     |     |
| --- | --- | --- | --- |
|  | mslocal=zs+1−zs,msgoal=sg⁡(zg)−zs.m\_{s}^{\\rm local}=z\_{s+1}-z\_{s},\\qquad m\_{s}^{\\rm goal}=\\operatorname{sg}(z\_{g})-z\_{s}. |  | (2) |

The observed successor zs+1z\_{s+1} provides a physically grounded endpoint and
remains attached to the encoder. The terminal goal zgz\_{g} is available before
acting but need not be a one-step successor. We therefore stop gradients
through zgz\_{g} only in msgoalm\_{s}^{\\rm goal}; zsz\_{s} and the role-shared action
operator remain trainable.

One conditional operator GητG\_{\\eta\_{\\tau}} represents
pητ​(a∣z,m,a−)p\_{\\eta\_{\\tau}}(a\\mid z,m,a^{-}) for both endpoint families and is trained by
the paired proper likelihood

|     |     |     |     |     |
| --- | --- | --- | --- | --- |
|  | ℒI2Aτ\\displaystyle\\mathcal{L}\_{\\rm I2A}^{\\tau} | =λinv​𝔼​\[−log⁡pητ​(as∣zs,mslocal,as−)\]\\displaystyle=\\lambda\_{\\rm inv}\\mathbb{E}\[-\\log p\_{\\eta\_{\\tau}}(a\_{s}\\mid z\_{s},m\_{s}^{\\rm local},a\_{s}^{-})\] |  |
|  |  | +λgoal​𝔼​\[−log⁡pητ​(as∣zs,msgoal,as−)\].\\displaystyle\\quad+\\lambda\_{\\rm goal}\\mathbb{E}\[-\\log p\_{\\eta\_{\\tau}}(a\_{s}\\mid z\_{s},m\_{s}^{\\rm goal},a\_{s}^{-})\]. |  | (3) |

Equation ( [3](https://arxiv.org/html/2607.26056v2#S3.E3 "In III-B Local and Goal Intent ‣ III Method ‣ INTACT: Isomorphic Intent-to-Action Learningfor Search-Free World Models")) presents both endpoint families to the same model with
m=y−zsm=y-z\_{s}. Under well specification, the population minimizer recovers the
expert conditional on the observed local and goal supports. Sharing one
nonlinear operator supplies the inductive bias for transferring action
structure between nearby state–intent regions. Section [IV-C](https://arxiv.org/html/2607.26056v2#S4.SS3 "IV-C RQ2: Does the Shared Construction Matter? ‣ IV Experiments ‣ INTACT: Isomorphic Intent-to-Action Learningfor Search-Free World Models")
evaluates this design against forward-only, local-intent-only, and goal-only
controls.

### III-CShared Actor and Single-Task Training

Both calls in Fig. [2](https://arxiv.org/html/2607.26056v2#S1.F2 "Fig. 2 ‣ I Introduction ‣ INTACT: Isomorphic Intent-to-Action Learningfor Search-Free World Models") use exactly the same actor input and
output grammar:

|     |     |     |     |     |
| --- | --- | --- | --- | --- |
|  | xs​(m)\\displaystyle x\_{s}(m) | =\[zs;m;zs⊙m;Aωτ​(as−)\],\\displaystyle=\[z\_{s};\\,m;\\,z\_{s}\\odot m;\\,A\_{\\omega\_{\\tau}}(a\_{s}^{-})\], |  |
|  | (μs​(m),ℓs​(m))\\displaystyle(\\mu\_{s}(m),\\ell\_{s}(m)) | =Gητ​(xs​(m)),\\displaystyle=G\_{\\eta\_{\\tau}}(x\_{s}(m)), |  |
|  | σs​(m)\\displaystyle\\sigma\_{s}(m) | =exp⁡(clip⁡(ℓs​(m),−5,2)),\\displaystyle=\\exp\\!\\left(\\operatorname{clip}(\\ell\_{s}(m),-5,2)\\right), |  |
|  | pητ​(as∣zs,m,as−)\\displaystyle p\_{\\eta\_{\\tau}}(a\_{s}\\mid z\_{s},m,a\_{s}^{-}) | =𝒩⁡(as,μs​(m),diag⁡(σs2​(m))),\\displaystyle=\\mathcal{N}\\!\\left(a\_{s};\\mu\_{s}(m),\\operatorname{diag}(\\sigma\_{s}^{2}(m))\\right), |  |
|  | ℒsingleτ\\displaystyle\\mathcal{L}\_{\\rm single}^{\\tau} | =ℒworldτ+ℒI2Aτ.\\displaystyle=\\mathcal{L}\_{\\rm world}^{\\tau}+\\mathcal{L}\_{\\rm I2A}^{\\tau}. |  | (4) |

Equation ( [4](https://arxiv.org/html/2607.26056v2#S3.E4 "In III-C Shared Actor and Single-Task Training ‣ III Method ‣ INTACT: Isomorphic Intent-to-Action Learningfor Search-Free World Models")) defines the actor input and its diagonal-Gaussian
output. Direct uses the predicted mean
μητ​(zs,m,as−)=μs​(m)\\mu\_{\\eta\_{\\tau}}(z\_{s},m,a\_{s}^{-})=\\mu\_{s}(m). The
interaction feature zs⊙mz\_{s}\\odot m lets the same displacement map to different
actions under different contact, pose, or obstacle states. The three-layer MLP
clips log standard deviation to \[−5,2\]\[-5,2\], bounding the scale while leaving its
mean unconstrained.

The two likelihood calls route endpoint gradients differently. The local call
updates zsz\_{s}, the physical successor zs+1z\_{s+1}, the action embedding, and the
shared operator. The goal call updates zsz\_{s}, the action embedding, and the
shared operator, but not the terminal-goal encoding. The world loss
updates the encoder, action embedding, and Forward stack.

Fig. 3: LeWM and INTACT deployment. LeWM searches frozen rollouts
against goal cost (a). In Direct mode, INTACT maps goal intent and action history to a plan, executes a prefix, then re-encodes and replans. Guarded A
optionally adds local CEM (b,c).

### III-DJoint Multi-Task Training

For the four-task model, the ViT encoder and two-layer projector are shared
across domains. Each task τ∈𝒯\\tau\\in\\mathcal{T} retains its own Forward
Predictor, action embedding, prediction projector, and action operator; each
action operator is shared between its local and goal calls, but not across
domains. Let θ\\theta denote the shared parameters
and ψτ\\psi\_{\\tau} the task-specific parameters. Every synchronized step processes
one batch of 256 clips from each task on a separate rank and applies the
following gradient split:

|     |     |     |     |     |
| --- | --- | --- | --- | --- |
|  | gshared\\displaystyle g\_{\\rm shared} | =1\|𝒯\|​∑τ∈𝒯∇θℒsingleτ,\\displaystyle=\\frac{1}{\|\\mathcal{T}\|}\\sum\_{\\tau\\in\\mathcal{T}}\\nabla\_{\\theta}\\mathcal{L}\_{\\rm single}^{\\tau}, |  |
|  | gheadτ\\displaystyle g\_{\\rm head}^{\\tau} | =∇ψτℒsingleτ.\\displaystyle=\\nabla\_{\\psi\_{\\tau}}\\mathcal{L}\_{\\rm single}^{\\tau}. |  | (5) |

The shared gradient in ( [5](https://arxiv.org/html/2607.26056v2#S3.E5 "In III-D Joint Multi-Task Training ‣ III Method ‣ INTACT: Isomorphic Intent-to-Action Learningfor Search-Free World Models")) is averaged across ranks at every
update, while each task-specific gradient updates only its corresponding
modules. An epoch lasts
as long as the largest task loader; shorter loaders cycle so that every update
still contains all four tasks.

SIGReg is applied within every task loss with λsig=0.03\\lambda\_{\\rm sig}=0.03 in the
joint model. By matching random one-dimensional latent projections to an
isotropic Gaussian, it discourages representational collapse. All
scaled-dot-product attention calls use the deterministic math backend, with
flash, memory-efficient, and cuDNN kernels disabled. At evaluation, the known domain
index selects the corresponding task-specific modules. Each task retains its
native action space and official evaluator, and the reported Macro is the
unweighted mean over the four task success rates.

We diagnose the learned geometry after training. For task τ\\tau, let pjp\_{j}
be normalized eigenvalues of the centered endpoint-latent covariance,
cr=stdi⁡‖zi‖2/meani⁡‖zi‖2c\_{r}=\\operatorname{std}\_{i}\\\|z\_{i}\\\|\_{2}/\\operatorname{mean}\_{i}\\\|z\_{i}\\\|\_{2}, and
cχ​(d)c\_{\\chi}(d) the radial coefficient of variation of a chi distribution. We
define

|     |     |     |     |     |
| --- | --- | --- | --- | --- |
|  | deff\\displaystyle d\_{\\rm eff} | =exp(−∑jpjlogpj),\\displaystyle=\\exp\\!\\left(-\\sum\_{j}p\_{j}\\log p\_{j}\\right), |  |
|  | SRSτ\\displaystyle\\operatorname{SRS}\_{\\tau} | =100​deffD​exp⁡\[−\|log⁡crcχ​(deff)\|\].\\displaystyle=100\\sqrt{\\frac{d\_{\\rm eff}}{D}\\exp\\!\\left\[-\\left\|\\log\\frac{c\_{r}}{c\_{\\chi}(d\_{\\rm eff})}\\right\|\\right\]}. |  | (6) |

SRS uses D=192D=192 and is averaged across tasks. For paired actor means and
expert blocks in native action coordinates, pointwise R2R^{2} measures coordinate
recovery; centered linear CKA measures global geometry; and O15O\_{15} averages
\|𝒩15​(u^i)∩𝒩15​(ui)\|/15\|\\mathcal{N}\_{15}(\\widehat{u}\_{i})\\cap\\mathcal{N}\_{15}(u\_{i})\|/15 after
per-coordinate standardization and self-neighbor exclusion. These are
post-training diagnostics, not optimization terms.

### III-EDirect Mode and Optional Prior-Guided Search

Figure [2](https://arxiv.org/html/2607.26056v2#S1.F2 "Fig. 2 ‣ I Introduction ‣ INTACT: Isomorphic Intent-to-Action Learningfor Search-Free World Models") identifies the deployment branch, and
Fig. [3](https://arxiv.org/html/2607.26056v2#S3.F3 "Fig. 3 ‣ III-C Shared Actor and Single-Task Training ‣ III Method ‣ INTACT: Isomorphic Intent-to-Action Learningfor Search-Free World Models") shows its rollout and optional search branch. At
deployment, encode the current and goal images as ztz\_{t} and zgz\_{g}. Direct
constructs H=5H=5 action blocks, conditioning every step on the raw goal
displacement zg−z~kz\_{g}-\\widetilde{z}\_{k}.

Initialize z~0=zt\\widetilde{z}\_{0}=z\_{t}. For each k=0,…,H−1k=0,\\ldots,H-1, use
ak−=at−a\_{k}^{-}=a\_{t}^{-} when k=0k=0 and ak−=a¯k−1a\_{k}^{-}=\\bar{a}\_{k-1} thereafter. This specifies
the history supplied to every Direct rollout step.

Here \[⋅;⋅\]\[\\,\\cdot\\,;\\,\\cdot\\,\] denotes temporal concatenation,
tailN\\operatorname{tail}\_{N} keeps the newest NN entries, and the empty slice
z~1:0\\widetilde{z}\_{1:0} is omitted.

The first block a¯0\\bar{a}\_{0} uses the observed ztz\_{t} before any FϕF\_{\\phi} call,
so predicted states affect only a¯1:H−1\\bar{a}\_{1:H-1}.

At each rollout step, the action operator produces one block and Forward
predicts the next latent:

|     |     |     |     |     |
| --- | --- | --- | --- | --- |
|  | mk\\displaystyle m\_{k} | =zg−z~k,\\displaystyle=z\_{g}-\\widetilde{z}\_{k}, |  |
|  | a¯k\\displaystyle\\bar{a}\_{k} | =μητ​(z~k,mk,ak−),\\displaystyle=\\mu\_{\\eta\_{\\tau}}\\!\\left(\\widetilde{z}\_{k},m\_{k},a\_{k}^{-}\\right), |  |
|  | 𝒵k\\displaystyle\\mathcal{Z}\_{k} | =tailN(\[zt−N+1:t;z~1:k\]),\\displaystyle=\\operatorname{tail}\_{N}\\!\\left(\[z\_{t-N+1:t};\\widetilde{z}\_{1:k}\]\\right), |  |
|  | 𝒜k\\displaystyle\\mathcal{A}\_{k} | =tailN(\[at−N+1:t−1;a¯0:k\]),\\displaystyle=\\operatorname{tail}\_{N}\\!\\left(\[a\_{t-N+1:t-1};\\bar{a}\_{0:k}\]\\right), |  |
|  | z~k+1\\displaystyle\\widetilde{z}\_{k+1} | =Fϕτ​(𝒵k,Aωτ​(𝒜k)).\\displaystyle=F\_{\\phi\_{\\tau}}\\!\\left(\\mathcal{Z}\_{k},A\_{\\omega\_{\\tau}}(\\mathcal{A}\_{k})\\right). |  | (7) |

Early rollout steps combine observed history with preceding
predictions; subsequent steps retain the same N=3N=3 Forward signature as
( [1](https://arxiv.org/html/2607.26056v2#S3.E1 "In III-A Problem Setting and Window Protocol ‣ III Method ‣ INTACT: Isomorphic Intent-to-Action Learningfor Search-Free World Models")). Let Rexec∈{1,…,H}R\_{\\rm exec}\\in\\{1,\\ldots,H\\} be the receding
horizon. With Rexec=1R\_{\\rm exec}=1, only the actor-produced first block is
executed; larger values also execute Forward-conditioned later blocks before
replanning from the next encoded observation.

Direct is search-free: it uses actor/Forward recurrence but no candidate
generation, terminal-cost calls, or distribution refits. Its reported latency
includes the full Forward recurrence. Guarded A instead treats the Direct plan
as a prior, draws local raw-action perturbations around it, and returns the
global best sequence across the retained reference, evaluated perturbations,
and re-scored final mean.

## IV Experiments

\\fnum@table

: Published training context and matched INTACT methods. Published rows retain their original training and evaluation protocols.
The two INTACT rows use the same task-specific one-epoch checkpoint family.
Published Macro deviations are propagated from taskwise deviations assuming independence.

|     |     |     |     |     |     |     |     |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Published results under paper-specific protocols |
| Method | Training | Success rate (%) ↑\\uparrow |
| Regime | Epochs | PushT | Cube | Reacher | TwoRoom | Macro |
| PLDM \[ [10](https://arxiv.org/html/2607.26056v2#bib.bib10 "")\] | E2E | 5 | ±5.078.0\\!\\pm\\!5.0 | ±2.865.0\\!\\pm\\!2.8 | ±5.478.0\\!\\pm\\!5.4 | ±1.297.0\\!\\pm\\!1.2 | ±1.9979.50\\!\\pm\\!1.99 |
| DINO-WM \[ [3](https://arxiv.org/html/2607.26056v2#bib.bib3 "")\] | frozen EE | 100 | ±4.574.0\\!\\pm\\!4.5 | ±4.786.0\\!\\pm\\!4.7 | ±5.179.0\\!\\pm\\!5.1 | ±0.0100.0\\!\\pm\\!0.0 | ±2.0784.75\\!\\pm\\!2.07 |
| LeWM \[ [4](https://arxiv.org/html/2607.26056v2#bib.bib4 "")\] | E2E | 10 | ±4.096.0\\!\\pm\\!4.0 | ±3.074.0\\!\\pm\\!3.0 | ±5.086.0\\!\\pm\\!5.0 | ±2.587.0\\!\\pm\\!2.5 | ±1.8885.75\\!\\pm\\!1.88 |
| Fast-LeWM \[ [12](https://arxiv.org/html/2607.26056v2#bib.bib12 "")\] | E2E | 10 | 96.0 | 80.0 | 88.0 | 98.0 | 90.50 |
| Fast-LeWM + SC \[ [12](https://arxiv.org/html/2607.26056v2#bib.bib12 "")\] | E2E | 10 | 98.0 | 82.0 | 90.0 | 98.0 | 92.00 |
| Qantara \[ [13](https://arxiv.org/html/2607.26056v2#bib.bib13 "")\] | E2E | 10 | ±1.190.1\\!\\pm\\!1.1 | ±0.793.7\\!\\pm\\!0.7 | ±1.880.9\\!\\pm\\!1.8 | ±0.0100.0\\!\\pm\\!0.0 | ±0.5691.18\\!\\pm\\!0.56 |
| GC-IDM \[ [38](https://arxiv.org/html/2607.26056v2#bib.bib38 "")\] | frozen EE | 50 | ±5.084.7\\!\\pm\\!5.0 | ±1.299.3\\!\\pm\\!1.2 | ±0.0100.0\\!\\pm\\!0.0 | ±0.0100.0\\!\\pm\\!0.0 | ±1.2996.00\\!\\pm\\!1.29 |
| Matched INTACT methods, one epoch |
| INTACT-Direct | E2E | 𝟏\\mathbf{1} | ±1.2687.44\\!\\pm\\!1.26 | ±0.00\\mathbf{100.00\\!\\pm\\!0.00} | ±0.0097.33\\!\\pm\\!0.00 | ±1.20\\mathbf{97.67\\!\\pm\\!1.20} | ±0.5995.61\\!\\pm\\!0.59 |
| INTACT-Guarded A | E2E | 𝟏\\mathbf{1} | ±0.69\\mathbf{91.56\\!\\pm\\!0.69} | ±0.3399.67\\!\\pm\\!0.33 | ±0.51\\mathbf{97.56\\!\\pm\\!0.51} | ±1.2697.56\\!\\pm\\!1.26 | ±0.44\\mathbf{96.58\\!\\pm\\!0.44} |

\\fnum@table

: Matched inference cost and Macro success. These rows use the same task-specific one-epoch checkpoint family; schedule,
candidate count, and planner-side latency from a separate timing benchmark
are reported with Macro success.

|     |     |     |     |     |
| --- | --- | --- | --- | --- |
| Inference | Schedule | Candidates↓\\downarrow | Latency(ms) ↓\\downarrow | Macro SR(%) ↑\\uparrow |
| Pure CEM | ×30300\\!\\times\\!30 | 9,000 | 1,650 | ±0.5180.86\\!\\pm\\!0.51 |
| Actor-on CEM | ×30300\\!\\times\\!30 | 9,000 | 1,480 | ±0.8294.61\\!\\pm\\!0.82 |
| Direct | – | 0 | 3.9–4.8 | ±0.5995.61\\!\\pm\\!0.59 |
| Guarded A | ×3128\\!\\times\\!3 | 384 | 203 | ±0.44\\mathbf{96.58\\!\\pm\\!0.44} |

Fig. 4: Control and action-readable representations.
Matched shared-encoder E5 checkpoints from four-task joint training are
evaluated on PushT with actor-disabled Pure CEM 30×1030{\\times}10 and an
episode-disjoint frozen ridge probe. The probe predicts the five-step block
ata\_{t} from observed one-block transition features
\[zt;zt+1;zt+1−zt;zt⊙zt+1\]\[z\_{t};\\,z\_{t+1};\\,z\_{t+1}-z\_{t};\\,z\_{t}\\odot z\_{t+1}\], excluding terminal goal
zgz\_{g}. Probe R2R^{2} is scaled by 100100. Bars and error bars report the mean
and sample standard deviation over three training seeds; each CEM score first
averages three 100-episode evaluation seeds.

### IV-AExperimental Setup

We evaluate PushT, OGBench Cube, DeepMind Control Suite (DMC) Reacher, and
TwoRoom with the official LeWM task interfaces and success predicates
\[ [4](https://arxiv.org/html/2607.26056v2#bib.bib4 ""), [42](https://arxiv.org/html/2607.26056v2#bib.bib42 "")\]. At deployment, the controller receives a
current RGB observation and a fixed RGB goal image, then outputs a block of five
environment actions. Simulator state never enters the controller; it is used
only by the official success test and diagnostic probes. Each trained
checkpoint is evaluated on three episode sets, with evaluation seeds
{0,1,42}\\{0,1,42\\} and 100 episodes per seed. We first average those 300 episodes for
each checkpoint, then report the mean and sample standard deviation across
three independently trained checkpoints. At expert-trajectory continuation
starts, the actor receives the preceding five normalized primitive actions.
Slots before the initial episode frame use the normalized representation of
the default zero action; the target action is excluded. Executed
actions update this history. Actor-enabled main rows use Rexec=5R\_{\\rm exec}=5.

Task-specific protocol.
Each model is trained from scratch for one full-data epoch with batch size 256,
AdamW learning rate ×10−45\\!\\times\\!10^{-4}, and training seeds
{3072,3073,3074}\\{3072,3073,3074\\}. The final model uses SIGReg 0.02 and the raw goal
displacement in ( [2](https://arxiv.org/html/2607.26056v2#S3.E2 "In III-B Local and Goal Intent ‣ III Method ‣ INTACT: Isomorphic Intent-to-Action Learningfor Search-Free World Models")). All task-specific results use the E1
checkpoint family.

Shared-encoder protocol.
Joint E5 training follows Sec. [III](https://arxiv.org/html/2607.26056v2#S3 "III Method ‣ INTACT: Isomorphic Intent-to-Action Learningfor Search-Free World Models") with SIGReg 0.03, Math-SDPA,
batch size 256 per task, and seeds {0,42,3072}\\{0,42,3072\\}. The factorial contains
forward-only LeWM, local-intent-only, goal-intent-only, and full INTACT.
Figure [4](https://arxiv.org/html/2607.26056v2#S4.F4 "Fig. 4 ‣ IV Experiments ‣ INTACT: Isomorphic Intent-to-Action Learningfor Search-Free World Models") evaluates their PushT-specific modules with Pure
CEM ×1030\\!\\times\\!10 and a fixed episode-disjoint probe split of 320/80
episodes (12,800/3,200 samples).

\\fnum@table

: Shared-encoder objective and planner ablations. Objective variants compare five-epoch training objectives under their native
inference interfaces; planner ablations vary only inference on the same
full-INTACT encoder family.

|     |     |     |     |     |     |     |
| --- | --- | --- | --- | --- | --- | --- |
| Method / objective | Planner | Success rate (%) ↑\\uparrow |
| PushT | Cube | Reacher | TwoRoom | Macro |
| Objective variants: shared encoder, five epochs; native inference |
| LeWM | CEM ×30300\\!\\times\\!30 | ±3.6774.56\\!\\pm\\!3.67 | ±1.8667.33\\!\\pm\\!1.86 | ±0.9683.11\\!\\pm\\!0.96 | ±8.3939.67\\!\\pm\\!8.39 | ±2.6766.17\\!\\pm\\!2.67 |
| Local intent only | Direct | ±0.1936.11\\!\\pm\\!0.19 | ±4.0367.56\\!\\pm\\!4.03 | ±1.3590.56\\!\\pm\\!1.35 | ±6.6878.56\\!\\pm\\!6.68 | ±0.6768.19\\!\\pm\\!0.67 |
| Goal-intent only | Direct | ±0.9681.78\\!\\pm\\!0.96 | ±0.00\\mathbf{100.00\\!\\pm\\!0.00} | ±0.3388.67\\!\\pm\\!0.33 | ±7.0469.22\\!\\pm\\!7.04 | ±1.8684.92\\!\\pm\\!1.86 |
| INTACT | Direct | ±0.96\\mathbf{86.11\\!\\pm\\!0.96} | ±0.00\\mathbf{100.00\\!\\pm\\!0.00} | ±0.84\\mathbf{97.22\\!\\pm\\!0.84} | ±3.67\\mathbf{81.56\\!\\pm\\!3.67} | ±0.51\\mathbf{91.22\\!\\pm\\!0.51} |
| Planner ablation: same INTACT encoder, five epochs |
| INTACT | Pure CEM | ±1.1778.11\\!\\pm\\!1.17 | ±3.0070.33\\!\\pm\\!3.00 | ±2.0380.33\\!\\pm\\!2.03 | ±4.5351.56\\!\\pm\\!4.53 | ±1.1370.08\\!\\pm\\!1.13 |
| INTACT | Direct | ±0.96\\mathbf{86.11\\!\\pm\\!0.96} | ±0.00\\mathbf{100.00\\!\\pm\\!0.00} | ±0.84\\mathbf{97.22\\!\\pm\\!0.84} | ±3.67\\mathbf{81.56\\!\\pm\\!3.67} | ±0.51\\mathbf{91.22\\!\\pm\\!0.51} |
| INTACT | Guarded A | ±2.7885.44\\!\\pm\\!2.78 | ±0.3899.22\\!\\pm\\!0.38 | ±0.8897.00\\!\\pm\\!0.88 | ±3.3680.44\\!\\pm\\!3.36 | ±0.3290.53\\!\\pm\\!0.32 |

Planner configurations.
Direct mode uses no candidates or terminal-cost calls. Pure CEM disables
the INTACT action operator and evaluates ×30=9,000300\\!\\times\\!30=9{,}000 raw-action
sequences as an actor-free test of the encoder–Forward stack; actor-on CEM uses
the same budget with the learned plan as initialization. Guarded A evaluates
384 candidate slots using K=128K=128 samples over I=3I=3 refits and
σ0=0.25\\sigma\_{0}=0.25 (the action prior is already accurate, whereas a larger
variance would dilute sampling around viable actions). It always retains the
Direct reference and the global best. The three interfaces are evaluated on
the same checkpoint families.

Implementation details.
A two-layer projector follows the encoder. Forward uses six causal
transformer layers, 16 heads, and history length three. The INTACT action
operator is a three-layer, width-1024 LayerNorm/GELU MLP. The backbone and shared action
operator contain 18.03 and 2.91 million trainable parameters. Images and
actions use ImageNet and training-split normalization. Strict records bind
each result to its checkpoint, data manifest, evaluator, task, solver, and
training/evaluation seeds.

### IV-BRQ1: Can Direct Mode Replace Search?

After one epoch (one tenth of LeWM’s training epochs), INTACT’s Direct
mode achieves 87.44/100.00/97.33/97.6787.44/100.00/97.33/97.67% on PushT/Cube/Reacher/TwoRoom
(95.61% macro) without candidate search
(Tables [IV](https://arxiv.org/html/2607.26056v2#S4 "IV Experiments ‣ INTACT: Isomorphic Intent-to-Action Learningfor Search-Free World Models") and [IV](https://arxiv.org/html/2607.26056v2#S4 "IV Experiments ‣ INTACT: Isomorphic Intent-to-Action Learningfor Search-Free World Models")).
On PushT, Direct mode takes 4.8 ms per plan, about 300×300\\times faster than
actor-on CEM (1.48 s for 9,000 candidates).
Disabling the actor isolates the encoder–Forward stack and yields
80.86% macro success with pure CEM.
Guarded A uses 384 candidates (23.44×23.44\\times fewer than pure CEM) and
achieves 96.58% macro success (+15.72+15.72 points over pure CEM).
It raises the lowest task success from 87.44% in Direct mode to 91.56%.
Direct mode exceeds actor-on CEM by 1.00 macro point.

Varying Rexec=1/2/5R\_{\\rm exec}=1/2/5 on matched PushT gives Direct success of
±0.9689.11\\!\\pm\\!0.96, ±1.8489.22\\!\\pm\\!1.84, and ±1.2687.44\\!\\pm\\!1.26%.
Executing five blocks reduces replanning frequency, with a 1.67-point
success decrease relative to executing one block.

INTACT conditions every rollout step on the raw goal displacement
zg−z~kz\_{g}-\\widetilde{z}\_{k}; its nonlinear action operator determines
state-dependent progress.

### IV-CRQ2: Does the Shared Construction Matter?

Table [IV-A](https://arxiv.org/html/2607.26056v2#S4.SS1 "IV-A Experimental Setup ‣ IV Experiments ‣ INTACT: Isomorphic Intent-to-Action Learningfor Search-Free World Models") isolates local and goal supervision. Local-intent-only
retains the attached physical call, whereas goal-intent-only retains the
deployable goal call; both use Direct mode. Table [IV-C](https://arxiv.org/html/2607.26056v2#S4.SS3 "IV-C RQ2: Does the Shared Construction Matter? ‣ IV Experiments ‣ INTACT: Isomorphic Intent-to-Action Learningfor Search-Free World Models")
then isolates parameter sharing while matching the objective, history,
parameter count, and inference protocol.

\\fnum@table

: Matched one-epoch PushT control of action-operator sharing. A separate training cohort is used for all rows; raw-goal four-slot inputs,
local/goal supervision, boundary-aware causal history, and
Direct H=Rexec=5H=R\_{\\rm exec}=5 are matched; deltas use unrounded means.

|     |     |     |     |
| --- | --- | --- | --- |
| Action operator | Params (M) | Direct SR (%) ↑\\uparrow | Δ\\Delta SR (pp) |
| Fully shared | 2.913 | ±0.38\\mathbf{87.56\\!\\pm\\!0.38} | 0.00 |
| Shared trunk, two heads | 2.914 | ±0.5184.11\\!\\pm\\!0.51 | −3.44-3.44 |
| Independent, matched | 2.912 | ±1.2085.00\\!\\pm\\!1.20 | −2.56-2.56 |
| Independent, ×2\\!\\times capacity | 5.827 | ±0.6984.56\\!\\pm\\!0.69 | −3.00-3.00 |

The fully shared operator reaches ±0.3887.56\\!\\pm\\!0.38%, outperforming matched
two-head and independent alternatives, including the double-capacity control,
by 2.56–3.44 points. The gain therefore cannot be explained by parameter
count alone.

The E5 factorial gives the direct quantitative test: local-intent-only and
goal-intent-only reach 68.19% and 84.92% macro success, whereas the full
isomorphic construction reaches 91.22%. Relative to goal-intent-only, the
attached physical call adds 4.33 points on PushT, 8.56 on Reacher, and 12.33
on TwoRoom; both methods reach 100% on Cube. Relative to matched
shared-encoder LeWM, full INTACT improves PushT/Cube/Reacher/TwoRoom by
11.55/32.67/14.11/41.89 points without candidate search. With the actor
disabled, the CEM macro rises from 66.17% to 70.08%. Restoring Direct
reaches 91.22%, whereas Guarded A reaches 90.53%: local verification
does not improve the shared model on average.

Fig. 5: Checkpoint diagnostics and success in Direct mode.
The 15 INTACT checkpoints comprise three seeds over E1–E5.
The first three panels report action-alignment and representation-geometry diagnostics;
SRS follows ( [6](https://arxiv.org/html/2607.26056v2#S3.E6 "In III-D Joint Multi-Task Training ‣ III Method ‣ INTACT: Isomorphic Intent-to-Action Learningfor Search-Free World Models")). All metrics are computed per task and then averaged. Purple
shades denote epochs; lines show linear fits. Higher values indicate stronger
alignment or geometry; these metrics are diagnostics, not training objectives.
The fits are descriptive and are not used for model selection.

![Refer to caption](https://arxiv.org/html/2607.26056v2/tsne_e1_e5.png)

Fig. 6: Shared-representation evolution from E1 to E5.
Checkpoints from one randomly selected run are visualized with 2D (top) and 3D
(bottom) tt-SNE; colors identify the four tasks. Column labels report that
run’s effective rank and Direct macro success. Across-seed Direct macro means
at E1–E5 are 38.03/79.06/90.11/90.08/91.22%.

![Refer to caption](https://arxiv.org/html/2607.26056v2/clickbell_7frames_pdf14.png)

Fig. 7: Matched ClickBell deployments. From the same start state and
visual goal, INTACT succeeds (top) while LeWM fails (bottom). On an RTX 5060,
INTACT takes about 1616 ms per inference and is substantially faster, more
successful and more consistent across trials than LeWM.

|     |     |
| --- | --- |
| (a)LeWM: Low precision | (b)LeWM: Wrong arm |
| ![Refer to caption](https://arxiv.org/html/2607.26056v2/clickbell_failure_modes.png) | ![Refer to caption](https://arxiv.org/html/2607.26056v2/x1.png) |
| (c)LeWM: Missed target | (d)INTACT: Success |
| ![Refer to caption](https://arxiv.org/html/2607.26056v2/x2.png) | ![Refer to caption](https://arxiv.org/html/2607.26056v2/x3.png) |

Fig. 8: ClickBell outcomes. LeWM fails in (a)–(c);
INTACT succeeds in (d). Both are simulation-trained and directly deployed
in unseen real scenes on Piper; inference uses an RTX 5060.

### IV-DRepresentation and Action-Family Diagnostics

Figure [4](https://arxiv.org/html/2607.26056v2#S4.F4 "Fig. 4 ‣ IV Experiments ‣ INTACT: Isomorphic Intent-to-Action Learningfor Search-Free World Models") pairs actor-disabled control with frozen action
readability for the same four-task jointly trained E5 factorial, using each
model’s PushT-specific modules. Pure CEM
×1030\\!\\times\\!10 gives ±3.8657.22\\!\\pm\\!3.86, ±1.8460.56\\!\\pm\\!1.84,
±2.7162.22\\!\\pm\\!2.71, and ±1.2664.89\\!\\pm\\!1.26% for LeWM, local-intent-only,
goal-intent-only, and INTACT. Their frozen action-probe R2R^{2} values are
±0.0160.707\\!\\pm\\!0.016, ±0.0330.773\\!\\pm\\!0.033, ±0.0010.757\\!\\pm\\!0.001, and
±0.0120.788\\!\\pm\\!0.012, respectively. INTACT leads both readouts, while
each single-intent control shows complementary gains over LeWM.

Across 15 INTACT checkpoints (three seeds, E1–E5), pointwise action R2R^{2},
linear CKA, standardized 15-nearest-neighbor predicted–expert action overlap,
and SRS as defined in ( [6](https://arxiv.org/html/2607.26056v2#S3.E6 "In III-D Joint Multi-Task Training ‣ III Method ‣ INTACT: Isomorphic Intent-to-Action Learningfor Search-Free World Models")) track Direct success with Pearson
r=0.983r=0.983, 0.9880.988, 0.9680.968, and 0.9400.940, respectively
(Fig. [5](https://arxiv.org/html/2607.26056v2#S4.F5 "Fig. 5 ‣ IV-C RQ2: Does the Shared Construction Matter? ‣ IV Experiments ‣ INTACT: Isomorphic Intent-to-Action Learningfor Search-Free World Models")).

Figure [7](https://arxiv.org/html/2607.26056v2#S4.F7 "Fig. 7 ‣ IV-C RQ2: Does the Shared Construction Matter? ‣ IV Experiments ‣ INTACT: Isomorphic Intent-to-Action Learningfor Search-Free World Models") follows E1–E5 checkpoints from one training run selected
at random and qualitatively visualizes increasing cross-task mixing;
Fig. [5](https://arxiv.org/html/2607.26056v2#S4.F5 "Fig. 5 ‣ IV-C RQ2: Does the Shared Construction Matter? ‣ IV Experiments ‣ INTACT: Isomorphic Intent-to-Action Learningfor Search-Free World Models") quantifies rank and radial geometry through SRS.

### IV-ERQ3: When Is Local Verification Useful?

Guarded A provides a task-dependent correction around the learned plan.
The verifier selects perturbations using the Forward model’s predicted cost.
Its 384 candidate slots use 4.27% of the baseline budget, raising macro success
from 95.61% to 96.58% for task-specific models, but lowering it from
91.22% to 90.53% for the shared encoder
(Tables [IV](https://arxiv.org/html/2607.26056v2#S4 "IV Experiments ‣ INTACT: Isomorphic Intent-to-Action Learningfor Search-Free World Models") and [IV-A](https://arxiv.org/html/2607.26056v2#S4.SS1 "IV-A Experimental Setup ‣ IV Experiments ‣ INTACT: Isomorphic Intent-to-Action Learningfor Search-Free World Models")). The benefit therefore depends on the checkpoint and task, motivating
verification as an optional deployment choice.

### IV-FSim-to-Real Transfer in Unseen Scenes

After training on 16,000 simulated episodes, matching the LeWM Cube budget, we
deploy INTACT on an AgileX Piper dual-arm platform without real-world
fine-tuning. ClickBell requires visually reaching and pressing a bell.
INTACT succeeds in 11/20 silver-bell trials (55%) and 13/20 blue-bell trials
(65%), or 24/40 overall (60%), whereas LeWM’s success rate under the same
real-robot protocol is near zero. LeWM’s multi-step open-loop decisions
accumulate error, and the physical task has no clear task-specific horizon.
INTACT instead executes one action chunk, re-encodes the new observation, and
replans in closed loop; planner-side inference takes 15–16 ms on an RTX 5060.
Direct mode needs neither a fixed horizon nor terminal-cost evaluation, explaining
the near-real-time loop and stable sim-to-real transfer.

## V Conclusion

INTACT learns a role-shared action operator for attached local and detached goal
intents. Its first Direct block precedes Forward rollout and therefore requires
no candidate search. Task-specific INTACT reaches its reported performance after one
end-to-end epoch, 1/101/10 of LeWM’s disclosed epoch budget, while improving
representation quality and task success and reducing planner-side inference
latency to roughly 1/3001/300 of actor-on CEM. Task-specific models reach 95.61%
macro success, or 96.58% with 384-candidate verification.

A shared four-domain encoder reaches 91.22%.
Simulation-trained INTACT reaches 60% in real scenes unseen during training
across both bell variants. Together, these results expose INTACT’s compression
principle: executable semantics in latent displacements amortize large-scale
online candidate search into one learned intent-to-action evaluation.

Limitations and future work.
The shared controller assumes known domain indices and task-specific modules.
Training currently uses only successful expert trajectories and no explicit
recovery demonstrations; when a deviation exceeds the controller’s generalized
recovery capability, it may fail to return to a successful trajectory.
Gaussian means can average incompatible action modes, while Forward errors
can affect later blocks. Future work will incorporate recovery trajectories
and explore longer horizons, automatic task inference, and transfer across
more objects and tasks.

## References

- \[1\]
  D. Hafner _et al._, “Learning latent dynamics for planning from pixels,”
  in _Int. Conf. Mach. Learn._, vol. 97, 2019, pp. 2555–2565.

- \[2\]
  N. Hansen, H. Su, and X. Wang, “TD-MPC2: Scalable, robust world models for
  continuous control,” in _Int. Conf. Learn. Represent._, 2024.

- \[3\]
  G. Zhou, H. Pan, Y. LeCun, and L. Pinto, “DINO-WM: World models on
  pre-trained visual features enable zero-shot planning,” in _Int. Conf._
  _Mach. Learn._, vol. 267, 2025, pp. 79 115–79 135.

- \[4\]
  L. Maes, Q. Le Lidec, D. Scieur, Y. LeCun, and R. Balestriero,
  “LeWorldModel: Stable end-to-end joint-embedding predictive architecture
  from pixels,” _arXiv:2603.19312_, 2026.

- \[5\]
  P.-T. de Boer, D. P. Kroese, S. Mannor, and R. Y. Rubinstein, “A tutorial on
  the cross-entropy method,” _Annals of Operations Research_, vol. 134,
  no. 1, pp. 19–67, 2005.

- \[6\]
  G. Williams _et al._, “Information theoretic MPC for model-based
  reinforcement learning,” in _IEEE International Conference on Robotics_
  _and Automation_, 2017.

- \[7\]
  D. Hafner, J. Pasukonis, J. Ba, and T. Lillicrap, “Mastering diverse control
  tasks through world models,” _Nature_, vol. 640, pp. 647–653, 2025.

- \[8\]
  M. Assran _et al._, “V-JEPA 2: Self-supervised video models enable
  understanding, prediction and planning,” _arXiv:2506.09985_, 2025.

- \[9\]
  R. Balestriero and Y. LeCun, “LeJEPA: Provable and scalable self-supervised
  learning without the heuristics,” _arXiv:2511.08544_, 2025.

- \[10\]
  U. Sobal, W. Zhang, K. Cho, R. Balestriero, T. G. J. Rudner, and Y. LeCun,
  “Learning from reward-free offline data: A case for planning with latent
  dynamics models,” in _Adv. Neural Inf. Process. Syst._, vol. 38, 2025.

- \[11\]
  H. Nam, Q. Le Lidec, L. Maes, Y. LeCun, and R. Balestriero, “Causal-JEPA:
  Learning world models through object-level latent masking,” in _Int._
  _Conf. Mach. Learn._, vol. 306, 2026, pp. 91 808–91 832.

- \[12\]
  Y. Gao and X. Xu, “Fast LeWorldModel,” _arXiv:2606.26217_, 2026.

- \[13\]
  R. Rakhimov, G. Bredis, Y. Maksyuta, and D. Gavrilov, “Qantara: Bridge-Flow
  Training for Multi-Paradigm JEPA Inference,” _arXiv:2607.04978v2_,
  2026.

- \[14\]
  S. Masip, J. Swinnen, Y. Du, R. Detry, and T. Tuytelaars, “FF-JEPA:
  Action-Free Task-Conditioned Subgoal Learning for Long-Horizon Planning with
  Latent World Models,” _arXiv:2606.09311v2_, 2026.

- \[15\]
  J. Bai and J. Xiong, “Progress-JEPA: Plan-Aware Representation Learning for
  Latent World Model Predictive Control,” _arXiv:2607.25337v3_, 2026.

- \[16\]
  X. Huang _et al._, “Traj-LeWM: Path-aware world-model planning via
  latent trajectory cost,” _arXiv:2608.14125_, 2026.

- \[17\]
  P. Agrawal, A. V. Nair, P. Abbeel, J. Malik, and S. Levine, “Learning to poke
  by poking: Experiential learning of intuitive physics,” in _Adv. Neural_
  _Inf. Process. Syst._, vol. 29, 2016.

- \[18\]
  D. Pathak, P. Agrawal, A. A. Efros, and T. Darrell, “Curiosity-driven
  exploration by self-supervised prediction,” in _Int. Conf. Mach._
  _Learn._, vol. 70, 2017, pp. 2778–2787.

- \[19\]
  D. Brandfonbrener, O. Nachum, and J. Bruna, “Inverse dynamics pretraining
  learns good representations for multitask imitation,” in _Adv. Neural_
  _Inf. Process. Syst._, vol. 36, 2023.

- \[20\]
  A. Zhang, R. McAllister, R. Calandra, Y. Gal, and S. Levine, “Learning
  invariant representations for reinforcement learning without
  reconstruction,” in _Int. Conf. Learn. Represent._, 2021.

- \[21\]
  P. Hansen-Estruch, A. Zhang, A. Nair, P. Yin, and S. Levine, “Bisimulation
  makes analogies in goal-conditioned reinforcement learning,” in _Int._
  _Conf. Mach. Learn._, vol. 162, 2022, pp. 8407–8426.

- \[22\]
  Y. Efroni, D. Misra, A. Krishnamurthy, A. Agarwal, and J. Langford, “Provably
  filtering exogenous distractors using multistep inverse dynamics,” in
  _Int. Conf. Learn. Represent._, 2022.

- \[23\]
  P. Ivashkov, R. Balestriero, and B. Schölkopf, “Sensorimotor world models:
  Perception for action via inverse dynamics,” _arXiv:2606.20104_, 2026.

- \[24\]
  Z. Zhang _et al._, “Delta-JEPA: Learning action-sensitive world models
  via latent difference decoding,” _arXiv:2606.31232_, 2026.

- \[25\]
  H. Yan _et al._, “Is forward prediction enough? physical state grounding
  for JEPA world models,” _arXiv:2608.06799_, 2026.

- \[26\]
  A. V. Nair, V. Pong, M. Dalal, S. Bahl, S. Lin, and S. Levine, “Visual
  reinforcement learning with imagined goals,” in _Adv. Neural Inf._
  _Process. Syst._, vol. 31, 2018.

- \[27\]
  D. Ghosh _et al._, “Learning to reach goals via iterated supervised
  learning,” in _Int. Conf. Learn. Represent._, 2021.

- \[28\]
  C. Zhu, R. Yu, S. Feng, B. Burchfiel, P. Shah, and A. Gupta, “Unified world
  models: Coupling video and action diffusion for pretraining on large robotic
  datasets,” in _Robotics: Science and Systems_, 2025.

- \[29\]
  J. Jang _et al._, “DreamGen: Unlocking generalization in robot learning
  through video world models,” in _Conf. Robot Learn._, vol. 305, 2025,
  pp. 5170–5194.

- \[30\]
  A. Srinivas, A. Jabri, P. Abbeel, S. Levine, and C. Finn, “Universal planning
  networks: Learning generalizable representations for visuomotor control,” in
  _Int. Conf. Mach. Learn._, 2018, pp. 4732–4741.

- \[31\]
  M. Janner, Y. Du, J. B. Tenenbaum, and S. Levine, “Planning with diffusion for
  flexible behavior synthesis,” in _Int. Conf. Mach. Learn._, 2022, pp.
  9902–9915.

- \[32\]
  M. Reuss, M. Li, X. Jia, and R. Lioutikov, “Goal-conditioned imitation
  learning using score-based diffusion policies,” in _Robotics: Science_
  _and Systems_, 2023.

- \[33\]
  C. Pinneri _et al._, “Sample-efficient cross-entropy method for real-time
  planning,” in _Proc. 2020 Conf. Robot Learn._, vol. 155, 2021, pp.
  1049–1065.

- \[34\]
  A. Argenson and G. Dulac-Arnold, “Model-based offline planning,” in
  _Int. Conf. Learn. Represent._, 2021.

- \[35\]
  K. Paster, S. A. McIlraith, and J. Ba, “Planning from pixels using inverse
  dynamics models,” in _Int. Conf. Learn. Represent._, 2021.

- \[36\]
  E. Trevisan and J. Alonso-Mora, “Biased-MPPI: Informing sampling-based model
  predictive control by fusing ancillary controllers,” _IEEE Robotics and_
  _Automation Letters_, vol. 9, no. 6, pp. 5871–5878, 2024.

- \[37\]
  Y. Wang _et al._, “PRISM: PRior-guided imagination sampling in world
  models,” _arXiv:2606.07974v2_, 2026.

- \[38\]
  H. Nguyen, X. Xu, and X. Huang, “Latent geometry beyond search: Amortizing
  planning in world models,” _arXiv:2605.08732_, 2026.

- \[39\]
  S. Bansal, O. Naphade, C. Aggarwal, and Vrishin M, “LePlanner: An
  iterative amortized controller for world models,” _arXiv:2609.13845_,
  2026.

- \[40\]
  Z. Li, P. Wu, X. Han, R. Cai, and Y. Du, “Structured 4D latent predictive
  model for robot planning,” _arXiv:2607.01166_, 2026.

- \[41\]
  W. Zhang _et al._, “Hierarchical planning with latent world models,” in
  _Conf. Robot Learn._, 2026.

- \[42\]
  S. Park, K. Frans, B. Eysenbach, and S. Levine, “OGBench: Benchmarking
  offline goal-conditioned RL,” in _Int. Conf. Learn. Represent._,
  2025.


## Appendix

The supplementary control results use a separate RTX 4090 evaluation with
aligned action histories in the Forward rollout (Appendix [D](https://arxiv.org/html/2607.26056v2#Sx1.SS4 "D Evaluation Protocol ‣ Appendix ‣ INTACT: Isomorphic Intent-to-Action Learningfor Search-Free World Models")).
For task-specific models, macro success is 95.58% in _Direct_ mode and
96.92% with Guarded A, compared with 95.61% and 96.58% in
Table [IV](https://arxiv.org/html/2607.26056v2#S4 "IV Experiments ‣ INTACT: Isomorphic Intent-to-Action Learningfor Search-Free World Models"). All comparisons within an evaluation use the same
rollout implementation.

### A Identification on Local and Goal Supports

Fix the action history and suppress a−a^{-} in the notation. Let νloc\\nu\_{\\rm loc}
be the distribution of (zs,zs+1)(z\_{s},z\_{s+1}) and νgoal\\nu\_{\\rm goal} the distribution of
(zs,sg⁡(zg))(z\_{s},\\operatorname{sg}(z\_{g})) induced by the training clips, and let
pE⋆(⋅∣z,y)p\_{E}^{\\star}(\\cdot\\mid z,y) be the expert one-block action law at a supported
pair. The two terms of ( [3](https://arxiv.org/html/2607.26056v2#S3.E3 "In III-B Local and Goal Intent ‣ III Method ‣ INTACT: Isomorphic Intent-to-Action Learningfor Search-Free World Models")) are the risks

|     |     |     |     |
| --- | --- | --- | --- |
|  | Rν(η)=𝔼(z,y)∼ν𝔼a∼pE⋆(⋅∣z,y)\[−logpη(a∣z,y)\],R\_{\\nu}(\\eta)=\\mathbb{E}\_{(z,y)\\sim\\nu}\\,\\mathbb{E}\_{a\\sim p\_{E}^{\\star}(\\cdot\\mid z,y)}\\left\[-\\log p\_{\\eta}(a\\mid z,y)\\right\], |  | (8) |

with ν∈{νloc,νgoal}\\nu\\in\\{\\nu\_{\\rm loc},\\nu\_{\\rm goal}\\}, so that
ℒI2A=λinv​Rνloc+λgoal​Rνgoal\\mathcal{L}\_{\\rm I2A}=\\lambda\_{\\rm inv}R\_{\\nu\_{\\rm loc}}+\\lambda\_{\\rm goal}R\_{\\nu\_{\\rm goal}}.

Proposition 1 (Local supervision does not fix goal behavior).
If pη(⋅∣z,y)=pη′(⋅∣z,y)p\_{\\eta}(\\cdot\\mid z,y)=p\_{\\eta^{\\prime}}(\\cdot\\mid z,y) for νloc\\nu\_{\\rm loc}-almost
every (z,y)(z,y), then Rνloc​(η)=Rνloc​(η′)R\_{\\nu\_{\\rm loc}}(\\eta)=R\_{\\nu\_{\\rm loc}}(\\eta^{\\prime}). In
particular, RνlocR\_{\\nu\_{\\rm loc}} cannot distinguish two operators that differ
only on goal conditions outside supp⁡νloc\\operatorname{supp}\\nu\_{\\rm loc}.

_Proof._ The integrand of ( [8](https://arxiv.org/html/2607.26056v2#Sx1.E8 "In A Identification on Local and Goal Supports ‣ Appendix ‣ INTACT: Isomorphic Intent-to-Action Learningfor Search-Free World Models")) at (z,y)(z,y) depends on the
operator only through pη(⋅∣z,y)p\_{\\eta}(\\cdot\\mid z,y). Equal integrands
νloc\\nu\_{\\rm loc}-almost everywhere give equal integrals. □\\square

When a deployment goal condition lies outside the local support, the local
inverse risk does not constrain its action law. The goal term supplies
supervision on the goal support.

Proposition 2 (Paired likelihood recovers both supports).
Let λinv,λgoal>0\\lambda\_{\\rm inv},\\lambda\_{\\rm goal}>0 and assume the model class
contains some η⋆\\eta^{\\star} with pη⋆=pE⋆p\_{\\eta^{\\star}}=p\_{E}^{\\star} on
supp⁡νloc∪supp⁡νgoal\\operatorname{supp}\\nu\_{\\rm loc}\\cup\\operatorname{supp}\\nu\_{\\rm goal}. Then
η\\eta minimizes ℒI2A\\mathcal{L}\_{\\rm I2A} if and only if
pη(⋅∣z,y)=pE⋆(⋅∣z,y)p\_{\\eta}(\\cdot\\mid z,y)=p\_{E}^{\\star}(\\cdot\\mid z,y) for νloc\\nu\_{\\rm loc}\- and
νgoal\\nu\_{\\rm goal}-almost every (z,y)(z,y). Hence two supported endpoints with
y∼zy′y\\sim\_{z}y^{\\prime} receive the same predicted action law, and endpoints with
different expert laws receive different predicted laws.

_Proof._ At every supported pair,

|     |     |     |     |     |
| --- | --- | --- | --- | --- |
|  |  | 𝔼a∼pE⋆​\[−log⁡pη​(a∣z,y)\]\\displaystyle\\mathbb{E}\_{a\\sim p\_{E}^{\\star}}\[-\\log p\_{\\eta}(a\\mid z,y)\] |  | (9) |
|  |  | =H\[pE⋆(⋅∣z,y)\]+DKL(pE⋆∥pη).\\displaystyle=H\\!\\left\[p\_{E}^{\\star}(\\cdot\\mid z,y)\\right\]+D\_{\\rm KL}\\!\\left(p\_{E}^{\\star}\\,\\\|\\,p\_{\\eta}\\right). |  |

Integrating over both supports, the entropy terms do not depend on η\\eta, and
the weighted KL terms are nonnegative. They vanish for η⋆\\eta^{\\star}, so the
minimizers are exactly the operators with zero KL almost everywhere on both
supports. The last statement follows because action equivalence is defined
by equality of expert laws. □\\square

Parameter sharing.
Proposition 2 holds for any well-specified model, shared or not. With finite data and capacity, a shared parameter set couples the local and
goal objectives.
Table [IV-C](https://arxiv.org/html/2607.26056v2#S4.SS3 "IV-C RQ2: Does the Shared Construction Matter? ‣ IV Experiments ‣ INTACT: Isomorphic Intent-to-Action Learningfor Search-Free World Models") compares shared and separate operators with
matched parameter counts.

Action selection in Direct mode.
For the diagonal Gaussian in ( [4](https://arxiv.org/html/2607.26056v2#S3.E4 "In III-C Shared Actor and Single-Task Training ‣ III Method ‣ INTACT: Isomorphic Intent-to-Action Learningfor Search-Free World Models")), minimizing
DKL(pE⋆∥pη)D\_{\\rm KL}(p\_{E}^{\\star}\\\|p\_{\\eta}) matches the mean and variance of each action
coordinate. At this optimum, Direct mode executes the conditional mean. If
the expert uses several distinct actions at the same input, their mean can
fall between those actions.

Encoder optimization.
With a fixed encoder, the best achievable risk is
H(a∣z,m)=H(a∣o,z,m)+I(a;o∣z,m)H(a\\mid z,m)=H(a\\mid o,z,m)+I(a;o\\mid z,m). The second term is positive when
two observations that need different actions under the same intent are mapped
to the same latent. Back-propagating the likelihood into EθE\_{\\theta} provides a training signal to
separate such observations; a frozen encoder retains these ambiguities.

Paired versus sampled endpoints.
Drawing one endpoint per transition (local with probability 1−p1-p, goal with
probability pp) gives the same expected loss as a weighted sum of the two
risks. We evaluate both calls on every transition and set their relative
weight with λinv\\lambda\_{\\rm inv} and λgoal\\lambda\_{\\rm goal}.

### B Method Derivations

Waypoint intent.
The waypoint variant minimizes the sum of squared latent increments over
the remaining steps of a horizon-HH segment,

|     |     |     |     |
| --- | --- | --- | --- |
|  | min⁡∑j=kH−1δk,…,δH−1⁡‖δj‖22s.t.∑j=kH−1δj=zg−zt+k.\\min\_{\\delta\_{k},\\ldots,\\delta\_{H-1}}\\sum\_{j=k}^{H-1}\\\|\\delta\_{j}\\\|\_{2}^{2}\\quad\\text{s.t.}\\quad\\sum\_{j=k}^{H-1}\\delta\_{j}=z\_{g}-z\_{t+k}. |  | (10) |

The solution splits the remaining displacement evenly,

|     |     |     |     |
| --- | --- | --- | --- |
|  | mt+kwp=sg⁡(zg)−zt+kH−k,qt+k=zt+k+mt+kwp,m^{\\rm wp}\_{t+k}=\\frac{\\operatorname{sg}(z\_{g})-z\_{t+k}}{H-k},\\qquad q\_{t+k}=z\_{t+k}+m^{\\rm wp}\_{t+k}, |  | (11) |

and the waypoint qt+kq\_{t+k} replaces zgz\_{g} in the goal call. This rescales the goal request by the remaining horizon and assigns equal
latent progress to each step. The raw
displacement mgoal=sg⁡(zg)−zsm^{\\rm goal}=\\operatorname{sg}(z\_{g})-z\_{s} keeps both direction and distance and
lets the operator choose how far to move from the current state. The two
versions share all other components; Appendices [E](https://arxiv.org/html/2607.26056v2#Sx1.SS5 "E Design Selection ‣ Appendix ‣ INTACT: Isomorphic Intent-to-Action Learningfor Search-Free World Models")
and [F](https://arxiv.org/html/2607.26056v2#Sx1.SS6 "F Extended Results ‣ Appendix ‣ INTACT: Isomorphic Intent-to-Action Learningfor Search-Free World Models") compare them.

Latent rollout geometry.
During a rollout in Direct mode, the realized step can be written as

|     |     |     |     |
| --- | --- | --- | --- |
|  | Δ​zk=αk​(zk,mk,ak−)​mk+rk,\\Delta z\_{k}=\\alpha\_{k}(z\_{k},m\_{k},a\_{k}^{-})\\,m\_{k}+r\_{k}, |  | (12) |

where αk\\alpha\_{k} is the progress chosen by the operator and rkr\_{k} collects
detours, contact changes, and other residuals. INTACT does not penalize
rkr\_{k}. The alternative is a linearity loss that pulls intermediate latents
onto the chord,

|     |     |     |     |
| --- | --- | --- | --- |
|  | ℒlin=∑k=1H−1‖zt+k−\[(1−kH)​zt+kH​zg\]‖22.\\mathcal{L}\_{\\rm lin}=\\sum\_{k=1}^{H-1}\\bigl\\\|z\_{t+k}-\\bigl\[(1-\\tfrac{k}{H})z\_{t}+\\tfrac{k}{H}z\_{g}\\bigr\]\\bigr\\\|\_{2}^{2}. |  | (13) |

Appendix [I](https://arxiv.org/html/2607.26056v2#Sx1.SS9 "I Latent Linearity Stress Test ‣ Appendix ‣ INTACT: Isomorphic Intent-to-Action Learningfor Search-Free World Models") tests this loss directly.

Interaction slot.
For an endpoint input q=z+δq=z+\\delta, the product slot equals
z⊙q=z⊙z+z⊙δz\\odot q=z\\odot z+z\\odot\\delta, so part of it does not depend on the
request. With a displacement input mm, the product z⊙mz\\odot m is a pure
state–intent interaction. If this interaction matters, the product should
help more for displacement inputs than for endpoint inputs.
Table [E](https://arxiv.org/html/2607.26056v2#Sx1.SS5 "E Design Selection ‣ Appendix ‣ INTACT: Isomorphic Intent-to-Action Learningfor Search-Free World Models") tests this with matched pairs, and variant G
centers only the product of an endpoint input.

Goal-call inputs.
The goal call is not conditioned on the remaining horizon. Within a clip,
the goal zt+Tz\_{t+T} lies T−j∈{1,…,7}T-j\\in\\{1,\\ldots,7\\} steps ahead of the current latent, but the operator sees only the
current latent, the displacement, the interaction slot, and the previous action
block.

### C Implementation Details

Table [C](https://arxiv.org/html/2607.26056v2#Sx1.SS3 "C Implementation Details ‣ Appendix ‣ INTACT: Isomorphic Intent-to-Action Learningfor Search-Free World Models") lists the architecture and optimization settings.
The task-specific and shared-encoder models differ only in the rows that show
two values. The backbone (encoder, projector, Forward Predictor, and action
embedding) has 18.03M trainable parameters per task, and the action operator
adds 2.91M. The shared-encoder implementation also passes one constant-zero
latent slot to the operator; it has no effect on the output.

\\fnum@table

: Architecture and training settings. Where two values are given, the first is the task-specific E1 model and the
second the shared-encoder E5 model.

|     |     |
| --- | --- |
| Component | Setting |
| Encoder | ViT-Tiny/14, ×224224\\!\\times\\!224 RGB, from scratch |
| Projector | 2-layer MLP, hidden 2048, BatchNorm, d=192d=192 |
| Forward Predictor | causal transformer, 6 layers, 16 heads, |
|  | head dim 64, MLP 2048, dropout 0.1, N=3N=3 |
| Action block | B=5B=5 primitive actions |
| Action operator | 3-layer MLP, width 1024, LayerNorm, GELU |
| Output | diagonal Gaussian, log⁡σ∈\[−5,2\]\\log\\sigma\\in\[-5,2\] |
| Clip length | 8 frames (T=7T=7 transitions) |
| Optimizer | AdamW, lr ×10−45\\!\\times\\!10^{-4}, weight decay 10−310^{-3} |
| Gradient clipping | 1.0 |
| Batch size | 256 (per task for the shared encoder) |
| Loss weights | forward 1.0, λinv=0.1\\lambda\_{\\rm inv}=0.1, λgoal=0.05\\lambda\_{\\rm goal}=0.05 |
| SIGReg | 17 knots, 1024 projections; 0.02 / 0.03 |
| Epochs | 1 / 5 |
| Training seeds | {3072,3073,3074}\\{3072,3073,3074\\} / {0,42,3072}\\{0,42,3072\\} |
| Attention | math SDPA, deterministic algorithms |
| Data split | 90% train / 10% validation |

### D Evaluation Protocol

Episodes and statistics.
All tasks use the official LeWM environments, start–goal sampler, and success
predicates. Each checkpoint is evaluated with seeds {0,1,42}\\{0,1,42\\} and 100
episodes per seed. The 300 episodes are pooled per checkpoint; tables report
the mean and sample standard deviation over three training seeds. Macro
values are first averaged over tasks within each training seed, so a Macro
deviation can be smaller than the taskwise deviations.

Action history.
At an expert-continuation start tt, the actor receives the five preceding
primitive actions of the expert trajectory. Slots before the first frame use
the raw zero action, normalized with the training statistics. After each
environment step, the executed primitive action enters this window and the
oldest one leaves. Within a rollout in Direct mode, every Forward call receives the
action context 𝒜k\\mathcal{A}\_{k} of ( [7](https://arxiv.org/html/2607.26056v2#S3.E7 "In III-E Direct Mode and Optional Prior-Guided Search ‣ III Method ‣ INTACT: Isomorphic Intent-to-Action Learningfor Search-Free World Models")): the newest NN blocks
after appending the current proposal a¯k\\bar{a}\_{k}.

Planners.
Table [D](https://arxiv.org/html/2607.26056v2#Sx1.SS4 "D Evaluation Protocol ‣ Appendix ‣ INTACT: Isomorphic Intent-to-Action Learningfor Search-Free World Models") lists the planner settings. CEM operates on
normalized raw-action sequences of H=5H=5 blocks with the Forward terminal cost
of LeWM. Pure CEM initializes from a zero mean and does not call the action
operator. Actor-on CEM replaces the zero mean with the Direct plan. Guarded
A also starts from the Direct plan, but each round keeps the Direct reference
and the best sequence observed so far as fixed candidates, refits the mean and
standard deviation to the top 16 of 128 samples, and finally re-scores the
refitted mean; it returns the lowest-cost sequence observed. All planners use
batch size 1 and execute Rexec=5R\_{\\rm exec}=5 blocks before replanning unless
stated otherwise.

\\fnum@table

: Planner settings.KK: samples per iteration; II: iterations; σ0\\sigma\_{0}: initial standard
deviation in normalized action units.

|     |     |     |     |     |     |
| --- | --- | --- | --- | --- | --- |
| Planner | K×IK\\!\\times\\!I | Top-kk | σ0\\sigma\_{0} | Init. | Operator |
| Direct | – | – | – | – | ✓ |
| Pure CEM | ×30300\\!\\times\\!30 | 30 | 1.0 | zero | – |
| Pure CEM (Fig. [4](https://arxiv.org/html/2607.26056v2#S4.F4 "Fig. 4 ‣ IV Experiments ‣ INTACT: Isomorphic Intent-to-Action Learningfor Search-Free World Models")) | ×1030\\!\\times\\!10 | 5 | 1.0 | zero | – |
| Actor-on CEM | ×30300\\!\\times\\!30 | 30 | 1.0 | Direct | ✓ |
| Guarded A | ×3128\\!\\times\\!3 | 16 | 0.25 | Direct | ✓ |

Hardware.
We use NVIDIA RTX 4090 GPUs for the supplementary simulation evaluations.
Table [IV](https://arxiv.org/html/2607.26056v2#S4 "IV Experiments ‣ INTACT: Isomorphic Intent-to-Action Learningfor Search-Free World Models") gives the published baselines, and
Table [IV](https://arxiv.org/html/2607.26056v2#S4 "IV Experiments ‣ INTACT: Isomorphic Intent-to-Action Learningfor Search-Free World Models") reports latency from a separate timing run.

### E Design Selection

We compare input designs on PushT using one
full-data epoch, three training seeds (3072–3074), and the math backend for
scaled dot-product attention. We evaluate in Direct mode unless stated otherwise.

\\fnum@table

: PushT intent-input grammar. Direct SR (%). qtq\_{t} is the waypoint of ( [11](https://arxiv.org/html/2607.26056v2#Sx1.E11 "In B Method Derivations ‣ Appendix ‣ INTACT: Isomorphic Intent-to-Action Learningfor Search-Free World Models")); E is the
final model (Table [IV](https://arxiv.org/html/2607.26056v2#S4 "IV Experiments ‣ INTACT: Isomorphic Intent-to-Action Learningfor Search-Free World Models")).

|     |     |     |     |
| --- | --- | --- | --- |
| ID | Intent input | Interaction | Direct SR |
| A | qtq\_{t} | zt⊙qtz\_{t}\\odot q\_{t} | ±0.5883.33\\!\\pm\\!0.58 |
| B | qtq\_{t} | – | ±1.5084.56\\!\\pm\\!1.50 |
| G | qtq\_{t} | zt⊙(qt−zt)z\_{t}\\odot(q\_{t}-z\_{t}) | ±1.0284.11\\!\\pm\\!1.02 |
| C | qt−ztq\_{t}-z\_{t} | zt⊙(qt−zt)z\_{t}\\odot(q\_{t}-z\_{t}) | ±2.1486.89\\!\\pm\\!2.14 |
| D | qt−ztq\_{t}-z\_{t} | – | ±1.7686.33\\!\\pm\\!1.76 |
| F | zg−ztz\_{g}-z\_{t} | – | ±0.1986.22\\!\\pm\\!0.19 |
| E | zg−ztz\_{g}-z\_{t} | zt⊙(zg−zt)z\_{t}\\odot(z\_{g}-z\_{t}) | ±1.53\\mathbf{87.67\\!\\pm\\!1.53} |

Intent input.
Table [E](https://arxiv.org/html/2607.26056v2#Sx1.SS5 "E Design Selection ‣ Appendix ‣ INTACT: Isomorphic Intent-to-Action Learningfor Search-Free World Models") varies the intent coordinate and the interaction
slot. Moving from the waypoint endpoint to its displacement (A→\\toC) adds
3.56 points, and replacing the waypoint displacement with the raw goal
displacement (C→\\toE) adds another 0.78. The product slot helps with
displacement inputs (C−-D =+0.56=+0.56, E−-F =+1.45=+1.45) but not with the raw
endpoint (A−-B =−1.23=-1.23). Centering only the product of an endpoint input
(G) recovers part of the gap to C. Most of the gain therefore comes from
giving the operator a displacement; the product and the raw goal add smaller
improvements relative to the observed variation across three training seeds.

Re-encoding interval.
Replanning after 1, 2, or 5 executed blocks gives 89.00/89.33/87.67% for E
and 88.56/87.44/86.22% for F. Executing all five blocks costs 1.3–2.3
points while replanning five times less often.

Gradient routing and latent straightening.
In the waypoint model A, detaching the encoder from the goal branch gives
81.89% and adding a chord penalty of weight 0.01 gives 82.44%, compared with
83.33% for the jointly trained model. The penalty lowers chord error but not
the control error. A strong flexible linearity weight of 0.3 reduces Direct
SR to 17.67% (Appendix [I](https://arxiv.org/html/2607.26056v2#Sx1.SS9 "I Latent Linearity Stress Test ‣ Appendix ‣ INTACT: Isomorphic Intent-to-Action Learningfor Search-Free World Models")).

Optimization.
For the waypoint model, SIGReg weights 0.02/0.03/0.04/0.09 give
83.11/81.89/83.00/79.00%. The lower weights give similar success rates in this sweep. A single-seed Huber-regression actor reaches 62.33%, well below
the probabilistic actor at the same setting. Forward-loss weights
1.0/0.3/0.1 give 81.89/79.78/72.56%; removing the Forward loss and bypassing
the predictor gives 28.44%, so action learning does not replace world
prediction. A higher learning rate of ×10−47.5\\!\\times\\!10^{-4} gives
±2.6784.56\\!\\pm\\!2.67%. Training for a second epoch raises SR from
±1.5779.44\\!\\pm\\!1.57% (epoch 1 of the same two-epoch schedule) to
±0.9685.56\\!\\pm\\!0.96%. The two-epoch model also has a higher effective rank
(about 59, against 44 for the selected one-epoch model).

\\fnum@table

: Planner matrix on the task-specific E1 checkpoints. Official SR (%), three training seeds; Worst is the lowest task. “Plan”
starts the raw-action CEM from the Direct plan; trust variants add a penalty
with weight one. Guarded rules keep the Direct plan and the best observed
sequence as candidates in every round.

|     |     |     |     |     |     |     |     |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Planner | Setting | PushT | Cube | Reacher | TwoRoom | Macro | Worst |
| Direct | – | 87.67 | 100.00 | 97.11 | 97.56 | 95.58 | 87.67 |
| Actor particles | K​128K128, I​1I1 | 92.22 | 100.00 | 95.33 | 98.11 | 96.42 | 92.22 |
| Actor particles | K​128K128, I​3I3 | 93.67 | 100.00 | 93.89 | 97.33 | 96.22 | 93.67 |
| Plan + raw CEM | σ0=0.05\\sigma\_{0}=0.05 | 90.56 | 100.00 | 97.44 | 97.67 | 96.42 | 90.56 |
| Plan + raw CEM | σ0=0.10\\sigma\_{0}=0.10 | 91.33 | 100.00 | 97.00 | 97.89 | 96.56 | 91.33 |
| Plan + raw CEM | σ0=0.25\\sigma\_{0}=0.25 | 92.11 | 99.78 | 97.33 | 97.89 | 96.78 | 92.11 |
| Plan + raw CEM | σ0=0.50\\sigma\_{0}=0.50 | 93.22 | 99.78 | 94.44 | 97.89 | 96.33 | 93.22 |
| Plan + raw CEM | σ0=1.00\\sigma\_{0}=1.00 | 88.78 | 99.56 | 87.56 | 98.00 | 93.47 | 87.56 |
| Plan + L2 trust | σ0=0.50\\sigma\_{0}=0.50 | 93.44 | 99.78 | 94.67 | 97.89 | 96.44 | 93.44 |
| Plan + actor-NLL trust | σ0=0.50\\sigma\_{0}=0.50 | 93.11 | 100.00 | 94.78 | 97.89 | 96.44 | 93.11 |
| Guarded A | K​128K128, I​3I3, σ0=0.25\\sigma\_{0}=0.25 | 91.78 | 99.78 | 98.11 | 98.00 | 96.92 | 91.78 |
| Guarded B | K​256K256, I​3I3, σ0=0.25\\sigma\_{0}=0.25 | 92.33 | 99.89 | 98.22 | 98.00 | 97.11 | 92.33 |
| Guarded C | K​128K128, I​5I5, smoothed | 91.56 | 99.78 | 98.67 | 97.78 | 96.94 | 91.56 |
| Guarded D | K​128K128, I​3I3, actor cov. + L2 | 92.00 | 99.78 | 98.22 | 98.11 | 97.03 | 92.00 |
| Pure raw CEM | K​128K128, I​3I3 | 58.00 | 65.22 | 73.89 | 79.78 | 69.22 | 58.00 |
| Pure raw CEM | K​300K300, I​30I30 | 87.89 | 67.44 | 83.33 | 83.22 | 80.47 | 67.44 |

Verifier.
Table [E](https://arxiv.org/html/2607.26056v2#Sx1.SS5 "E Design Selection ‣ Appendix ‣ INTACT: Isomorphic Intent-to-Action Learningfor Search-Free World Models") compares the search rules built around the
Direct plan. Every rule that starts from the plan improves PushT, where Direct
is weakest. Without a guard, search can also hurt: at σ0=1.0\\sigma\_{0}=1.0 Reacher
drops from 97.11% to 87.56%, and the trust penalties and actor particles lose
1.8–3.2 points on Reacher. The four guarded rules keep Reacher above 98% and lie
within 0.2 points of each other in Macro. Guarded A uses 384 candidates
and no extra terms, so it is the verifier reported in the main
text. The actor-particle rule with three rounds gives the best worst-task
score (93.67%) and is an alternative when PushT matters most. With the actor
switched off, the same 384-candidate budget reaches only 69.22%.

### F Extended Results

\\fnum@table

: Task-specific E1 models under all four planners. RTX 4090 re-evaluation under the official task protocol. Entries give
success rate (%), mean ±\\pm sample SD over three training seeds.

|     |     |     |     |     |     |     |
| --- | --- | --- | --- | --- | --- | --- |
| Planner | Candidates | PushT | Cube | Reacher | TwoRoom | Macro |
| Pure CEM ×30300\\!\\times\\!30 | 9,000 | ±3.4087.89\\!\\pm\\!3.40 | ±1.1767.44\\!\\pm\\!1.17 | ±1.7683.33\\!\\pm\\!1.76 | ±0.5183.22\\!\\pm\\!0.51 | ±1.1380.47\\!\\pm\\!1.13 |
| Actor-on CEM ×30300\\!\\times\\!30 | 9,000 | ±2.60\\mathbf{92.67\\!\\pm\\!2.60} | ±1.0297.11\\!\\pm\\!1.02 | ±2.0890.33\\!\\pm\\!2.08 | ±1.26\\mathbf{98.22\\!\\pm\\!1.26} | ±0.6094.58\\!\\pm\\!0.60 |
| Direct | 0 | ±1.5387.67\\!\\pm\\!1.53 | ±0.00\\mathbf{100.00\\!\\pm\\!0.00} | ±0.5197.11\\!\\pm\\!0.51 | ±1.2697.56\\!\\pm\\!1.26 | ±0.6095.58\\!\\pm\\!0.60 |
| Guarded A | 384 | ±0.5191.78\\!\\pm\\!0.51 | ±0.1999.78\\!\\pm\\!0.19 | ±0.19\\mathbf{98.11\\!\\pm\\!0.19} | ±0.8898.00\\!\\pm\\!0.88 | ±0.30\\mathbf{96.92\\!\\pm\\!0.30} |

\\fnum@table

: Official protocol and CLEAR-LeWM v0.9 Moderate on the
task-specific E1 checkpoints. Same checkpoints and seeds for both protocols; scores from different
protocols are not averaged together.

|     |     |     |     |     |     |     |
| --- | --- | --- | --- | --- | --- | --- |
| Protocol | Planner | PushT | Cube | Reacher | TwoRoom | Macro |
| Official | Pure CEM ×30300\\!\\times\\!30 | ±3.4087.89\\!\\pm\\!3.40 | ±1.1767.44\\!\\pm\\!1.17 | ±1.7683.33\\!\\pm\\!1.76 | ±0.5183.22\\!\\pm\\!0.51 | ±1.1380.47\\!\\pm\\!1.13 |
| Official | Direct | ±1.5387.67\\!\\pm\\!1.53 | ±0.00100.00\\!\\pm\\!0.00 | ±0.5197.11\\!\\pm\\!0.51 | ±1.2697.56\\!\\pm\\!1.26 | ±0.6095.58\\!\\pm\\!0.60 |
| Official | Guarded A | ±0.5191.78\\!\\pm\\!0.51 | ±0.1999.78\\!\\pm\\!0.19 | ±0.1998.11\\!\\pm\\!0.19 | ±0.8898.00\\!\\pm\\!0.88 | ±0.3096.92\\!\\pm\\!0.30 |
| CLEAR Moderate | Pure CEM ×30300\\!\\times\\!30 | ±2.3389.67\\!\\pm\\!2.33 | ±2.0448.89\\!\\pm\\!2.04 | ±1.3982.22\\!\\pm\\!1.39 | ±2.0172.22\\!\\pm\\!2.01 | ±0.6073.25\\!\\pm\\!0.60 |
| CLEAR Moderate | Direct | ±1.7688.33\\!\\pm\\!1.76 | ±0.00100.00\\!\\pm\\!0.00 | ±0.3898.11\\!\\pm\\!0.38 | ±2.5295.44\\!\\pm\\!2.52 | ±0.9895.47\\!\\pm\\!0.98 |
| CLEAR Moderate | Guarded A | ±0.5894.33\\!\\pm\\!0.58 | ±0.1999.89\\!\\pm\\!0.19 | ±0.8498.78\\!\\pm\\!0.84 | ±2.0395.67\\!\\pm\\!2.03 | ±0.5097.17\\!\\pm\\!0.50 |

Task-specific planners.
Table [F](https://arxiv.org/html/2607.26056v2#Sx1.SS6 "F Extended Results ‣ Appendix ‣ INTACT: Isomorphic Intent-to-Action Learningfor Search-Free World Models") reports per-task success for the four planners in the RTX 4090 evaluation.
Starting CEM from the Direct plan raises PushT from 87.67% to 92.67% but
lowers Cube to 97.11% and Reacher to 90.33%. With 9,000 unit-variance
candidates, the search can move far away from a plan that was already good.
Guarded A always keeps the Direct plan as a candidate and samples with
σ0=0.25\\sigma\_{0}=0.25. It keeps most of the PushT gain (91.78%) and does not lose
on Reacher (98.11%).

Corrected protocol.
Table [F](https://arxiv.org/html/2607.26056v2#Sx1.SS6 "F Extended Results ‣ Appendix ‣ INTACT: Isomorphic Intent-to-Action Learningfor Search-Free World Models") repeats the evaluation under CLEAR-LeWM
Moderate (Appendix [L](https://arxiv.org/html/2607.26056v2#Sx1.SS12 "L Corrected Evaluation Protocol ‣ Appendix ‣ INTACT: Isomorphic Intent-to-Action Learningfor Search-Free World Models")). The three planners keep the same order
as under the official protocol, and Direct and Guarded A stay within one point
of their official Macro. Cube drops for Pure CEM, from 67.44% to 48.89%,
because CLEAR removes start–goal pairs that are already solved.

\\fnum@table

: PushT waypoint attribution chain. Pure CEM disables the action operator. Probes are frozen and trained on
disjoint episodes. The last row also changes SIGReg from 0.09 to 0.03.

|     |     |     |     |     |     |
| --- | --- | --- | --- | --- | --- |
| Training | Direct | CEM×1030\\!\\times\\!10 | StateR2R^{2} | ActionR2R^{2} | Rank |
| LeWM | – | ±10.2441.22\\!\\pm\\!10.24 | .616 | .673 | 63.7 |
| ++ local inverse | ±1.0736.56\\!\\pm\\!1.07 | ±2.2757.22\\!\\pm\\!2.27 | .652 | .791 | 67.0 |
| ++ waypoint intent | ±0.8879.00\\!\\pm\\!0.88 | ±2.5959.44\\!\\pm\\!2.59 | .658 | .786 | 67.0 |
| SIGReg 0.03 | ±1.95\\mathbf{81.89\\!\\pm\\!1.95} | ±1.71\\mathbf{69.22\\!\\pm\\!1.71} | .680 | .804 | 43.7 |

Waypoint attribution chain.
Table [F](https://arxiv.org/html/2607.26056v2#Sx1.SS6 "F Extended Results ‣ Appendix ‣ INTACT: Isomorphic Intent-to-Action Learningfor Search-Free World Models") adds the components of the waypoint model one at a
time. A local inverse loss alone barely supports Direct control (36.56%) but
already improves the actor-free planner from 41.22% to 57.22%. Adding the
goal call lifts Direct to 79.00%. Lowering SIGReg to 0.03 improves both
interfaces and both probes while reducing effective rank, so a higher rank is
not required for a better action representation.

\\fnum@table

: Shared-encoder objectives at E1 and E5. Six training objectives with the same encoder and seeds {0,42,3072}\\{0,42,3072\\}.
“Waypoint” variants use the waypoint goal call of ( [11](https://arxiv.org/html/2607.26056v2#Sx1.E11 "In B Method Derivations ‣ Appendix ‣ INTACT: Isomorphic Intent-to-Action Learningfor Search-Free World Models"));
“goal” variants use the raw displacement. LeWM has no action operator and
is evaluated with Pure CEM throughout.

|     |     |     |     |     |     |     |
| --- | --- | --- | --- | --- | --- | --- |
| Objective | Planner | PushT | Cube | Reacher | TwoRoom | Macro |
| E1 |
| LeWM | CEM ×30300\\!\\times\\!30 | ±7.0217.00\\!\\pm\\!7.02 | ±3.1051.78\\!\\pm\\!3.10 | ±4.02\\mathbf{22.56\\!\\pm\\!4.02} | ±1.3533.44\\!\\pm\\!1.35 | ±2.1031.19\\!\\pm\\!2.10 |
| Local intent only | Direct | ±4.3428.89\\!\\pm\\!4.34 | ±5.1851.44\\!\\pm\\!5.18 | ±3.0112.89\\!\\pm\\!3.01 | ±13.0759.56\\!\\pm\\!13.07 | ±3.8338.19\\!\\pm\\!3.83 |
| Waypoint intent only | Direct | ±0.6919.22\\!\\pm\\!0.69 | ±7.5268.44\\!\\pm\\!7.52 | ±4.1911.22\\!\\pm\\!4.19 | ±31.2444.89\\!\\pm\\!31.24 | ±7.8935.94\\!\\pm\\!7.89 |
| Goal intent only | Direct | ±2.6027.33\\!\\pm\\!2.60 | ±2.00\\mathbf{74.00\\!\\pm\\!2.00} | ±1.4511.67\\!\\pm\\!1.45 | ±16.0147.33\\!\\pm\\!16.01 | ±5.0340.08\\!\\pm\\!5.03 |
| Waypoint INTACT | Direct | ±8.22\\mathbf{31.89\\!\\pm\\!8.22} | ±10.6069.56\\!\\pm\\!10.60 | ±6.3810.89\\!\\pm\\!6.38 | ±9.64\\mathbf{60.33\\!\\pm\\!9.64} | ±7.43\\mathbf{43.17\\!\\pm\\!7.43} |
| Goal INTACT | Direct | ±6.3927.33\\!\\pm\\!6.39 | ±8.7663.11\\!\\pm\\!8.76 | ±3.2011.22\\!\\pm\\!3.20 | ±21.6448.78\\!\\pm\\!21.64 | ±5.9537.61\\!\\pm\\!5.95 |
| E5, actor-disabled Pure CEM ×30300\\!\\times\\!30 |
| LeWM | Pure CEM | ±2.8974.00\\!\\pm\\!2.89 | ±1.9267.11\\!\\pm\\!1.92 | ±1.9083.78\\!\\pm\\!1.90 | ±9.3439.89\\!\\pm\\!9.34 | ±2.7666.19\\!\\pm\\!2.76 |
| Local intent only | Pure CEM | ±0.5174.78\\!\\pm\\!0.51 | ±2.2266.56\\!\\pm\\!2.22 | ±0.9682.78\\!\\pm\\!0.96 | ±0.6950.89\\!\\pm\\!0.69 | ±0.2268.75\\!\\pm\\!0.22 |
| Waypoint intent only | Pure CEM | ±4.8277.56\\!\\pm\\!4.82 | ±0.1968.11\\!\\pm\\!0.19 | ±4.9184.00\\!\\pm\\!4.91 | ±8.3438.89\\!\\pm\\!8.34 | ±3.5867.14\\!\\pm\\!3.58 |
| Goal intent only | Pure CEM | ±3.15\\mathbf{80.11\\!\\pm\\!3.15} | ±2.0368.33\\!\\pm\\!2.03 | ±1.92\\mathbf{85.11\\!\\pm\\!1.92} | ±9.7940.78\\!\\pm\\!9.79 | ±2.1468.58\\!\\pm\\!2.14 |
| Waypoint INTACT | Pure CEM | ±4.1678.67\\!\\pm\\!4.16 | ±2.65\\mathbf{71.00\\!\\pm\\!2.65} | ±0.3381.67\\!\\pm\\!0.33 | ±4.3745.00\\!\\pm\\!4.37 | ±1.0169.08\\!\\pm\\!1.01 |
| Goal INTACT | Pure CEM | ±1.7677.67\\!\\pm\\!1.76 | ±3.4270.22\\!\\pm\\!3.42 | ±1.3381.67\\!\\pm\\!1.33 | ±3.66\\mathbf{52.78\\!\\pm\\!3.66} | ±0.51\\mathbf{70.58\\!\\pm\\!0.51} |
| E5, Direct |
| Local intent only | Direct | ±0.3336.67\\!\\pm\\!0.33 | ±3.9867.56\\!\\pm\\!3.98 | ±0.3891.22\\!\\pm\\!0.38 | ±6.7578.56\\!\\pm\\!6.75 | ±1.0968.50\\!\\pm\\!1.09 |
| Waypoint intent only | Direct | ±0.5876.00\\!\\pm\\!0.58 | ±0.5199.44\\!\\pm\\!0.51 | ±3.5066.44\\!\\pm\\!3.50 | ±9.3272.89\\!\\pm\\!9.32 | ±2.9278.69\\!\\pm\\!2.92 |
| Goal intent only | Direct | ±0.8882.00\\!\\pm\\!0.88 | ±0.00\\mathbf{100.00\\!\\pm\\!0.00} | ±0.8886.00\\!\\pm\\!0.88 | ±6.5669.33\\!\\pm\\!6.56 | ±2.0584.33\\!\\pm\\!2.05 |
| Waypoint INTACT | Direct | ±2.4080.67\\!\\pm\\!2.40 | ±0.5198.78\\!\\pm\\!0.51 | ±6.2356.33\\!\\pm\\!6.23 | ±2.2277.78\\!\\pm\\!2.22 | ±1.5178.39\\!\\pm\\!1.51 |
| Goal INTACT | Direct | ±0.84\\mathbf{85.78\\!\\pm\\!0.84} | ±0.00\\mathbf{100.00\\!\\pm\\!0.00} | ±1.64\\mathbf{97.22\\!\\pm\\!1.64} | ±3.53\\mathbf{81.89\\!\\pm\\!3.53} | ±0.48\\mathbf{91.22\\!\\pm\\!0.48} |
| E5, Guarded A ×3128\\!\\times\\!3 |
| Local intent only | Guarded A | ±2.0149.11\\!\\pm\\!2.01 | ±4.4869.44\\!\\pm\\!4.48 | ±0.7792.56\\!\\pm\\!0.77 | ±6.0577.56\\!\\pm\\!6.05 | ±0.6572.17\\!\\pm\\!0.65 |
| Waypoint intent only | Guarded A | ±3.6777.89\\!\\pm\\!3.67 | ±0.19\\mathbf{99.89\\!\\pm\\!0.19} | ±2.0187.44\\!\\pm\\!2.01 | ±10.1874.78\\!\\pm\\!10.18 | ±3.9185.00\\!\\pm\\!3.91 |
| Goal intent only | Guarded A | ±2.0183.78\\!\\pm\\!2.01 | ±0.5899.33\\!\\pm\\!0.58 | ±1.3595.22\\!\\pm\\!1.35 | ±5.4870.44\\!\\pm\\!5.48 | ±1.6187.19\\!\\pm\\!1.61 |
| Waypoint INTACT | Guarded A | ±3.3484.44\\!\\pm\\!3.34 | ±0.6999.22\\!\\pm\\!0.69 | ±1.3582.89\\!\\pm\\!1.35 | ±6.8874.22\\!\\pm\\!6.88 | ±1.5885.19\\!\\pm\\!1.58 |
| Goal INTACT | Guarded A | ±3.53\\mathbf{86.11\\!\\pm\\!3.53} | ±0.1999.22\\!\\pm\\!0.19 | ±0.58\\mathbf{97.33\\!\\pm\\!0.58} | ±4.34\\mathbf{79.78\\!\\pm\\!4.34} | ±0.83\\mathbf{90.61\\!\\pm\\!0.83} |
| E5, CLEAR-LeWM v0.9 Moderate, native interface |
| LeWM | Pure CEM | ±1.7677.67\\!\\pm\\!1.76 | ±0.6951.11\\!\\pm\\!0.69 | ±0.5180.22\\!\\pm\\!0.51 | ±15.0332.89\\!\\pm\\!15.03 | ±3.9060.47\\!\\pm\\!3.90 |
| Local intent only | Direct | ±0.8433.56\\!\\pm\\!0.84 | ±3.0240.78\\!\\pm\\!3.02 | ±2.5262.78\\!\\pm\\!2.52 | ±1.8670.33\\!\\pm\\!1.86 | ±1.6351.86\\!\\pm\\!1.63 |
| Waypoint intent only | Direct | ±1.0776.11\\!\\pm\\!1.07 | ±0.1999.56\\!\\pm\\!0.19 | ±5.6964.33\\!\\pm\\!5.69 | ±9.9868.11\\!\\pm\\!9.98 | ±2.9677.03\\!\\pm\\!2.96 |
| Goal intent only | Direct | ±4.2284.11\\!\\pm\\!4.22 | ±0.00\\mathbf{100.00\\!\\pm\\!0.00} | ±4.1084.00\\!\\pm\\!4.10 | ±5.6860.11\\!\\pm\\!5.68 | ±1.2682.06\\!\\pm\\!1.26 |
| Waypoint INTACT | Direct | ±1.0781.78\\!\\pm\\!1.07 | ±0.5898.67\\!\\pm\\!0.58 | ±5.6457.89\\!\\pm\\!5.64 | ±4.3673.33\\!\\pm\\!4.36 | ±0.4677.92\\!\\pm\\!0.46 |
| Goal INTACT | Direct | ±1.71\\mathbf{88.78\\!\\pm\\!1.71} | ±0.1999.89\\!\\pm\\!0.19 | ±1.07\\mathbf{97.89\\!\\pm\\!1.07} | ±4.81\\mathbf{79.67\\!\\pm\\!4.81} | ±0.67\\mathbf{91.56\\!\\pm\\!0.67} |

\\fnum@table

: Shared-encoder INTACT Direct from E1 to E5. The same three training runs per objective, evaluated after each epoch.

|     |     |     |     |     |     |     |
| --- | --- | --- | --- | --- | --- | --- |
| Objective | Epoch | PushT | Cube | Reacher | TwoRoom | Macro |
| Goal INTACT | E1 | ±6.3927.33\\!\\pm\\!6.39 | ±8.7663.11\\!\\pm\\!8.76 | ±3.2011.22\\!\\pm\\!3.20 | ±21.6448.78\\!\\pm\\!21.64 | ±5.9537.61\\!\\pm\\!5.95 |
| Goal INTACT | E2 | ±6.6771.22\\!\\pm\\!6.67 | ±1.3398.00\\!\\pm\\!1.33 | ±25.6060.44\\!\\pm\\!25.60 | ±1.9081.11\\!\\pm\\!1.90 | ±7.5477.69\\!\\pm\\!7.54 |
| Goal INTACT | E3 | ±0.8882.67\\!\\pm\\!0.88 | ±0.7799.56\\!\\pm\\!0.77 | ±2.6794.11\\!\\pm\\!2.67 | ±2.8781.78\\!\\pm\\!2.87 | ±0.4189.53\\!\\pm\\!0.41 |
| Goal INTACT | E4 | ±2.5083.56\\!\\pm\\!2.50 | ±0.00\\mathbf{100.00\\!\\pm\\!0.00} | ±0.9696.44\\!\\pm\\!0.96 | ±3.3879.67\\!\\pm\\!3.38 | ±0.3689.92\\!\\pm\\!0.36 |
| Goal INTACT | E5 | ±0.84\\mathbf{85.78\\!\\pm\\!0.84} | ±0.00\\mathbf{100.00\\!\\pm\\!0.00} | ±1.64\\mathbf{97.22\\!\\pm\\!1.64} | ±3.53\\mathbf{81.89\\!\\pm\\!3.53} | ±0.48\\mathbf{91.22\\!\\pm\\!0.48} |
| Waypoint INTACT | E1 | ±8.2231.89\\!\\pm\\!8.22 | ±10.6069.56\\!\\pm\\!10.60 | ±6.3810.89\\!\\pm\\!6.38 | ±9.6460.33\\!\\pm\\!9.64 | ±7.4343.17\\!\\pm\\!7.43 |
| Waypoint INTACT | E2 | ±7.6264.00\\!\\pm\\!7.62 | ±5.2192.67\\!\\pm\\!5.21 | ±15.5839.89\\!\\pm\\!15.58 | ±2.1475.78\\!\\pm\\!2.14 | ±6.4168.08\\!\\pm\\!6.41 |
| Waypoint INTACT | E3 | ±4.5175.67\\!\\pm\\!4.51 | ±1.0098.67\\!\\pm\\!1.00 | ±11.7959.33\\!\\pm\\!11.79 | ±5.6177.67\\!\\pm\\!5.61 | ±2.6277.83\\!\\pm\\!2.62 |
| Waypoint INTACT | E4 | ±1.7179.11\\!\\pm\\!1.71 | ±0.6799.00\\!\\pm\\!0.67 | ±6.7762.44\\!\\pm\\!6.77 | ±3.0074.67\\!\\pm\\!3.00 | ±2.1778.81\\!\\pm\\!2.17 |
| Waypoint INTACT | E5 | ±2.4080.67\\!\\pm\\!2.40 | ±0.5198.78\\!\\pm\\!0.51 | ±6.2356.33\\!\\pm\\!6.23 | ±2.2277.78\\!\\pm\\!2.22 | ±1.5178.39\\!\\pm\\!1.51 |

Shared encoder.
Table [F](https://arxiv.org/html/2607.26056v2#Sx1.SS6 "F Extended Results ‣ Appendix ‣ INTACT: Isomorphic Intent-to-Action Learningfor Search-Free World Models") compares six shared-encoder objectives under the same evaluation conditions.
After one epoch, waypoint INTACT is the strongest Direct model (43.17%), but by
E5 goal INTACT leads by 12.8 points (91.22% against 78.39%).
Table [F](https://arxiv.org/html/2607.26056v2#Sx1.SS6 "F Extended Results ‣ Appendix ‣ INTACT: Isomorphic Intent-to-Action Learningfor Search-Free World Models") shows the crossover at E2: the waypoint model stalls
near 78% while goal INTACT keeps improving, mainly on Reacher. The E1 ranking
is therefore not the final ranking. With the action operator switched off,
every objective with an action loss beats forward-only LeWM in Macro, and goal
INTACT is best (70.58%). Guarded A raises the two waypoint models by
6.3–6.8 points, local intent only by 3.7, and goal intent only by 2.9, but
lowers goal INTACT by 0.6. Under CLEAR Moderate,
goal INTACT keeps the best Macro (91.56%), 31.1 points above LeWM.

\\fnum@table

: Shared-encoder representation snapshots. Fixed samples; σ¯\\bar{\\sigma} is the mean per-dimension latent standard
deviation, Cos. the mean pairwise cosine, and Act. R2R^{2} a frozen action
probe trained on disjoint episodes. These are offline measurements and do not
depend on the planner.

|     |     |     |     |     |     |     |     |     |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
|  | E1 | E5 |
| Objective | Rank | σ¯\\bar{\\sigma} | Cos. | Act. R2R^{2} | Rank | σ¯\\bar{\\sigma} | Cos. | Act. R2R^{2} |
| LeWM | 25.53 | .830 | .554 | .309 | 94.06 | .964 | .039 | .366 |
| Local intent only | 24.03 | .902 | .590 | .372 | 85.24 | .956 | .087 | .401 |
| Waypoint intent only | 24.83 | .846 | .582 | .328 | 93.87 | .959 | .049 | .393 |
| Goal intent only | 24.45 | .839 | .604 | .349 | 93.47 | .965 | .047 | .390 |
| Waypoint INTACT | 25.73 | .877 | .587 | .383 | 87.17 | .960 | .080 | .406 |
| Goal INTACT | 25.34 | .888 | .616 | .382 | 89.26 | .958 | .081 | .409 |

Representation.
Table [F](https://arxiv.org/html/2607.26056v2#Sx1.SS6 "F Extended Results ‣ Appendix ‣ INTACT: Isomorphic Intent-to-Action Learningfor Search-Free World Models") reports the offline snapshots. Rank grows from
about 25 to about 90 between E1 and E5 for all objectives. At E5, LeWM has the
highest rank but the lowest action probe, and goal INTACT has the highest
probe with a lower rank. Effective rank alone does not explain the performance ordering in this comparison.

Gauge controls.
These tests ask whether a trained action operator still works on the encoder
of another run once the two latent spaces are aligned by a linear map fitted on
calibration episodes. All are evaluated with CLEAR Moderate Direct. Matching
waypoint INTACT’s encoder to a waypoint-intent-only operator gives 77.92%;
the same map fitted on shuffled pairs gives 9.38%. With 4/16/64 calibration
episodes the matched transfer reaches 31.50/66.00/76.92%, with transfer performance approaching 77% at 64 episodes. Operators moved between seeds of the same objective reach
87.92% (waypoint INTACT) and 79.54% (waypoint intent only). Encoders trained
with only a local inverse loss or only LeWM, aligned into a waypoint INTACT
operator, reach 84.75% and 75.67%. In the reverse direction, a waypoint
INTACT encoder paired with the action head of the LeWM run reaches 5.50%, and with
a local-inverse head 65.25%: alignment can reuse a trained goal operator but
cannot create one.

Paired Cube example.
We repeat the paired Cube comparison of Fig.  using the E5 models from training seed 3072. INTACT
Direct solves 300/300 episodes (100 on each evaluation seed), and LeWM CEM
×30300\\!\\times\\!30 solves 198/300 (66 on each seed). Because INTACT solves every
episode, all 102 discordant pairs favor INTACT and none favor LeWM.

Actor-disabled control and probe by seed.
Table [F](https://arxiv.org/html/2607.26056v2#Sx1.SS6 "F Extended Results ‣ Appendix ‣ INTACT: Isomorphic Intent-to-Action Learningfor Search-Free World Models") reports per-seed PushT success when we repeat the
actor-disabled comparison of Fig. [4](https://arxiv.org/html/2607.26056v2#S4.F4 "Fig. 4 ‣ IV Experiments ‣ INTACT: Isomorphic Intent-to-Action Learningfor Search-Free World Models"). INTACT has the highest Pure CEM ×1030\\!\\times\\!10
success on two of three seeds and the lowest spread.

\\fnum@table

: PushT Pure CEM ×1030\\!\\times\\!10 success by training seed. Shared-encoder E5 models of Fig. [4](https://arxiv.org/html/2607.26056v2#S4.F4 "Fig. 4 ‣ IV Experiments ‣ INTACT: Isomorphic Intent-to-Action Learningfor Search-Free World Models"); each entry pools 300
episodes. The last column repeats the frozen action-probe R2R^{2}.

|     |     |     |     |     |     |
| --- | --- | --- | --- | --- | --- |
| Objective | s0 | s42 | s3072 | Mean | Probe R2R^{2} |
| LeWM | 60.67 | 55.00 | 54.33 | ±3.4856.67\\!\\pm\\!3.48 | ±0.0160.707\\!\\pm\\!0.016 |
| Local only | 59.67 | 62.00 | 60.33 | ±1.2060.67\\!\\pm\\!1.20 | ±0.0330.773\\!\\pm\\!0.033 |
| Goal only | 61.33 | 65.00 | 60.00 | ±2.5962.11\\!\\pm\\!2.59 | ±0.0010.757\\!\\pm\\!0.001 |
| INTACT | 63.67 | 63.67 | 64.33 | ±0.38\\mathbf{63.89\\!\\pm\\!0.38} | ±0.012\\mathbf{0.788\\!\\pm\\!0.012} |

### G Actor Sharing in the Waypoint Model

Table [IV-C](https://arxiv.org/html/2607.26056v2#S4.SS3 "IV-C RQ2: Does the Shared Construction Matter? ‣ IV Experiments ‣ INTACT: Isomorphic Intent-to-Action Learningfor Search-Free World Models") uses the final goal-displacement model. An
earlier cohort ran the same question on the waypoint model with six designs
(Table [G](https://arxiv.org/html/2607.26056v2#Sx1.SS7 "G Actor Sharing in the Waypoint Model ‣ Appendix ‣ INTACT: Isomorphic Intent-to-Action Learningfor Search-Free World Models")). Parameter counts match within 0.12% except for
the double-capacity control.

\\fnum@table

: Actor sharing in the PushT waypoint model. Direct SR (%). pp: exact McNemar test on 900 paired episodes against the
fully shared operator.

|     |     |     |     |     |
| --- | --- | --- | --- | --- |
| Design | Params (M) | Direct SR | Δ\\Delta | pp |
| Waypoint intent only | 3.110 | ±1.1774.44\\!\\pm\\!1.17 | −8.67-8.67 | ×10−111.6\\!\\times\\!10^{-11} |
| Independent, matched | 3.114 | ±1.0079.67\\!\\pm\\!1.00 | −3.44-3.44 | 0.002 |
| Independent, ×2\\!\\times capacity | 6.220 | ±2.0381.67\\!\\pm\\!2.03 | −1.44-1.44 | 0.20 |
| Shared trunk, two heads | 3.110 | ±0.7782.11\\!\\pm\\!0.77 | −1.00-1.00 | 0.36 |
| Condition token | 3.111 | ±1.20\\mathbf{83.67\\!\\pm\\!1.20} | +0.56+0.56 | 0.64 |
| Fully shared | 3.110 | ±1.0783.11\\!\\pm\\!1.07 | 0 | – |

\\fnum@table

: Mechanism measurements for Table [G](https://arxiv.org/html/2607.26056v2#Sx1.SS7 "G Actor Sharing in the Waypoint Model ‣ Appendix ‣ INTACT: Isomorphic Intent-to-Action Learningfor Search-Free World Models"). Offline, on fixed PushT batches. Shared: fraction of operator parameters
reached by both losses. Cos.: cosine between the local and goal gradients.
Shuffle: action change when goals are permuted. Cons.: Forward consistency
error of the goal-call action.

|     |     |     |     |     |
| --- | --- | --- | --- | --- |
| Design | Shared | Cos. | Shuffle | Cons. |
| Condition token | 1.000 | 0.506 | 1.256 | 0.1320 |
| Fully shared | 1.000 | 0.575 | 1.263 | 0.1275 |
| Shared trunk, two heads | 0.987 | 0.138 | 1.200 | 0.1309 |
| Independent, ×2\\!\\times | 0 | 0 | 1.030 | 0.1382 |
| Independent, matched | 0 | 0 | 1.029 | 0.1370 |
| Waypoint intent only | 1.000 | 0.321 | 0.889 | 0.1133 |

Designs in which both losses reach the same parameters (fully shared,
condition token, shared trunk) are within one point of each other. The
matched independent operator loses 3.44 points (p=0.002p=0.002), and removing the
local call loses 8.67. Doubling the independent operator’s capacity recovers
part of the gap. Across the six designs, the shuffle response in
Table [G](https://arxiv.org/html/2607.26056v2#Sx1.SS7 "G Actor Sharing in the Waypoint Model ‣ Appendix ‣ INTACT: Isomorphic Intent-to-Action Learningfor Search-Free World Models") follows SR with Spearman ρ=0.94\\rho=0.94: better
controllers react more to the goal. The waypoint-intent-only model has the
lowest Forward consistency error but the lowest SR, so agreeing with the
Forward model does not by itself make an action correct.

### H Diagnostics

Definitions.
For each task, the action diagnostics compare the goal-call mean u^i\\widehat{u}\_{i}
with the expert block uiu\_{i} on 640 transitions per task in native action
coordinates. Ract2R^{2}\_{\\rm act} is the pointwise coefficient of determination. Linear CKA is
‖U^⊤​U‖F2/(‖U^⊤​U^‖F​‖U⊤​U‖F)\\\|\\widehat{U}^{\\top}U\\\|\_{F}^{2}/(\\\|\\widehat{U}^{\\top}\\widehat{U}\\\|\_{F}\\\|U^{\\top}U\\\|\_{F}) for
column-centered U^\\widehat{U} and UU. O15O\_{15} standardizes each coordinate,
excludes the query point, and averages
\|𝒩15​(u^i)∩𝒩15​(ui)\|/15\|\\mathcal{N}\_{15}(\\widehat{u}\_{i})\\cap\\mathcal{N}\_{15}(u\_{i})\|/15. SRS follows
( [6](https://arxiv.org/html/2607.26056v2#S3.E6 "In III-D Joint Multi-Task Training ‣ III Method ‣ INTACT: Isomorphic Intent-to-Action Learningfor Search-Free World Models")). All metrics are computed per task and averaged over the four
tasks.

To measure how much the operator uses its goal input, let
(μt,σt)(\\mu\_{t},\\sigma\_{t}) be the Gaussian for the deployed goal and
(μ~t,σ~t)(\\widetilde{\\mu}\_{t},\\widetilde{\\sigma}\_{t}) the Gaussian for a different goal at the
same state. We use the RMS standardized mean shift

|     |     |     |     |
| --- | --- | --- | --- |
|  | Gsep=𝔼t​\[(1da​∑j(μt,j−μ~t,j)212​(σt,j2+σ~t,j2)+ϵ)1/2\].G\_{\\rm sep}=\\mathbb{E}\_{t}\\Bigl\[\\Bigl(\\tfrac{1}{d\_{a}}\\textstyle\\sum\_{j}\\frac{(\\mu\_{t,j}-\\widetilde{\\mu}\_{t,j})^{2}}{\\frac{1}{2}(\\sigma\_{t,j}^{2}+\\widetilde{\\sigma}\_{t,j}^{2})+\\epsilon}\\Bigr)^{1/2}\\Bigr\]. |  | (14) |

It measures the size of the response relative to the operator’s own
uncertainty, not whether the response is correct.

Correlation analysis.
We repeat the correlation analysis of Fig. [5](https://arxiv.org/html/2607.26056v2#S4.F5 "Fig. 5 ‣ IV-C RQ2: Does the Shared Construction Matter? ‣ IV Experiments ‣ INTACT: Isomorphic Intent-to-Action Learningfor Search-Free World Models") using success
rates from the supplementary evaluation. Table [H](https://arxiv.org/html/2607.26056v2#Sx1.SS8 "H Diagnostics ‣ Appendix ‣ INTACT: Isomorphic Intent-to-Action Learningfor Search-Free World Models") reports
results across 15 checkpoints (three runs, E1–E5). The first-difference column
correlates the change of a metric between consecutive epochs of one run with
the change in success (n=12n=12). The last column first subtracts the mean of
each epoch from both quantities. This lowers the correlations to 0.39–0.67,
so most of the association comes from how the models change during training.

\\fnum@table

: Diagnostic metrics versus Direct Macro success. 15 shared-encoder INTACT checkpoints. rr: Pearson; ρ\\rho: Spearman;
Δ\\Delta: first differences; repr\_{\\rm ep}: epoch-adjusted partial correlation.

|     |     |     |     |     |
| --- | --- | --- | --- | --- |
| Metric | rr | ρ\\rho | Δ\\Delta | repr\_{\\rm ep} |
| Ract2R^{2}\_{\\rm act} | 0.984 | 0.870 | 0.972 | 0.471 |
| Linear CKA | 0.989 | 0.781 | 0.984 | 0.665 |
| O15O\_{15} | 0.974 | 0.971 | 0.951 | 0.503 |
| SRS | 0.947 | 0.974 | 0.954 | 0.390 |

\\fnum@table

: Diagnostic trajectory of the shared-encoder model. Mean over three training runs at each epoch.

|     |     |     |     |     |     |
| --- | --- | --- | --- | --- | --- |
|  | E1 | E2 | E3 | E4 | E5 |
| Direct Macro (%) | 37.61 | 77.69 | 89.53 | 89.92 | 91.22 |
| Ract2R^{2}\_{\\rm act} | 0.325 | 0.399 | 0.418 | 0.417 | 0.418 |
| Linear CKA | 0.436 | 0.507 | 0.529 | 0.526 | 0.529 |
| O15O\_{15} | 0.130 | 0.180 | 0.205 | 0.211 | 0.216 |
| SRS | 31.7 | 45.4 | 51.6 | 55.4 | 58.3 |

Table [H](https://arxiv.org/html/2607.26056v2#Sx1.SS8 "H Diagnostics ‣ Appendix ‣ INTACT: Isomorphic Intent-to-Action Learningfor Search-Free World Models") shows the per-epoch means. Ract2R^{2}\_{\\rm act} and
CKA saturate at E3 together with Cube and Reacher success, whereas O15O\_{15}
and SRS continue to rise through E5.

Earlier objective study.
Before the final factorial, we trained 14 single-seed objectives on all four
tasks (56 method–task units, E5) and evaluated them with CLEAR-LeWM v0.9 Direct
in Moderate and Strict mode. Table [H](https://arxiv.org/html/2607.26056v2#Sx1.SS8 "H Diagnostics ‣ Appendix ‣ INTACT: Isomorphic Intent-to-Action Learningfor Search-Free World Models") correlates the
geometry and actor metrics of these units with success after subtracting the
mean of each task. Effective rank and GsepG\_{\\rm sep} rise with success and the
deployment NLL falls with it, under both modes. Over the ten intent-coordinate
configurations of this study, the four-task SRS follows Moderate and Strict
Direct SR with Pearson r=0.985r=0.985 and 0.9810.981 (Spearman ρ=0.76\\rho=0.76 and 0.810.81).

Pooled checkpoints.
Pooling the 30 checkpoints of goal and waypoint INTACT (three runs each, E1–E5)
with 15 checkpoints from the earlier study, predicted–expert CKA and kNN
overlap correlate with Direct SR at r=0.896r=0.896 and 0.9530.953, pointwise action
R2R^{2} at 0.8130.813, and expert-action NLL at −0.785-0.785. Leaving out one epoch at
a time keeps CKA within \[0.887,0.912\]\[0.887,0.912\] and kNN within \[0.945,0.961\]\[0.945,0.961\]. Each
point is one checkpoint, not one transition.

\\fnum@table

: Task-centered correlation with E5 Direct success in the
earlier objective study. 56 method–task units, CLEAR-LeWM v0.9.

|     |     |     |
| --- | --- | --- |
| Metric | Moderate | Strict |
| Effective rank | 0.938 | 0.902 |
| GsepG\_{\\rm sep} | 0.841 | 0.850 |
| Deployment NLL | −0.659-0.659 | −0.643-0.643 |

### I Latent Linearity Stress Test

This separately trained PushT cohort uses four-frame clips, one epoch,
learning rate 10−410^{-4}, batch size 256, local inverse weight 0.1, and
SIGReg 0.09; only the linearity term changes. The control has the local
inverse loss and no linearity term. The flexible penalty lets the latent move
off the chord by a learned amount; the strict penalty targets the chord
directly.

\\fnum@table

: PushT latent-linearity stress test. Official SR (%), three training seeds. Pure CEM disables the action
operator.

|     |     |     |     |
| --- | --- | --- | --- |
| Linearity term | Weight | Direct | Pure CEM ×1030\\!\\times\\!10 |
| None (control) | 0 | ±1.4534.67\\!\\pm\\!1.45 | ±6.17\\mathbf{42.33\\!\\pm\\!6.17} |
| Flexible | 0.01 | ±0.1935.89\\!\\pm\\!0.19 | ±2.5240.78\\!\\pm\\!2.52 |
| Strict | 0.01 | ±1.02\\mathbf{36.22\\!\\pm\\!1.02} | ±3.9540.56\\!\\pm\\!3.95 |
| Strict | 0.03 | ±1.6435.56\\!\\pm\\!1.64 | ±1.6842.22\\!\\pm\\!1.68 |
| Flexible | 0.30 | ±0.6717.67\\!\\pm\\!0.67 | – |

Small penalties change neither Direct nor actor-free planning by more than
1.8 points. A large flexible weight halves Direct success, lowers effective
rank to 41.96, and drops the frozen action probe to R2=0.111R^{2}=0.111. These results support using goal displacement as an operator input without
imposing it as a latent-path target. The local-inverse experiment in
Table [F](https://arxiv.org/html/2607.26056v2#Sx1.SS6 "F Extended Results ‣ Appendix ‣ INTACT: Isomorphic Intent-to-Action Learningfor Search-Free World Models") uses eight-frame clips and a different seed set,
so its absolute success rates are not directly comparable.

### J Earlier Latent-Flow Experiment

We evaluated a variant that replaces LeWM’s deterministic predictor with
five-step flow matching on PushT. With the original LeWM evaluator (CEM,
50 episodes), the deterministic model reaches 20/92/94/98% at
E1/E5/E10/E15. The flow model with SIGReg 0.03 reaches 8/78/90/88%, and the
one with matched SIGReg 0.09 reaches 2/44/74/80%. At matched optimizer steps
the flow model also takes 18.4% longer per step (0.568 s against 0.479 s).
The SIGReg 0.03 comparison changes both the predictor and regularization
weight. Neither flow configuration improves success over the deterministic
model at the reported epochs.

### K Episode-Disjoint Evaluation

The PushT data are split by episode into 14,948/1,868/1,869
train/validation/test episodes with no overlap. We retrain a local-inverse
model and a waypoint INTACT model on the training split only and evaluate
Direct on 100 start–goal pairs drawn from test episodes, for each of three
training seeds and three evaluation seeds.

\\fnum@table

: PushT Direct successes on held-out episodes. 100 test-only start–goal pairs per cell.

|     |     |     |     |     |     |     |
| --- | --- | --- | --- | --- | --- | --- |
|  | Local inverse | Waypoint INTACT |
| Train seed | e0 | e1 | e42 | e0 | e1 | e42 |
| 3072 | 38 | 45 | 42 | 84 | 89 | 76 |
| 3073 | 36 | 49 | 40 | 85 | 86 | 80 |
| 3074 | 35 | 51 | 43 | 87 | 85 | 74 |
| Pooled | 42.11 | 82.89 |

The INTACT model solves 82.89% of the held-out pairs against 42.11% for the
local-inverse model (Table [K](https://arxiv.org/html/2607.26056v2#Sx1.SS11 "K Episode-Disjoint Evaluation ‣ Appendix ‣ INTACT: Isomorphic Intent-to-Action Learningfor Search-Free World Models")). Of the 900 paired
episodes, 381 are solved only by INTACT and 14 only by the local-inverse model
(exact McNemar p=×10−94p=5\\!\\times\\!10^{-94}; episodes from the same checkpoint are
not independent; the pooled test is descriptive). Every training seed
improves, from 41.67/41.67/43.00% to 83.00/83.67/82.00%. The 82.89% on
unseen episodes is close to the 81.89% achieved with the same training
recipe on the standard split (Table [F](https://arxiv.org/html/2607.26056v2#Sx1.SS6 "F Extended Results ‣ Appendix ‣ INTACT: Isomorphic Intent-to-Action Learningfor Search-Free World Models")).

### L Corrected Evaluation Protocol

All main results use the official LeWM protocol for comparability with prior
work. CLEAR-LeWM is a separate, versioned benchmark that fixes several issues
of that protocol. We use CLEAR-LeWM v0.9: the public release v0.8.0 (commit
e8292bb) with the causal action history of Appendix [D](https://arxiv.org/html/2607.26056v2#Sx1.SS4 "D Evaluation Protocol ‣ Appendix ‣ INTACT: Isomorphic Intent-to-Action Learningfor Search-Free World Models"),
the aligned rollout, and a full provenance record for every result, evaluated
only on RTX 4090. Its manifests and success predicates are those of v0.8. CLEAR and official scores are reported separately.

Sampling and evaluator changes.
The official sampler draws rows uniformly and keeps pairs that are already
solved at the start. This favors long episodes and adds automatic successes:
38.38% of valid Cube pairs and 8.82% of TwoRoom pairs start inside the
success threshold, and a random controller reaches 49% and 26% on them.
CLEAR Moderate removes initially solved pairs, samples episodes uniformly,
restores the last valid row, and fixes the evaluator defects listed in
Table [L](https://arxiv.org/html/2607.26056v2#Sx1.SS12 "L Corrected Evaluation Protocol ‣ Appendix ‣ INTACT: Isomorphic Intent-to-Action Learningfor Search-Free World Models"). Random success on Cube and TwoRoom drops to
15.67% and 6.67% (Table [L](https://arxiv.org/html/2607.26056v2#Sx1.SS12 "L Corrected Evaluation Protocol ‣ Appendix ‣ INTACT: Isomorphic Intent-to-Action Learningfor Search-Free World Models")). Strict keeps the same
data handling but requires precise task completion.

\\fnum@table

: Automatic success under the official and CLEAR protocols. Initially solved: share of valid pairs that start inside the official
threshold. Random controllers average three runs (official) or evaluation
seeds 0/1/42 (CLEAR).

|     |     |     |     |     |
| --- | --- | --- | --- | --- |
| Task | Initiallysolved | Officialrandom | Moderaterandom | Strictrandom |
| PushT | 0.22 | 4.00 | 4.00 | 5.00 |
| Cube | 38.38 | 49.00 | 15.67 | 6.00 |
| Reacher | 0.57 | 13.00 | 7.33 | 8.00 |
| TwoRoom | 8.82 | 26.00 | 6.67 | 1.67 |

Success criteria.
Table [L](https://arxiv.org/html/2607.26056v2#Sx1.SS12 "L Corrected Evaluation Protocol ‣ Appendix ‣ INTACT: Isomorphic Intent-to-Action Learningfor Search-Free World Models") gives the criterion for each task.
On Cube, a policy can meet the Moderate position threshold while leaving the
block in the wrong orientation. Strict also checks orientation up to cube
symmetry and requires the pose to hold for three steps. Reacher changes the
quantity being scored: Moderate measures joint-angle error, whereas Strict
measures fingertip position.

\\fnum@table

: CLEAR-LeWM v0.9 task definitions. Hold: consecutive successful environment steps required.

|     |     |     |
| --- | --- | --- |
| Task | Moderate | Strict |
| PushT | Pusher and T position <20<20 px, T angle <20∘<20^{\\circ}; first hit. | T only, <10<10 px and <10∘<10^{\\circ}; hold 3. |
| Cube | Initially unsolved; cube center ≤4\\leq 4 cm; first hit. | Center ≤3\\leq 3 cm and orientation ≤15∘\\leq 15^{\\circ} up to cube symmetry; hold 3. |
| Reacher | Only the shoulder angle wraps; joint error <0.05<0.05 rad; dm-control’s own termination disabled; first hit. | Fingertip within 1 cm; hold 2. |
| TwoRoom | Clean cross-room pair, swept-disk collision, endpoint <16<16 px. | Legal doorway crossing, goal-side arrival, endpoint <8<8 px. |

Comparison on CLEAR.
Under Moderate, Direct mode exceeds the released LeWM by 3.0, 49.7, 18.4,
and 11.8 percentage points on PushT, Cube, Reacher, and TwoRoom, respectively
(Table [L](https://arxiv.org/html/2607.26056v2#Sx1.SS12 "L Corrected Evaluation Protocol ‣ Appendix ‣ INTACT: Isomorphic Intent-to-Action Learningfor Search-Free World Models")). On Cube, where all sampled starts are
initially unsolved, Direct reaches 100% while the random policy reaches
15.67%. The task-specific INTACT models in this table were evaluated only under Moderate. On Reacher, the released
LeWM scores 79.67% under Moderate and 87.00% under Strict. The fingertip
can be near the goal even when the joint angles differ. Both CLEAR settings
disable the simulator’s early termination so that CLEAR scores the trajectory
using its own criterion.

\\fnum@table

: CLEAR-LeWM v0.9 Moderate/Strict results. Each cell: Moderate/Strict SR (%). INTACT uses the task-specific Direct
models (Strict not run); LeWM and random average evaluation seeds 0/1/42;
community rows are self-reported single-seed submissions on the same manifests, without Reacher.

|     |     |     |     |     |
| --- | --- | --- | --- | --- |
| Model | PushT | Cube | Reacher | TwoRoom |
| INTACT Direct | 88.33/– | 100.00/– | 98.11/– | 95.44/– |
| Official LeWM | 85.33/70.00 | 50.33/22.00 | 79.67/87.00 | 83.67/51.67 |
| Random | 4.00/5.00 | 15.67/6.00 | 7.33/8.00 | 6.67/1.67 |
| DINOv2 No-Proprio | 8/7 | 43/17 | –/– | 55/26 |
| GCBC Joint | 9/9 | 16/3 | –/– | 15/9 |

Paired outcomes of local verification.
We compare Direct and Guarded A on the same CLEAR Moderate start–goal pairs
using the same task-specific checkpoint. Each task contributes 900 paired
outcomes: three training seeds, three evaluation seeds, and 100 starts per
evaluation seed. This pairing distinguishes successes gained through
verification from successes lost, which the aggregate rates in
Table [F](https://arxiv.org/html/2607.26056v2#Sx1.SS6 "F Extended Results ‣ Appendix ‣ INTACT: Isomorphic Intent-to-Action Learningfor Search-Free World Models") combine.

On PushT, 62 pairs succeed only with Guarded A and eight only in Direct mode.
The net gain is 54 out of 900, or 6.0 percentage points, with a gain for each
of the three training seeds. Of the 105 PushT trials that fail in Direct mode,
verification recovers 62; it loses eight of the 795 that already succeed.

On Cube, Direct solves all 900 and verification
loses one. Reacher gains 12 successes and loses six; TwoRoom gains five and
loses three. Thus PushT accounts for 54 of the 61 net additional successes
across the four tasks.
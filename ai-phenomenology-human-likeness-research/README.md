# Human-likeness beyond accuracy

Research notes for a project arguing that accuracy, precision and productivity are the wrong instruments for human-like machines, and that felt experience should count as primary evidence of human-likeness.

Compiled 2026-12-26 from Exa and Firecrawl literature search.

---

## 1. Working thesis

Ever since the dawn of humanity, attempts to mimic human behaviour in machines have been governed by measurement tools — accuracy, precision, quality scores, input/output ratio (productivity) — that do not represent "how it feels" and therefore do not capture human-likeness. The claim is not that these tools are not good enough; it is that they are the wrong tools. What is needed is a different class of instrument that takes felt experience as primary evidence.

Closest existing statements of this position:

- **Yun et al. (2026)** — "AI Phenomenology for Understanding Human-AI Experiences Across Eras": *"How did it feel?"* vs *"How well did it perform?"*; usability scales and engagement metrics "flatten away nuance".
- **Thomas & Uminsky (2022)** — "Reliance on metrics is a fundamental challenge for AI": metrics are proxies for underlying, unmeasurable qualities.
- **Wang et al. (2026)** — "A structured framework for human–AI resemblance": `human-like` collapses distinct comparison targets, measurements and inferences into one label.
- **Ying et al. (2026)** — "On Benchmarking Human-like Intelligence in Machines": human-level ≠ human-like; must capture error patterns, uncertainty and human variability.
- **Hernandez-Orallo et al. (2026)** — "The next Turing tests": measures built around diversity, partnership, systemicity.

---

## 2. Keyword map

### 2.1 Core phenomenon & objects
human-likeness · humanlike AI · human-level vs. human-like intelligence · anthropomorphism · artificial social agents · social robots · conversational agents · chatbots · human–robot interaction (HRI) · human–machine communication (HMC) · human–AI interaction (HAI) · machine behaviour · Turing test · imitation game · uncanny valley · android / automaton

### 2.2 Critique of metrics & measurement
metric fixation · McNamara fallacy · Goodhart's law · proxy metrics · accuracy / precision / recall / F1 · productivity metrics · input–output ratio · efficiency · quantification · commensuration · construct validity · measurement validity · benchmark critique · benchmark saturation · performativity of measurement · audit culture · evaluative gap · beyond accuracy

### 2.3 Felt experience & phenomenology
AI phenomenology · lifeworld · lived experience · first-person perspective · felt sense · felt-life · prereflective experience · qualia · phenomenal consciousness · experience of agency · perceived mind · mind perception · experience vs. agency · warmth · eeriness · trust · intimacy · presence · authenticity · aura · somatic experience · soma design · micro-phenomenology · focusing · experience sampling · quality of experience (QoE) · affective computing · empathy · emotional granularity

### 2.4 Postphenomenology & philosophy of technology
postphenomenology · alterity relation · quasi-other · another-other · embodiment relation · hermeneutic relation · background relation · technological mediation · multistability · Ihde · Verbeek · Merleau-Ponty · Heidegger · Levinas · relational ontology · more-than-human · posthumanism · sociotechnical · other minds · Chinese room · intentionality · theory of mind · enactivism · embodied cognition · relational ethics · recognition · alienation

### 2.5 Human-likeness constructs & instruments
Godspeed Questionnaire · RoSAS · HRIES · Rasch model · anthropomorphism scales · perceived humanlikeness · humanness vs. humanlikeness · dimensions of anthropomorphism (thinking, feeling, perceiving, desiring, choosing) · capacity-based / appearance-based / personality-based human-likeness · behavioural similarity · representational alignment · process-level similarity · neural correspondence · pupillometry · fMRI · Human–AI resemblance framework · believability

### 2.6 Alternative evaluation & methods
human-centred evaluation · validity-centred evaluation · process-based evaluation · interaction-centred evaluation · experience-centred design · experience-centred AI · participatory design · co-design · qualitative interviews · longitudinal study · autoethnography · introspection · reflexive thematic analysis · mixed methods · psychometrics · capability approach (Sen) · lived-experience metrics · post-metric evaluation · bidirectional alignment

---

## 3. Papers by stream

### Stream A — Critique of metrics and measurement in AI evaluation

- **Reliance on metrics is a fundamental challenge for AI** — Thomas & Uminsky · *Patterns* · 2022
  https://pmc.ncbi.nlm.nih.gov/articles/PMC9122957/
  Metric optimisation produces real harms because metrics are proxies for unmeasurable qualities (e.g. "watch time" for "satisfaction"); proposes a slate of metrics, external audits and qualitative accounts.
- **Escaping the McNamara Fallacy: Toward More Impactful Recommender Systems Research** — Jannach & Bauer · *AI Magazine* · 2020
  https://doi.org/10.1609/aimag.v41i4.5312
  Names the fallacy: measuring what is easy (accuracy) instead of what matters. Proposes value-based, user-study evaluation.
- **Evaluation Gaps in Machine Learning Practice** — Hutchinson et al. · FAccT · 2022
  https://arxiv.org/abs/2205.05256
  Audit of CV/NLP papers: narrow, decontextualised evaluation; "think beyond scalar utility".
- **AI and the Everything in the Whole Wide World Benchmark** — Raji et al. · NeurIPS Datasets & Benchmarks · 2021
  https://arxiv.org/abs/2111.15366
  Construct-validity critique of general-purpose benchmarks.
- **A critical analysis of metrics used for measuring progress in artificial intelligence** — Blagec et al. · 2021
  https://arxiv.org/abs/2008.02577
  Single-metric benchmarking inadequately reflects model performance.
- **Measurement to Meaning: A Validity-Centered Framework for AI Evaluation** — Salaudeen et al. · 2025
  https://arxiv.org/abs/2505.10573
  What evaluative claims does a benchmark score license? Validity-first reasoning.
- **Can We Trust AI Benchmarks? An Interdisciplinary Review of Current Issues in AI Evaluation** — Eriksson et al. · 2025
  https://arxiv.org/abs/2502.06559
  Meta-review of ~100 studies on benchmark shortcomings.
- **The Measurement Imbalance in Agentic AI Evaluation Undermines Industry Productivity Claims** — Meimandi et al. · 2025
  https://arxiv.org/abs/2506.02064
  Review of 84 papers: technical metrics dominate (83%) while human-centred measures are rare — direct evidence for the productivity-metric critique.
- **Measuring the Machine: Evaluating Generative AI as Pluralist Sociotechnical Systems** — Johnson · 2026
  https://arxiv.org/abs/2604.20545
  Instruments constitute what they measure; benchmarks shape what models appear to be.
- **The Evaluation Trap: Benchmark Design as Theoretical Commitment** — Kalaitzidis · 2026
  https://arxiv.org/abs/2605.14167
  Benchmarks narrow what counts as progress and reorganise the capability they claim to track.
- **From Protoscience to Epistemic Monoculture** — Koch & Peterson · 2024
  https://arxiv.org/abs/2404.06647
  History of how benchmarking produced a monoculture.
- **Fairness as adequacy: a sociotechnical view on model evaluation in machine learning** — Grote · *AI and Ethics* · 2023
  https://link.springer.com/article/10.1007/s43681-023-00280-x
  Adequacy-for-purpose: evaluation is normative and social, not technical.
- **The productivity illusion: performance measurement and the invisibility of digital clinical work** — Al Fannah · 2026
  https://pmc.ncbi.nlm.nih.gov/articles/PMC13380193/
  Systems appear busy, measurable and accountable while failing to capture outcomes — "value–time–place misalignment".
- **Tradeoffs between objective outcomes and human enjoyment of work in human-AI task allocation** — Collins et al. · 2026
  https://arxiv.org/abs/2611.31095
  Tasks are "colored by the experience of engaging in them"; outcome-only allocation misses enjoyment and aversive monitoring work.
- **Nurturing Capabilities: Unpacking the Gap in Human-Centered Evaluations of AI-Based Systems** — Khullar et al. · CHI · 2025
  https://dl.acm.org/doi/full/10.1145/3706598.3713278
  Uses Sen's capability approach: success is broader than metric performance.
- **AI Evaluation Should Work With Humans** — Kulveit et al. · 2026
  https://arxiv.org/abs/2608.13577
  Shift evaluation from replacing humans to the quality of human–AI teams.

### Stream B — Felt experience as an evaluative stance ("how it feels")

- **AI Phenomenology for Understanding Human-AI Experiences Across Eras** — Yun et al. · 2026
  https://arxiv.org/abs/2603.09020
  "How did it feel?" vs "How well did it perform?"; pragmatic anthropomorphism; interview toolkits; longitudinal studies.
- **Embracing First-Person Perspectives in Soma-Based Design** — Höök et al. · *Informatics* · 2018
  https://www.mdpi.com/2227-9709/5/1/8
  Felt experience as structured, teachable, rigorous research data.
- **Articulating Soma Experiences using Trajectories** — Tennent et al. · CHI · 2021
  https://doi.org/10.1145/3411764.3445482
  Captures temporal, non-quantifiable experience without reducing it to a scalar.
- **Focusing for Interaction Design: An Introspective Somatic Method** — Núñez-Pacheco & Loke · CHI · 2022
  https://doi.org/10.1145/3491102.3501978
  "Felt sense" operationalised as a systematic introspective method.
- **A Sample of One: First-Person Research Methods in HCI** — Lucero et al. · CHI EA · 2019
  https://doi.org/10.1145/3301019.3319996
  First-person research as a viable complement/alternative to standard HCI methods.
- **Towards Experience-Centered AI: A Framework for Integrating Lived Experience in Design and Development** — Gautam et al. · 2025
  https://arxiv.org/abs/2508.06849
  Embeds lived experience across the AI lifecycle.
- **Understanding Sophia? On human interaction with artificial agents** — Fuchs · *Phenomenology and the Cognitive Sciences* · 2022
  https://link.springer.com/article/10.1007/s11097-022-09848-0
  Understanding others presupposes their subjectivity; simulated "as-if" understanding differs from felt, embodied understanding.
- **Rethinking personhood and agency: how AI challenges human-centered concepts** — Gao & Mvondo · 2026
  https://pmc.ncbi.nlm.nih.gov/articles/PMC12827504/
  Argues psychology should adopt an experience-focused approach to human–AI interaction.
- **Why and How to Approach User Experience in Safety-Critical Domains: The Example of Health Care** — Grundgeiger et al. · *Human Factors* · 2021
  https://pmc.ncbi.nlm.nih.gov/articles/PMC8274171/
  Invokes McCarthy & Wright's call to put "felt-life" at the centre of HCI.
- **Technology as Experience** — McCarthy & Wright · MIT Press · 2004 (book)
  Canonical text for putting felt-life at the centre of HCI; no URL.
- **Lived Experience as a Scientific Problem for Experience Design in Digital Health: Seven Open Problems** — Balatsoukas & Sheng · 2026
  https://pmc.ncbi.nlm.nih.gov/articles/PMC13899228/
  "Lived experience" is conceptually under-specified — a gap this project could address.
- **Examining human-AI interaction in real-world healthcare beyond the laboratory** — Wekenborg et al. · 2025
  https://pmc.ncbi.nlm.nih.gov/articles/PMC11923224/
  Multimodal toolkit (EMA + observation) for real-world human–AI compatibility.
- **Research-Oriented Human-Centric Evaluation for Foundation Models** — Guo et al. · 2026
  https://arxiv.org/abs/2506.01793
  Subjective interaction experience as a first-class evaluation dimension.
- **Categorical AI phenomenology: A first-person approach** — Prentner · 2026
  https://arxiv.org/abs/2608.20420
  Phenomenology-first method for AI consciousness questions.
- **Subjective visualization experiences: impact of visual design and experimental design** — Koesten et al. · 2023
  https://arxiv.org/abs/2310.13713
  Shows subjective experience can be measured experimentally and diverges from objective measures.
- **Somaesthetic Appreciation Design** — Höök et al. · CHI · 2016
  https://doi.org/10.1145/2858036.2858583
  Design strategies for subtle bodily inquiry.

### Stream C — Postphenomenology and philosophy of human–machine relations

- **A phenomenology and epistemology of large language models: transparency, trust, and trustworthiness** — Heersmink et al. · *Ethics and Information Technology* · 2024
  https://dl.acm.org/doi/10.1007/s10676-024-09777-3
  LLMs experienced as "quasi-other"; anthropomorphism and interactional flow create (unwarranted) trust.
- **Reconfiguring the alterity relation: the role of communication in interactions with social robots and chatbots** — Root · *AI & Society* · 2024
  https://link.springer.com/article/10.1007/s00146-024-01953-9
  Chatbots can become an "another-other"; alterity grounded in communicative exchange, not appearance.
- **Humans, Animals, and Robots: A Phenomenological Approach to Human-Robot Relations** — Coeckelbergh · *International Journal of Social Robotics* · 2011
  https://coeckelbergh.net/wp-content/uploads/2015/03/51.pdf
  Relational, non-essentialist account of "human" as enacted in relation.
- **Digital Intimacy in China and Japan: A Phenomenological and Postphenomenological Perspective** — Liberati · 2022
  https://pmc.ncbi.nlm.nih.gov/articles/PMC9273696/
  Postphenomenology of digital companions and intimacy.
- **Falling in love with robots: a phenomenological study of experiencing technological alterities** — Viik · *Paladyn* · 2020
  https://www.degruyterbrill.com/document/doi/10.1515/pjbr-2020-0005/html
  First-person phenomenology of experiencing a robot as other.
- **Aidification of the self: a phenomenological approach to machine consciousness through human-robot 'between-ness'** — Tanaka · 2026
  https://pmc.ncbi.nlm.nih.gov/articles/PMC13286008/
  LLM speech as "parole parlée" detached from lived experience; self-consciousness as relational.
- **Machine horizons: post-phenomenological AI studies** — Benjamin · PhD thesis, University of Twente · 2023
  https://doi.org/10.3990/1.9789036555357
  Programme for investigating how AI shapes lived experience.
- **Noosemia: toward a Cognitive and Phenomenological Account of Intentionality Attribution in Human-Generative AI Interaction** — De Santis & Rizzi · 2025
  https://arxiv.org/abs/2508.02622
  Users attribute intentionality/interiority from linguistic performance rather than physical resemblance.
- **An Enactivist Approach to Human-Computer Interaction: Bridging the Gap Between Human Agency and Affordances** — Hila · 2025
  https://arxiv.org/abs/2509.07871
  Proposes "feelings of agency" as a measurable alternative construct.
- **The experience of agency in human-computer interactions: a review** — Limerick et al. · *Frontiers in Human Neuroscience* · 2014
  https://pmc.ncbi.nlm.nih.gov/articles/PMC4140386/
  Reviews implicit and explicit measures of the feeling of control.
- **Artificial intelligence and the disruption of being human: A postphenomenological analysis** — Claassen · 2025
  https://research.tudelft.nl/en/publications/artificial-intelligence-and-the-disruption-of-being-human-a-postp/
  Reads AI through Ihde's four human–technology relations.
- **Reconsidering Alterity of Ihde's Garden: A Conceptual Critique** — Penttilä & Mertanen · *Human Studies* · 2025
  https://link.springer.com/article/10.1007/s10746-024-09779-6
  Critique of the ambiguity of the alterity/quasi-other concept.

### Stream D — Human-likeness: constructs, instruments, psychometrics

- **A structured framework for human–AI resemblance: Evidence, inference and perception** — Wang et al. · *Physics of Life Reviews* 59:76–93 · 2026
  https://doi.org/10.1016/j.plrev.2026.09.003
  Review; separates behavioural, representational, process-dynamic and neural evidence from perceived resemblance; refuses a forced single score.
- **On Benchmarking Human-like Intelligence in Machines** — Ying et al. · *Open Mind* · 2026
  https://pmc.ncbi.nlm.nih.gov/articles/PMC13618755/
  Human-like ≠ human-level; must capture error profiles, graded uncertainty and population variability.
- **How human-like is LLM cognition?** — Hussain, Mata & Wulff · *Current Opinion in Behavioral Sciences* · 2026
  https://doi.org/10.1016/j.cobeha.2026.101700
  "Jagged alignment": human-likeness varies by dimension, not globally.
- **Humanlikeness as design, anthropomorphism as inference: a conceptual framework for human–robot interaction** — Phillips & de Visser · *Frontiers in Cognition* · 2026
  https://www.frontiersin.org/journals/cognition/articles/10.3389/fcogn.2026.1786256/full
  Distinguishes designed humanlikeness from observer attribution; curated measures.
- **The Right Kind of Human-Like: Measuring and Testing Human-Likeness Perception of Text-Based Conversational Agents** — Ischen, Wang & Smit · *Human-Machine Communication* · 2026
  https://doi.org/10.30658/hmc.13.2
  Typology: appearance, capacity, personality; direct and indirect measures (N = 373).
- **Anthropomorphism in human–robot interactions: a multidimensional conceptualization** — Kühne & Peter · *Communication Theory* · 2022
  https://academic.oup.com/ct/article/33/1/42/6762954
  Five attributed capacities: thinking, feeling, perceiving, desiring, choosing.
- **Measuring the Uncanny Valley Effect** — Ho & MacDorman · *International Journal of Social Robotics* · 2016
  https://link.springer.com/article/10.1007/s12369-016-0380-9
  Validated indices for humanness, warmth, attractiveness and eeriness.
- **Feeling robots and human zombies: Mind perception and the uncanny valley** — Gray & Wegner · *Cognition* · 2012
  http://mpmlab.nfshost.com/Gray%20%26%20Wegner%20-%20Uncanny%20Valley.pdf
  Eeriness driven by attributed *experience* (capacity to feel), not agency.
- **Instruments for Measuring Psychological Dimensions in Human-Robot Interaction: Systematic Review of Psychometric Properties** — Vagnetti et al. · 2024
  https://pmc.ncbi.nlm.nih.gov/articles/PMC11187516/
  Systematic review of reliability and validity of HRI instruments.
- **Perceived Human-Likeness of Social Robots: Testing the Rasch Model as a Method for Measuring Anthropomorphism** — Ruijten et al. · *International Journal of Social Robotics* · 2019
  https://doi.org/10.1007/s12369-019-00516-z
  Places human-like characteristics on one measurable scale.
- **Dimensions of anthropomorphism: from humanness to humanlikeness** — Złotowski, Strasser & Bartneck · HRI · 2014
  https://doi.org/10.1145/2559636.2559679
  Only emotionality, not intelligence, made a robot seem more humanlike.
- **Beyond the Machine: An Integrative Framework of Anthropomorphism in AI** — Curșeu & Radu · 2026
  https://pmc.ncbi.nlm.nih.gov/articles/PMC13024659/
  Integrates anthropomorphism with acceptance, control and autonomy levels.
- **The uncanny valley effect in embodied conversational agents: a critical systematic review** — Cihodaru-Ștefanache & Podina · 2025
  https://pmc.ncbi.nlm.nih.gov/articles/PMC12493983/
  PRISMA review of 29 studies on UVE in ECAs.
- **Uncanny Valley in Conversation? Effects of Internal and External Human-Likeness on Intimacy and Trust** — Jang et al. · 2026
  https://pmc.ncbi.nlm.nih.gov/articles/PMC13701690/
  Internal human-likeness (self-disclosure, inner life) evokes uncanny effects independent of appearance.
- **Humanlike AI Design Increases Anthropomorphism but Yields Divergent Outcomes on Engagement and Trust Globally** — Schimmelpfennig et al. · 2025
  https://arxiv.org/abs/2512.17898
  Cross-cultural experiments (N = 3,500, 10 countries).
- **On the human-likeness of computers: Building blocks of anthropomorphism** — Buder · 2026
  https://doi.org/10.23668/psycharchives.21732
  BBA framework: features → Intelligence/Sociality → human-likeness evaluations.
- **A Computational Framework for Evaluating Human-likeness in LLMs' Open-ended Human Behaviors** — Lei et al. · PMLR 306 · 2026
  https://proceedings.mlr.press/v306/lei26c.html
  Distribution-based measure of human-likeness and believability.
- **Can machines think? Interaction and perspective taking with robots investigated via fMRI** — Krach et al. · *PLoS ONE* · 2008
  https://pmc.ncbi.nlm.nih.gov/articles/PMC2440351/
  Theory-of-mind network engagement scales with humanlike features of the partner.
- **Measurement instruments for the anthropomorphism, animacy, likeability, perceived intelligence, and perceived safety of robots (Godspeed)** — Bartneck et al. · *International Journal of Social Robotics* · 2009
  https://doi.org/10.1007/s12369-008-0001-3
  The standard HRI instrument — the incumbent to argue against.

### Stream E — Turing test, behavioural paradigm and its alternatives

- **Computing Machinery and Intelligence** — Turing · *Mind* · 1950
  https://doi.org/10.1093/mind/LIX.236.433
  Founding move: replaces "Can machines think?" with a behavioural imitation game.
- **The Turing Trap: The Promise & Peril of Human-Like Artificial Intelligence** — Brynjolfsson · *Daedalus* · 2022
  https://arxiv.org/abs/2201.04200
  Human-like AI vs. AI that augments humans; economics of chasing mimicry.
- **The next Turing tests: Reimagining conceptions and measures of AI** — Hernandez-Orallo et al. · *Science* · 2026
  https://doi.org/10.1126/science.aee3176
  Diversity, partnership, systemicity as evaluation principles.
- **Beyond Behavior: Why AI Evaluation Needs a Cognitive Revolution** — Konigsberg · 2026
  https://arxiv.org/abs/2604.05631
  Traces how Turing's behavioural epistemology became the field's constraint.
- **Process Matters more than Output for Distinguishing Humans from Machines** — Rmus et al. · 2026
  https://arxiv.org/abs/2605.06524
  Process Turing Test.
- **People cannot distinguish GPT-4 from a human in a Turing test** — Jones & Bergen · 2024
  https://arxiv.org/abs/2405.08007
  Empirical state of the imitation game; judgements rely on style and socioemotional traits.
- **The Turing test is not a good benchmark for thought in LLMs** — Bayne & Williams · 2023
  https://pubmed.ncbi.nlm.nih.gov/37985901/
  Argument against the test as a benchmark for thought.
- **We need a Weizenbaum test for AI** — Stilgoe · *Science* · 2023
  https://pubmed.ncbi.nlm.nih.gov/37561865/
  A different test sensitive to social meaning rather than imitation.
- **The Turing Test: the first 50 years** — French · *Trends in Cognitive Sciences* · 2000
  https://pubmed.ncbi.nlm.nih.gov/10689346/
  Classic review of limitations.
- **On the Measure of Intelligence** — Chollet · 2019
  https://arxiv.org/abs/1911.01547
  Argues for skill-acquisition efficiency over task score.
- **Machine Psychometrics: A Mathematical Psychology of Artificial Intelligence** — Bogdan & de Valois-Franklin · 2026
  https://arxiv.org/abs/2605.23952
  A disciplined measurement layer between capability scores and claims about inner life.
- **Stop Evaluating AI with Human Tests, Develop Principled, AI-specific Tests instead** — 2025
  https://arxiv.org/abs/2507.23009
  Human psychometric tests applied to LLMs as "ontological error".
- **Understanding Is a Process** — Blaha et al. · *Frontiers in Psychology* · 2022
  https://pmc.ncbi.nlm.nih.gov/articles/PMC9008134/
  Understanding as a temporal process, not a pass/fail state.
- **Why We Need a New Framework for Emotional Intelligence in AI** — Parks et al. · 2025
  https://arxiv.org/abs/2512.23163
  Human EI has a phenomenological component that AI lacks; some EI measures are irrelevant to AI.
- **Perceived AGI: Believability as Dimensional Completeness, Not Capability** — Cochinescu · 2026
  https://arxiv.org/abs/2607.15883
  Believability from first-person stances signalling an inner life, separable from task intelligence.
- **The Media Inequality, Uncanny Mountain, and the Singularity is Far from Near** — Hoorn & Huang · 2023
  https://arxiv.org/abs/2303.09275
  Tests Media Equation, uncanny valley and singularity assumptions against real interaction.

### Stream F — Human-centred and interaction-centred evaluation

- **Evaluating Human-Language Model Interaction (HALIE)** — Lee et al. · 2022
  https://arxiv.org/abs/2212.09746
  Framework and metrics for the interactive process, not only the final output.
- **A Survey of Human-Centered Evaluations in Human-Centered Machine Learning** — Sperrle et al. · *Computer Graphics Forum* · 2021
  https://doi.org/10.1111/cgf.14329
  Accuracy/F-score covers only result-oriented aspects; surveys human-centred practice.
- **Psychological Metrics for Dialog System Evaluation** — Giorgi et al. · 2023
  https://arxiv.org/abs/2305.14757
  Emotional entropy, style/emotion matching, agreeableness, empathy.
- **A multidimensional measurement of photorealistic avatar quality of experience** — Cutler et al. · 2025
  https://arxiv.org/abs/2411.09066
  Ten subjective dimensions (realism, trust, creepiness, affinity…); PSNR/SSIM/LPIPS/FID/FVD correlate weakly.
- **From Accuracy to Readiness: Metrics and Benchmarks for Human-AI Decision-Making** — Lee · 2026
  https://arxiv.org/abs/2603.18895
  Evaluation of human–AI teams centred on readiness rather than model accuracy.
- **What Does 'Human-Centred AI' Mean?** — Guest · 2026
  https://pmc.ncbi.nlm.nih.gov/articles/PMC13113117/
  AI as a sociotechnical human–technology relationship.
- **UX Matters: The Critical Role of UX in Responsible AI** — Liao et al. · *ACM Interactions* · 2024
  https://interactions.acm.org/archive/view/july-august-2024/ux-matters-the-critical-role-of-ux-in-responsible-ai
  UX research must supply experience-related measures alongside performance metrics.

---

## 4. Search strings (Scopus / Web of Science / Google Scholar)

```
("human-likeness" OR humanlike OR anthropomorphism) AND ("beyond accuracy" OR "metric critique" OR "validity" OR "construct validity")

("AI phenomenology" OR "first-person" OR "lived experience" OR "felt sense" OR "felt-life") AND ("human-AI interaction" OR "human-robot interaction")

postphenomenology AND (AI OR robot OR chatbot) AND (alterity OR "quasi-other" OR mediation)

("uncanny valley" OR "mind perception") AND (experience OR agency) AND (anthropomorphism OR humanlikeness)

("Turing test" OR "imitation game") AND (critique OR alternative OR "benchmark" OR "human-likeness")

productivity AND ("metric" OR measurement) AND (AI OR automation) AND (critique OR "human experience" OR alienation)

"quality of experience" AND (AI OR robot OR avatar) AND (subjective OR "lived experience")

anthropomorphism AND (scale OR instrument OR Rasch OR "measurement invariance" OR psychometric)
```

---

## 5. Reading of the field

The thesis is not a lone claim; it is converging from four directions that still rarely cite each other:

1. **Evaluation science** has established that benchmarks are proxies with validity problems (Thomas & Uminsky; Salaudeen et al.; Raji et al.), and that human-centred terms are systematically under-measured (Meimandi et al.).
2. **HRI psychometrics** has built many scales for anthropomorphism and uncanny-ness, but these measure *perception of the machine*, not the *felt quality of the relation*.
3. **Postphenomenology** supplies the conceptual vocabulary — quasi-other, alterity, lived relation — but almost no evaluation instruments.
4. **HCI/design** has first-person and soma methods that make felt experience rigorous (Höök; Tennent et al.; Núñez-Pacheco & Loke), yet these are not connected to AI benchmarking.

Closest existing bridges: Yun et al. 2026 (AI phenomenology), Wang et al. 2026 (human–AI resemblance), Ying et al. 2026 (human-like evaluation), and Fuchs 2022 (phenomenological precondition of understanding).

### Candidate contribution

A validity framework and instrument in which first-person felt experience is primary evidence for human-likeness, explicitly cross-referencing the psychometric and postphenomenological streams.

### Gaps to exploit

- No shared definition of "felt human-likeness" across evaluation, HRI and postphenomenology.
- Psychometric scales (Godspeed, RoSAS, HRIES, Rasch) measure trait attribution, not lived relation.
- First-person methods are treated as qualitative supplements, not as validation criteria.
- Productivity/efficiency metrics are assumed to be neutral while they encode a particular conception of the human (see Turing Trap; McNamara fallacy; productivity illusion).
- Almost no longitudinal work on how the feeling of human-likeness changes over time (Yun et al. is an exception; "temporal co-evolution tracking" is proposed there).

---

## 6. Notes on provenance

- Compiled via Exa and Firecrawl paper search (web, arXiv, PubMed/PMC, MIT Press, Springer, ACM, Science).
- Venues are given where confirmed by search results; arXiv/PMC entries are preprints or open-access records.
- Some 2026 entries reflect the current (late-2026) publication cycle.

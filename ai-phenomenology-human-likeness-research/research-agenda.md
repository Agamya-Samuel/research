# Research agenda — felt human-likeness as primary evidence

Derived from the literature map in `README.md` (86 references; `references.csv`). This file turns the reading into propositions, constructs, designs and a reading order.

---

## 1. Positioning in one sentence

Existing evaluation measures what a system *outputs* and what users *attribute* to it; the missing layer is what the relation *feels like* from the first-person perspective over time — and that layer can be made rigorous.

Four literatures, currently disconnected:

| Stream | What it gives | What it lacks |
|---|---|---|
| Evaluation science | Valid critiques of accuracy/precision/productivity and validity frameworks | Any account of felt experience |
| HRI psychometrics | Operational scales (Godspeed, RoSAS, HRIES, Rasch) | Measures attribution *about* the machine, not the lived relation |
| Postphenomenology | Vocabulary of alterity, quasi-other, mediation, lived relation | Instruments, empirical operationalisation |
| HCI / soma design | First-person, micro-phenomenological and somatic methods | Connection to AI benchmarking |

---

## 2. Propositions to test

- **P1 (insufficiency).** Accuracy, precision and productivity explain little variance in users' felt sense of human-likeness once interaction is non-trivial. *(Test: compare benchmark scores with felt-experience ratings across systems; cf. Cutler et al. 2025, where objective avatar metrics correlated weakly with subjective dimensions.)*
- **P2 (factor structure).** Felt human-likeness is multidimensional and includes at least: felt understanding, felt reciprocity, felt agency/autonomy of the other, ontological ambiguity, and temporal continuity. *(Cf. Kühne & Peter 2022; Ischen et al. 2026; Yun et al. 2026.)*
- **P3 (experience over attribution).** Attributed "experience" (capacity to feel) is a stronger predictor of felt human-likeness than attributed "agency" or intelligence. *(Cf. Gray & Wegner 2012; Złotowski et al. 2014.)*
- **P4 (breakdown).** Felt human-likeness is most visible in moments of breakdown, repair and remembered interaction — not in single-shot ratings. *(Cf. Heideggerian breakdown in Yun et al. 2026; Goffman-style repair; micro-phenomenology.)*
- **P5 (temporal instability).** Felt human-likeness changes over weeks and is reset by technical events (memory loss, model updates, policy changes). *(Cf. Replika case in Root 2024; Yun et al.'s "temporal co-evolution tracking".)*

---

## 3. Candidate constructs and how to capture them

| Construct | Phenomenological anchor | Candidate capture methods |
|---|---|---|
| Felt understanding | Fuchs 2022; Heersmink et al. 2024 | Micro-phenomenological interview (later "diamond" questions); video-cued recall |
| Felt reciprocity | Root 2024; Liberati 2022 | Diary / experience sampling over days; interaction diaries |
| Felt agency (of user and of AI) | Limerick et al. 2014; Hila 2025 | Intentional binding; agency ratings at event level |
| Ontological ambiguity ("quasi-other" / "another-other") | Ihde; Root 2024; Yun et al. 2026 | Open elicitation; "what is this thing to you?" sorting |
| Eeriness / uncanny | Ho & MacDorman 2016; Gray & Wegner 2012 | Eeriness index; physiological measures (pupillometry, fMRI per Krach et al.) |
| Warmth / trust / safety | Bartneck et al. 2009; Carpinella et al. 2017 | Godspeed / RoSAS, but paired with first-person accounts |
| Temporal arc (trust, attachment, disappointment) | Yun et al. 2026; Tennent et al. 2021 | Soma trajectories; longitudinal design; critical-incident diaries |
| Authenticity / "inner life" | Cochinescu 2026; Jang et al. 2026 | Perceived-mind items + self-disclosure manipulations |

### Validity criteria for felt instruments
- reflexivity and positionality statements (first-person methods);
- member checking and inter-subjective agreement;
- triangulation with behavioural, psychometric and physiological data;
- explicit "validity claims" per evidence family (Wang et al. 2026; Salaudeen et al. 2025);
- test–retest reliability and measurement invariance across cultures (Schimmelpfennig et al. 2025 warns of divergence).

---

## 4. Four study designs

1. **Longitudinal AI phenomenology (4–8 weeks).** Recruit users of companion/generative AI; weekly micro-phenomenological interviews + experience sampling + interaction logs; thematic and trajectory analysis. Directly extends Yun et al. (2026).
2. **Metric–experience divergence study.** Across N systems (or model versions), collect benchmark accuracy, interaction cost and subjective felt-experience ratings; test P1. Design mirrors Cutler et al. (2025) for avatars but for text/voice agents.
3. **Instrument development.** Build a "Felt Human-Likeness Inventory": generate items from interviews (not from existing scales), factor-analyse, test against Godspeed/RoSAS and against behavioural human-likeness measures; report incremental validity (does it predict something existing scales do not?).
4. **Breakdown and repair corpus.** Collect accounts of technical failures, memory resets, policy changes; phenomenological analysis of how alterity collapses back into tool-use. Grounds P4–P5.

---

## 5. Reading order (6 passes)

1. **The critique** — Thomas & Uminsky 2022; Jannach & Bauer 2020; Bayne & Williams 2023; Brynjolfsson 2022.
2. **The measurement state of the art** — Wang et al. 2026; Ying et al. 2026; Hussain et al. 2026; Vagnetti et al. 2024.
3. **The felt turn** — Yun et al. 2026; Fuchs 2022; Höök et al. 2018; Núñez-Pacheco & Loke 2022.
4. **The philosophical vocabulary** — Coeckelbergh 2011; Heersmink et al. 2024; Root 2024; Liberati 2022.
5. **The human-likeness instruments** — Gray & Wegner 2012; Kühne & Peter 2022; Ischen et al. 2026; Bartneck et al. 2009 (as incumbent).
6. **Alternative evaluation** — Lee et al. 2022 (HALIE); Sperrle et al. 2021; Khullar et al. 2025; Cutler et al. 2025.

---

## 6. Quick "who says what" map

- "Metrics are proxies / metrics mislead" → Thomas & Uminsky; Jannach & Bauer; Raji et al.; Meimandi et al.; Al Fannah.
- "Human-like ≠ human-level" → Ying et al.; Wang et al.; Hussain et al.
- "The test is behavioural and that is the problem" → Konigsberg; Rmus et al.; Hernandez-Orallo et al.; Turing (as target).
- "Measurement is performative / constitutes what it measures" → Johnson; Kalaitzidis; Guest.
- "Felt experience can be rigorous data" → Höök et al.; Tennent et al.; Núñez-Pacheco & Loke; Yun et al.
- "Human-likeness is a relation, not a property" → Coeckelbergh; Fuchs; Heersmink et al.; Root; Liberati.
- "Feeling is what makes something uncannily human" → Gray & Wegner; Kühne & Peter; Jang et al.
- "Human-centred evaluation must include experience" → Sperrle et al.; Lee et al.; Khullar et al.; Liao et al.

---

## 7. Gaps worth claiming

- No shared operational definition of *felt human-likeness*.
- No instrument treats first-person experience as a **validation criterion** for AI human-likeness.
- The psychometric and phenomenological traditions almost never cite each other.
- Productivity metrics are treated as neutral, while they encode a specific image of the human (Turing Trap; productivity illusion).
- Longitudinal, within-person designs are rare.

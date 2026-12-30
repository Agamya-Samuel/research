# Claim-by-claim fact-check

**Snapshot:** 2026-12-26
**Method:** Direct X post lookup, arXiv abstract and HTML/PDF checks, GitHub repo metadata, project pages, and press/third-party trackers. Dates and numbers below are from primary sources unless marked otherwise.

## 1. The 13 Dec post and immediate reaction

| Claim in script | Verdict | Evidence |
|---|---|---|
| On 13 Dec, first-year PhD student Junhan Sun posted three lines on X | Confirmed | Post ID 2132123317746499813, created 2026-12-13T14:39:46Z. Text is exactly three lines: "I've completely solved JEPA. / A new era—the multimodal era—is coming. / I will open-source it." |
| First-year PhD student | Confirmed | His personal site and press reports describe him as a first-year CS PhD student at Zhejiang University; X bio says "PhD student @ ZJU". |
| Post passed 8 million views | Confirmed as plausible/true | X lookup does not expose views. Reports give about 8.6-8.7M by 15 Dec and 12.6M by 23 Dec. The script's 8.3M on 15 Dec midday is plausible. |
| About 27K likes on 15 Dec midday | Plausible, not independently confirmed | A tracker reported about 21,500 likes on 14 Dec; current lookup on 26 Dec shows 36,313 likes, 3,532 reposts, 3,853 replies. Growth is consistent with ~27K on 15 Dec midday. |
| Yann LeCun replied with eyes emoji | Confirmed | Post 2132212969824227661, 2026-12-13T20:36:01Z, direct reply to Sun's post. |
| LeCun's three replies listed in Sources | Confirmed with nuance | Only the eyes emoji is a direct reply to Sun. "He contributes to them. We'll see the results." (2132431062282244154, 14 Dec 11:02 UTC) replies to a user attacking Sun. "4 years. There have been 4400 papers on JEPA since then." (2132430622522036496, 14 Dec 11:00 UTC) replies to a user asking LeCun what he is working on. |
| LeCun later said JEPA cannot be "completely solved" | New context, not in script | Post 2136079963627385313, 24 Dec: "JEPA is a framework, a paradigm, a class of methods... those problems will never have perfect solutions that 'completely solve' them." Does not name Sun, but pushes back on the framing. |

## 2. Junhan Sun's published work

| Claim in script | Verdict | Evidence |
|---|---|---|
| INTACT (Sun et al.), arXiv:2607.26056 | Confirmed | "INTACT: Isomorphic Intent-to-Action Learning for Search-Free World Models", submitted 28 Jul 2026, revised 3 Dec 2026 (v2). 20 authors, Sun first. |
| INTACT 95.61% success on four simulated visual-control tasks | Confirmed, with scope | Task-specific models achieve 95.61% macro success; shared four-domain encoder reaches 91.22%. 96.58% with optional 384-candidate verification. |
| About 300x less planner-side latency than search | Confirmed | Direct mode 3.9-4.8 ms vs actor-on CEM 1,480 ms (about 1/300). Planner-side only. |
| 60% on one real-robot task in unseen scenes | Confirmed | ClickBell: 11/20 silver-bell trials + 13/20 blue-bell trials = 24/40 = 60%, simulation-trained without real-world fine-tuning. |
| INTACT's published model has 18.03M trainable parameters | Imprecise | Paper: backbone 18.03M + shared action operator 2.91M = about 20.94M trainable parameters. |
| SADL (Sun et al.), arXiv:2611.21596 | Confirmed | "SADL: On the Demand-Supply Geometry of Representation Collapse", submitted 16 Nov 2026, revised 17 Dec 2026 (v2). 10 authors, Sun first. |
| SADL: collapse in 5 of 10 runs before, 0 of 10 after | Confirmed | Specifically Flash+SIGReg in the independent paired ten-seed four-task LeWM audit: 5/10 paired rank-drop events before, 0/10 after adding SADL. Abstract generalizes 50% to 0% across single-task and joint four-task LeWM and INTACT. |
| SADL models are ViT-Tiny and ViT-S, per Limitations | Confirmed | Limitations: "Our models are ViT-Tiny and ViT-S, and on a small dataset whose baseline is already healthy (CIFAR-10) the gain is within seed noise." Confirmed in v1 and v2. |
| INTACT and SADL are "really published" | Confirmed as preprints | Both are arXiv preprints with public code (zju3dv/INTACT-JEPA and zju3dv/SADL). No peer-reviewed publication found. |

## 3. LeWorldModel and other cited papers

| Claim in script | Verdict | Evidence |
|---|---|---|
| LeWorldModel (Maes, Le Lidec, Scieur, LeCun, Balestriero), arXiv:2603.19312 | Confirmed | Correct title, authors, and ID. |
| About 15M parameters | Confirmed | Abstract: "~15M parameters". |
| Single GPU for a few hours | Confirmed | Abstract: "trainable on a single GPU in a few hours". |
| Planning up to 48x faster than foundation-model-based world models | Confirmed | Abstract: "plans up to 48x faster". |
| LeJEPA (Balestriero, LeCun), arXiv:2511.08544 | Confirmed | Correct ID and authors. |
| VL-JEPA (Chen et al.), arXiv:2512.10942 | Confirmed | Correct ID; Delong Chen first author, includes LeCun and Pascale Fung. |
| LeCun 2022 position paper | Confirmed | OpenReview ID BZ5a1r-kVsf. |

## 4. 360°-JEPA echo

| Claim in script | Verdict | Evidence |
|---|---|---|
| A day later a second team posted in the same format about 360 vision | Confirmed | Yao Zhang (@yaozhang_x) post 2132482939594420612, 2026-12-14T14:28:47Z, about 23h49m after Sun's post. Text: "We've completely solved 360° visual representations with JEPA. A new era—the omnidirectional vision era—is coming. We will open-source everything. [eyes emoji]" |
| Posted with a 45-page paper | Incorrect page count; timing loose | arXiv:2612.22573 v1 submitted 14 Dec 16:04 UTC, about 1.5 hours after the post. PDF v1, v2, and v3 are all 44 pages. |
| Source link https://x.com/Sofilyzia_1/status/... | Wrong handle | Status ID resolves, but the account is @yaozhang_x. Canonical URL: https://x.com/yaozhang_x/status/2132482939594420612 |
| One pass over 85k panoramas in 1.2 to 1.5 GPU-hours | Confirmed | 1.22-1.31 GPU-h on 4x A100 (8.34-9.06 GiB peak), 1.51 GPU-h on 8x RTX PRO 6000, 0.411 GPU-h on 1x RTX PRO 6000. |
| About 10 GB GPU memory | Confirmed | 10.09 GiB peak on RTX PRO 6000; 8.34-9.06 GiB on 4x A100. |
| Label-based method (MTPano) as re-run is about 184 GPU-hours, about 174 for labels (Table 25) | Confirmed | Table 25: MTPano-85k total 184.15 GPU-h; pseudo-label generation 173.91 GPU-h; plus 7.87 warm-up and 2.37 main-loop. |
| Polar mIoU 19.72 to 46.78 on DINOv3-L | Confirmed | 360-JEPA-P on DINOv3-L. |
| Rotated segmentation improves on 15 of 16 backbones and upright on 10 of 16 | Confirmed | Abstract and results: rotated 15/16, upright 10/16, depth 13/16. |
| PanoVGGT scores 87.1 on depth against 78.1 | Confirmed with variant note | PanoVGGT linear depth delta1 = 87.11; 360-JEPA-C on DINOv3-L = 78.19. MTPano-140k + 360-JEPA-C reaches 84.09. |
| The paper states its own limits | Confirmed | Limitations section: formulation assumes exact occlusion-free ray bijection under rotation about a fixed optical center; does not cover translation, parallax, or dynamic motion; sub-patch high-frequency restoration still benefits from pixel skips/multi-scale decoders; multi-pass continuation on indoor-heavy corpora risks outdoor domain drift; full SO(3) invariance trades a gravity-aligned depth prior. |

## 5. Second-hand / unverified material

| Item | Status |
|---|---|
| Paper title "Real Intelligence" | Unverified. Appears only in third-party/relayed posts; no arXiv or official page. |
| Scaling details from conversations | Unverified. No primary source. |
| 18M-parameter robot demo | Originally second-hand (group-chat screenshots); now public as INTACT-Zero (23 Dec), but its relation to the 13 Dec claim is still not explicitly established. |
| Advisor Hao Zhao's reported comments (18 Dec) | Third-party account @NFT_Chen summarizing Zhao; not posted on Zhao's or Sun's account. |
| Group-chat screenshots saying "model 18M", "I'll publish next week" | Unverified; posted by other users, not Sun's account. |

## 6. INTACT-Zero update (post-script)

- **Released:** 23 Dec 2026. Project page: https://roboparty.github.io/INTACT-Zero/ ; repo: https://github.com/Roboparty/INTACT-Zero
- **Repo facts (26 Dec):** created 2026-12-23T11:36:39Z; one commit (d592ca1, 24 Dec, author DavidSunok); HTML/assets/media only; Apache-2.0; 393 stars, 30 forks.
- **Project-page claims:** ~18M-parameter policy; trained purely in simulation from scratch; 500-1,000 trajectories per task; ~5 ms inference on RTX 5060; zero-shot sim-to-real; tasks include JEPA letter blocks, Rubik's cube face turn, marker insertion, AirPods insertion; a 3-task co-trained 6:42 continuous take; uncut 1x archives.
- **Still missing:** paper, training code, evaluation code, weights, success rates, failure counts, baselines, full training cost.
- **Relation to claim:** not explicitly tied by the team to "completely solved JEPA" on 13 Dec. Treat as a demo of a related policy, not verification of the original claim.

## 7. Arithmetic and wording checks

- 184.15 total = 7.87 warm-up + 2.37 main-loop + 173.91 pseudo-labels. The script's "about 184" and "about 174 for labels" are correct.
- 5/10 = 50%; 0/10 = 0%. Correct.
- 18.03M + 2.91M = 20.94M. Script's 18.03M is backbone-only.
- 360 paper: 44 pages. Script's 45 is off by one.
- 8.3M views / 27K likes: plausible snapshot, not directly verifiable now.
- "About 300x" = 1,480 ms / ~4.3 ms = ~344x; paper says "about 300x" / "roughly 1/300". Correct.

## 8. Final assessment

- **Script's central thesis:** correct. The 13 Dec claim is unverified, and nothing public shows it false.
- **Script's description of earlier work:** correct, with the INTACT parameter-count caveat.
- **Script's 360°-JEPA numbers:** correct, with variant naming and page-count correction.
- **Script's "no demo yet":** true at the 15 Dec snapshot, outdated after 23 Dec.
- **Most important missing update:** INTACT-Zero demo and LeCun's 24 Dec statement on the phrase "completely solve."

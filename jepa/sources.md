# Sources and verification status

## Primary X posts

- **Junhan Sun's claim (13 Dec 2026)** — https://x.com/DavidSunok47/status/2132123317746499813
  - Confirmed via X lookup. Exact three-line text; created 2026-12-13T14:39:46Z.
  - At 26 Dec 2026: 36,313 likes, 3,532 reposts, 3,853 replies. Views not exposed by lookup.
- **LeCun eyes emoji (13 Dec 2026)** — https://x.com/ylecun/status/2132212969824227661
  - Confirmed. Direct reply to Sun's post; 2026-12-13T20:36:01Z.
- **LeCun "4 years..." (14 Dec 2026)** — https://x.com/ylecun/status/2132430622522036496
  - Confirmed. Reply to @xucian_ asking whether LeCun is working on anything new.
- **LeCun "He contributes to them..." (14 Dec 2026)** — https://x.com/ylecun/status/2132431062282244154
  - Confirmed. Reply to @LilZeeinthex attacking Sun.
- **LeCun on "completely solve" (24 Dec 2026)** — https://x.com/ylecun/status/2136079963627385313
  - Confirmed via tracker quote; not directly fetched through X lookup in this session. Treat quote as secondary until verified live.
- **Yao Zhang's 360°-JEPA post (14 Dec 2026)** — https://x.com/yaozhang_x/status/2132482939594420612
  - Confirmed. Note: the script's URL uses @Sofilyzia_1; the status ID resolves to @yaozhang_x. Use the canonical handle.
- **Sun's SADL announcement (19 Nov 2026)** — https://x.com/DavidSunok47/status/2123394363124523226
  - Reported by tracker; not independently fetched.
- **LeCun "Nice" reply to SADL (19 Nov 2026)** — https://x.com/ylecun/status/2123441052245713135
  - Reported by tracker; not independently fetched.

## Papers

- **INTACT** — https://arxiv.org/abs/2607.26056
  - "INTACT: Isomorphic Intent-to-Action Learning for Search-Free World Models", Sun et al.
  - v1 28 Jul 2026; v2 3 Dec 2026; 15 pages, 8 figures.
  - Key numbers: 95.61% macro success (task-specific), 91.22% shared encoder, 96.58% with 384 candidates, ~300x planner-side latency vs actor-on CEM, 60% ClickBell (24/40), 18.03M backbone + 2.91M action operator.
  - Local full text: `evidence/intact-arxiv-2607.26056v2.md`
- **SADL** — https://arxiv.org/abs/2611.21596
  - "SADL: On the Demand-Supply Geometry of Representation Collapse", Sun et al.
  - v1 16 Nov 2026; v2 17 Dec 2026; 49 pages.
  - Key numbers: collapse rate 50% to 0% over ten seeds; 5/10 to 0/10 Flash+SIGReg paired ten-seed four-task LeWM audit; models ViT-Tiny and ViT-S; no auxiliary networks/parameters.
  - Local full text: `evidence/sadl-arxiv-2611.21596v2.md`
  - Local v1 PDF: `evidence/pdfs/sadl-v1.pdf`
- **360°-JEPA** — https://arxiv.org/abs/2612.22573
  - "360°-JEPA: Latent Prediction Is All You Need", Yao Zhang et al.
  - v1 14 Dec 2026 16:04 UTC; v2 15 Dec; v3 24 Dec; 44 pages.
  - Project page: https://deepcybo-physai.github.io/360-JEPA/
  - Key numbers: 85k panoramas; 1.22-1.31 GPU-h on 4x A100; 1.51 GPU-h on 8x RTX PRO 6000; 0.411 GPU-h on 1x RTX; 10.09 GiB peak; MTPano 184.15 total / 173.91 labels; polar 19.72 to 46.78 (360-JEPA-P, DINOv3-L); rotated 15/16; upright 10/16; PanoVGGT 87.11 depth vs 78.19 for 360-JEPA-C/DINOv3-L.
  - Local full text: `evidence/360-jepa-arxiv-2612.22573.md`
  - Local v3 PDF: `evidence/pdfs/360-jepa-v3.pdf`
- **LeWorldModel** — https://arxiv.org/abs/2603.19312
  - "LeWorldModel: Stable End-to-End Joint-Embedding Predictive Architecture from Pixels", Maes et al.
  - v1 13 Mar 2026; v3 3 Jun 2026.
  - ~15M parameters; single GPU/few hours; up to 48x faster planning.
- **LeJEPA** — https://arxiv.org/abs/2511.08544
  - "LeJEPA: Provable and Scalable Self-Supervised Learning Without the Heuristics", Balestriero and LeCun, 11 Nov 2025.
- **VL-JEPA** — https://arxiv.org/abs/2512.10942
  - "VL-JEPA: Joint Embedding Predictive Architecture for Vision-language", Chen et al., 11 Dec 2025.
- **LeCun 2022 position paper** — https://openreview.net/forum?id=BZ5a1r-kVsf
  - "A Path Towards Autonomous Machine Intelligence".

## INTACT-Zero (demo released 23 Dec 2026)

- **Project page** — https://roboparty.github.io/INTACT-Zero/
  - Claims: ~18M-parameter policy; trained purely in simulation from scratch; 500-1,000 trajectories per task; ~5 ms inference on RTX 5060; zero-shot sim-to-real; tasks: JEPA letter blocks, Rubik's cube face turn, marker insertion, AirPods insertion; 3-task co-trained 6:42 continuous take; uncut 1x archives.
- **GitHub** — https://github.com/Roboparty/INTACT-Zero
  - Created 2026-12-23T11:36:39Z; one commit d592ca1 (24 Dec, author DavidSunok); HTML/assets/media only; Apache-2.0; 393 stars, 30 forks at 26 Dec.
  - No paper, training code, evaluation code, weights, success rates, or baselines.
- **36kr / InfoQ report (24 Dec 2026)** — https://eu.36kr.com/en/p/4125730722976521
  - Confirms demo release and missing code/weights/statistics; notes JEPA.fyi's five evidence categories.

## Unofficial / reconstruction

- **vanwayplus/open_solved_jepa** — https://github.com/vanwayplus/open_solved_jepa
  - Created 2026-12-14T12:38:15Z. README states it is "NOT the original author's official code release" and was reconstructed from screenshots/plots. Not evidence about Sun's model.
- **zju3dv/SADL** — https://github.com/zju3dv/SADL
  - Official earlier SADL code (per tracker/press).
- **zju3dv/INTACT-JEPA** — https://github.com/zju3dv/INTACT-JEPA
  - Official earlier INTACT code (per tracker).

## Third-party trackers / press

- **JEPA Solved Tracker** — https://jepasolved.com/junhan-sun-jepa-claim
  - Useful timeline, but last verified before the INTACT-Zero demo; its "no demo" status does not reflect 23 Dec release.
- **ExplainX fact-check (17 Dec 2026)** — https://explainx.ai/blog/junhan-sun-solved-jepa-claim-six-patches-claimed-vs-verified-december-2026
  - Notes pre-claim status; confirms SADL/INTACT code and unofficial repo.
- **Cellcog** — https://cellcog.ai/blog/jepa-solved-claim/
  - Reports ~8.6M views by 15 Dec and no code as of 22 Dec.
- **India Today (15 Dec 2026)** — https://www.indiatoday.in/technology/story/jepa-ai-breakthrough-claim-junhan-sun-open-source-release-3061848-2026-12-15
  - Reports 8.7M views; no paper/code/weights at that time.
- **Turing Post on X (23 Dec 2026)** — https://x.com/TheTuringPost/status/2135808795096096794
  - Reports 12.6M views on the original post; describes INTACT-zero as 18M-parameter robot policy.
- **Unverified JEPA register** — https://www.worldmanufactures.com/robotic-world/jepa-unverified/
  - Lists "Real Intelligence" paper title as unverified. Not a primary source.

## Claims not verified

- Paper title "Real Intelligence".
- Scaling details relayed from conversations.
- Advisor Hao Zhao's reported comments (third-party @NFT_Chen summary, 18 Dec).
- Group-chat screenshots ("model 18M", "I'll publish next week").
- Exact historical view/like counts at 15 Dec midday IST (plausible, not directly checkable).
- Whether INTACT-Zero is the work referred to by the 13 Dec post.

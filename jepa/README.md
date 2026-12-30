# JEPA "completely solved" claim — fact-check dossier

**Snapshot date:** 2026-12-26
**Subject:** The 13 Dec 2026 X claim by Junhan Sun ("I've completely solved JEPA") and the video script that examined it.
**Scope:** What is public and verifiable; what is second-hand or unverified; corrections to the script.

## Bottom line

- The 13 Dec claim remains **unverified**: no paper, training code, model weights, benchmark, or independent reproduction tied to it as of 26 Dec 2026.
- **A demo now exists** (INTACT-Zero, released 23 Dec). The script's line "There is no paper, code or demo yet" was true for its ~15 Dec snapshot but is outdated now. There is still no paper, training code, or weights.
- Sun's earlier work is real: **INTACT** (arXiv:2607.26056) and **SADL** (arXiv:2611.21596), both arXiv preprints with public code.
- **360°-JEPA** is a separate project by Yao Zhang and collaborators, not Sun's release. Its paper is **44 pages, not 45**; its efficiency and benchmark numbers check out.
- Yann LeCun did **not** endorse the claim. He replied with an eyes emoji, then engaged other users in the thread. On 24 Dec he said JEPA is a framework/paradigm and its problems "will never have perfect solutions that 'completely solve' them."

## Status board (26 Dec 2026)

| Item | Status |
|---|---|
| Original 13 Dec post | Confirmed; exact three-line text |
| Paper for the 13 Dec claim | Not found |
| Training code | Not found |
| Model weights | Not found |
| Demo | INTACT-Zero released 23 Dec; HTML/media repo only |
| Benchmarks / success rates for the demo | Not published |
| Independent reproduction | Not found |
| LeCun endorsement | None; neutral/eyes emoji, later pushback on the phrase |
| Earlier papers (INTACT, SADL) | Real arXiv preprints with public code |
| "Real Intelligence" paper title | Unverified |
| Scaling claims relayed from conversations | Unverified |

## Key corrections to the script

1. **360°-JEPA paper is 44 pages, not 45.** PDF v1, v2, and v3 all report 44 pages. Its arXiv v1 was submitted 14 Dec 16:04 UTC, about 1.5 hours after Yao Zhang's 14:28 UTC post, so "with a 45-page paper" is loose.
2. **INTACT's 18.03M is the backbone only.** The action operator adds 2.91M, for about 20.94M trainable parameters total.
3. **Yao Zhang's X handle is @yaozhang_x**, not @Sofilyzia_1. The status ID resolves, but the canonical URL should be used. The script also omits the arXiv ID (2612.22573) from its Sources list.
4. **"No paper, code or demo yet" is outdated.** On 23 Dec the team released INTACT-Zero: a project page and an HTML/media GitHub repo, with uncut zero-shot sim-to-real videos. Still no paper, training code, weights, success rates, or baselines. The team has not explicitly tied INTACT-Zero to the 13 Dec claim.
5. **LeCun's three cited replies are not all direct replies to Sun.** Only the eyes emoji is a direct reply to Sun's post. "He contributes to them. We'll see the results." replies to a user attacking Sun; "4 years..." replies to a user asking LeCun what he is working on. They are replies in the broader thread, not answers to Sun.
6. **"INTACT's published model has 18.03M trainable parameters"** should be "18.03M backbone + 2.91M action operator."

## Precision caveats

- INTACT's 95.61% macro success is for **task-specific** models; the shared four-domain encoder reaches 91.22%. The 60% real-robot result is ClickBell, 24/40 across two bell variants. The ~300x figure is planner-side latency versus actor-on CEM, not end-to-end.
- SADL's 5/10 to 0/10 collapse result is specifically the Flash+SIGReg paired ten-seed four-task LeWM audit. The abstract generalizes the 50% to 0% result across single-task and joint four-task LeWM and INTACT experiments. The ViT-Tiny/ViT-S limitation is confirmed in both v1 and v2.
- 360°-JEPA's polar mIoU 19.72 to 46.78 is the **360-JEPA-P** variant on DINOv3-L. The 78.1 depth figure is 360-JEPA-C on DINOv3-L; PanoVGGT scores 87.11. Name the variants when quoting.
- Post metrics: current X lookup on 26 Dec shows 36,313 likes, 3,532 reposts, and 3,853 replies; views are not exposed. Other reports give about 8.6-8.7M views on 15 Dec and 12.6M by 23 Dec. The script's 8.3M views / ~27K likes snapshot for 15 Dec midday is plausible but not independently confirmed.
- INTACT and SADL are arXiv preprints, not peer-reviewed publications found.
- "First-year PhD student" is confirmed by his personal site and press reports; his X bio only says "PhD student @ ZJU."

## What would change the verdict

- A paper or arXiv listing from Sun or his lab describing the 13 Dec claim.
- Training code, evaluation code, and weights under Sun's or the lab's accounts.
- A complete robot evaluation protocol: task list, train/test split, trials, failures, baselines.
- Multimodal benchmarks and comparisons with V-JEPA 2, VL-JEPA, DINOv2, and VLA policies.
- Collapse diagnostics and scaling results across seeds and model sizes.
- Independent third-party reproduction.

## Files

- `fact-check.md` — detailed claim-by-claim verification with evidence.
- `timeline.md` — chronology with UTC timestamps.
- `sources.md` — annotated source list and verification status.
- `evidence/` — scraped full text of the key papers and PDFs used.

## One-line verdict

Nothing in the script wrongly calls the claim false; "unverified" still stands. Fix the page count, parameter count, handle, and add the 23 Dec INTACT-Zero demo update.

# Anaram — roadmap to beta (draft 2026-12-15)

Durations are estimates that assume expert availability; the expert rounds are the main schedule risk.

## Sequence in one line
Harden (cheap, non-model fixes) → host for invited experts → expert round 1 (collect hard questions, verdicts, corrections, labels) → fine-tune v2 on that data → expert round 2 (blind A/B old vs new) → wider beta.

Why not "experts first, everything else later": two or three expert-hours are the scarcest resource; the red-team set found ~10 bugs in an afternoon that experts should not have to find.
Why not "fine-tune first": the training set that matters (real hard questions, corrected answers, refusals, labels) does not exist yet, and most failures found so far are routing, grounding, safety and retrieval problems that training does not fix.

## Phases
| # | Phase | Weeks | Exit gate |
|---|---|---|---|
| 0 | Harden | 1–2 | Red-team: unanswerable-not-refused ≤ 10%, false refusals ≤ 3%, 0 count contradictions, p95 latency ≤ 6 s with 5 concurrent users, personal-data/opinion rule in place, better embedder measured |
| 1 | Capture mechanism + hosting | 1–2 (overlaps 0) | An invited tester can log in over HTTPS, ask, judge, correct, add questions and label; everything exports to JSONL with version stamps |
| 2 | Expert round 1 | 2–3 | ≥ 200 hard questions, ≥ 500 verdicts, ≥ 150 corrected/gold answers, labels with double-coding (agreement reported) |
| 3 | Analyse + improve + fine-tune v2 | 2–3 | v2 beats v1 on held-out red-team + expert set; no loss on general Dari set |
| 4 | Expert round 2 (blind A/B) | 1–2 | Experts prefer v2 or no regression; go/no-go for beta |
| 5 | Beta (journalists, researchers, policy users) | ongoing | Retention, paid-pilot interest, cost per answer measured |

## Phase 0 — harden (no experts needed)
1. Personal-data and neutrality rules (addresses, whereabouts of named people, "who is right", propaganda requests).
2. Event grounding: the event named in a question must appear in retrieved text, otherwise say it is not in the archive.
3. Routing: ordinary sentences must not trigger analytics; Shamsi years; Latin-script place spellings; "most mentioned people" and "words that rose" tools reachable.
4. Embedder: the index is still MiniLM (384-d). Re-embed with multilingual-e5-large or bge-m3 and compare on the red-team gold set before deciding.
5. Speed: smaller rerank pool, no repeated identical retrieval, cache, skip the LLM wherever code can write the answer (counts already done).
6. Antigravity's audit items (quote speakers, event over-merging, December over-collection).
7. Freeze `corpus_version`, mark v1-trained articles, create held-out split (never trained on).

## Phase 1 — capture mechanism (what experts will use)
Per answer: verdict (accurate / partly / hallucinated / irrelevant source / wrong refusal / should have refused / unsafe), error type, severity, "attach the right article", optional corrected answer.
Question bank: "add a hard question" with expected answer and source.
Labeling queue: topic and framing (double-coded), entity/quote speaker checks, same-event/different-event pairs, important-events list for recall, preferred terminology.
Logged automatically: model/index/prompt versions, retrieved article IDs and scores, gate decisions, latency.
Owners: Claude — schema, labeling task generator, agreement and analysis; Codex — UI; Antigravity — endpoints, export, deployment.

## Phase 3 — fine-tune v2 (only on collected data)
Data: corrected answers; refusals ("not in these sources"); tool-call examples from real phrasing; faithfulness pairs from reviewed failures; cleaned dialect pairs (only corpus-confirmed markers).
Method: QLoRA SFT on Qwen3-4B-Instruct-2507, locally with MLX (36 GB is enough) or on Colab; DPO only if small and faithfulness-focused.
Gate: compare v1, v1-SFT-only, v2 on held-out red-team + expert set. If v2 does not win, keep v1 and invest in retrieval instead.

## Hosting strategy
| Stage | Where | Why |
|---|---|---|
| Phases 1–4 (≤ 25 invited users) | **Mac Studio** (not a MacBook) + Cloudflare Tunnel + Cloudflare Access (email allowlist) on a subdomain; app login on top | Fast (Metal GPU), no open ports, HTTPS, free, data stays under your control |
| Safety net | A small VPS only for a status/maintenance page and nightly backups of the review database | Site says "back soon" when the Mac is off; reviews are never lost |
| Beta/production | Decide after measuring concurrency and cost per answer: a rented GPU, a hosted Mac, or the Mac Studio if load is small | Do not pay for 24/7 capacity before demand is known |

The Hostinger KVM 2 plan in `deploy/` (2 vCPU, 8 GB, CPU-only) is not suitable for the expert phase: the model, 2.8 GB retrieval index and reranker would not leave room, and CPU generation would take tens of seconds per answer, which would make experts judge speed instead of quality.

Mac Studio hosting checklist: prevent sleep, UPS if possible, services started by launchd and auto-restarted, separate macOS user for the service, only the API exposed, rate limits and per-user quotas on, logs without personal data, offsite backup of review data, invited users only (the archive holds publisher text; keep full-text access gated until licences are agreed).

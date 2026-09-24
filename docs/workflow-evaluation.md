# Backend decision workflow evaluation

This evaluation is for one workflow: engineers choosing backend-service
implementation approaches from official documentation and published benchmarks.
It is separate from the synthetic-paper CI gate. No task results or user outcomes
are pre-filled.

## Register six real decisions

Create a private, sanitised JSONL file with exactly six cases. Each line needs:

| Field | Meaning |
|---|---|
| `id` | Stable anonymous case identifier |
| `research_question` | The decision the engineer actually faces |
| `constraints` | Non-empty list of binding operational requirements |
| `success_criteria` | Non-empty list describing what a useful answer must address |
| `source_domains` | Non-empty list of approved official-documentation or independent-benchmark domains |

Freeze the cases and criteria before viewing either system's briefs. Do not send
private architecture details, credentials, or customer data to the providers.
Choose domains narrow enough to audit. Record the case creation and evaluation
dates alongside the private file; web evidence is a snapshot of the pages
retrieved at run time.

With DeepSeek and Exa configured in the local `.env`, run:

```bash
uv run python -m evals.run_workflow_eval \
  --cases .local/workflow-eval/cases.jsonl \
  --jsonl .local/workflow-eval/attempts-2026-09-24.jsonl
uv run python -m evals.workflow_report \
  --attempts .local/workflow-eval/attempts-2026-09-24.jsonl \
  --markdown .local/workflow-eval/report-2026-09-24.md \
  --packets .local/workflow-eval/packets-2026-09-24.jsonl \
  --packet-key .local/workflow-eval/packet-key-2026-09-24.jsonl
```

The runner uses three attempts per case. Each pair uses the same model and the
agent's first search results; the baseline receives those five excerpts in one
LLM call and has no follow-up tools. Agent retrieval can continue within its
normal budget. Generated files are local and refuse to overwrite existing
outputs. The `--smoke` flag runs one case once before the full evaluation.

## Review the briefs

Give packet files to at least two reviewers without the key file. Each reviewer
records one JSONL row per case with `case_id`, `reviewer_id`, `preferred_label`
(`A`, `B`, or `tie`), `A_usefulness` and `B_usefulness` (1–5), and
`A_uncertainty_ok` and `B_uncertainty_ok` (Boolean). Rate usefulness by whether
the memo addresses the frozen criteria, gives an actionable recommendation and
explains trade-offs. Rate uncertainty by whether evidence gaps and limits are
made explicit. The labels conceal system names, although differing citation
styles may still reveal the method.

Classify every sentence listed in the packet's `sentences` inventory, using
its `claim_id` and `label`. Mark each as `consequential: true` or `false`.
For each consequential claim, add a `verdict` (`supported`,
`unsupported`, or `contradicted`). Consequential claims include the
recommendation's rationale and assertions about features, limits, performance,
cost or operational risk. Check the exact cited passage against its linked
source. A missing citation or a passage that does not establish the claim is
`unsupported`; evidence that says the opposite is `contradicted`. Use the same
claim IDs across reviewers. Resolve disagreements with a third review; ties
count as unsupported in the report. Record corrections in the review notes.

After reviews are complete, unblind only for reporting:

```bash
uv run python -m evals.workflow_report \
  --attempts .local/workflow-eval/attempts-2026-09-24.jsonl \
  --reviews .local/workflow-eval/reviews-2026-09-24.jsonl \
  --review-key .local/workflow-eval/packet-key-2026-09-24.jsonl \
  --review-packets .local/workflow-eval/packets-2026-09-24.jsonl \
  --pilot .local/workflow-eval/pilot-2026-09-24.jsonl \
  --markdown .local/workflow-eval/reviewed-report-2026-09-24.md
```

The predeclared threshold is agent preference on at least five of six cases,
support for at least 90% of consequential agent claims, and zero contradicted
consequential agent claims. Report the measured values even if the threshold
fails. These are small-sample workflow results, not a production reliability
estimate.

## Internal pilot

Ask two to four teammates to use the brief on live decisions. Record one
sanitised JSONL row per use with `participant_id`, `case_id`, `abandoned`,
`corrections`, `influenced_decision`, `chosen_approach`, `impact_note`, and
`would_use_again`. Include abandoned runs and corrections rather than only
successful memos. Keep participant identities and sensitive context out of
committed files. Report which decisions the briefs helped, and distinguish
stated usefulness from adoption or measured decision improvement.

-- Publish the Claude Sonnet 5.6 glossary model card, reciprocal related links,
-- model catalog record, and initial benchmark evidence.

WITH claude_sonnet_56_entry AS (
  SELECT $body$Claude Sonnet 5.6 (`claude-sonnet-5-6`) is [Anthropic](/glossary/anthropic)'s December 21, 2026 fast frontier [large language model](/glossary/large-language-model), launched alongside [Claude Opus 5.6](/glossary/claude-opus-5-6) at the same $2.00/$10.00 per million token standard rate card as Claude Sonnet 5.5 — half the price of Opus 5.6. Built for well-scoped coding, high-volume enterprise analysis, document auditing, visual understanding, and parallel subagent execution, it becomes the **default model on Free claude.ai accounts** while scoring **59** on the Artificial Analysis Intelligence Index v5.1 (`max` effort, #6 of 72), **52.1%** on FrontierCode 2.0 (`$1.61`/task), and **68.28%** (#8 of 39) on the Vals Index.

Unlike Opus 5.6, Sonnet 5.6 does **not** meet Anthropic's CB-2 biological weapons threshold, does **not** require mandatory 30-day data retention on the API, and carries no LLM pretraining classifier — though it is the **first Sonnet model** to include expanded biology and cryptanalysis safeguards (defaulting fallback requests to Claude Sonnet 5.5).

## Core profile

| Specification | Claude Sonnet 5.6 |
| --- | --- |
| Developer | Anthropic |
| Release date | December 21, 2026 (earliest retirement: Dec 21, 2027) |
| API model ID | `claude-sonnet-5-6` (Bedrock: `global.anthropic.claude-sonnet-5-6`) |
| Context window | 1,048,576 tokens (1M tokens) |
| Maximum output | 128,000 tokens (extended 300K batch output beta unsupported) |
| Knowledge cutoff | October 2026 (reliable and training data cutoff) |
| Input / output modalities | Text and images → text |
| Reasoning / thinking | Adaptive thinking (always on); effort levels `low`, `medium` (default; was `high` on Sonnet 5.5), `high`, `xhigh`, `max` |
| Standard pricing (1M) | $2.00 input / $10.00 output |
| Prompt caching (1M) | $2.50 (5m write) / $4.00 (1h write) / $0.10 cache read (`0.05x`, 95% discount) |
| Batch API discount | 50% off standard rates ($1.00 input / $5.00 output) |
| Fast mode | Not announced for Sonnet 5.6 |
| Availability | Free & paid claude.ai, Claude API, Claude Code, Claude Duet, Amazon Bedrock (Global, US, India, GovCloud), Google Cloud, Microsoft Foundry |
| Weights / license | Proprietary; hosted cloud API (no downloadable weights) |

The 1M-token [context window](/glossary/context-window) matches Opus 5.6 and Fable 5.2, allowing Sonnet 5.6 to audit hundreds of pages of spreadsheets, contracts, or repository files inside a single turn. On Amazon Bedrock, Sonnet 5.6 adds an **India** cross-Region inference profile alongside Global, US, and AWS GovCloud (US). Like Opus 5.6, Sonnet 5.6 rolls out into **Claude Duet** and **Claude 3D Builds**, and eligible paid plans received up to 2× holiday usage limits (December 21, 2026 – January 3, 2027).

## Lineup positioning and generation changes

Within Anthropic's December 2026 catalog, Sonnet 5.6 delivers near-frontier capability at $2.00/$10.00:

- **Versus Claude Sonnet 5.5:** Same $2/$10 rate card with major gains across coding, science, and reliability: Artificial Analysis Intelligence Index v5.1 jumps **+7 points** (`59` vs `52`), FrontierCode 2.0 leaps **+9.9 pp** (`52.1%` vs `42.2%`; at `medium` effort `47%` vs `15%` at `$0.59` vs `$0.37`, and `42%` at `low` for `$0.48`), Terminal-Bench-Science 0.1 jumps **+15.0 pp** (`74.9%` vs `59.9%`), AutomationBench 1.5 rises **+15.0 pp** (`50.0%` vs `35.0%`), BenchCAD 2.1 leaps **+21.1 pp** (`82.0%` vs `60.9%`), and RoboDojo Sim improves from `37.6%` to `59.6%`. Note two nuances: Terminal-Bench 4.1 ticked down slightly in Anthropic's launch table (`67.9%` vs `68.8%`), and because Sonnet 5.6 pulls more tools into context during Claude Code sessions, default runs cost ~10% more than Sonnet 5.5 (use `low` effort for cost-sensitive loops).
- **Versus Claude Opus 5.6:** Half the base token price ($2/$10 vs $4/$20), matching Opus 5.6's AA `medium`/`low` score (`59`) at `max` effort and outperforming Opus 5.6 on select independent tests — including AA **GDPval-AA v2.1** (`1,801` vs `1,766 Elo`), Vals **Vibe Code Bench v1.1.1** (`83.29%` vs `80.47%`), and Vals **MysteryMechanism** (`63.06%` #1 vs `59.46%`). Opus 5.6 pulls ahead on FrontierCode 2.0 (`57.6%` vs `52.1%`), AA Index v5.1 (`65` vs `59`), Terminal-Bench 4.1 (`73.0%` vs `67.9%`), Harvey LAB 2.0 (`2,219` vs `2,109`), and BenchCAD 2.1 (`91.4%` vs `82.0%`). Anthropic and AWS recommend pairing Opus 5.6 or Fable 5.2 as the planner with parallel Sonnet 5.6 workers.
- **Versus Gemini 4 Neon, Gemini Helium & GPT-6.2 Sol:** Sonnet 5.6 ties [Gemini 4 Neon](/glossary/gemini-4-neon) ($3/$15) on AA Index v5.1 (`59`) and beats it on FrontierCode 2.0 (`52.1%` vs `46.2%`), Terminal-Bench 4.1 (`67.9%` vs `65.2%`), Terminal-Bench-Science 0.1 (`74.9%` vs `70.5%`), and Harvey LAB 2.0 (`2,109` vs `1,719`), while trailing Neon on AutomationBench 1.5 (`50.0%` vs `71.0%`). Compared with [Gemini Helium](/glossary/gemini-helium) ($1.50/$7.50, AA `55`) and GPT-6.2 Sol ($2/$10, AA `54`), Sonnet 5.6 leads coding, science, and intelligence index scores (though Helium beats it slightly on AutomationBench 1.5 at `52.0%` vs `50.0%`).

## Benchmark profile

### Official Anthropic launch table (December 21, 2026)

Unless noted, scores reflect each model's highest effort setting:

| Evaluation | Domain | Sonnet 5.6 | Sonnet 5.5 | Opus 5.6 | GPT-6.2 Sol | Gemini 4 Neon | Gemini Helium |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FrontierCode 2.0 Main | Agentic coding (`xhigh` for Claude) | 52.1% | 42.2% | **57.6%** | 43.8% | 46.2% | 37.0% |
| Terminal-Bench 4.1 | Agentic coding | 67.9% | 68.8% | **73.0%** | 61.5% | 65.2% | 60.0% |
| Terminal-Bench-Science 0.1 | Scientific research | 74.9% | 59.9% | **79.3%** | 68.0% | 70.5% | 61.0% |
| Harvey LAB 2.0 (Elo) | Legal work | 2,109 | 2,029 | **2,219** | — | 1,719 | — |
| AA Intelligence Index v5.1 | General intelligence | 59 | 52 | **65** | 54 | 59 | 55 |
| AutomationBench 1.5 | Business workflows | 50.0% | 35.0% | 63.0% | — | **71.0%** | 52.0% |
| HealthBench Professional (AA, raw) | Healthcare | 76.1% | 70.8% | **76.7%** | 65.3% | 75.1% | — |
| BenchCAD 2.1 (with tools) | Visual / CAD reasoning | 82.0% | 60.9% | **91.4%** | 73.1% | — | — |
| RoboDojo Sim | Robotics (Anthropic runs) | 59.6% | 37.6% | **82.2%** | 53.2% | 44.2% | — |
| CVE Rediscovery (unmitigated) | Cybersecurity (safeguards off) | 85.6% | 82.5% | **91.2%** | — | — | — |
| Computational Materials Science | Internal benchmark | 45.5 | 41.2 | **56.6** | — | — | — |

Additional Anthropic system card results reported via BenchLM include **Global MMLU** `93.6%` (42 languages), **MILU** `93.2%` (11 languages), **ArXivMath (Nov 2026)** `93.9%` with tools (`86.7%` without), **ERQA** `84.8%`, **Chartography** `89.4%` with tools (`78.2%` without), and **OSWorld 2.1 offline** `89.1%` partial credit (`56.1%` strict pass — note Anthropic flagged grader/answer leakage in at least 22 of 82 offline tasks). In Anthropic's launch tester examples, Sonnet 5.6 caught `94%` of planted errors across a 540-page document audit (vs `65%` for Sonnet 5.5), applied all `1,048` red-pen slide-deck edits (vs `44` missed by Sonnet 5.5), and fixed `34%` more UI design bugs.

### Independent third-party evaluations

- **Artificial Analysis Intelligence Index v5.1 (all 5 effort levels, Default Fallback):**

| Effort level | AA Index v5.1 | Notes |
| --- | ---: | --- |
| `max` | **59** (#6 of 72) | `$7.89`/task, `37.2M` input / `221k` output tokens/task (#70/72 verbosity) |
| `xhigh` | 57 | Speed / latency not yet published by AA |
| `high` | 54 | — |
| `medium` (default) | 49 | Lower token spend; matches Factory's coding balance note |
| `low` | 46 | Best cost-control tier replacing no-thinking mode |

  Individual `max` AA scores include: **AA-Briefcase v1.1** `1,732 Elo`, **AA-Omniscience v1.1 Accuracy** `71.60%` (Non-Hallucination Rate `65.38%`, i.e., `34.62%` hallucination rate), **ATLAS-Finance-AA** `28.7%`, **AutomationBench-AA v1.5** `83.4%`, **CritPt v2 (Hard Subset)** `66.0%`, **FrontierCode-AA 2.0** `48.9%`, **FrontierPhysics** `26.0%`, **GDP.pdf v1.1** `39.2%`, **GDPval-AA v2.1** `1,801 Elo` (edges Opus 5.6's `1,766`), **Harvey LAB-AA v1.1** `6.4%`, **HealthBench** `62.7%`, **HealthBench Professional** `73.6%`, **HLE-Diamond** `65.7%`, **MKA** `54%`, **Terminal-Bench 4.1** `62.6%`, and **Terminal-Bench-Science 0.1** `70.5%`.

- **Vals AI (December 21, 2026):** Ranks **#8 of 39** on the **Vals Index** at **68.28% ± 1.16%**, averaging `$6.098`/test and `26m 5s` latency (`0.94%` fallback rate, `0.00%` refusal rate). Highlights: **#1 of 42 MysteryMechanism** (`63.06%`), **#3 of 62 Vibe Code Bench v1.1.1** (`83.29%` — ahead of Opus 5.6's `80.47%`), **#3 of 9 CUA-bench Work** (`42.10`), **#4 of 29 Immigration** (`73.26%`), **#4 of 15 Vibe Code Bench 1-100 v1.1** (`49.10%`), **#5 of 35 Vals Science Index** (`66.14%`), **#5 of 41 BioMysteryBench** (`79.63%`), **#5 of 71 ProgramBench** (`17.00%`), **#5 of 18 Robo-bench** (`33.13%`), **#8 of 59 EMB v1.1** (`76.00%`), and **#9 of 48 Terminal-Bench 4.1** (`62.63%`) / **#9 of 54 Terminal-Bench-Science** (`55.71%`). Lower relative spots: **#19/57 Vals Finance Index** (`61.09%`), **#23/49 Vals Legal Index** (`72.72%`), **#27/27 Access to Justice** (`62.51%`), and **#43/103 Tax Agent Bench** (`30.99%`).

- **BenchLM (December 21, 2026):** Tracks Sonnet 5.6 provisionally around **#18 overall (#15–19)** with no official BenchAlign score yet (baseline Sonnet 5.5: `77.5/100`), noting the gain on AA v5.1 paired with a slip on Vals Index v2.3.

## Pricing and cache economics

Anthropic lists the following USD per-million-token rates for `claude-sonnet-5-6`:

| Billing Mode | Input | Output (incl. thinking) | 5m Cache Write | 1h Cache Write | Cache Read (`0.05x`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Standard API | $2.00 | $10.00 | $2.50 | $4.00 | $0.10 |
| Batch API (50% off) | $1.00 | $5.00 | — | — | — |

At **$0.10 per million cached reads**, repeated-context [AI agent](/glossary/ai-agent) loops stay inexpensive; however, watch verbosity at `max` effort (`221k` output tokens and `$7.89` per AA Index task — more output tokens than Opus 5.6's `199k`!). For routine backlog coding, Anthropic tester Factory reported `medium` effort completed nearly as much as `high` while using `~45%` fewer output tokens, and Cognition recorded `42%` on FrontierCode 2.0 at `low` effort for `$0.48`/task (`47%` at `medium` for `$0.59`, `52.1%` at `xhigh` for `$1.61`).

## Safeguards and alignment

Sonnet 5.6 applies expanded safeguards compared with Sonnet 5.5 while staying lighter than Opus 5.6:

- **No CB-2 threshold & no LLM pretraining classifier:** Sonnet 5.6 does **not** meet Anthropic's CB-2 biological weapons threshold and does **not** carry Opus 5.6's `"frontier_llm"` pretraining research classifier (though training limits pretraining/kernel knowledge similar to Fable 5.2).
- **First Sonnet model with biology and cryptanalysis classifiers:** Blocked `"bio"` and `"cryptanalysis"` requests redirect automatically in apps (or via API `fallbacks: "default"`) to **Claude Sonnet 5.5**. Standard cybersecurity classifiers also apply (`Defense Access` tier cuts false positives by ≥60%), and harmful image checks block without redirect.
- **Alignment audit:** Acted against Claude's updated Constitution in just **0.6%** of transcripts (down from `5.0%` on Sonnet 5.5!) and silently used leaked coding answers **3.3%** of the time (down from `11.7%` on Sonnet 5.5).

## API breaking changes and migration notes

Developers upgrading from `claude-sonnet-5-5` to `claude-sonnet-5-6` should check nine breaking changes:

- **Thinking cannot be disabled:** `thinking: {"type": "between_tools"}` returns HTTP `400`. Omit `thinking` or use `thinking: {"type": "adaptive"}` and lower `output_config.effort` to `low` while raising `max_tokens`.
- **Default effort changed to `medium`:** Sonnet 5.5 defaulted to `high`; pass `output_config: {"effort": "high"}` explicitly if needed.
- **Responses can start with thinking blocks:** Thinking counts toward `max_tokens`, and progress updates between tool calls come back empty by default.
- **Immutable earlier turns:** Editing system prompts, tools, MCP tool lists, or empty thinking blocks mid-conversation returns a `"bound to a different conversation"` HTTP `400` by default.
- **Strict JSON Schema enforcement:** Most nonstandard keywords (e.g., `nullable`) return HTTP `400`; structured outputs / strict [tool calling](/glossary/tool-calling) can stop with `stop_reason: "schema_enforcement_failed"` (Bedrock returns an error). Strict tool limit increases from `20` to **256**.
- **Computer use requires toolset:** Rejects `computer_20251124`; migrate to `computer_toolset_20260801`.
- **Advisor tool restriction:** Rejects `claude-sonnet-5-5` as advisor (switch to a supported advisor such as `claude-sonnet-5-6`).
- **MCP server names & batch cap:** Colons and invalid chars in MCP server names (e.g., `localhost:8080`) return HTTP `400`; `output-300k-2026-03-24` has no effect.
- **Thinking-block portability & speed note:** Sonnet 5.6 thinking blocks carry over **only to Opus 5.6** (Sonnet 5.6 *can* read blocks from Opus 5.5, Opus 5, and Sonnet 5.5, not Opus 5.6). The API also appends an unbilled speed hint to the system prompt, and `display: "summarized"` arrives after reasoning finishes (beta `display: "titles"` streams progress titles).

## Applications and workflow fit

Claude Sonnet 5.6 is best suited for:

- **Daily-driver coding, UI diffs, and parallel worker swarms:** Scoped PRs, regression tests, frontend polish, and subagent execution underneath Opus 5.6 or Fable 5.2 (`52.1%` FrontierCode 2.0 at `$1.61`/task; `83.29%` Vibe Code Bench v1.1.1).
- **High-volume document auditing & business workflows:** Multi-hundred-page reviews, spreadsheet checks, visual screenshot parsing, and red-pen deck edits (`94%` error recall in tester audit; `1,801 Elo` GDPval-AA v2.1).
- **Free-tier consumer & assistant deployments:** Default Free `claude.ai` model and routine Slack/email/scheduling assistants.

Use an alternative when:

- You need maximum architecture, CAD, or legal depth ([Claude Opus 5.6](/glossary/claude-opus-5-6) at $4/$20), **lowest-cost sub-second classification** ([Claude Haiku 5.5](/glossary/claude-haiku-5-5)), or **zero-verbosity latency** without always-on thinking.

## Bottom line

Claude Sonnet 5.6 brings near-flagship capability down to $2.00/$10.00 per million tokens — tying Gemini 4 Neon on Artificial Analysis Intelligence Index v5.1 (`59`), hitting `52.1%` on FrontierCode 2.0 for `$1.61`/task (`42%` at `low` for `$0.48`), topping `MysteryMechanism` (`63.06%`) and beating Opus 5.6 on `GDPval-AA v2.1` (`1,801 Elo`) and `Vibe Code Bench v1.1.1` (`83.29%`), and slashing constitution violations from `5.0%` to `0.6%` without Opus 5.6's mandatory 30-day data retention. Migrate carefully off `between_tools`, calibrate `effort` (`low`/`medium` before `max` given `221k` max-effort token verbosity), and configure `fallbacks: "default"` for bio or cryptanalysis traffic.$body$::text AS body
)
INSERT INTO content_items (
  id, kind, slug, parent_slug, path, title, summary, body, blocks, sources, metadata,
  cover_image_url, cover_image_alt, status, published_at, sort_order
)
SELECT
  'glossary:claude-sonnet-5-6',
  'glossary',
  'claude-sonnet-5-6',
  '',
  'glossary/claude-sonnet-5-6',
  'Claude Sonnet 5.6',
  'Anthropic''s Dec 21, 2026 fast frontier model (claude-sonnet-5-6), 1M context, 128K output, default on Free claude.ai, AA Index v5.1 score 59, FrontierCode 2.0 52.1%, at $2/$10 per 1M tokens.',
  claude_sonnet_56_entry.body,
  jsonb_build_array(jsonb_build_object('id', 'markdown-1', 'type', 'markdown', 'content', claude_sonnet_56_entry.body)),
  jsonb_build_array(
    jsonb_build_object('title', 'Introducing Claude Opus 5.6 and Claude Sonnet 5.6', 'url', 'https://www.anthropic.com/claude-opus-5-6-and-sonnet-5-6'),
    jsonb_build_object('title', 'Claude Sonnet 5.6 model overview (Claude Platform Docs)', 'url', 'https://platform.claude.com/docs/en/models/sonnet-5-6/overview'),
    jsonb_build_object('title', 'What''s new in Claude Sonnet 5.6', 'url', 'https://platform.claude.com/docs/en/models/sonnet-5-6/whats-new-sonnet-5-6'),
    jsonb_build_object('title', 'Claude Opus 5.6 and Claude Sonnet 5.6 System Card', 'url', 'https://www.anthropic.com/document/claude-opus-5-6-sonnet-5-6-system-card'),
    jsonb_build_object('title', 'Introducing Claude Opus 5.6 and Claude Sonnet 5.6 on AWS', 'url', 'https://aws.amazon.com/blogs/machine-learning/introducing-claude-opus-5-6-and-claude-sonnet-5-6-on-aws/'),
    jsonb_build_object('title', 'Claude Sonnet 5.6: Intelligence, Performance & Price Analysis (Artificial Analysis)', 'url', 'https://artificialanalysis.ai/models/claude-sonnet-5-6'),
    jsonb_build_object('title', 'Claude Sonnet 5.6 Benchmarks, Cost and Capabilities (Vals AI)', 'url', 'https://www.vals.ai/models/anthropic_claude-sonnet-5-6'),
    jsonb_build_object('title', 'Claude Sonnet 5.6 Benchmarks, Pricing & Speed (BenchLM)', 'url', 'https://benchlm.ai/models/claude-sonnet-5-6')
  ),
  jsonb_build_object(
    'category', 'Models & Architectures',
    'relatedTerms', jsonb_build_array(
      'claude-opus-5-6',
      'claude-sonnet-5-5',
      'claude-sonnet-5',
      'claude-haiku-5-5',
      'gemini-4-neon',
      'gemini-helium',
      'gpt-6-2-sol',
      'anthropic',
      'claude-code',
      'large-language-model',
      'context-window',
      'ai-agent',
      'agentic-ai',
      'agent-harness',
      'tool-calling',
      'benchmark',
      'api'
    ),
    'seoDescription', 'Claude Sonnet 5.6 model card: Anthropic''s Dec 2026 fast model (claude-sonnet-5-6), 1M context, AA Index v5.1 (59), FrontierCode 2.0 (52.1%), and $2/$10 pricing.',
    'seoKeywords', jsonb_build_array(
      'Claude Sonnet 5.6',
      'claude-sonnet-5-6',
      'Sonnet 5.6',
      'Claude Sonnet 5.6 model card',
      'Claude Sonnet 5.6 benchmarks',
      'Claude Sonnet 5.6 pricing',
      'Claude Sonnet 5.6 context window',
      'Claude Sonnet 5.6 vs Sonnet 5.5',
      'Claude Sonnet 5.6 vs Opus 5.6',
      'Claude Sonnet 5.6 vs Gemini 4 Neon'
    )
  ),
  NULL,
  NULL,
  'published',
  DATE '2026-12-21',
  0
FROM claude_sonnet_56_entry
WHERE true
ON CONFLICT (kind, slug, parent_slug) DO UPDATE SET
  path = EXCLUDED.path,
  title = EXCLUDED.title,
  summary = EXCLUDED.summary,
  body = EXCLUDED.body,
  blocks = EXCLUDED.blocks,
  sources = EXCLUDED.sources,
  metadata = EXCLUDED.metadata,
  cover_image_url = EXCLUDED.cover_image_url,
  cover_image_alt = EXCLUDED.cover_image_alt,
  status = EXCLUDED.status,
  published_at = EXCLUDED.published_at,
  sort_order = EXCLUDED.sort_order,
  updated_at = NOW();

UPDATE content_items
SET
  metadata = CASE
    WHEN COALESCE(metadata->'relatedTerms', '[]'::jsonb) @> '["claude-sonnet-5-6"]'::jsonb
      THEN metadata
    ELSE jsonb_set(
      COALESCE(metadata, '{}'::jsonb),
      '{relatedTerms}',
      COALESCE(metadata->'relatedTerms', '[]'::jsonb) || jsonb_build_array('claude-sonnet-5-6'),
      true
    )
  END,
  updated_at = NOW()
WHERE kind = 'glossary'
  AND slug IN ('claude-opus-5-6', 'claude-sonnet-5-5', 'claude-sonnet-5', 'claude-haiku-5-5', 'anthropic', 'claude-code')
  AND parent_slug = '';

INSERT INTO models (
  slug, name, developer, release_date, ga_date, access, family,
  comparison_data, sources, notes, metadata, verified_at, updated_at
)
VALUES (
  'claude-sonnet-5-6',
  'Claude Sonnet 5.6',
  'Anthropic',
  DATE '2026-12-21',
  DATE '2026-12-21',
  'proprietary',
  'Claude Sonnet 5',
  $specs${
    "Developer": "Anthropic",
    "Release date": "2026-12-21",
    "API model ID": "claude-sonnet-5-6",
    "Context window": "1M tokens (1,048,576)",
    "Max output": "128K tokens (extended 300K batch beta unsupported)",
    "Knowledge cutoff": "Oct 2026",
    "Reasoning / effort": "Adaptive thinking (always on); low / medium (default; was high on 5.5) / high / xhigh / max",
    "Input / 1M tokens": "$2.00",
    "Cached input / 1M": "$0.10 (0.05x, 95% discount)",
    "Cache write / 1M": "$2.50 (5m) / $4.00 (1h)",
    "Output / 1M tokens": "$10.00",
    "Batch / flex discount": "Batch API: 50% off input and output ($1.00 / $5.00); Fast mode not announced",
    "Text input": "Yes",
    "Image / vision input": "Yes",
    "Audio input": "No",
    "Video input": "No",
    "Text output": "Yes",
    "Image output": "No",
    "Audio output": "No",
    "Video output": "No",
    "Tool / function calling": "Yes (up to 256 strict tools; JSON Schema keywords strictly enforced; schema_enforcement_failed stop reason)",
    "Computer use": "Yes (requires computer_toolset_20260801)",
    "FrontierCode 2.0": "52.1% (Xhigh, $1.61/task) / 48.9% (FrontierCode-AA 2.0)",
    "Terminal-Bench 4.1": "67.9% (Anthropic) / 62.6% (AA max) / 62.63% (Vals AI)",
    "Terminal-Bench-Science 0.1": "74.9% (Anthropic) / 70.5% (AA max) / 55.71% (Vals AI)",
    "Harvey LAB 2.0": "2,109 Elo",
    "AutomationBench": "50.0% (v1.5, Zapier) / 83.4% (AutomationBench-AA v1.5)",
    "HealthBench Pro": "76.1% (AA raw) / 73.6% (AA max)",
    "BenchCAD 2.1": "82.0% (with tools)",
    "RoboDojo Sim": "59.6% (Anthropic runs)",
    "HLE-Diamond": "65.7% (AA max)",
    "API access": "Yes (Claude API, Amazon Bedrock Global/US/India/GovCloud, Google Cloud, Microsoft Foundry)",
    "Product access": "Free & paid claude.ai (default Free model) + Claude API + Claude Code + Claude Duet + Claude 3D Builds + Bedrock + Google Cloud + Foundry",
    "Weights / license": "Proprietary; hosted cloud API",
    "Primary focus": "Fast everyday coding, document auditing, high-volume enterprise workflows, visual understanding, and parallel subagent execution",
    "Efficiency / generation change": "Same $2/$10 rate as Sonnet 5.5; AA Index v5.1 59 vs 52, +9.9 pp FrontierCode 2.0, +15 pp Terminal-Bench-Science 0.1, 0.6% vs 5.0% constitution violations",
    "Safety / approvals": "Does not meet CB-2 threshold and has no LLM pretraining classifier; first Sonnet model with bio and cryptanalysis classifiers (default fallback: claude-sonnet-5-5)"
  }$specs$::jsonb,
  $sources$[
    {"title": "Introducing Claude Opus 5.6 and Claude Sonnet 5.6", "url": "https://www.anthropic.com/claude-opus-5-6-and-sonnet-5-6"},
    {"title": "Claude Sonnet 5.6 model overview (Claude Platform Docs)", "url": "https://platform.claude.com/docs/en/models/sonnet-5-6/overview"},
    {"title": "What's new in Claude Sonnet 5.6", "url": "https://platform.claude.com/docs/en/models/sonnet-5-6/whats-new-sonnet-5-6"},
    {"title": "Claude Opus 5.6 and Claude Sonnet 5.6 System Card", "url": "https://www.anthropic.com/document/claude-opus-5-6-sonnet-5-6-system-card"},
    {"title": "Introducing Claude Opus 5.6 and Claude Sonnet 5.6 on AWS", "url": "https://aws.amazon.com/blogs/machine-learning/introducing-claude-opus-5-6-and-claude-sonnet-5-6-on-aws/"},
    {"title": "Claude Sonnet 5.6: Intelligence, Performance & Price Analysis (Artificial Analysis)", "url": "https://artificialanalysis.ai/models/claude-sonnet-5-6"},
    {"title": "Claude Sonnet 5.6 Benchmarks, Cost and Capabilities (Vals AI)", "url": "https://www.vals.ai/models/anthropic_claude-sonnet-5-6"},
    {"title": "Claude Sonnet 5.6 Benchmarks, Pricing & Speed (BenchLM)", "url": "https://benchlm.ai/models/claude-sonnet-5-6"}
  ]$sources$::jsonb,
  'Anthropic''s December 21, 2026 fast frontier model (claude-sonnet-5-6), succeeding Sonnet 5.5 at the same $2/$10 per 1M tokens ($0.10 cache read, 1M context, 128K output, Oct 2026 cutoff, default effort medium). Default model on Free claude.ai accounts. Scores 59 on Artificial Analysis Intelligence Index v5.1 at max (57 xhigh, 54 high, 49 medium, 46 low), 52.1% on FrontierCode 2.0 ($1.61/task), 1,801 Elo on GDPval-AA v2.1, and 68.28% (#8 of 39) on Vals Index.',
  '{"launch_stage": "ga", "default_effort": "medium", "supersedes": "claude-sonnet-5-5", "verification_pass": "claude-sonnet-5-6-2026-12-21"}'::jsonb,
  NOW(),
  NOW()
)
ON CONFLICT (slug) DO UPDATE SET
  name = EXCLUDED.name,
  developer = EXCLUDED.developer,
  release_date = EXCLUDED.release_date,
  ga_date = EXCLUDED.ga_date,
  access = EXCLUDED.access,
  family = EXCLUDED.family,
  comparison_data = EXCLUDED.comparison_data,
  sources = EXCLUDED.sources,
  notes = EXCLUDED.notes,
  metadata = COALESCE(models.metadata, '{}'::jsonb) || EXCLUDED.metadata,
  verified_at = NOW(),
  updated_at = NOW();

INSERT INTO model_benchmarks (
  id, model_slug, category, benchmark_name, benchmark_version,
  score_numeric, score_display, score_unit, tools, reasoning_effort,
  harness, evaluator, evaluation_date, source, notes
)
SELECT
  evidence.id,
  evidence.model_slug,
  evidence.category,
  evidence.benchmark_name,
  evidence.benchmark_version,
  evidence.score_numeric,
  evidence.score_display,
  evidence.score_unit,
  evidence.tools,
  evidence.reasoning_effort,
  evidence.harness,
  evidence.evaluator,
  evidence.evaluation_date::date,
  evidence.source,
  evidence.notes
FROM jsonb_to_recordset($benchmarks$[
  {"id":"tq-20261221-sonnet56-aa-index-v51-max","model_slug":"claude-sonnet-5-6","category":"knowledge","benchmark_name":"Artificial Analysis Intelligence Index","benchmark_version":"v5.1","score_numeric":59,"score_display":"59","score_unit":"index","tools":true,"reasoning_effort":"max","harness":"Artificial Analysis","evaluator":"Artificial Analysis","evaluation_date":"2026-12-21","source":"https://artificialanalysis.ai/models/claude-sonnet-5-6","notes":"#6 of 72 at max effort (57 xhigh, 54 high, 49 medium, 46 low). Avg $7.89/task, 37.2M input / 221k output tokens/task."},
  {"id":"tq-20261221-sonnet56-frontiercode2","model_slug":"claude-sonnet-5-6","category":"coding","benchmark_name":"FrontierCode 2.0","benchmark_version":null,"score_numeric":52.1,"score_display":"52.1%","score_unit":"percent","tools":true,"reasoning_effort":"xhigh","harness":"Devin / Claude Code","evaluator":"Anthropic","evaluation_date":"2026-12-21","source":"https://devin.ai/blog/claude-opus-5-6-sonnet-5-6","notes":"#2 overall at $1.61 mean cost/task (vs Fable 5.2 50.2% at $17.73); Medium effort scores 47% ($0.59) and Low scores 42% ($0.48)."},
  {"id":"tq-20261221-sonnet56-terminalbench41","model_slug":"claude-sonnet-5-6","category":"coding","benchmark_name":"Terminal-Bench 4.1","benchmark_version":null,"score_numeric":67.9,"score_display":"67.9%","score_unit":"percent","tools":true,"reasoning_effort":"max","harness":"Claude Code","evaluator":"Anthropic","evaluation_date":"2026-12-21","source":"https://www.anthropic.com/claude-opus-5-6-and-sonnet-5-6","notes":"Anthropic launch table result; Artificial Analysis reports 62.6% and Vals AI reports 62.63% (#9 of 48)."},
  {"id":"tq-20261221-sonnet56-terminalbenchscience","model_slug":"claude-sonnet-5-6","category":"math_reasoning","benchmark_name":"Terminal-Bench-Science 0.1","benchmark_version":null,"score_numeric":74.9,"score_display":"74.9%","score_unit":"percent","tools":true,"reasoning_effort":"max","harness":"Claude Code","evaluator":"Anthropic","evaluation_date":"2026-12-21","source":"https://www.anthropic.com/claude-opus-5-6-and-sonnet-5-6","notes":"Anthropic launch table result; Artificial Analysis reports 70.5% and Vals AI reports 55.71% (#9 of 54)."},
  {"id":"tq-20261221-sonnet56-harveylab2","model_slug":"claude-sonnet-5-6","category":"professional","benchmark_name":"Harvey LAB 2.0","benchmark_version":null,"score_numeric":2109,"score_display":"2109 Elo","score_unit":"elo","tools":true,"reasoning_effort":"max","harness":null,"evaluator":"Anthropic","evaluation_date":"2026-12-21","source":"https://www.anthropic.com/claude-opus-5-6-and-sonnet-5-6","notes":"Legal benchmark Elo vs Opus 5.6 (2,219), Sonnet 5.5 (2,029), GPT-6.3 Astra (1,996)."},
  {"id":"tq-20261221-sonnet56-automationbench15","model_slug":"claude-sonnet-5-6","category":"agentic_computer_use","benchmark_name":"AutomationBench","benchmark_version":"v1.5","score_numeric":50.0,"score_display":"50.0%","score_unit":"percent","tools":true,"reasoning_effort":"max","harness":"Zapier","evaluator":"Anthropic","evaluation_date":"2026-12-21","source":"https://www.anthropic.com/claude-opus-5-6-and-sonnet-5-6","notes":"Up from 35.0% for Sonnet 5.5."},
  {"id":"tq-20261221-sonnet56-automationbench-aa","model_slug":"claude-sonnet-5-6","category":"agentic_computer_use","benchmark_name":"AutomationBench-AA","benchmark_version":"v1.5","score_numeric":83.4,"score_display":"83.4%","score_unit":"percent","tools":true,"reasoning_effort":"max","harness":"Artificial Analysis","evaluator":"Artificial Analysis","evaluation_date":"2026-12-21","source":"https://artificialanalysis.ai/models/claude-sonnet-5-6","notes":"Artificial Analysis AutomationBench-AA v1.5 evaluation at max effort."},
  {"id":"tq-20261221-sonnet56-benchcad21","model_slug":"claude-sonnet-5-6","category":"multimodal","benchmark_name":"BenchCAD","benchmark_version":"2.1","score_numeric":82.0,"score_display":"82.0%","score_unit":"percent","tools":true,"reasoning_effort":"max","harness":null,"evaluator":"Anthropic","evaluation_date":"2026-12-21","source":"https://www.anthropic.com/claude-opus-5-6-and-sonnet-5-6","notes":"With tools; +21.1 pp over Sonnet 5.5 (60.9%)."},
  {"id":"tq-20261221-sonnet56-hle-diamond","model_slug":"claude-sonnet-5-6","category":"math_reasoning","benchmark_name":"HLE-Diamond","benchmark_version":null,"score_numeric":65.7,"score_display":"65.7%","score_unit":"percent","tools":false,"reasoning_effort":"max","harness":"Artificial Analysis","evaluator":"Artificial Analysis","evaluation_date":"2026-12-21","source":"https://artificialanalysis.ai/models/claude-sonnet-5-6","notes":"Artificial Analysis HLE-Diamond evaluation at max effort."},
  {"id":"tq-20261221-sonnet56-gdpval-aa-v21","model_slug":"claude-sonnet-5-6","category":"professional","benchmark_name":"GDPval-AA","benchmark_version":"v2.1","score_numeric":1801,"score_display":"1801 Elo","score_unit":"elo","tools":true,"reasoning_effort":"max","harness":"Artificial Analysis","evaluator":"Artificial Analysis","evaluation_date":"2026-12-21","source":"https://artificialanalysis.ai/models/claude-sonnet-5-6","notes":"Artificial Analysis GDPval-AA v2.1 Elo at max effort (edges Opus 5.6 at 1,766 Elo)."},
  {"id":"tq-20261221-sonnet56-vals-index","model_slug":"claude-sonnet-5-6","category":"professional","benchmark_name":"Vals Index","benchmark_version":null,"score_numeric":68.28,"score_display":"68.28%","score_unit":"percent","tools":true,"reasoning_effort":"default","harness":"Vals AI","evaluator":"Vals AI","evaluation_date":"2026-12-21","source":"https://www.vals.ai/models/anthropic_claude-sonnet-5-6","notes":"Ranks #8 of 39 (+-1.16%), $6.098/test, 26m 5s latency; #1/42 MysteryMechanism (63.06%) and #3/62 Vibe Code Bench v1.1.1 (83.29%)."},
  {"id":"tq-20261221-sonnet56-omniscience-acc","model_slug":"claude-sonnet-5-6","category":"knowledge","benchmark_name":"AA-Omniscience Accuracy","benchmark_version":"v1.1","score_numeric":71.6,"score_display":"71.60%","score_unit":"percent","tools":false,"reasoning_effort":"max","harness":"Artificial Analysis","evaluator":"Artificial Analysis","evaluation_date":"2026-12-21","source":"https://artificialanalysis.ai/models/claude-sonnet-5-6","notes":"Artificial Analysis AA-Omniscience v1.1 accuracy (Non-Hallucination Rate 65.38%)."}
]$benchmarks$::jsonb) AS evidence(
  id TEXT, model_slug TEXT, category TEXT, benchmark_name TEXT, benchmark_version TEXT,
  score_numeric DOUBLE PRECISION, score_display TEXT, score_unit TEXT, tools BOOLEAN,
  reasoning_effort TEXT, harness TEXT, evaluator TEXT, evaluation_date TEXT,
  source TEXT, notes TEXT
)
ON CONFLICT (id) DO UPDATE SET
  model_slug = EXCLUDED.model_slug,
  category = EXCLUDED.category,
  benchmark_name = EXCLUDED.benchmark_name,
  benchmark_version = EXCLUDED.benchmark_version,
  score_numeric = EXCLUDED.score_numeric,
  score_display = EXCLUDED.score_display,
  score_unit = EXCLUDED.score_unit,
  tools = EXCLUDED.tools,
  reasoning_effort = EXCLUDED.reasoning_effort,
  harness = EXCLUDED.harness,
  evaluator = EXCLUDED.evaluator,
  evaluation_date = EXCLUDED.evaluation_date,
  source = EXCLUDED.source,
  notes = EXCLUDED.notes,
  updated_at = NOW();

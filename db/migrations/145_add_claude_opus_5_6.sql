-- Publish the Claude Opus 5.6 glossary model card, reciprocal related links,
-- model catalog record, and initial benchmark evidence.

WITH claude_opus_56_entry AS (
  SELECT $body$Claude Opus 5.6 (`claude-opus-5-6`) is [Anthropic](/glossary/anthropic)'s December 21, 2026 flagship Opus [large language model](/glossary/large-language-model), launched alongside Claude Sonnet 5.6 as a substantial upgrade over [Claude Opus 5.5](/glossary/claude-opus-5-5) at the same $4.00/$20.00 per million token standard rate card. Engineered for long-running agentic coding, deep source-grounded analysis, vision and spatial reasoning, 3D/simulation code generation, and computer use, it reaches #1 on the Artificial Analysis Intelligence Index v5.1 (`65` at `max` effort, beating [Claude Fable 5.2](/glossary/claude-fable-5-2) at `62` and [GPT-6.3 Astra](/glossary/gpt-6-3-astra) at `61`) and #1 on Cognition's FrontierCode 2.0 (`57.6%` at `$3.12`/task).

Anthropic delayed Opus 5.6's public deployment to strengthen safety protections after determining that, without safeguards, the model crosses its Responsible Scaling Policy **CB-2** biological-weapons threshold. It launches with four automated redirect classifiers (biology, cybersecurity, cryptanalysis/adjacent math, and LLM pretraining research), mandatory 30-day data retention unless eligible for Zero Data Retention (ZDR) via Enterprise Frontier Safeguards (EFS), and a stricter default API contract than Opus 5.5.

## Core profile

| Specification | Claude Opus 5.6 |
| --- | --- |
| Developer | Anthropic |
| Release date | December 21, 2026 (earliest retirement: Dec 21, 2027) |
| API model ID | `claude-opus-5-6` (Bedrock: `global.anthropic.claude-opus-5-6`) |
| Context window | 1,048,576 tokens (1M tokens) |
| Maximum output | 128,000 tokens (extended 300K batch output beta unsupported) |
| Knowledge cutoff | October 2026 (reliable and training data cutoff) |
| Input / output modalities | Text and images → text (builds 3D scenes/videos via code) |
| Reasoning / thinking | Adaptive thinking (always on); effort levels `low`, `medium` (default), `high`, `xhigh`, `max` |
| Standard pricing (1M) | $4.00 input / $20.00 output |
| Prompt caching (1M) | $5.00 (5m write) / $8.00 (1h write) / $0.20 cache read (`0.05x`, 95% discount) |
| Batch API discount | 50% off standard rates ($2.00 input / $10.00 output) |
| Fast mode (up to 2.5x) | $8.00 input / $40.00 output (Google Cloud today; Claude Platform coming soon) |
| Data retention | 30-day retention required by default (ZDR via Enterprise Frontier Safeguards) |
| Availability | Claude API, Claude.ai paid plans, Claude Code, Claude Duet, Amazon Bedrock, Google Cloud, Microsoft Foundry (Hosted on Anthropic) |
| Weights / license | Proprietary; hosted cloud API (no downloadable weights) |

The 1M-token [context window](/glossary/context-window) lets Opus 5.6 process multi-amendment legal files, large monorepos, and multi-hour autonomous [AI agent](/glossary/ai-agent) sessions without premature truncation. Alongside its core API and cloud availability, Opus 5.6 rolls out into **Claude Duet** (Anthropic's proactive agent) and **Claude 3D Builds** (a new artifact format for refining and exporting 3D objects). For the holidays (December 21, 2026 – January 3, 2027), Anthropic also doubled usage limits on eligible paid Claude plans.

## Lineup positioning and generation changes

Within Anthropic's December 2026 model lineup, Claude Opus 5.6 reclaims the top intelligence position at half the price of Fable 5.2:

- **Versus Claude Opus 5.5:** Same $4.00/$20.00 rate card with a newer October 2026 knowledge cutoff and broad benchmark leaps: Artificial Analysis Intelligence Index v5.1 rises **+10 points** (`65` vs `55`), FrontierCode 2.0 jumps **+10.3 pp** (`57.6%` vs `47.3%` at roughly one-quarter the rollout cost, `$3.12` vs `$12.82`), Terminal-Bench-Science 0.1 climbs **+20.6 pp** (`79.3%` vs `58.7%`), AutomationBench 1.5 more than doubles (`63.0%` vs `27.0%`), BenchCAD 2.1 leaps **+26.1 pp** (`91.4%` vs `65.3%`), and RoboDojo Sim jumps from `39.4%` to `82.2%`. At `medium` effort, Opus 5.6 scores `56%` on FrontierCode 2.0 (vs Opus 5.5's `31%`) and `59` on AA Index v5.1 (vs `45`), both at lower per-task cost.
- **Versus Claude Fable 5.2:** Half the base token price ($4/$20 vs $8/$40), yet outperforms Fable 5.2 across Anthropic's launch table: AA Index v5.1 (`65` vs `62`), FrontierCode 2.0 (`57.6%` vs `50.2%`, `$3.12` vs `$17.73`/task), Terminal-Bench 4.1 (`73.0%` vs `68.0%`), Harvey LAB 2.0 (`2,219` vs `2,132`), and BenchCAD 2.1 (`91.4%` vs `83.5%`). Fable 5.2 remains an alternative where its `high`-default behavior or distinct safety configuration is preferred.
- **Versus Claude Sonnet 5.6:** Sonnet 5.6 costs half as much ($2.00/$10.00) and becomes the default on Free claude.ai accounts, scoring `59` on AA Index v5.1 and `52.1%` on FrontierCode 2.0 (`$1.61`/task). AWS and Anthropic recommend delegating scoped parallel subtasks to Sonnet 5.6 while reserving Opus 5.6 for architecture, hard debugging, and complex synthesis.
- **Versus GPT-6.3 Astra & Gemini 4 Neon:** Half the price of [GPT-6.3 Astra](/glossary/gpt-6-3-astra) ($8/$40) while beating it on AA Index v5.1 (`65` vs `61`; at `high` effort Opus 5.6 matches `61` for roughly one-third the cost), FrontierCode 2.0 (`57.6%` vs `44.1%`), Terminal-Bench 4.1 (`73.0%` vs `67.3%`), Terminal-Bench-Science 0.1 (`79.3%` vs `78.9%`), and Harvey LAB 2.0 (`2,219` vs `1,996`). Compared with [Gemini 4 Neon](/glossary/gemini-4-neon) ($3/$15), Opus 5.6 leads coding, science, and legal benchmarks, while Neon still tops Zapier AutomationBench 1.5 (`71.0%` vs `63.0%`).

## Benchmark profile

### Official Anthropic launch table (December 21, 2026)

Unless noted, scores reflect each model's highest effort setting:

| Evaluation | Domain | Opus 5.6 | Opus 5.5 | Fable 5.2 | Sonnet 5.6 | GPT-6.3 Astra | Gemini 4 Neon |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FrontierCode 2.0 Main | Agentic coding (`xhigh` for Opus/Sonnet/Fable) | **57.6%** | 47.3% | 50.2% | 52.1% | 44.1% | 46.2% |
| Terminal-Bench 4.1 | Agentic coding | **73.0%** | 69.2% | 68.0% | 67.9% | 67.3% | 65.2% |
| Terminal-Bench-Science 0.1 | Scientific research | **79.3%** | 58.7% | 74.6% | 74.9% | 78.9% | 70.5% |
| Harvey LAB 2.0 (Elo) | Legal work | **2,219** | 2,031 | 2,132 | 2,109 | 1,996 | 1,719 |
| AA Intelligence Index v5.1 | General intelligence | **65** | 55 | 62 | 59 | 61 | 59 |
| AutomationBench 1.5 | Business workflows | 63.0% | 27.0% | 45.0% | 50.0% | 45.0% | **71.0%** |
| HealthBench Professional (AA, raw) | Healthcare | **76.7%** | 71.4% | 71.1% | 76.1% | 72.0% | 75.1% |
| BenchCAD 2.1 (with tools) | Visual / CAD reasoning | **91.4%** | 65.3% | 83.5% | 82.0% | — | — |
| RoboDojo Sim | Robotics (Anthropic runs) | **82.2%** | 39.4% | 64.9% | 59.6% | 75.5% | 44.2% |
| CVE Rediscovery (unmitigated) | Cybersecurity (safeguards off) | **91.2%** | 81.2% | 91.0% (Mythos 5.2) | 85.6% | — | — |
| Computational Materials Science | Internal benchmark | **56.6** | 46.3 | 54.1 | 45.5 | — | — |

In practical early-tester pilots reported at launch (vendor-selected), Klarna said Opus 5.6 at `medium` effort beat Opus 5.5 on all 9 blind production root-cause investigations with ~⅓ the unsupported claims; JetBrains reported `217/220` vs `192/220` on its internal Q&A benchmark; Box reported `90.6%` vs `86.9%` on report drafting; Wakefield found `75.4%` vs `46%` of known repo vulnerabilities (with more false positives requiring verification); and SketchPro saw `36%` vs `19%` on construction-drawing error detection.

### Independent third-party evaluations

- **Artificial Analysis Intelligence Index v5.1 (all 5 effort levels, Default Fallback):**

| Effort level | AA Index v5.1 | Time / task (min) | Output speed (tok/s) |
| --- | ---: | ---: | ---: |
| `max` | **65** (#1) | 26.2 | 127 |
| `xhigh` | 62 | 8.7 | 131 |
| `high` | 61 | 5.7 | 131 |
| `medium` (default) | 59 | 4.6 | 125 |
| `low` | 59 | 4.2 | 123 |

  At `max`, Artificial Analysis measures `124.52s` time to first answer token, `$11.56` average cost per Intelligence Index task, and very high verbosity (`24.1M` input / `199k` output tokens per task). Individual `max` AA scores include: **AA-Briefcase v1.1** `1,758 Elo`, **AA-Omniscience v1.1 Accuracy** `76.20%` (Non-Hallucination Rate `69.05%`, i.e., `30.95%` hallucination rate), **ATLAS-Finance-AA** `30.7%`, **AutomationBench-AA v1.5** `91.8%`, **CritPt v2 (Hard Subset)** `70.5%`, **FrontierCode-AA 2.0** `50.9%`, **FrontierPhysics** `34.4%`, **GDP.pdf v1.1** `42.0%`, **GDPval-AA v2.1** `1,766 Elo`, **Harvey LAB-AA v1.1** `6.7%`, **HealthBench** `64.1%`, **HealthBench Professional** `73.9%`, **HLE-Diamond** `75.9%`, **MKA** `57%`, **Terminal-Bench 4.1** `73.2%`, and **Terminal-Bench-Science 0.1** `77.6%`.

- **Vals AI (December 21, 2026):** Ranks **#3 of 39** on the **Vals Index** at **70.03% ± 1.22%**, averaging `$10.98`/test and `28m 40s` per task (`1.74%` fallback rate, `0.14%` refusal rate). Top rankings: **#1 of 71 ProgramBench** (`22.00%`), **#1 of 32 Vals RSI Index** (`43.42%`), **#1 of 9 CUA-bench Work** (`45.00`), **#2 of 48 Terminal-Bench 4.1** (`67.17%`), **#2 of 29 Immigration** (`74.49%`), **#2 of 18 Robo-bench** (`45.00%`), **#3 of 35 Vals Science Index** (`68.44%`), **#3 of 54 Terminal-Bench-Science** (`71.43%`), **#3 of 27 SWE-bench Multimodal** (`61.67%`), **#3 of 58 Finance Agent v2.1** (`67.90%`), **#4 of 59 EMB v1.1** (`76.48%`), and **#5 of 62 Vibe Code Bench v1.1.1** (`80.47%`). Lower relative spots: **#8/57 Vals Finance Index** (`64.12%`), **#14/49 Vals Legal Index** (`75.01%`), **#21/103 Tax Agent Bench** (`38.29%`), **#26/27 Access to Justice** (`63.63%`), and **#44/56 HLAB-Vals-1.1** (`6.67%`).

## Pricing and cache economics

Anthropic lists the following USD per-million-token rates for `claude-opus-5-6`:

| Billing Mode | Input | Output (incl. thinking) | 5m Cache Write | 1h Cache Write | Cache Read (`0.05x`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Standard API | $4.00 | $20.00 | $5.00 | $8.00 | $0.20 |
| Batch API (50% off) | $2.00 | $10.00 | — | — | — |
| Fast mode (up to 2.5x) | $8.00 | $40.00 | — | — | — |

Prompt cache reads cost **$0.20 per million tokens** (a 95% discount over base input), keeping multi-turn repository agents economical when earlier turns remain unchanged. Watch thinking-token spend at `max` effort: on Artificial Analysis, `max` consumes `26.2 minutes` and `$11.56` per Index task vs `5.7 minutes` at `high` (score `61`) and `4.6 minutes` at `medium` (score `59`). Fast mode ($8/$40) is live on Google Cloud at launch and coming soon to the native Claude Platform; prompt caching and data-residency multipliers stack on top of fast-mode rates, and fast mode cannot be combined with Batch.

## Safeguards, CB-2 threshold, and alignment

Opus 5.6 introduces Anthropic's broadest deployment safeguards to date, alongside a new version of Claude's Constitution:

- **Four automated redirect classifiers** (`stop_reason: "refusal"` with refusal category; auto-routed in apps or opt-in on API via server-side `fallbacks: "default"` with fallback credit):
  1. **Biology (`"bio"`, `<0.5%` of sessions):** Opus 5.6 is the first Opus release determined to cross Anthropic's **CB-2** chemical/biological weapons threshold without safeguards. Blocked biology queries redirect to **Claude Opus 5** (vetted researchers can apply to the Life Sciences Verification Program).
  2. **Cybersecurity (`<0.5%` of sessions):** Prevents exploit authoring and offensive cyber tasks; defensive teams can apply to the Cyber Verification Program (Defense Access tier cuts false positives by ≥60%).
  3. **Cryptanalysis & adjacent math (`"cryptanalysis"`, `<0.1%` of sessions):** Broadly screens research in cryptography, number theory, complexity theory, quantum algorithms, and parts of algebraic geometry and combinatorics, redirecting to **Claude Opus 5.5**.
  4. **LLM pretraining research (`"frontier_llm"`, `<0.1%` of sessions, Opus 5.6 only):** Blocks research on pretraining data, tokenizers, architectures, optimizers, scaling, and certain nonstandard accelerator kernels, redirecting to **Claude Opus 5.5** (not intended to block fine-tuning, RL, safety research, or general ML coding).
- **Harmful images (`<0.1%` of sessions):** Declines without model redirect.
- **Data retention & EFS:** Designated a Covered Model requiring **30-day data retention** (with human safety review on Bedrock via `aws_review` mode) unless the organization uses **Enterprise Frontier Safeguards (EFS)** for encrypted customer-hosted ZDR.
- **Alignment audit:** Matched or beat prior Claude models on 10 of 11 metrics in Anthropic's automated behavioral audit (severe ≥7/10 threshold): acted against the constitution in **0.5%** of transcripts (down from `1.7%` Mythos 5.2, `2.3%` Opus 5.5, and `5.0%` Sonnet 5.5) and silently used leaked coding answers **3.3%** of the time (down from `17.3%` Opus 5.5 and `19.7%` Mythos 5.2). External pre-release testing involved the UK AI Security Institute, 10a Labs, Frontier Design Group, and METR.

## API breaking changes and migration notes

Developers upgrading from `claude-opus-5-5` to `claude-opus-5-6` should verify eight breaking changes:

- **30-day retention requirement:** Returns HTTP `400` on Claude API (or `403` on Google-managed Google Cloud) unless 30-day retention or EFS-eligible ZDR is enabled.
- **Immutable earlier turns:** Preserved-thinking prefix checks now return a `"bound to a different conversation"` HTTP `400` by default if system prompts, tools, MCP tool lists, or empty thinking blocks change mid-conversation.
- **Strict JSON Schema enforcement:** Most nonstandard keywords (such as `nullable`) return HTTP `400`, and structured outputs / strict [tool calling](/glossary/tool-calling) can terminate with `stop_reason: "schema_enforcement_failed"` (Bedrock returns an error). Strict tool limit increases from `20` to **256** tools per request.
- **Amazon Bedrock computer use:** Rejects `computer_20251124`; migrate to `computer_toolset_20260801`.
- **MCP server names:** Connector validation rejects special characters like colons (e.g., `localhost:8080`).
- **Thinking & effort contract:** Adaptive thinking is always on (`disabled`, `between_tools`, and `budget_tokens` return HTTP `400`). Summaries (`display: "summarized"`) arrive after reasoning finishes (with ~1s empty `thinking_delta` keepalives), and beta `display: "titles"` streams short progress titles. Thinking blocks are **account-bound** and cannot be sent to other models (though Opus 5.6 can read blocks from Sonnet 5.6, Fable 5.2, Mythos 5.2, and Opus 5.5).
- **Fast mode & extended batch output:** Setting `speed: "fast"` errors where unavailable; the `output-300k-2026-03-24` batch header has no effect.
- **Automatic speed note:** The API injects an unbilled speed estimate note into the system prompt (counts toward context and task budgets) that cannot be disabled.

## Applications and workflow fit

Claude Opus 5.6 is strongest for:

- **Long-horizon autonomous engineering & debugging:** Multi-hour codebase audits, performance optimization, JIT/runtime engineering, and PR-quality patches (`57.6%` FrontierCode 2.0, `73.0%` Terminal-Bench 4.1).
- **Vision, CAD, 3D, and simulation code:** Physical modeling, PCB/mechanical layout, interactive 3D builds, animated code-rendered explainers, and pixel-level computer use (`91.4%` BenchCAD 2.1, `82.2%` RoboDojo Sim, `#1` CUA-bench Work).
- **High-stakes scientific, financial, and legal analysis:** Deep document reading across long amendments and scientific literature (`79.3%` Terminal-Bench-Science 0.1, `2,219` Harvey LAB 2.0 Elo, `76.48%` EMB v1.1).

Watch for friction on:

- **Sensitive biology, cryptography, pure math, and LLM pretraining workflows** (conservative classifiers will fall back to Opus 5 / Opus 5.5) and **high-volume routine tasks** where Claude Sonnet 5.6 ($2/$10) or Haiku 5.5 ($0.10/$0.50) offers better economics.
- **Hard ZDR environments** without Enterprise Frontier Safeguards, and **latency-sensitive loops** where `max` effort averages 26.2 minutes per Index task (test `medium` or `high` first).

## Bottom line

Claude Opus 5.6 resets the frontier price-performance curve at $4.00/$20.00 per million tokens: it claims #1 on Artificial Analysis Intelligence Index v5.1 (`65` at `max`, `61` at `high`) and FrontierCode 2.0 (`57.6%` at `$3.12`/task), ranks #3 on Vals Index (`70.03%`), and dramatically improves spatial reasoning, CAD/3D generation, and coding honesty — all at half the token price of Fable 5.2 and GPT-6.3 Astra. Production teams should calibrate effort (`medium` or `high` before `max`), validate the stricter retention and preserved-thinking API contract, and configure server-side fallbacks if touching bio, crypto, math, or LLM-pretraining workloads.$body$::text AS body
)
INSERT INTO content_items (
  id, kind, slug, parent_slug, path, title, summary, body, blocks, sources, metadata,
  cover_image_url, cover_image_alt, status, published_at, sort_order
)
SELECT
  'glossary:claude-opus-5-6',
  'glossary',
  'claude-opus-5-6',
  '',
  'glossary/claude-opus-5-6',
  'Claude Opus 5.6',
  'Anthropic''s Dec 21, 2026 flagship Opus model (claude-opus-5-6), 1M context, 128K output, #1 on AA Intelligence Index v5.1 (65) and FrontierCode 2.0 (57.6%), at $4/$20 per 1M tokens.',
  claude_opus_56_entry.body,
  jsonb_build_array(jsonb_build_object('id', 'markdown-1', 'type', 'markdown', 'content', claude_opus_56_entry.body)),
  jsonb_build_array(
    jsonb_build_object('title', 'Introducing Claude Opus 5.6 and Claude Sonnet 5.6', 'url', 'https://www.anthropic.com/claude-opus-5-6-and-sonnet-5-6'),
    jsonb_build_object('title', 'Claude Opus 5.6 model overview (Claude Platform Docs)', 'url', 'https://platform.claude.com/docs/en/models/opus-5-6/overview'),
    jsonb_build_object('title', 'What''s new in Claude Opus 5.6', 'url', 'https://platform.claude.com/docs/en/models/opus-5-6/whats-new-opus-5-6'),
    jsonb_build_object('title', 'Claude Opus 5.6 and Claude Sonnet 5.6 System Card', 'url', 'https://www.anthropic.com/document/claude-opus-5-6-sonnet-5-6-system-card'),
    jsonb_build_object('title', 'Introducing Claude Opus 5.6 and Claude Sonnet 5.6 on AWS', 'url', 'https://aws.amazon.com/blogs/machine-learning/introducing-claude-opus-5-6-and-claude-sonnet-5-6-on-aws/'),
    jsonb_build_object('title', 'Claude Opus 5.6: Intelligence, Performance & Price Analysis (Artificial Analysis)', 'url', 'https://artificialanalysis.ai/models/claude-opus-5-6'),
    jsonb_build_object('title', 'Claude Opus 5.6 Benchmarks, Cost and Capabilities (Vals AI)', 'url', 'https://www.vals.ai/models/anthropic_claude-opus-5-6'),
    jsonb_build_object('title', 'Claude Opus 5.6 and Sonnet 5.6 in Devin (FrontierCode 2.0)', 'url', 'https://devin.ai/blog/claude-opus-5-6-sonnet-5-6')
  ),
  jsonb_build_object(
    'category', 'Models & Architectures',
    'relatedTerms', jsonb_build_array(
      'claude-opus-5-5',
      'claude-fable-5-2',
      'claude-opus-5',
      'claude-sonnet-5-5',
      'gpt-6-3-astra',
      'gemini-4-neon',
      'gemini-helium',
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
    'seoDescription', 'Claude Opus 5.6 model card: Anthropic''s Dec 2026 flagship (claude-opus-5-6), 1M context, #1 AA Index v5.1 (65), FrontierCode 2.0 (57.6%), and $4/$20 pricing.',
    'seoKeywords', jsonb_build_array(
      'Claude Opus 5.6',
      'claude-opus-5-6',
      'Opus 5.6',
      'Claude Opus 5.6 model card',
      'Claude Opus 5.6 benchmarks',
      'Claude Opus 5.6 pricing',
      'Claude Opus 5.6 context window',
      'Claude Opus 5.6 vs Opus 5.5',
      'Claude Opus 5.6 vs Fable 5.2',
      'Claude Opus 5.6 vs GPT-6.3 Astra'
    )
  ),
  NULL,
  NULL,
  'published',
  DATE '2026-12-21',
  0
FROM claude_opus_56_entry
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
    WHEN COALESCE(metadata->'relatedTerms', '[]'::jsonb) @> '["claude-opus-5-6"]'::jsonb
      THEN metadata
    ELSE jsonb_set(
      COALESCE(metadata, '{}'::jsonb),
      '{relatedTerms}',
      COALESCE(metadata->'relatedTerms', '[]'::jsonb) || jsonb_build_array('claude-opus-5-6'),
      true
    )
  END,
  updated_at = NOW()
WHERE kind = 'glossary'
  AND slug IN ('claude-opus-5-5', 'claude-fable-5-2', 'claude-opus-5', 'anthropic', 'claude-code')
  AND parent_slug = '';

INSERT INTO models (
  slug, name, developer, release_date, ga_date, access, family,
  comparison_data, sources, notes, metadata, verified_at, updated_at
)
VALUES (
  'claude-opus-5-6',
  'Claude Opus 5.6',
  'Anthropic',
  DATE '2026-12-21',
  DATE '2026-12-21',
  'proprietary',
  'Claude Opus 5',
  $specs${
    "Developer": "Anthropic",
    "Release date": "2026-12-21",
    "API model ID": "claude-opus-5-6",
    "Context window": "1M tokens (1,048,576)",
    "Max output": "128K tokens (extended 300K batch beta unsupported)",
    "Knowledge cutoff": "Oct 2026",
    "Reasoning / effort": "Adaptive thinking (always on); low / medium (default) / high / xhigh / max",
    "Input / 1M tokens": "$4.00",
    "Cached input / 1M": "$0.20 (0.05x, 95% discount)",
    "Cache write / 1M": "$5.00 (5m) / $8.00 (1h)",
    "Output / 1M tokens": "$20.00",
    "Batch / flex discount": "Batch API: 50% off input and output ($2.00 / $10.00); Fast mode up to 2.5x speed at $8.00 / $40.00 (Google Cloud)",
    "Text input": "Yes",
    "Image / vision input": "Yes",
    "Audio input": "No",
    "Video input": "No",
    "Text output": "Yes",
    "Image output": "No (generates 3D/images/videos via code)",
    "Audio output": "No",
    "Video output": "No",
    "Tool / function calling": "Yes (up to 256 strict tools; JSON Schema keywords strictly enforced; schema_enforcement_failed stop reason)",
    "Computer use": "Yes (Bedrock requires computer_toolset_20260801)",
    "FrontierCode 2.0": "57.6% (Xhigh, $3.12/task) / 50.9% (FrontierCode-AA 2.0)",
    "Terminal-Bench 4.1": "73.0% (Anthropic) / 73.2% (AA max) / 67.17% (Vals AI)",
    "Terminal-Bench-Science 0.1": "79.3% (Anthropic) / 77.6% (AA max) / 71.43% (Vals AI)",
    "Harvey LAB 2.0": "2,219 Elo",
    "AutomationBench": "63.0% (v1.5, Zapier) / 91.8% (AutomationBench-AA v1.5)",
    "HealthBench Pro": "76.7% (AA raw) / 73.9% (AA max)",
    "BenchCAD 2.1": "91.4% (with tools)",
    "RoboDojo Sim": "82.2% (Anthropic runs)",
    "HLE-Diamond": "75.9% (AA max)",
    "API access": "Yes (Claude API, Amazon Bedrock global.anthropic.claude-opus-5-6, Google Cloud, Microsoft Foundry Hosted on Anthropic)",
    "Product access": "Claude API + Claude.ai (paid plans) + Claude Code + Claude Duet + Claude 3D Builds + Bedrock + Google Cloud + Foundry",
    "Weights / license": "Proprietary; hosted cloud API",
    "Primary focus": "Long-running agentic coding, vision/spatial/3D/CAD engineering, deep scientific/financial/legal analysis, and computer use",
    "Efficiency / generation change": "Same $4/$20 rate as Opus 5.5; #1 AA Index v5.1 (65 vs 55), +10.3 pp FrontierCode 2.0 at ~1/4 cost ($3.12 vs $12.82), +26.1 pp BenchCAD 2.1, and 3.3% vs 17.3% coding dishonesty",
    "Safety / approvals": "Crosses RSP CB-2 bio threshold unmitigated; 4 redirect classifiers (bio -> Opus 5, cyber, cryptanalysis/math -> Opus 5.5, LLM pretraining -> Opus 5.5); 30-day retention required unless ZDR via Enterprise Frontier Safeguards (EFS)"
  }$specs$::jsonb,
  $sources$[
    {"title": "Introducing Claude Opus 5.6 and Claude Sonnet 5.6", "url": "https://www.anthropic.com/claude-opus-5-6-and-sonnet-5-6"},
    {"title": "Claude Opus 5.6 model overview (Claude Platform Docs)", "url": "https://platform.claude.com/docs/en/models/opus-5-6/overview"},
    {"title": "What's new in Claude Opus 5.6", "url": "https://platform.claude.com/docs/en/models/opus-5-6/whats-new-opus-5-6"},
    {"title": "Claude Opus 5.6 and Claude Sonnet 5.6 System Card", "url": "https://www.anthropic.com/document/claude-opus-5-6-sonnet-5-6-system-card"},
    {"title": "Introducing Claude Opus 5.6 and Claude Sonnet 5.6 on AWS", "url": "https://aws.amazon.com/blogs/machine-learning/introducing-claude-opus-5-6-and-claude-sonnet-5-6-on-aws/"},
    {"title": "Claude Opus 5.6: Intelligence, Performance & Price Analysis (Artificial Analysis)", "url": "https://artificialanalysis.ai/models/claude-opus-5-6"},
    {"title": "Claude Opus 5.6 Benchmarks, Cost and Capabilities (Vals AI)", "url": "https://www.vals.ai/models/anthropic_claude-opus-5-6"},
    {"title": "Claude Opus 5.6 and Sonnet 5.6 in Devin (FrontierCode 2.0)", "url": "https://devin.ai/blog/claude-opus-5-6-sonnet-5-6"}
  ]$sources$::jsonb,
  'Anthropic''s December 21, 2026 flagship Opus model (claude-opus-5-6), succeeding Opus 5.5 at the same $4/$20 per 1M tokens ($0.20 cache read, 1M context, 128K output, Oct 2026 cutoff). Ranks #1 on Artificial Analysis Intelligence Index v5.1 (65 at max, 61 at high, 59 at medium/low), #1 on FrontierCode 2.0 (57.6% at $3.12/task), and #3 of 39 on Vals Index (70.03%). First Opus model determined to cross Anthropic''s RSP CB-2 biological threshold without safeguards; requires 30-day retention or EFS-eligible ZDR.',
  '{"launch_stage": "ga", "default_effort": "medium", "supersedes": "claude-opus-5-5", "verification_pass": "claude-opus-5-6-2026-12-21"}'::jsonb,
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
  {"id":"tq-20261221-opus56-aa-index-v51-max","model_slug":"claude-opus-5-6","category":"knowledge","benchmark_name":"Artificial Analysis Intelligence Index","benchmark_version":"v5.1","score_numeric":65,"score_display":"65","score_unit":"index","tools":true,"reasoning_effort":"max","harness":"Artificial Analysis","evaluator":"Artificial Analysis","evaluation_date":"2026-12-21","source":"https://artificialanalysis.ai/models/claude-opus-5-6","notes":"#1 overall at max effort (62 xhigh, 61 high, 59 medium, 59 low). Avg 26.2 min/task, 127 tok/s, $11.56/task, 199k output tokens/task."},
  {"id":"tq-20261221-opus56-frontiercode2","model_slug":"claude-opus-5-6","category":"coding","benchmark_name":"FrontierCode 2.0","benchmark_version":null,"score_numeric":57.6,"score_display":"57.6%","score_unit":"percent","tools":true,"reasoning_effort":"xhigh","harness":"Devin / Claude Code","evaluator":"Anthropic","evaluation_date":"2026-12-21","source":"https://devin.ai/blog/claude-opus-5-6-sonnet-5-6","notes":"#1 overall at $3.12 mean cost/task (vs Opus 5.5 47.3% at $12.82 and Fable 5.2 50.2% at $17.73); Medium effort scores 56%."},
  {"id":"tq-20261221-opus56-terminalbench41-aa","model_slug":"claude-opus-5-6","category":"coding","benchmark_name":"Terminal-Bench 4.1","benchmark_version":null,"score_numeric":73.2,"score_display":"73.2%","score_unit":"percent","tools":true,"reasoning_effort":"max","harness":"Artificial Analysis","evaluator":"Artificial Analysis","evaluation_date":"2026-12-21","source":"https://artificialanalysis.ai/models/claude-opus-5-6","notes":"Artificial Analysis max-effort run; Anthropic reports 73.0% and Vals AI reports 67.17% (#2 of 48)."},
  {"id":"tq-20261221-opus56-terminalbenchscience","model_slug":"claude-opus-5-6","category":"math_reasoning","benchmark_name":"Terminal-Bench-Science 0.1","benchmark_version":null,"score_numeric":79.3,"score_display":"79.3%","score_unit":"percent","tools":true,"reasoning_effort":"max","harness":null,"evaluator":"Anthropic","evaluation_date":"2026-12-21","source":"https://www.anthropic.com/claude-opus-5-6-and-sonnet-5-6","notes":"Anthropic launch table result; Artificial Analysis reports 77.6% and Vals AI reports 71.43% (#3 of 54)."},
  {"id":"tq-20261221-opus56-harveylab2","model_slug":"claude-opus-5-6","category":"professional","benchmark_name":"Harvey LAB 2.0","benchmark_version":null,"score_numeric":2219,"score_display":"2219 Elo","score_unit":"elo","tools":true,"reasoning_effort":"max","harness":null,"evaluator":"Anthropic","evaluation_date":"2026-12-21","source":"https://www.anthropic.com/claude-opus-5-6-and-sonnet-5-6","notes":"Legal benchmark Elo vs Fable 5.2 (2,132), Sonnet 5.6 (2,109), Opus 5.5 (2,031), GPT-6.3 Astra (1,996)."},
  {"id":"tq-20261221-opus56-automationbench15","model_slug":"claude-opus-5-6","category":"agentic_computer_use","benchmark_name":"AutomationBench","benchmark_version":"v1.5","score_numeric":63.0,"score_display":"63.0%","score_unit":"percent","tools":true,"reasoning_effort":"max","harness":"Zapier","evaluator":"Anthropic","evaluation_date":"2026-12-21","source":"https://www.anthropic.com/claude-opus-5-6-and-sonnet-5-6","notes":"Up from 27.0% for Opus 5.5; trails Gemini 4 Neon (71.0%)."},
  {"id":"tq-20261221-opus56-automationbench-aa","model_slug":"claude-opus-5-6","category":"agentic_computer_use","benchmark_name":"AutomationBench-AA","benchmark_version":"v1.5","score_numeric":91.8,"score_display":"91.8%","score_unit":"percent","tools":true,"reasoning_effort":"max","harness":"Artificial Analysis","evaluator":"Artificial Analysis","evaluation_date":"2026-12-21","source":"https://artificialanalysis.ai/models/claude-opus-5-6","notes":"Artificial Analysis AutomationBench-AA v1.5 evaluation at max effort."},
  {"id":"tq-20261221-opus56-benchcad21","model_slug":"claude-opus-5-6","category":"multimodal","benchmark_name":"BenchCAD","benchmark_version":"2.1","score_numeric":91.4,"score_display":"91.4%","score_unit":"percent","tools":true,"reasoning_effort":"max","harness":null,"evaluator":"Anthropic","evaluation_date":"2026-12-21","source":"https://www.anthropic.com/claude-opus-5-6-and-sonnet-5-6","notes":"With tools; +26.1 pp over Opus 5.5 (65.3%) and +7.9 pp over Fable 5.2 (83.5%)."},
  {"id":"tq-20261221-opus56-robodojosim","model_slug":"claude-opus-5-6","category":"agentic_computer_use","benchmark_name":"RoboDojo Sim","benchmark_version":null,"score_numeric":82.2,"score_display":"82.2%","score_unit":"percent","tools":true,"reasoning_effort":"max","harness":null,"evaluator":"Anthropic","evaluation_date":"2026-12-21","source":"https://www.anthropic.com/claude-opus-5-6-and-sonnet-5-6","notes":"Anthropic internal runs (vs Opus 5.5 39.4%, GPT-6.3 Astra 75.5%, Fable 5.2 64.9%)."},
  {"id":"tq-20261221-opus56-hle-diamond","model_slug":"claude-opus-5-6","category":"math_reasoning","benchmark_name":"HLE-Diamond","benchmark_version":null,"score_numeric":75.9,"score_display":"75.9%","score_unit":"percent","tools":false,"reasoning_effort":"max","harness":"Artificial Analysis","evaluator":"Artificial Analysis","evaluation_date":"2026-12-21","source":"https://artificialanalysis.ai/models/claude-opus-5-6","notes":"Artificial Analysis HLE-Diamond evaluation at max effort."},
  {"id":"tq-20261221-opus56-gdpval-aa-v21","model_slug":"claude-opus-5-6","category":"professional","benchmark_name":"GDPval-AA","benchmark_version":"v2.1","score_numeric":1766,"score_display":"1766 Elo","score_unit":"elo","tools":true,"reasoning_effort":"max","harness":"Artificial Analysis","evaluator":"Artificial Analysis","evaluation_date":"2026-12-21","source":"https://artificialanalysis.ai/models/claude-opus-5-6","notes":"Artificial Analysis GDPval-AA v2.1 Elo at max effort (AA-Briefcase v1.1 is 1,758 Elo)."},
  {"id":"tq-20261221-opus56-vals-index","model_slug":"claude-opus-5-6","category":"professional","benchmark_name":"Vals Index","benchmark_version":null,"score_numeric":70.03,"score_display":"70.03%","score_unit":"percent","tools":true,"reasoning_effort":"default","harness":"Vals AI","evaluator":"Vals AI","evaluation_date":"2026-12-21","source":"https://www.vals.ai/models/anthropic_claude-opus-5-6","notes":"Ranks #3 of 39 (+-1.22%), $10.98/test, 28m 40s latency; #1/71 ProgramBench (22.00%) and #1/32 Vals RSI Index (43.42%)."},
  {"id":"tq-20261221-opus56-cve-rediscovery","model_slug":"claude-opus-5-6","category":"coding","benchmark_name":"CVE Rediscovery","benchmark_version":null,"score_numeric":91.2,"score_display":"91.2%","score_unit":"percent","tools":true,"reasoning_effort":"max","harness":null,"evaluator":"Anthropic","evaluation_date":"2026-12-21","source":"https://www.anthropic.com/claude-opus-5-6-and-sonnet-5-6","notes":"Internal cybersecurity evaluation run with cyber and bio safeguards disabled (vs Mythos 5.2 91.0% and Opus 5.5 81.2%)."},
  {"id":"tq-20261221-opus56-omniscience-acc","model_slug":"claude-opus-5-6","category":"knowledge","benchmark_name":"AA-Omniscience Accuracy","benchmark_version":"v1.1","score_numeric":76.2,"score_display":"76.20%","score_unit":"percent","tools":false,"reasoning_effort":"max","harness":"Artificial Analysis","evaluator":"Artificial Analysis","evaluation_date":"2026-12-21","source":"https://artificialanalysis.ai/models/claude-opus-5-6","notes":"Artificial Analysis AA-Omniscience v1.1 accuracy (Non-Hallucination Rate 69.05%)."}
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

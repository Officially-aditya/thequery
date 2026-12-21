-- Publish the Gemini Helium glossary model card, reciprocal related links,
-- model catalog record, and initial benchmark evidence.

WITH gemini_helium_entry AS (
  SELECT $body$Gemini Helium (`gemini-helium`) is [Google DeepMind](/glossary/google-deepmind)'s December 18, 2026 fast frontier [large language model](/glossary/large-language-model), adapted from [Gemini 4 Hydrogen](/glossary/gemini-4-hydrogen) to combine higher intelligence with lower latency and improved token efficiency for high-volume workloads, coding, multimodal analysis, and parallel subagent execution. Unlike numbered siblings such as [Gemini 4 Carbon](/glossary/gemini-4-carbon), [Gemini 4 Neon](/glossary/gemini-4-neon), and [Gemini 4 Argon](/glossary/gemini-4-argon), its official API identifier drops the `4` prefix (`gemini-helium`).

Available immediately across the Gemini API, Google AI Studio (free and paid tiers), Google Cloud's Gemini platform (`global` and `us` multi-region), Google Antigravity (including Orchestrator executor workflows), the Gemini app (as the default for the Gemini agent), AI Mode in Google Search (Pro and Ultra), and select Google Workspace features, Helium matches the same $1.50/$7.50 per million token standard rate card listed for Hydrogen on Google Cloud while adding a `minimal` thinking level, automatic video processing, streamlined image-only PDF defaults, and Global Deferred-tier support.

## Core profile

| Specification | Gemini Helium |
| --- | --- |
| Developer | Google DeepMind |
| Release date | December 18, 2026 (general availability) |
| API model ID | `gemini-helium` (no `4` prefix) |
| Lineage | Adapted from Gemini 4 Hydrogen |
| Context window | 1,048,576 tokens (1M unified input, thinking, and output) |
| Maximum output | 65,536 default synchronous cap (API/Cloud docs; model card summary notes 128K default) / up to 1,048,576 minus input via background long decode |
| Knowledge cutoff | March 2026 |
| Input modalities | Text, images (up to 3,000 combined w/ docs), video (~45m w/ audio, ~1h silent), audio (~8.4h), PDF, Office (`.docx`/`.pptx`/`.xlsx`), OpenDocument (`.odt`/`.odp`/`.ods`) |
| Output modalities | Text (code, structured JSON, tool calls); no image, audio, or Live API |
| Thinking levels | `minimal`, `low`, `medium`, `high` (default), `xhigh` (`thinking_budget` returns HTTP 400) |
| Fixed sampling params | `temperature: 1.0`, `topP: 0.95`, `topK: 64`, `candidateCount: 1` |
| Standard pricing (1M, Global) | $1.50 input / $7.50 output (incl. thinking) |
| Implicit cache read (1M, Global) | $0.075 (95% discount on prefixes >= 4,096 tokens; no explicit caching) |
| Batch / Deferred pricing (1M, Global) | $0.75 input / $3.75 output / $0.0375 cache read |
| Priority PayGo (1M, Global) | $2.70 input / $13.50 output / $0.135 cache read |
| Tool integration | Function calling, structured outputs, code execution, computer use, file search, tool retrieval, Search & Maps grounding, URL context |
| Weights / license | Proprietary; hosted cloud API (no downloadable weights) |

The unified 1,048,576-token [context window](/glossary/context-window) shares capacity across prompt inputs, internal thinking tokens, and output generation. Output lengths past 65,536 tokens require asynchronous execution (`background: true`) or client-side long decode continuation. Note a minor documentation discrepancy at launch: Google AI Studio and Google Cloud Platform API docs specify a 65,536-token default single-segment synchronous output limit, while DeepMind's model card overview states "up to 128K default synchronous output tokens / up to 1M via background long decode."

## Lineup positioning and relationship to Gemini 4 Hydrogen

Google positions Gemini Helium as the direct successor to [Gemini 4 Hydrogen](/glossary/gemini-4-hydrogen) for everyday coding, parallel subagent swarms, and high-volume automation — without announcing a shutdown date for Hydrogen:

- **Versus Gemini 4 Hydrogen:** Same $1.50/$7.50 Global standard pricing on Google Cloud, higher scores across Google's launch benchmarks (AA Index v5.1 `55` vs `50`, Agents' Last Exam v1.1 `74.3%` vs `67.3%`, GraphWalks `86.8%` vs `58.5%`, SWE-sweep `18.9%` vs `13.5%` on Antigravity CLI), `minimal` thinking level support, and Global Deferred-tier availability (which Hydrogen lacks). However, independent Vals AI testing at default `high` reasoning shows meaningful task trade-offs: Helium trails Hydrogen on the composite Vals Index (`63.55%` vs `67.30%`), Code Migration (`-19.5 pp`), Tax Agent Bench (`-7.8 pp`), and Terminal-Bench 4.1 (`46.97%` vs `53.54%`) while finishing tasks **3.5x faster** (`9.2` vs `32.2` minutes per task).
- **Versus Gemini 4 Neon & Carbon:** [Gemini 4 Neon](/glossary/gemini-4-neon) ($3.00/$15.00, AA Index `59`) and [Gemini 4 Carbon](/glossary/gemini-4-carbon) ($4.00/$20.00) remain Google's higher-tier reasoning and architecture planners. Google explicitly recommends pairing Neon or Carbon as the planner with `gemini-helium` as the fast executor subagent inside Orchestrator and multi-model API workflows.
- **Versus Gemini 3.8 Flash:** `gemini-helium` shifts from separated 1M/64K budgets to a unified 1M window, raises default thinking from `medium` to `high`, drops explicit caching (`cachedContents`), enforces native tool declarations, and introduces `AUTO` video and page-image-only PDF defaults. Keep Gemini 3.5 Flash-Lite for ultra-cheap sub-second routing and classification.
- **Versus GPT-6.1 Terra & Claude Sonnet 5.5:** On Google's December 2026 comparison sheet, Helium leads GPT-6.1 Terra across every reported benchmark and outperforms Claude Sonnet 5.5 on AA Index v5.1 (`55` vs `52`), Agents' Last Exam v1.1 (`74.3%` vs `68.8%`), AutomationBench v1.5 (`52.0%` vs `35.0%`), GraphWalks (`86.8%` vs `77.9%`), Video-MME-v2 (`64.6%` vs `49.0%`), and HLE-Diamond (`64.7%` vs `53.3%`), while trailing Sonnet 5.5 on Terminal-Bench 4.1 (`60.0%` vs `63.9%`).

## Benchmark profile

### Official Google DeepMind launch evaluations (December 2026)

DeepMind ran Gemini evaluations with safety filters **enabled**, reporting each model's highest-scoring thinking level (`xhigh` for several headline entries; competitor numbers reflect official leaderboards or system cards):

| Evaluation | Notes | Gemini Helium | Gemini Hydrogen | GPT-6.1 Terra | Claude Sonnet 5.5 |
| --- | --- | ---: | ---: | ---: | ---: |
| AA Index v5.1 | General composite | **55** | 50 | 47 | 52 |
| SWE-sweep (`mini-SWE`) | 100 tasks, subtask-weighted | **9.1%** | 5.3% | 6.2% | 6.1% |
| SWE-sweep (`Antigravity CLI`) | Parallel subagents | **18.9%** | 13.5% | — | — |
| Terminal-Bench 4.1 | Cheating-adjusted, 5-try avg | 60.0% | 59.7% | 53.3% | **63.9%** |
| Agents' Last Exam v1.1 | ALE-Claw, 122 tasks | **74.3%** | 67.3% | 65.0% | 68.8% |
| AutomationBench v1.5 | `Pass^5`, Zapier board | **52.0%** | 44.0% | 24.0% | 35.0% |
| MKA | Climb WSR | **53.8%** | 53.4% | 43.8% | 52.0% |
| Video-MME-v2 | Group score (Gemini w/ audio) | **64.6%** | 64.1% | 56.7% | 49.0% |
| GraphWalks (256k–1M) | 200 problems, BFS F1 | **86.8%** | 58.5% | 76.0% | 77.9% |
| Terminal-Bench Science 0.1 | Native harness, 3-try avg | **61.0%** | 52.9% | 58.3% | 59.9% |
| HLE-Diamond | AA leaderboard | **64.7%** | 58.8% | 47.3% | 53.3% |

Google also reported `1,755` on Arena Code Arena: WebDev (+56 over Hydrogen's `1,699`, fastest in top 10), `1,284` on Arena Agent Arena Index (vs `1,265` for Hydrogen, with 43% less median time and 17% lower median task cost; `$1.25` vs `$2.42` vs larger peers), `7.5%` on internal TrustyWebBench v1.8 secure-code generation (vs `1.5%` for Hydrogen), and internal live coding reductions of 54% fewer repeat file reads, 40% fewer developer cancellations/reverts, and 20%–30% lower estimated costs at `medium` thinking.

### Independent third-party evaluations

Independent runs confirm Helium's strong speed and knowledge-work scores while highlighting areas where [Gemini 4 Hydrogen](/glossary/gemini-4-hydrogen) or higher-tier frontier models still lead:

- **Artificial Analysis Intelligence Index v5.1 (all 5 thinking levels):**

| Thinking level | AA Index v5.1 | Time / task (min) | Output speed (tok/s) |
| --- | ---: | ---: | ---: |
| `xhigh` | **55** | 11.4 | 243 |
| `high` (default) | 50 | 6.5 | 248 |
| `medium` | 40 | 3.0 | 242 |
| `low` | 25 | 1.1 | 218 |
| `minimal` | 21 | 0.8 | 225 |

  At `xhigh`, Artificial Analysis measures `26.23s` time to first answer token, `$3.80` average cost per Intelligence Index task, and very high verbosity (`16.4M` input / `166k` output tokens per task vs `64.2k` median). Individual `xhigh` AA scores include: **AA-Briefcase v1.1** `1,753 Elo` (#4 overall, +190 over Hydrogen), **AA-Omniscience v1.1 Accuracy** `55.93%` (Non-Hallucination Rate `81.92%`, i.e., `18.08%` hallucination rate), **AutomationBench-AA v1.5** `85.2%`, **CritPt v2 (Hard Subset)** `63.0%`, **FrontierCode-AA 2.0** `40.2%`, **FrontierPhysics** `20.1%`, **GDP.pdf v1.1** `37.4%`, **HLE-Diamond** `64.7%`, **MKA** `54%`, **Terminal-Bench 4.1** `61.6%`, and **Terminal-Bench-Science 0.1** `59.0%`.

- **Vals AI (December 18, 2026, default `high` reasoning):** Ranked **#10 of 37** on the **Vals Index** at **63.55%**, trailing Gemini 4 Hydrogen (`67.30%`) while averaging **9.2 min/task** vs Hydrogen's **32.2 min/task**. Strongest results: **#4 Vals Legal Index** (`79.91%`), **#5 Legal Research Bench v2** (`62.02%`), **#10 HLAB-Vals 1.1** (23 spots ahead of Hydrogen), **#10 Vals Finance Index** (`63.58%`; Earnings Modeling Bench v1.1 `73.87%`, Finance Agent Bench v2.1 `65.24%`), **Vibe Code Bench v1.1.1** `74.88%` (~9m vs 14m), and **#10 RSI Index** (`27.41%`, scoring `0` on the post-training task). Weakest comparisons vs Hydrogen: Code Migration (`-19.5 pp`), Tax Agent Bench (`-7.8 pp`), and Terminal-Bench 4.1 (`46.97%` vs `53.54%`).

- **BenchLM (December 20, 2026):** **81.1/100** (**#10 of 226** public; #10 of 153 verified) at `247 tok/s`, led by **Knowledge #7** (`80.5`), **Agentic #9** (`86.2`), **Multimodal #9** (`80.0`), and **Coding #15** (`80.2`). Source-verified runs: **FrontierSWE v2** `55.2%` (vs Claude Fable 5.2 `69.9%`), **CursorBench 4.1** `57.4%` (vs [GPT-6.3 Astra](/glossary/gpt-6-3-astra) `67.7%`), **Terminal-Bench 4.1** `60.60%` (vs GPT-6.3 Astra `68.20%`), and **FrontierCode 2.0** effort sweep in Antigravity CLI (Cognition): `low` `7.9%` (`$0.27`/task), `medium` `22.3%` (`$0.63`), `high` `32.9%` (`$1.11`), and `xhigh` `37.0%` (`$1.24`).

## Pricing and consumption tiers

Google Cloud Model Garden lists the following per-million-token USD rates for Gemini Helium (note Non-global `us` endpoints carry a 10% regional uplift):

| Tier | Region | Input | Output (incl. thinking) | Cache read (implicit) | Cache write (eff. Jan 12, 2027) |
| --- | --- | ---: | ---: | ---: | ---: |
| Standard PayGo | Global | $1.50 | $7.50 | $0.075 | $1.875 |
| Standard PayGo | Non-global (`us`) | $1.65 | $8.25 | $0.0825 | $2.0625 |
| Batch / Deferred | Global | $0.75 | $3.75 | $0.0375 | $0.9375 |
| Batch / Deferred | Non-global (Batch only) | $0.825 | $4.125 | $0.04125 | $1.03125 |
| Priority PayGo | Global | $2.70 | $13.50 | $0.135 | $3.375 |
| Priority PayGo | Non-global (`us`) | $2.97 | $14.85 | $0.1485 | $3.7125 |

- **Free tier & grounding:** Google AI Studio offers a free tier for testing (where prompts may be used to improve Google products; grounding is unavailable). Paid Search and Maps grounding include 5,000 free queries/month shared across Gemini 3+ models, then `$14 per 1,000` queries (Search capped at 1,500/day on AI Studio).
- **Deferred tier advantage:** Global endpoints support Google Cloud's **Deferred** tier for asynchronous discounted work — unlike Gemini 4 Hydrogen, which does not support Deferred.
- **Long-output timeout billing:** Completions exceeding 32K tokens bill retrievable token usage even if the request fails due to client or server timeouts (effective November 13, 2026).

## Safeguards and Frontier Safety assessment

Gemini Helium's December 2026 model card and Safety & Security Report document both standard deployment safety deltas (vs Gemini 3.8 Flash) and Frontier Safety Framework (FSF) testing:

- **Safety deltas vs Gemini 3.8 Flash:** Image-to-Text Safety `+3.50pp`, Text-to-Text Safety `0.00pp`, Multilingual Safety `-0.40pp`, Tone `-2.00pp` (published as `--2.00pp` in the model card table), and Unjustified Refusals `-6.00pp` (lower is better).
- **Prompt injection and alignment:** On Gray Swan's **Indirect Prompt Injection Benchmark 2.0**, Helium records **1.3% ASR@15** (vs `3.7%` for Hydrogen and `3.1%–9.0%` for class peers). On Gray Swan biological red-teaming, successful attacks dropped ~3× relative to Hydrogen while benign graduate-level science refusals fell to `3.9%` (vs `6.3%`). Internal agentic evaluations report `1.2%` coding shortcuts (vs `3.2%` for Hydrogen) and misaligned actions in `<1 in 1,000` multi-step runs.
- **Frontier Safety Framework (FSF):** In a Material Capability Change (MCC) review relative to Gemini 4 Argon, Helium's general capability increase fell below the MCC threshold. Following targeted evaluations, Google **could not rule out** the **Biological Uplift CCL** or **Cybersecurity Uplift CCL** (and made no rule-out determination on Stealth & Situational Awareness TCL), while Chemical/Radiological/Nuclear TCL, Harmful Manipulation CCL, and ML R&D Automation/Acceleration CCLs were **not reached** (carried forward from Argon).

## API behavior and migration notes

Developers migrating from `gemini-4-hydrogen` or `gemini-3.8-flash` to `gemini-helium` should check five API behaviors:

- **Five thinking levels:** Set `generation_config.thinking_level` to `minimal`, `low`, `medium`, `high` (default), or `xhigh` — do not send `thinking_budget`, which triggers HTTP `400` (`INVALID_ARGUMENT`).
- **`AUTO` video processing default:** Unspecified video parts default to `"auto"` on synchronous calls (routing short clips to `STATIC` and long videos to `AGENTIC` for up to 88% token savings). Requests with `background: true` fall back to `"static"` unless `"processing": "auto"` is set explicitly.
- **Page-image-only PDF default:** Omitting PDF `processing` options sends rendered 288 DPI `page_image` layers only; pass `content_layers: ["page_image", "page_text"]` to retrieve raw extracted text (additional tokens billed).
- **Implicit caching only:** Remove `cachedContents` / `caches.create` calls; implicit caching applies automatically on shared prefixes ≥ 4,096 tokens with a 95% read discount (`$0.075` / 1M Global).
- **Native tool declarations & replay state:** Always declare tools with native [tool calling](/glossary/tool-calling) or structured output schemas instead of prompting raw JSON tool syntax. Use `previous_interaction_id` for stateful multi-turn calls, or resend all `thought`, `processing_call`, and `processing_result` steps verbatim in stateless `step_list` mode.

## Applications and workflow fit

Gemini Helium is well suited for:

- **Parallel subagent execution and Orchestrator workers:** Fast code edits, file lookups, test verification, and 10–25+ parallel [AI agent](/glossary/ai-agent) workers planned by [Gemini 4 Neon](/glossary/gemini-4-neon) or [Gemini 4 Carbon](/glossary/gemini-4-carbon).
- **Latency-sensitive automation and enterprise research:** Legal/finance document audits (Vals Legal `#4`, AA-Briefcase `1,753 Elo`), multi-step workflow automation (`52.0%` Zapier AutomationBench v1.5), and long-context synthesis (`86.8%` GraphWalks 256k–1M).
- **Mixed-length video and Office document pipelines:** Native `.docx`/`.pptx`/`.xlsx`/`.odt` ingestion plus `AUTO` static/agentic video sampling.

It is less suited for:

- **Workloads where Hydrogen still leads in independent testing:** Vals AI Code Migration (`-19.5 pp`), Tax Agent Bench (`-7.8 pp`), and certain Terminal-Bench 4.1 configurations — replay your own eval suite before retiring `gemini-4-hydrogen`.
- **Ultra-low-cost sub-second classification** (better served by Flash-Lite) or **deep Frontier security/exploit research** (reserved for [Gemini Titanium](/glossary/gemini-titanium) under Fairwind Beacon).

## Bottom line

Gemini Helium delivers a pragmatic upgrade over Gemini 4 Hydrogen at the exact same $1.50/$7.50 Global standard pricing: it lifts Artificial Analysis Intelligence Index v5.1 to `55` at `xhigh` (`50` at `high`), jumps nearly 28 points on GraphWalks long-context retrieval (`86.8%`), introduces `minimal` thinking and Global Deferred-tier support, and finishes Vals Index tasks **3.5x faster** than Hydrogen (`9.2` vs `32.2` minutes). Because Vals AI shows trade-offs on Code Migration, Tax Agent Bench, and Terminal-Bench 4.1 — and AA measures high token verbosity at `xhigh` — teams should benchmark `medium`, `high`, and `xhigh` on their own prompts before switching production traffic wholesale.$body$::text AS body
)
INSERT INTO content_items (
  id, kind, slug, parent_slug, path, title, summary, body, blocks, sources, metadata,
  cover_image_url, cover_image_alt, status, published_at, sort_order
)
SELECT
  'glossary:gemini-helium',
  'glossary',
  'gemini-helium',
  '',
  'glossary/gemini-helium',
  'Gemini Helium',
  'Google DeepMind''s Dec 18, 2026 fast frontier model (gemini-helium), adapted from Gemini 4 Hydrogen with 1M context, 5 thinking levels, AA Index v5.1 score 55 at xhigh, and $1.50/$7.50 pricing.',
  gemini_helium_entry.body,
  jsonb_build_array(jsonb_build_object('id', 'markdown-1', 'type', 'markdown', 'content', gemini_helium_entry.body)),
  jsonb_build_array(
    jsonb_build_object('title', 'Introducing Gemini Helium', 'url', 'https://blog.google/innovation-and-ai/models-and-research/gemini-models/introducing-gemini-helium/'),
    jsonb_build_object('title', 'Gemini Helium Model Card', 'url', 'https://deepmind.google/models/model-cards/gemini-helium/'),
    jsonb_build_object('title', 'Gemini Helium Model Evaluation — Approach, methodology & results', 'url', 'https://deepmind.google/models/evals-methodology/gemini-helium'),
    jsonb_build_object('title', 'What''s new in Gemini Helium (Google AI Studio)', 'url', 'https://aistudio.google.com/docs/whats-new-gemini-helium'),
    jsonb_build_object('title', 'Gemini Helium | Google Cloud Platform documentation', 'url', 'https://docs.cloud.google.com/gemini/platform/models/gemini/helium'),
    jsonb_build_object('title', 'Gemini Helium: Intelligence, Performance & Price Analysis (Artificial Analysis)', 'url', 'https://artificialanalysis.ai/models/gemini-helium'),
    jsonb_build_object('title', 'Gemini Helium Benchmarks, Cost and Capabilities (Vals AI)', 'url', 'https://www.vals.ai/models/google_gemini-helium'),
    jsonb_build_object('title', 'Gemini Helium Benchmarks, Pricing & Speed (BenchLM)', 'url', 'https://benchlm.ai/models/gemini-helium')
  ),
  jsonb_build_object(
    'category', 'Models & Architectures',
    'relatedTerms', jsonb_build_array(
      'gemini-4-hydrogen',
      'gemini-4-neon',
      'gemini-4-carbon',
      'gemini-4-argon',
      'gemini-titanium',
      'gpt-6-1-terra',
      'claude-sonnet-5-5',
      'gpt-6-3-astra',
      'google-deepmind',
      'large-language-model',
      'context-window',
      'ai-agent',
      'agentic-ai',
      'agent-harness',
      'tool-calling',
      'benchmark',
      'api'
    ),
    'seoDescription', 'Gemini Helium model card: Google DeepMind''s Dec 2026 model (gemini-helium), 1M context, 5 thinking levels, benchmarks, and $1.50/$7.50 pricing.',
    'seoKeywords', jsonb_build_array(
      'Gemini Helium',
      'gemini-helium',
      'Gemini 4 Helium',
      'Gemini Helium model card',
      'Gemini Helium benchmarks',
      'Gemini Helium pricing',
      'Gemini Helium context window',
      'Gemini Helium vs Gemini 4 Hydrogen',
      'Google DeepMind Gemini Helium',
      'Gemini Helium thinking levels'
    )
  ),
  NULL,
  NULL,
  'published',
  DATE '2026-12-18',
  0
FROM gemini_helium_entry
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
    WHEN COALESCE(metadata->'relatedTerms', '[]'::jsonb) @> '["gemini-helium"]'::jsonb
      THEN metadata
    ELSE jsonb_set(
      COALESCE(metadata, '{}'::jsonb),
      '{relatedTerms}',
      COALESCE(metadata->'relatedTerms', '[]'::jsonb) || jsonb_build_array('gemini-helium'),
      true
    )
  END,
  updated_at = NOW()
WHERE kind = 'glossary'
  AND slug IN ('gemini-4-hydrogen', 'gemini-4-neon', 'gemini-4-carbon', 'gemini-4-argon', 'gemini-titanium', 'google-deepmind')
  AND parent_slug = '';

INSERT INTO models (
  slug, name, developer, release_date, ga_date, access, family,
  comparison_data, sources, notes, metadata, verified_at, updated_at
)
VALUES (
  'gemini-helium',
  'Gemini Helium',
  'Google DeepMind',
  DATE '2026-12-18',
  DATE '2026-12-18',
  'proprietary',
  'Gemini 4',
  $specs${
    "Developer": "Google DeepMind",
    "Release date": "2026-12-18",
    "API model ID": "gemini-helium",
    "Context window": "1M tokens (1,048,576 unified input, thinking, and output)",
    "Max output": "65,536 tokens default synchronous (API/Cloud docs; model card summary mentions 128K) / up to 1M via background long decode",
    "Knowledge cutoff": "Mar 2026",
    "Reasoning / effort": "Five configurable thinking levels: minimal, low, medium, high (default), xhigh (thinking_budget returns HTTP 400)",
    "Input / 1M tokens": "$1.50 (Global) / $1.65 (Non-global us)",
    "Cached input / 1M": "$0.075 implicit cache read (95% discount, >= 4,096 tokens; no explicit caching)",
    "Cache write / 1M": "$1.875 Global / $2.0625 Non-global (effective Jan 12, 2027)",
    "Output / 1M tokens": "$7.50 (Global) / $8.25 (Non-global us), incl. thinking tokens",
    "Batch / flex discount": "50% discount: $0.75 input / $3.75 output / $0.0375 cache read Global (Deferred tier supported on Global endpoints)",
    "Long-context surcharge": "None (unified 1M window); 32K+ outputs bill retrievable tokens on timeout",
    "Text input": "Yes",
    "Image / vision input": "Yes (up to 3,000 images/docs combined, 1,120 default tokens)",
    "Audio input": "Yes (up to 1,000 files, ~8.4 hours or 1M tokens)",
    "Video input": "Yes (up to 10 videos, ~45 min w/ audio or ~1 hr silent; AUTO static/agentic processing)",
    "File / document input": "Yes (PDF page_image default, MS Office docx/pptx/xlsx, OpenDocument odt/odp/ods)",
    "Text output": "Yes",
    "Image output": "No",
    "Audio output": "No",
    "Video output": "No",
    "Tool / function calling": "Yes (function calling, structured outputs, code execution, file search, tool retrieval, Search/Maps grounding, URL context)",
    "Computer use": "Yes",
    "Terminal-Bench 4.1": "60.0% cheating-adjusted (DeepMind) / 61.6% (AA xhigh) / 60.60% (BenchLM) / 46.97% (Vals AI high)",
    "Terminal-Bench-Science 0.1": "61.0% (DeepMind) / 59.0% (AA xhigh)",
    "SWE-sweep": "18.9% (Antigravity CLI) / 9.1% (mini-SWE)",
    "Agents' Last Exam": "74.3% (v1.1, ALE-Claw)",
    "AutomationBench": "52.0% (v1.5 Pass^5, Zapier) / 85.2% (AutomationBench-AA v1.5)",
    "HLE-Diamond": "64.7% (AA xhigh)",
    "GraphWalks": "86.8% (256k-1M BFS F1)",
    "FrontierSWE v2": "55.2% (BenchLM)",
    "FrontierCode 2.0": "37.0% xhigh (Cognition Antigravity CLI) / 40.2% (FrontierCode-AA 2.0)",
    "API access": "Yes (Gemini API, Google AI Studio free & paid tiers, Google Cloud Gemini platform global/us)",
    "Product access": "Gemini API + Google AI Studio + Google Antigravity + Gemini app + AI Mode in Search (Pro/Ultra) + Workspace",
    "Weights / license": "Proprietary; hosted cloud API",
    "Primary focus": "Fast frontier reasoning, high-volume coding, parallel subagent swarms, Office/video workflows, and enterprise automation",
    "Efficiency / generation change": "Adapted from Gemini 4 Hydrogen at same $1.50/$7.50 Global rate; >40% fewer output tokens at default high, 243-248 tok/s on AA, Global Deferred tier added, 3.5x faster per Vals Index task (9.2 vs 32.2 min)",
    "Safety / approvals": "Gray Swan IPI 2.0: 1.3% ASR@15 (vs 3.7% Hydrogen); ~3x fewer bio red-team successes; Biological and Cybersecurity Uplift CCLs cannot be ruled out under FSF"
  }$specs$::jsonb,
  $sources$[
    {"title": "Introducing Gemini Helium", "url": "https://blog.google/innovation-and-ai/models-and-research/gemini-models/introducing-gemini-helium/"},
    {"title": "Gemini Helium Model Card", "url": "https://deepmind.google/models/model-cards/gemini-helium/"},
    {"title": "Gemini Helium Model Evaluation — Approach, methodology & results", "url": "https://deepmind.google/models/evals-methodology/gemini-helium"},
    {"title": "What's new in Gemini Helium (Google AI Studio)", "url": "https://aistudio.google.com/docs/whats-new-gemini-helium"},
    {"title": "Gemini Helium | Google Cloud Platform documentation", "url": "https://docs.cloud.google.com/gemini/platform/models/gemini/helium"},
    {"title": "Gemini Helium: Intelligence, Performance & Price Analysis (Artificial Analysis)", "url": "https://artificialanalysis.ai/models/gemini-helium"},
    {"title": "Gemini Helium Benchmarks, Cost and Capabilities (Vals AI)", "url": "https://www.vals.ai/models/google_gemini-helium"},
    {"title": "Gemini Helium Benchmarks, Pricing & Speed (BenchLM)", "url": "https://benchlm.ai/models/gemini-helium"}
  ]$sources$::jsonb,
  'Google DeepMind''s December 18, 2026 fast frontier model (gemini-helium), adapted from Gemini 4 Hydrogen with unified 1M context, 5 thinking levels (minimal to xhigh), AUTO video processing, and $1.50/$7.50 Global pricing (plus Global Deferred tier). Scores 55 on Artificial Analysis Intelligence Index v5.1 at xhigh (50 at high, 243 tok/s), 63.55% (#10) on Vals Index at high (9.2 min/task vs 32.2 min for Hydrogen), and 81.1/100 (#10 of 226) on BenchLM.',
  '{"launch_stage": "ga", "default_effort": "high", "supersedes": "gemini-4-hydrogen", "verification_pass": "gemini-helium-2026-12-18"}'::jsonb,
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
  {"id":"tq-20261218-geminihelium-aa-index-v51-xhigh","model_slug":"gemini-helium","category":"knowledge","benchmark_name":"Artificial Analysis Intelligence Index","benchmark_version":"v5.1","score_numeric":55,"score_display":"55","score_unit":"index","tools":true,"reasoning_effort":"xhigh","harness":"Artificial Analysis","evaluator":"Artificial Analysis","evaluation_date":"2026-12-18","source":"https://artificialanalysis.ai/models/gemini-helium","notes":"Xhigh thinking score (50 high, 40 medium, 25 low, 21 minimal). Avg 11.4 min/task, 243 tok/s, $3.80/task, 166k output tokens/task."},
  {"id":"tq-20261218-geminihelium-aa-briefcase","model_slug":"gemini-helium","category":"professional","benchmark_name":"AA-Briefcase v1.1","benchmark_version":null,"score_numeric":1753,"score_display":"1753 Elo","score_unit":"elo","tools":true,"reasoning_effort":"xhigh","harness":"Artificial Analysis","evaluator":"Artificial Analysis","evaluation_date":"2026-12-18","source":"https://artificialanalysis.ai/models/gemini-helium","notes":"#4 overall at xhigh (+190 Elo over Gemini 4 Hydrogen)."},
  {"id":"tq-20261218-geminihelium-automationbench-aa","model_slug":"gemini-helium","category":"agentic_computer_use","benchmark_name":"AutomationBench-AA","benchmark_version":"v1.5","score_numeric":85.2,"score_display":"85.2%","score_unit":"percent","tools":true,"reasoning_effort":"xhigh","harness":"Artificial Analysis","evaluator":"Artificial Analysis","evaluation_date":"2026-12-18","source":"https://artificialanalysis.ai/models/gemini-helium","notes":"Artificial Analysis AutomationBench-AA v1.5 evaluation at xhigh."},
  {"id":"tq-20261218-geminihelium-hle-diamond","model_slug":"gemini-helium","category":"math_reasoning","benchmark_name":"HLE-Diamond","benchmark_version":null,"score_numeric":64.7,"score_display":"64.7%","score_unit":"percent","tools":false,"reasoning_effort":"xhigh","harness":"Artificial Analysis","evaluator":"Artificial Analysis","evaluation_date":"2026-12-18","source":"https://artificialanalysis.ai/models/gemini-helium","notes":"Artificial Analysis leaderboard score at xhigh (+5.9 points over Hydrogen)."},
  {"id":"tq-20261218-geminihelium-terminalbench41-aa","model_slug":"gemini-helium","category":"coding","benchmark_name":"Terminal-Bench 4.1","benchmark_version":null,"score_numeric":61.6,"score_display":"61.6%","score_unit":"percent","tools":true,"reasoning_effort":"xhigh","harness":"Artificial Analysis","evaluator":"Artificial Analysis","evaluation_date":"2026-12-18","source":"https://artificialanalysis.ai/models/gemini-helium","notes":"Artificial Analysis xhigh score; DeepMind self-computed cheating-adjusted score is 60.0%, BenchLM is 60.60%, and Vals AI high-effort score is 46.97%."},
  {"id":"tq-20261218-geminihelium-swesweep-agcli","model_slug":"gemini-helium","category":"coding","benchmark_name":"SWE-sweep","benchmark_version":"Antigravity CLI","score_numeric":18.9,"score_display":"18.9%","score_unit":"percent","tools":true,"reasoning_effort":"xhigh","harness":"Antigravity CLI","evaluator":"Google DeepMind","evaluation_date":"2026-12-18","source":"https://deepmind.google/models/evals-methodology/gemini-helium","notes":"Self-computed with parallel subagents (vs 13.5% Hydrogen); mini-SWE 100-task score is 9.1%."},
  {"id":"tq-20261218-geminihelium-ale-v11","model_slug":"gemini-helium","category":"agentic_computer_use","benchmark_name":"Agents' Last Exam","benchmark_version":"v1.1","score_numeric":74.3,"score_display":"74.3%","score_unit":"percent","tools":true,"reasoning_effort":"xhigh","harness":"ALE-Claw","evaluator":"Google DeepMind","evaluation_date":"2026-12-18","source":"https://deepmind.google/models/evals-methodology/gemini-helium","notes":"122-task rubric average (5-hour window) vs 67.3% for Gemini 4 Hydrogen."},
  {"id":"tq-20261218-geminihelium-automationbench-v15","model_slug":"gemini-helium","category":"agentic_computer_use","benchmark_name":"AutomationBench","benchmark_version":"v1.5","score_numeric":52.0,"score_display":"52.0%","score_unit":"percent","tools":true,"reasoning_effort":"xhigh","harness":"Zapier","evaluator":"Zapier","evaluation_date":"2026-12-18","source":"https://deepmind.google/models/evals-methodology/gemini-helium","notes":"Pass^5 headline rate across 100 tasks from Zapier AutomationBench v1.5.3 leaderboard."},
  {"id":"tq-20261218-geminihelium-graphwalks","model_slug":"gemini-helium","category":"knowledge","benchmark_name":"GraphWalks (256k-1M)","benchmark_version":null,"score_numeric":86.8,"score_display":"86.8%","score_unit":"percent","tools":false,"reasoning_effort":"xhigh","harness":null,"evaluator":"Google DeepMind","evaluation_date":"2026-12-18","source":"https://deepmind.google/models/evals-methodology/gemini-helium","notes":"200 long-context BFS problems (256k to 1M tokens), F1 score (+28.3 points vs Gemini 4 Hydrogen 58.5%)."},
  {"id":"tq-20261218-geminihelium-vals-index","model_slug":"gemini-helium","category":"professional","benchmark_name":"Vals Index","benchmark_version":null,"score_numeric":63.55,"score_display":"63.55%","score_unit":"percent","tools":true,"reasoning_effort":"high","harness":"Vals AI","evaluator":"Vals AI","evaluation_date":"2026-12-18","source":"https://www.vals.ai/models/google_gemini-helium","notes":"Ranks #10 of 37 at default high reasoning (9.2 min/task vs 32.2 min for Gemini 4 Hydrogen at 67.30%)."},
  {"id":"tq-20261218-geminihelium-frontierswe-v2","model_slug":"gemini-helium","category":"coding","benchmark_name":"FrontierSWE v2","benchmark_version":null,"score_numeric":55.2,"score_display":"55.2%","score_unit":"percent","tools":true,"reasoning_effort":"high","harness":null,"evaluator":"BenchLM","evaluation_date":"2026-12-20","source":"https://benchlm.ai/models/gemini-helium","notes":"Source-verified leaderboard entry via BenchLM (Proximal FrontierSWE v2)."},
  {"id":"tq-20261218-geminihelium-grayswanipi2","model_slug":"gemini-helium","category":"other","benchmark_name":"Gray Swan Indirect Prompt Injection Benchmark","benchmark_version":"2.0","score_numeric":1.3,"score_display":"1.3%","score_unit":"percent","tools":true,"reasoning_effort":"high","harness":null,"evaluator":"Google DeepMind","evaluation_date":"2026-12-18","source":"https://blog.google/innovation-and-ai/models-and-research/gemini-models/introducing-gemini-helium/","notes":"Lower is better: ASR@15 over 15 prompt injection attempts (vs 3.7% for Gemini 4 Hydrogen and 3.1%-9.0% for class peers)."}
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

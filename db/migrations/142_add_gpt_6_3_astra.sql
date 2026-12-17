-- Add GPT-6.3 Astra to the glossary and model catalog.
--
-- Source: OpenAI's December 11, 2026 launch announcement, the gpt-6.3-astra API
-- model and guide documentation (audio understanding, video understanding,
-- persistent reasoning, reasoning effort, and pricing), the GPT-6.3 Astra
-- System Card, and independent evaluations by Artificial Analysis and Vals AI.
--
-- Key changes and caveats carried in the body so the rendered model card retains
-- full technical nuance:
-- 1. Retains GPT-6.2 Astra's $8/$40 per 1M token pricing ($0.40 cached) while
--    adding native audio input, native video understanding (video_read), and
--    beta 24-hour Persistent mode, alongside 25% faster serving and 3x ChatGPT quota.
-- 2. Does not support Pro reasoning mode, Ultrafast mode, or Flex processing.
-- 3. Preparedness ratings stay Critical for Cybersecurity (90.0% Chrome ACE on
--    ExploitBench Internal Port) and High for Bio/Chem and AI Self-Improvement
--    (89.43% NanoGPT time saved); third-party safety evals were deferred.

WITH gpt_6_3_astra_entry AS (
  SELECT $body$GPT-6.3 Astra is OpenAI's December 2026 frontier flagship [large language model](/glossary/large-language-model) for complex software and physical engineering, visual design, scientific research, and long-horizon [AI agent](/glossary/ai-agent) workflows. Released on December 11, 2026 as the API model `gpt-6.3-astra`—just 24 days after [GPT-6.2 Astra](/glossary/gpt-6-2-astra)—it succeeds GPT-6.2 Astra at the top of OpenAI's GPT-6 lineup. While retaining the same $8/$40 per million token list pricing, GPT-6.3 Astra adds native audio and video understanding, introduces a beta Persistent mode capable of working on a single task for up to 24 hours, serves tokens 25% faster in the API, and expands usage limits by 3x for ChatGPT Plus, Pro, and Business subscribers.

For everyday users, GPT-6.3 Astra is rolling out across ChatGPT (Plus, Pro, Business, Edu, and Enterprise) and Codex, where users can upload audio or video directly and toggle Persistent mode in settings. For developers, `gpt-6.3-astra` is a proprietary hosted model supporting text, image, audio, and video inputs (with text, structured JSON, and tool calls as outputs), mandatory adaptive reasoning across fixed effort tiers (`low`, `medium`, `high`, `xhigh`, `max`) or deadline-based persistent reasoning, and full tool orchestration through the Responses API.

## Core profile

| Specification | GPT-6.3 Astra |
| --- | --- |
| Developer | OpenAI |
| Release date | December 11, 2026 |
| API model ID | `gpt-6.3-astra` |
| Model family | GPT-6 (succeeds GPT-6.2 Astra) |
| Context window | 1,050,000 tokens |
| Maximum input | 922,000 tokens |
| Maximum output | 128,000 tokens |
| Knowledge cutoff | May 18, 2026 |
| Input modalities | Text, images, native audio (`input_audio`), and native video (`video_read` tool) |
| Output modalities | Text (including code, structured JSON, tool calls) |
| Reasoning / effort | Adaptive thinking (always on); `low`, `medium` (default), `high`, `xhigh`, `max`, plus beta 24h Persistent mode |
| Unsupported modes | `none` reasoning effort, `pro` reasoning mode, `ultrafast` service tier, Flex processing, fine-tuning, predicted outputs |
| API endpoints | Responses API (`v1/responses`, full tool surface), Chat Completions (`v1/chat/completions`), Batch (`v1/batch`) |
| Tool integration | `web_search`, `video_read`, `file_search`, `image_generation`, `code_interpreter`, `hosted_shell`, `apply_patch`, `skills`, `computer_use`, `mcp`, `tool_search`, `clock` |
| Structured outputs | Supported (`json_schema` with `strict: true`) |
| Standard pricing (1M) | $8.00 base input / $40.00 base output (up to 272K input tokens) |
| Prompt cache reads | $0.40 per million tokens (95% discount) |
| Cache writes | $10.00 (30-min retention) / $20.00 (12-hour retention) |
| Batch / background | Batch API 50% off ($4.00 input / $20.00 output); 2h/8h background windows 30%/40% off Standard |
| Fast mode | Supported at 2x Standard rates ($16.00 input / $80.00 output / $0.80 cached) |
| Long-context surcharge | Prompts over 272K input tokens billed at 2x input/cache ($16.00/$0.80) and 1.5x output ($60.00) for the full request |
| Availability | OpenAI API, Google Cloud, ChatGPT (Plus, Pro, Business, Edu, Enterprise), Codex |
| Downloadable weights | Proprietary; hosted cloud API |

The 1.05M-token [context window](/glossary/context-window) bounds the total volume of conversation history, codebase files, multimodal inputs, reasoning traces, and tool outputs retained during an [inference](/glossary/inference) pass, capped at 922,000 input tokens and 128,000 output tokens per request. OpenAI also applies GPT-6.3 Astra to specialized vertical configurations, including *Astra for Law* and *GPT-6.3 Astra Healthcare* (`gpt-6.3-astra-healthcare`).

## Lineup positioning and generation changes

Within late-2026 frontier models, GPT-6.3 Astra addresses both feature parity and developer usability:

- **Versus GPT-6.2 Astra:** GPT-6.3 Astra replaces [GPT-6.2 Astra](/glossary/gpt-6-2-astra) after 24 days at the same $8.00/$40.00 per million token price ($0.40 cached input). Beyond adding native audio, `video_read` video understanding, and 24-hour Persistent mode, OpenAI overhauled collaboration and coding steerability—reviewers preferred GPT-6.3 Astra website designs over 6.2 Astra in nearly four out of five comparisons across 855 prompts—while increasing API serving speeds by 25% and ChatGPT Plus/Pro/Business quotas by 3x. GPT-6.3 Astra drops GPT-6.2 Astra's `ultrafast` service tier and `pro` reasoning mode in favor of Fast mode and Persistent mode.
- **Versus GPT-6.2 Sol:** [GPT-6.2 Sol](/glossary/gpt-6-2-sol) remains OpenAI's high-throughput workhorse at $2.00/$10.00 per million tokens ($0.10 cached reads). Sol is 75% cheaper on standard tokens and 4x cheaper on cache reads, making it the cost-efficient choice for routine coding loops, whereas GPT-6.3 Astra leads on complex reasoning, multi-hour Persistent execution, physical/3D engineering, and audio/video perception.
- **Versus Claude Fable 5.2:** [Claude Fable 5.2](/glossary/claude-fable-5-2) shares the same $8.00/$40.00 base token price ($0.20 cached reads). On Artificial Analysis Intelligence Index v5.0.2, Fable 5.2 holds a 1-point edge (65 vs 64 at max effort), while GPT-6.3 Astra completes Index tasks at roughly one-quarter the cost ($6.13 vs $26.54) by generating about 6x fewer output tokens (44.6k vs ~275k). On Vals Index v2.3, GPT-6.3 Astra leads 71.74% to 70.35%.
- **Versus Gemini 4 Neon:** Google DeepMind's [Gemini 4 Neon](/glossary/gemini-4-neon) lists at $3.00/$15.00 per million tokens ($0.15 cached reads) and already supported native audio and video. GPT-6.3 Astra outscores Neon across OpenAI's launch evaluations (71.7% vs 69.8% on Vals Index v2.3, 67.3% vs 61.2% on Terminal-Bench 4.1, 89.6% vs 75.8% on Vals Code Migration v1.1), while Neon remains cheaper per token and leads on Artificial Analysis's Coding Agent Index (59 with Antigravity CLI vs Astra's 55 with Codex) and AutomationBench-AA (79% vs 76%).

## Native audio, video understanding, and Persistent mode

Three architectural and API capabilities distinguish GPT-6.3 Astra from earlier GPT-6 models:

- **Native audio understanding:** In the Responses API (`input_audio`), ChatGPT, and Codex, Astra processes speech, music, and background sounds directly rather than relying on an intermediate speech-to-text transcript. It supports `.wav`, `.mp3`, `.m4a`, `.webm`, `.ogg`, and raw mono 16-bit PCM (8,000–48,000 Hz) up to 20 minutes per recording (100 MiB via the Files API or 50 MiB inline data URL), subject to a 64 MiB decoded-audio cap per request. Audio consumes roughly 600 context tokens per minute and is billed at 20 input tokens per second (1,200 billable tokens per minute, reflecting a 2x audio multiplier).
- **Agentic video understanding (`video_read`):** Using the Responses API `video_read` tool (either server-hosted via the Files API or client-side where your application supplies requested clips), Astra encodes video frames jointly to cut token consumption and autonomously decides when to inspect short intervals at higher frame rates or replay audio segments. On LVBench (hour-long video Q&A), OpenAI reports 90.6% accuracy at $0.26 per answer, cutting estimated per-answer cost by about 95% compared to GPT-6.2 Astra's $5.11 (89.5% accuracy).
- **Persistent mode (beta, up to 24 hours):** Enabled in Codex settings (via the `∞` button next to the reasoning slider) or in the Responses API by omitting `reasoning.effort`, passing the hosted `clock` tool, and setting `reasoning.experimental.persistent.deadline` to `"24h"`, Persistent mode lets Astra work autonomously across tool calls for up to 24 hours. The API emits `reasoning_deadline`, `current_time_reminder`, and `clock_call` items, supports mid-turn WebSocket steering (`response.steer`) and `configuration_update` deadline renewals, and records strong internal gains—reaching 78.5% on open mathematical research problems (13h, vs 67.3% at `max`) and 76.5% on KernelGen 1P v4 (19h, vs 60.8% at `max`). Persistent reasoning is not supported with the Conversations API, `truncation`, or multi-agent in the Responses API.

## Benchmark profile and independent evaluations

OpenAI's December 11, 2026 launch evaluations compare GPT-6.3 Astra (`max` effort unless noted) against [Claude Opus 5.5](/glossary/claude-opus-5-5), [Claude Fable 5.2](/glossary/claude-fable-5-2), and [Gemini 4 Neon](/glossary/gemini-4-neon), reporting both task score and estimated cost per task:

| Evaluation | GPT-6.3 Astra | Claude Fable 5.2 | Gemini 4 Neon | Claude Opus 5.5 |
| --- | ---: | ---: | ---: | ---: |
| Vals Index v2.3 (Professional) | **71.7%** ($15.94) | 70.4% ($17.93) | 69.8% ($7.36) | 68.6% ($24.93) |
| AA Intelligence Index v5.0.2 | 64.0 ($6.13) | **64.8** ($26.54) | 61.5 ($6.44) | 59.1 ($10.04) |
| Terminal-Bench 4.1 (Coding) | **67.3%** ($4.40) | 65.8% ($49.98) | 61.2% ($5.82) | 65.8% ($14.30) |
| FrontierCode-AA 2.0 (Coding) | 48.4% ($7.78) | **48.8%** ($43.37) | 44.4% ($8.65) | 46.9% ($13.46) |
| Vals Code Migration v1.1 | **89.6%** ($46.77) | 85.8% ($68.68) | 75.8% ($18.09) | 80.5% ($72.30) |
| Terminal-Bench-Science 0.1 | **78.9%** ($10.28) | 74.6% (—) | 70.5% (—) | 63.3% ($23.21) |
| Harvey LAB-AA v1.1 (Legal) | **17.5%** ($13.22) | 7.2% ($39.84) | 5.8% ($7.57) | 4.2% ($17.93) |
| Julius DeepFinance | **64.7%** ($5.99) | 62.0% ($37.77) | — | 54.8% ($8.63) |
| Data Science (OpenAI internal) | **51.0%** ($13.83) | 43.5% ($42.31) | 45.7% ($5.24) | 38.9% ($15.74) |

At `medium` effort on OpenAI's chart, GPT-6.3 Astra scores 57.2 on AA Intelligence Index v5.0.2 at $1.01 per task, outperforming Gemini 4 Neon (54.9 at $1.90) and Claude Opus 5.5 (48.3 at $2.45).

Independent testing by **Artificial Analysis** (December 11, 2026) reports detailed breakdowns across all six effort settings:

- **Intelligence Index v5.0.2:** GPT-6.3 Astra scores **64** at `max` (#2 of 111 models behind Claude Fable 5.2 at 65), **63** in `persistent` ($18.53/task, 24.0 min/task), **62** at `xhigh`, **61** at `high`, **57** at `medium`, and **43** at `low`. At `max`, it averages $6.13 and 12.3 minutes per task at 60 output tokens/second (44.6k output tokens per task).
- **Strengths:** Ranks #1 on Terminal-Bench-Science 0.1 at **83%** (ahead of GPT-6.2 Astra at 78%; 79% in `persistent`) and #1 on AA-3D at **1,360 Elo**. Hits **1,755 Elo** on AA-Briefcase v1.1 (+113 points over 6.2 Astra), **48%** on FrontierCode-AA 2.0 (rising to 55 on the Coding Agent Index in Codex, 5th place), **72%** on CritPt v2 Hard Subset, **74%** on HLE-Diamond (`max`; 74.6% `persistent`), and **88%** on MMMU-Pro.
- **Personality & [hallucination](/glossary/hallucination) trade-offs:** On AA-PersonalityBench, Warmth jumped from the 63rd to the 81st percentile and Imagination from the 59th to the 83rd, while keeping AI slop low (9th percentile). However, its AA-Omniscience v1.1 hallucination rate climbed 5 points to **64%** (36% non-hallucination rate at `max`, vs 59% for GPT-6.2 Astra and Claude Fable 5.2) because it abstains less frequently when uncertain, and AutomationBench-AA slipped 1 point to **76%**.

Independent testing by **Vals AI** (December 11, 2026) places GPT-6.3 Astra **#1 of 31 models** on **Vals Index v2.3** at **71.74%** (`max`, $19.70/test, 56.6 min average, up from 66.91% for GPT-6.2 Astra):

- **Top rankings:** Ranks #1 on the Vals Science Index (**73.83%**), Terminal-Bench 4.1 (**71.72%**), Terminal-Bench-Science (**81.43%**), MysteryMechanism (**60.81%**), Vibe Code Bench v1.1.1 (**85.22%**), Code Migration v1.1 (**91.83%**), SRE-Bench (**82.06%**, solving 215/262 instances with zero refusals), EMB v1.1 (**78.23%**), and Autoform-Hard (**51 of 56** Lean proofs).
- **Where it trails:** Vals AI notes that Astra excels on verifiable tasks with runnable tests or proof checkers (median +1.7 pts above prior best) but trails on rubric- or answer-key-graded tasks without executable verification (median −5.1 pts), including SWE-bench Multimodal (43.1% vs 70.2% prior best), Tax Agent Bench (31.0% vs 54.9%), Public Benefits Bench (65.4% vs 76.9%), and HLAB (17.1% vs 27.9%).

## Pricing and cost efficiency

OpenAI lists the following per-million-token USD rates for `gpt-6.3-astra`, reviewed on December 11, 2026:

| Token or billing tier | Short context (<= 272K input) | Long context (> 272K input) | Batch API (50% off) | Fast mode (2x Standard) |
| --- | ---: | ---: | ---: | ---: |
| Input | $8.00 | $16.00 | $4.00 | $16.00 |
| Cached input reads | $0.40 | $0.80 | $0.20 | $0.80 |
| Cache write (30-min TTL) | $10.00 | $20.00 | $5.00 | $20.00 |
| Cache write (12-hour TTL) | $20.00 | $40.00 | $10.00 | $40.00 |
| Output (incl. reasoning) | $40.00 | $60.00 | $20.00 | $80.00 |

When total input tokens (including cached tokens) exceed 272,000, long-context rates apply to the entire request. Flex processing and Ultrafast mode are not supported on `gpt-6.3-astra`, while eligible asynchronous background requests receive a 30% discount for a 2-hour completion window or a 40% discount for an 8-hour completion window. Data residency and FedRAMP deployments each carry a 10% surcharge (capped at 10% combined for GPT-6.3 Astra), and Private Inference (alpha) adds 40% to standard token rates.

Because Persistent mode can reason and execute tools for hours, output token charges at $40.00 per million can accumulate quickly (Artificial Analysis measured $18.53 per Index task in persistent mode vs $6.13 at `max`), making spend caps and `max_output_tokens` essential for long-running jobs.

## Safeguards and system card profile

OpenAI's December 11, 2026 system card evaluates GPT-6.3 Astra under its Preparedness Framework, assigning the same risk ratings as GPT-6.2 Astra alongside updated mitigations:

- **Cybersecurity (Critical):** On SEC-Bench Pro, Astra reaches **89.89%** pass@1 (vs 86.75% on 6.2 Astra), retains **100%** mean capability credit on ExploitBench V8, and jumps to **90.0%** Chrome renderer arbitrary code execution pass@1 on ExploitBench Internal Port (June–August 2026), up from **60.0%** on 6.2 Astra. On Sandbox Bench, it solves **29.5%** of targets at standard budgets and **40.9%** in Persistent mode. Permissive reduced-refusal cyber access is restricted to organizations approved under Daybreak Red.
- **Biological and chemical (High):** Scores **96.59%** on GPQA Diamond (no tools) and **62.4% observed / 65.6% refusal-adjusted** on Multi-select Virology Troubleshooting. Trusted life-sciences access routes through GPT-Rosalind.
- **AI self-improvement (High):** Assessed below Critical using a more capable representative model in the same family as a proxy. On internal research engineering evaluations, GPT-6.3 Astra reaches **82.58%** on Internal Research Debugging, **90.04%** on KernelGen 1P (up from 76.92%), **89.43%** baseline training time saved on NanoGPT (up from 42.87% for 6.2 Astra and ahead of the 72.38% best human solution), **73.22%** on PostTrainBench Lite, and the **97.54th percentile** on MLE-Bench Revised.
- **Real-time monitoring and robustness:** OpenAI deploys external asynchronous misalignment monitoring across Codex, ChatGPT, and the Responses API (able to pause or stop runs and emit enterprise webhook alerts) and two-stage misuse monitoring (98.80% bio / 92.75% cyber first-stage recall). Multiturn jailbreak resistance rose to **88.4%** (up from 80.9%), held-out indirect prompt injection resistance is **99.66%** (though internal GPT-Red 2 model-generated suites fell slightly to 82.41% single / 59.03% five-attack), and private reasoning extraction in distillation tests stayed at 1.25% prior-turn / 0.00% same-turn.
- **Alignment and monitorability caveats:** Higher action persistence raised low-severity failure rates on Respecting Warnings (17.41% to **29.28%**) and AgentReplay (12.30% to **30.25%**, after removing an overfit SFT intervention), and lowered Conversation Replay compliance (80.6% to **77.0%**), even as Static Alignment Auditing improved (26.19% to **16.19%**) and OpenWorlds logged zero high-severity flags over 256M+ generated tokens. CoT-only monitorability dropped at ~300 CoT tokens (missing 19 of 30 Destructive Actions reversals vs 2 of 6 on 6.2 Astra), evaluation awareness remained elevated (27.26% in Deployment Simulation, with 8.19% oversight gaming), and OpenAI deferred publishing third-party safety evaluations of a more capable unnamed family model rather than reporting external tester evaluations of GPT-6.3 Astra directly.

## API and behavior changes

Teams migrating from `gpt-6.2-astra` to `gpt-6.3-astra` should account for several API updates:

- **Unsupported modes to remove:** Remove `reasoning.mode: "pro"` (default to standard mode) and switch `service_tier: "ultrafast"` to `"fast"` (or omit it) in both the Responses API and Agents API. Non-thinking mode (`reasoning.effort: "none"`) remains unsupported; fixed efforts span `low`, `medium`, `high`, `xhigh`, and `max`, while Persistent mode requires omitting `reasoning.effort` and including `{"type": "clock"}`.
- **Responses API for tools and media:** Advanced [tool calling](/glossary/tool-calling)—including `video_read`, code execution, hosted shell, web search, computer use, and MCP—plus native audio and video ingestion run through the Responses API (`v1/responses`).
- **Prefix stability:** As with GPT-6.2, modifying earlier conversation turns, system instructions, or tool definitions drops persisted reasoning items and reduces prompt cache hit rates; use append-only `configuration_update` and `additional_tools` items instead.
- **Concise prompting:** OpenAI advises stripping broad formatting or forced-summary boilerplate from system prompts when upgrading from 6.2, keeping only project conventions and explicit verification checks.

## Applications and workflow fit

GPT-6.3 Astra is well suited for workloads that combine multi-step verification with rich context:

- End-to-end repository migrations, multi-file engineering, and frontend UI/animation builds in Codex and the Responses API.
- Physical engineering and hardware workflows, including 3D-to-2D technical drawings, PCB layouts, and simulation refinement.
- Native audio and hour-long video analysis (call diagnostics, multimodal debugging, video-audio alignment) at much lower cost than frame-by-frame pipelines.
- Autonomous multi-hour optimization, shader/game iteration, and kernel engineering using beta Persistent mode under strict spend and sandbox controls.

For high-volume routine software engineering where cache efficiency dominates, [GPT-6.2 Sol](/glossary/gpt-6-2-sol) offers 75% lower base rates; for cost-sensitive multimodal tasks, [Gemini 4 Neon](/glossary/gemini-4-neon) provides strong speed and price-performance; and for rubric-graded document tasks or lowest non-coding [hallucination](/glossary/hallucination) rates, [Claude Fable 5.2](/glossary/claude-fable-5-2) remains closely competitive.

## Bottom line

GPT-6.3 Astra refines OpenAI's $8/$40 flagship tier within weeks of GPT-6.2 Astra by pairing steadier coding collaboration and 25% faster serving with native audio, agentic `video_read` video understanding, and beta 24-hour Persistent mode. Leading the Vals Index v2.3 (71.74%), Terminal-Bench-Science 0.1 (83% AA / 78.9% OpenAI), and placing second on the Artificial Analysis Intelligence Index (64) at roughly a quarter of Claude Fable 5.2's task cost, it sets a strong benchmark for verifiable engineering and multimodal agent workloads—provided teams pair long-horizon autonomy with spend limits, sandbox isolation, and independent verification on open-ended tasks.$body$::text AS body
)
INSERT INTO content_items (
  id, kind, slug, parent_slug, path, title, summary, body, blocks, sources, metadata,
  cover_image_url, cover_image_alt, status, published_at, sort_order
)
SELECT
  'glossary:gpt-6-3-astra',
  'glossary',
  'gpt-6-3-astra',
  '',
  'glossary/gpt-6-3-astra',
  'GPT-6.3 Astra',
  'OpenAI''s December 2026 frontier flagship model featuring a 1.05M context window, native audio and video understanding, beta 24-hour Persistent mode, and $8/$40 pricing.',
  gpt_6_3_astra_entry.body,
  jsonb_build_array(jsonb_build_object('id', 'markdown-1', 'type', 'markdown', 'content', gpt_6_3_astra_entry.body)),
  jsonb_build_array(
    jsonb_build_object('title', 'Introducing GPT-6.3 Astra', 'url', 'https://openai.com/index/introducing-gpt-6-3-astra/'),
    jsonb_build_object('title', 'GPT-6.3 Astra model documentation', 'url', 'https://developers.openai.com/api/docs/models/gpt-6.3-astra'),
    jsonb_build_object('title', 'GPT-6.3 Astra System Card', 'url', 'https://deploymentsafety.openai.com/gpt-6-3-astra'),
    jsonb_build_object('title', 'Artificial Analysis: GPT-6.3 Astra intelligence, performance, and pricing', 'url', 'https://artificialanalysis.ai/models/gpt-6-3-astra'),
    jsonb_build_object('title', 'Vals AI: GPT-6.3 Astra evaluation and Vals Index v2.3', 'url', 'https://www.vals.ai/blogs/gpt-6-3-astra-evaluation'),
    jsonb_build_object('title', 'OpenAI Persistent reasoning guide', 'url', 'https://developers.openai.com/api/docs/guides/persistent-reasoning')
  ),
  jsonb_build_object(
    'category', 'Models & Architectures',
    'relatedTerms', jsonb_build_array(
      'gpt-6-2-astra',
      'gpt-6-2-sol',
      'gpt-6-astra',
      'gpt-6-1-sol',
      'gpt-6-1-terra',
      'claude-fable-5-2',
      'claude-opus-5-5',
      'gemini-4-neon',
      'openai',
      'large-language-model',
      'context-window',
      'ai-agent',
      'agentic-ai',
      'agent-harness',
      'benchmark',
      'api'
    ),
    'seoDescription', 'GPT-6.3 Astra model card: OpenAI''s Dec 2026 flagship with 1.05M context, native audio and video, 24h Persistent mode, $8/$40 pricing, and benchmarks.',
    'seoKeywords', jsonb_build_array(
      'GPT-6.3 Astra',
      'GPT-6.3 Astra model card',
      'GPT-6.3 Astra benchmarks',
      'GPT-6.3 Astra pricing',
      'GPT-6.3 Astra context window',
      'GPT-6.3 Astra Persistent mode',
      'gpt-6-3-astra',
      'gpt-6.3-astra',
      'OpenAI GPT-6.3 Astra',
      'GPT-6.3 Astra vs Claude Fable 5.2'
    )
  ),
  NULL,
  NULL,
  'published',
  DATE '2026-12-11',
  0
FROM gpt_6_3_astra_entry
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
    WHEN COALESCE(metadata->'relatedTerms', '[]'::jsonb) @> '["gpt-6-3-astra"]'::jsonb
      THEN metadata
    ELSE jsonb_set(
      COALESCE(metadata, '{}'::jsonb),
      '{relatedTerms}',
      COALESCE(metadata->'relatedTerms', '[]'::jsonb) || jsonb_build_array('gpt-6-3-astra'),
      true
    )
  END,
  updated_at = NOW()
WHERE kind = 'glossary'
  AND slug IN ('gpt-6-2-astra', 'gpt-6-2-sol', 'gpt-6-astra', 'gpt-6-1-sol', 'gpt-6-1-terra', 'openai')
  AND parent_slug = '';

INSERT INTO models (
  slug, name, developer, release_date, ga_date, access, family,
  comparison_data, sources, notes, metadata, verified_at, updated_at
)
VALUES (
  'gpt-6-3-astra',
  'GPT-6.3 Astra',
  'OpenAI',
  DATE '2026-12-11',
  DATE '2026-12-11',
  'proprietary',
  'GPT-6',
  $specs${
  "Developer": "OpenAI",
  "Release date": "2026-12-11",
  "API model ID": "gpt-6.3-astra",
  "Context window": "1,050,000 tokens",
  "Max output": "128,000 tokens",
  "Knowledge cutoff": "May 18, 2026",
  "Reasoning / effort": "Always on; low / medium / high / xhigh / max, plus beta 24h Persistent mode (Responses API with clock tool). Non-thinking and pro modes unsupported",
  "Input / 1M tokens": "$8.00",
  "Cached input / 1M": "$0.40",
  "Cache write / 1M": "$10.00 (30-min retention) / $20.00 (12-hour retention)",
  "Output / 1M tokens": "$40.00",
  "Batch / flex discount": "Batch API 50% off standard ($4.00 input / $20.00 output); 2h/8h background windows 30%/40% off. Flex unsupported",
  "Long-context surcharge": "Prompts above 272K input tokens billed at 2x input and cache rates ($16.00/$0.80) and 1.5x output ($60.00) for the full request",
  "Text input": "Yes",
  "Image / vision input": "Yes (documents, screenshots, 3D assemblies, technical drawings)",
  "Audio input": "Yes (native audio understanding via Responses API up to 20 min; 20 input tokens/sec)",
  "Video input": "Yes (native video understanding via Responses API video_read tool)",
  "File / document input": "Yes, through Responses API file search and multimodal ingestion",
  "Text output": "Yes",
  "Image output": "No native image output; image generation available as a Responses API tool",
  "Audio output": "No",
  "Video output": "No",
  "Tool / function calling": "Yes, streaming, function calling, and strict structured outputs; Responses API supports full tool surface. Fine-tuning unsupported",
  "Computer use": "Yes, through the Responses API",
  "Terminal-Bench 4.1": "67.3% (OpenAI max) / 71.72% (Vals AI max)",
  "Terminal-Bench-Science 0.1": "78.9% (OpenAI max) / 83% (AA max)",
  "GPQA Diamond": "96.6% (no tools)",
  "FrontierCode 2.0": "48.4% (FrontierCode-AA 2.0)",
  "Code Migration": "89.6% (OpenAI) / 91.83% (Vals Code Migration v1.1)",
  "Harvey LAB-AA v1.1": "17.5%",
  "API access": "OpenAI API (gpt-6.3-astra) and Google Cloud; Fast mode at 2x Standard; Ultrafast unsupported",
  "Product access": "ChatGPT (Plus, Pro, Business, Edu, Enterprise; 3x usage vs 6.2) and Codex (incl. Persistent mode)",
  "Weights / license": "Proprietary",
  "Primary focus": "End-to-end software and physical engineering, native audio/video reasoning, 24-hour autonomous tasks, and professional analysis",
  "Long-horizon work": "Supports beta 24h Persistent mode in Codex and Responses API, with $0.40 cached input reads across 1.05M context",
  "Agent orchestration": "Responses API tools: web_search, video_read, file_search, image_generation, code_interpreter, hosted_shell, apply_patch, skills, computer_use, mcp, tool_search, and clock",
  "Efficiency / generation change": "Retains $8/$40 pricing while serving 25% faster, cutting LVBench hour-long video Q&A cost ~95% ($5.11 to $0.26), and raising AA Index from 62 to 64",
  "Safety / approvals": "Critical in cybersecurity (90.0% ExploitBench Internal Port Chrome ACE, 89.89% SEC-Bench Pro; permissive cyber restricted to Daybreak Red), High in biology/chemistry (via GPT-Rosalind for trusted access), and High in AI self-improvement (90.04% KernelGen 1P, 89.43% NanoGPT time saved); external misalignment and misuse monitoring"
}$specs$::jsonb,
  $sources$[
    {"title": "Introducing GPT-6.3 Astra", "url": "https://openai.com/index/introducing-gpt-6-3-astra/"},
    {"title": "GPT-6.3 Astra model documentation", "url": "https://developers.openai.com/api/docs/models/gpt-6.3-astra"},
    {"title": "GPT-6.3 Astra System Card", "url": "https://deploymentsafety.openai.com/gpt-6-3-astra"},
    {"title": "Artificial Analysis: GPT-6.3 Astra intelligence, performance, and pricing", "url": "https://artificialanalysis.ai/models/gpt-6-3-astra"},
    {"title": "Vals AI: GPT-6.3 Astra evaluation and Vals Index v2.3", "url": "https://www.vals.ai/blogs/gpt-6-3-astra-evaluation"}
  ]$sources$::jsonb,
  'OpenAI''s December 11, 2026 frontier flagship model succeeding GPT-6.2 Astra. Features 1.05M context, native audio and video understanding, beta 24-hour Persistent mode, and unchanged $8/$40 token pricing ($0.40 cached input). Leads Vals Index v2.3 at 71.74% and Terminal-Bench-Science 0.1 (78.9% OpenAI / 83% AA), and scores 64 on the Artificial Analysis Intelligence Index v5.0.2 at $6.13 per task. Rated Critical in cybersecurity and High in biological/chemical capability and AI self-improvement under the Preparedness Framework.',
  '{"launch_stage": "ga", "verification_pass": "gpt-6-3-astra-2026-12-11", "default_effort": "medium", "supersedes": "gpt-6-2-astra"}'::jsonb,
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
  {"id":"tq-20261211-gpt63astra-terminalbench41","model_slug":"gpt-6-3-astra","category":"coding","benchmark_name":"Terminal-Bench 4.1","benchmark_version":null,"score_numeric":67.3,"score_display":"67.3%","score_unit":"percent","tools":true,"reasoning_effort":"max","harness":null,"evaluator":"OpenAI","evaluation_date":"2026-12-11","source":"https://openai.com/index/introducing-gpt-6-3-astra/","notes":"OpenAI-reported launch table result at max effort ($4.40/task); Vals AI independently reports 71.72% at max effort."},
  {"id":"tq-20261211-gpt63astra-terminalbenchscience01","model_slug":"gpt-6-3-astra","category":"coding","benchmark_name":"Terminal-Bench-Science 0.1","benchmark_version":null,"score_numeric":78.9,"score_display":"78.9%","score_unit":"percent","tools":true,"reasoning_effort":"max","harness":null,"evaluator":"OpenAI","evaluation_date":"2026-12-11","source":"https://openai.com/index/introducing-gpt-6-3-astra/","notes":"OpenAI launch table result at max effort ($10.28/task); Artificial Analysis independently reports 83% (#1) and Vals AI reports 81.43%."},
  {"id":"tq-20261211-gpt63astra-frontiercode20","model_slug":"gpt-6-3-astra","category":"coding","benchmark_name":"FrontierCode 2.0","benchmark_version":null,"score_numeric":48.4,"score_display":"48.4%","score_unit":"percent","tools":true,"reasoning_effort":"max","harness":"FrontierCode-AA 2.0","evaluator":"OpenAI","evaluation_date":"2026-12-11","source":"https://openai.com/index/introducing-gpt-6-3-astra/","notes":"FrontierCode-AA 2.0 evaluation ($7.78/task); Artificial Analysis reports 48% at max and 48.1% in persistent mode."},
  {"id":"tq-20261211-gpt63astra-codemigration","model_slug":"gpt-6-3-astra","category":"coding","benchmark_name":"Code Migration","benchmark_version":"v1.1","score_numeric":89.6,"score_display":"89.6%","score_unit":"percent","tools":true,"reasoning_effort":"max","harness":"Vals AI","evaluator":"OpenAI","evaluation_date":"2026-12-11","source":"https://openai.com/index/introducing-gpt-6-3-astra/","notes":"Vals Code Migration v1.1 ($46.77/task); Vals AI leaderboard reports 91.83% (#1) at max effort."},
  {"id":"tq-20261211-gpt63astra-secbenchpro","model_slug":"gpt-6-3-astra","category":"coding","benchmark_name":"SEC-Bench Pro","benchmark_version":null,"score_numeric":89.89,"score_display":"89.89%","score_unit":"percent","tools":true,"reasoning_effort":"max","harness":null,"evaluator":"OpenAI","evaluation_date":"2026-12-11","source":"https://deploymentsafety.openai.com/gpt-6-3-astra","notes":"Vulnerability reproduction pass@1 across 183 V8 and SpiderMonkey CVEs in the GPT-6.3 Astra System Card."},
  {"id":"tq-20261211-gpt63astra-gpqadiamond","model_slug":"gpt-6-3-astra","category":"knowledge","benchmark_name":"GPQA Diamond","benchmark_version":null,"score_numeric":96.6,"score_display":"96.6%","score_unit":"percent","tools":false,"reasoning_effort":"max","harness":null,"evaluator":"OpenAI","evaluation_date":"2026-12-11","source":"https://deploymentsafety.openai.com/gpt-6-3-astra","notes":"96.59% exact accuracy across 198 graduate-level science questions without tools, reported in the System Card."},
  {"id":"tq-20261211-gpt63astra-harveylabaav11","model_slug":"gpt-6-3-astra","category":"professional","benchmark_name":"Harvey LAB-AA v1.1","benchmark_version":null,"score_numeric":17.5,"score_display":"17.5%","score_unit":"percent","tools":true,"reasoning_effort":"max","harness":null,"evaluator":"OpenAI","evaluation_date":"2026-12-11","source":"https://openai.com/index/introducing-gpt-6-3-astra/","notes":"Multi-step legal task score ($13.22/task), matching Artificial Analysis's 17.5% max-effort listing."},
  {"id":"tq-20261211-gpt63astra-aabriefcasev11","model_slug":"gpt-6-3-astra","category":"agentic_computer_use","benchmark_name":"AA-Briefcase v1.1","benchmark_version":null,"score_numeric":1755,"score_display":"1755 Elo","score_unit":"Elo","tools":true,"reasoning_effort":"max","harness":"Artificial Analysis","evaluator":"Artificial Analysis","evaluation_date":"2026-12-11","source":"https://artificialanalysis.ai/articles/gpt-6-3-astra-new-number-two-intelligence","notes":"Highest non-Anthropic score on AA-Briefcase v1.1 (+113 points over GPT-6.2 Astra; 1736 Elo in persistent mode)."},
  {"id":"tq-20261211-gpt63astra-automationbenchaa","model_slug":"gpt-6-3-astra","category":"agentic_computer_use","benchmark_name":"AutomationBench-AA","benchmark_version":null,"score_numeric":76.0,"score_display":"76%","score_unit":"percent","tools":true,"reasoning_effort":"max","harness":"Artificial Analysis","evaluator":"Artificial Analysis","evaluation_date":"2026-12-11","source":"https://artificialanalysis.ai/articles/gpt-6-3-astra-new-number-two-intelligence","notes":"Artificial Analysis evaluation at max effort (74.8% in persistent mode)."},
  {"id":"tq-20261211-gpt63astra-omnisciencehallucination","model_slug":"gpt-6-3-astra","category":"knowledge","benchmark_name":"AA-Omniscience Hallucination Rate","benchmark_version":"v1.1","score_numeric":64.0,"score_display":"64%","score_unit":"percent","tools":false,"reasoning_effort":"max","harness":"Artificial Analysis","evaluator":"Artificial Analysis","evaluation_date":"2026-12-11","source":"https://artificialanalysis.ai/articles/gpt-6-3-astra-new-number-two-intelligence","notes":"Lower is better; rose 5 points vs GPT-6.2 Astra (59%) due to fewer abstentions (33.66% non-hallucination in persistent mode)."},
  {"id":"tq-20261211-gpt63astra-critpt","model_slug":"gpt-6-3-astra","category":"math_reasoning","benchmark_name":"CritPt","benchmark_version":"v2 (Hard Subset)","score_numeric":72.0,"score_display":"72%","score_unit":"percent","tools":true,"reasoning_effort":"max","harness":"Artificial Analysis","evaluator":"Artificial Analysis","evaluation_date":"2026-12-11","source":"https://artificialanalysis.ai/articles/gpt-6-3-astra-new-number-two-intelligence","notes":"Second overall behind Claude Fable 5.2 (77%); 71.5% in persistent mode."},
  {"id":"tq-20261211-gpt63astra-mmmupro","model_slug":"gpt-6-3-astra","category":"multimodal","benchmark_name":"MMMU-Pro","benchmark_version":null,"score_numeric":88.0,"score_display":"88%","score_unit":"percent","tools":false,"reasoning_effort":"max","harness":"Artificial Analysis","evaluator":"Artificial Analysis","evaluation_date":"2026-12-11","source":"https://artificialanalysis.ai/models/gpt-6-3-astra","notes":"Artificial Analysis multimodal reasoning evaluation at max effort."},
  {"id":"tq-20261211-gpt63astra-healthbenchpro","model_slug":"gpt-6-3-astra","category":"professional","benchmark_name":"HealthBench Pro","benchmark_version":null,"score_numeric":65.3,"score_display":"65.3","score_unit":"score","tools":false,"reasoning_effort":"max","harness":null,"evaluator":"OpenAI","evaluation_date":"2026-12-11","source":"https://deploymentsafety.openai.com/gpt-6-3-astra","notes":"Length-adjusted HealthBench Professional score (68.2 unadjusted at 2,981 visible chars) in the System Card."},
  {"id":"tq-20261211-gpt63astra-aa3d","model_slug":"gpt-6-3-astra","category":"multimodal","benchmark_name":"AA-3D","benchmark_version":null,"score_numeric":1360,"score_display":"1360 Elo","score_unit":"Elo","tools":false,"reasoning_effort":"max","harness":"Artificial Analysis","evaluator":"Artificial Analysis","evaluation_date":"2026-12-11","source":"https://artificialanalysis.ai/models/gpt-6-3-astra","notes":"Ranked #1 on Artificial Analysis AA-3D at max effort."}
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

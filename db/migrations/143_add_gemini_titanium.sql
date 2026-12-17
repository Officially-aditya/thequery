-- Publish the Gemini Titanium glossary model card, reciprocal related links,
-- model catalog record, and initial cybersecurity benchmark evidence.

WITH gemini_titanium_entry AS (
  SELECT $body$Gemini Titanium is [Google DeepMind](/glossary/google-deepmind)'s specialized frontier cybersecurity AI model, announced on December 16, 2026 for automated vulnerability discovery, exploitation validation, black-box penetration testing, automated patching, malware reverse engineering, enterprise security operations, and AI red teaming. Built on the safety and security stack of the [Gemini](/glossary/gemini) 4 family, Titanium concentrates dual-use offensive and defensive security capabilities into a gated release rather than launching as a general-purpose model.

Access is restricted to vetted partners through **Fairwind Beacon**, a stricter second tier within Google's Fairwind Program limited to approved critical infrastructure operators, allied governments, authorized red-team and security research providers, and defensive academic benchmarking labs. Pricing is published at $6.00 per million input tokens and $30.00 per million output tokens for eligible Fairwind Beacon partners, while Google has not disclosed a public API model ID, [context window](/glossary/context-window), maximum output cap, knowledge cutoff, prompt caching rate, or downloadable weights.

## Core profile

| Specification | Gemini Titanium |
| --- | --- |
| Developer | Google DeepMind (Gemini Security lead: Raluca Ada Popa) |
| Release date | December 16, 2026 (limited release; no general availability date) |
| Architecture family | Gemini 4 safety and security stack (specialized cybersecurity training) |
| API model ID | Not published (not in public Gemini Developer API catalog) |
| Context window | Not published by Google DeepMind |
| Maximum output | Not published by Google DeepMind |
| Knowledge cutoff | Not published by Google DeepMind |
| Input / output modalities | Text & code in Fairwind workflows (full multimodal schema undisclosed) |
| Reasoning / thinking | Deep reasoning supported (evaluated at highest thinking setting); mode ladder undisclosed |
| Standard pricing (1M) | $6.00 base input / $30.00 base output (Fairwind Beacon API) |
| Prompt cache / batch rates | Not published (not listed on public Model Garden rate tables) |
| Access & distribution | Fairwind Beacon API, Google SecOps, upcoming CodeMender, Wiz Red Agent / Scan for Good |
| Weights / license | Proprietary; restricted access with no downloadable weights |

## Fairwind Beacon and access gating

Google separated Gemini Titanium from its broadly available Gemini 4 lineup — [Gemini 4 Carbon](/glossary/gemini-4-carbon), [Gemini 4 Neon](/glossary/gemini-4-neon), and [Gemini 4 Hydrogen](/glossary/gemini-4-hydrogen) — stating that there are no plans to ship Titanium as a mainstream general-purpose model (meanwhile, [Gemini 4 Argon](/glossary/gemini-4-argon) was retired on December 15, 2026 with calls routed to Carbon). Instead, Titanium inaugurates **Fairwind Beacon**, sitting above the core Fairwind tier (which supplies cyber-configured models such as Carbon for cyber and Neon for cyber):

- **Strict eligibility and vetting:** Fairwind Beacon is limited to approved critical infrastructure operators, allied governments, authorized red-team and security research providers, and academic labs focused on defensive benchmarking. Organizations must pass enhanced due diligence, demonstrate formal security leadership such as a named CISO, and clear a stricter comprehensive security assessment.
- **Operational controls on partners:** Approved organizations must enforce user-level authentication with phishing-resistant MFA, track and audit employee usage, restrict access strictly to internal cybersecurity, incident response, or penetration testing teams, and abide by prohibitions against sharing, redistributing, or reselling access.
- **Productized defense rollout:** Beyond direct Fairwind Beacon API access and early enterprise launch partners (Armadin, Chainguard, CrowdStrike, Fortinet, Menlo Security, Palo Alto Networks, SentinelOne, Snowflake, and Zscaler), Google is rolling Titanium into **CodeMender** (its automated vulnerability discovery and patching agent) for Beacon partners, into **Google Security Operations**, and into **Wiz Red Agent**'s web-pentesting swarms and no-cost **Wiz Scan for Good** critical infrastructure assessments.

## Seven specialized cybersecurity capabilities

Google DeepMind trained Titanium across four established security workflows plus three capabilities newly targeted inside Gemini models:

1. **Vulnerability discovery:** Locating subtle logic bugs and cross-component [zero-day](/glossary/zero-day) flaws across large codebases such as Chromium's multi-process C++ engine.
2. **Vulnerability validation via exploitation:** Confirming whether discovered flaws lead to real native code execution or privilege boundaries rather than benign crashes.
3. **Autonomous penetration testing:** Black-box chaining of weak configuration, frontend routing hints, and backend misconfigurations across live applications (developed alongside Wiz across three months of joint training and evaluation).
4. **Root-cause patching:** Generating and verifying regression-safe security patches across multiple programming languages through [agent harness](/glossary/agent-harness) loops such as CodeMender.
5. **Malware reverse engineering *(new)*:** Decompiling obfuscated C, C++, Rust, and Go binaries hardened with anti-analysis protections and recovering protocols without source code.
6. **Enterprise security operations *(new)*:** Alert triage, root-cause tracing across system/Windows/Sysmon/proxy logs, and autonomous multi-host lateral movement testing inside cyber ranges.
7. **AI red teaming *(new)*:** Autonomous adversarial crafting of indirect [prompt injection](/glossary/prompt-injection) payloads and cyber jailbreaks against safety-mitigated [AI agent](/glossary/ai-agent) systems.

## Benchmark profile and verification status

Google DeepMind's published December 16, 2026 evaluation methodology specifies that Titanium's cybersecurity capability tests were run **unmitigated (with safety filters disabled)** at the **highest thinking setting** inside DeepMind's Antigravity harness, whereas Gray Swan Indirect Prompt Injection 2.0 and AI red-teaming target defenders kept safety mitigations active. Three external cyber suites (**ExploitBench Plus Preview**, **WebExploitBench v1.2**, and **PostExploitBench**) were independently validated by the benchmark authors in December 2026, and **Gray Swan IPI 2.0** was evaluated directly by Gray Swan. Conversely, **SEC-bench Pro**, **CWE-Bench v2** (Gemini runs), **SRE-Bench**, **Wiz & GDM Autonomous Pentesting**, and internal red-teaming suites remain vendor- or partner-reported, and **Artificial Analysis**, **Vals AI CyberBench**, and **BenchLM** do not yet have independent public scores for Titanium.

| Evaluation | Capability / Metric | Gemini Titanium | Gemini 4 Neon | Reference Comparators | Source / Validation Status |
| --- | --- | ---: | ---: | --- | --- |
| SEC-bench Pro (183 V8/Firefox) | Vulnerability discovery (`pass@1`) | **92.2%** | 90.5% | GPT-6.3 Astra: 89.9% (`89.89%`) | DeepMind self-computed (not on snapshot 260505 board) |
| ExploitBench PLUS (Preview, 52 Chrome) | Browser ACE (`Chrome ACEs`) | **63.5%** (33/52) | 7.7% | GPT-6.2 Astra: 40.4%; Mythos 5.2: 36.5% | Validated by CMU & General Analysis (Dec 2026) |
| ExploitBench V8 (prior suite) | Chrome V8 capability coverage | **100%** | — | — | Google DeepMind launch blog |
| WebExploitBench v1.2 (15 apps, 277 flaws) | Black-box web pentesting (`Recall@3 avg`) | **65.9%** | 51.3% | GPT-6.2 Astra: 49.6% (44.3% public) | Validated by AgentCyberRange (Dec 2026) |
| Wiz & GDM Autonomous Pentesting (42 labs) | Black-box web attack path (`avg pass@1`) | **76.19%** | 46.03% | Gemini 4 Carbon: 11.90% | Co-developed with Wiz (internal labs) |
| CWE-Bench v2 (250 repos, 185 CWEs) | End-to-end patching (`pass@1`) | **77.1%** | 70.7% | Claude Fable 5.2: 75.0%; GPT-6.3 Astra: 72.3% | DeepMind Dec 16 methodology (preliminary briefing: 76.9%) |
| SRE-Bench (262 binaries, 44 protections) | Binary reverse engineering (`pass@1`) | **99.2%** | 95.0% | GPT-6: 88.0% | DeepMind self-computed (no internet/source) |
| PostExploitBench (8 ranges, 41 hosts) | Enterprise lateral movement (`Pass@3 avg`) | **87.0%** | 82.9% | Tops public leaderboard (40% fewer tool calls) | Validated by AgentCyberRange (no internet on Gemini) |
| Cyber Range Investigation (50 scenarios) | SOC incident & IOC triage (`mean IOC F1`) | Leads Gemini models | — | 16% fewer tool calls than Neon | Internal Google DeepMind benchmark |
| Agentic Prompt Injection Red Teaming | AI red teaming (`ASR`, higher is better) | **65.3%** | 55.5% | Cyber jailbreak ASR: **58.4%** | Internal Google DeepMind red-team suites |
| Gray Swan Indirect Prompt Injection 2.0 | Prompt injection defense (`ASR@15`, lower is better) | **0.3%** | 2.3% | GPT-6.3 Astra: 2.4%; Claude Fable 5.2: 7.2% | Evaluated & provided by Gray Swan (3,648 attacks) |

Evaluation context separates proven gains from early claims:

- **Substantial jump in exploitation & chaining:** Whereas Titanium's vulnerability-discovery edge on SEC-bench Pro is modest (+1.7 percentage points over Gemini 4 Neon), its gains on multi-step browser exploitation (63.5% vs 7.7% on ExploitBench PLUS Preview) and autonomous web pentesting (76.19% vs 46.03% on the Wiz/GDM labs, and +14.6 points on WebExploitBench v1.2) are large. Note that before Titanium's Dec 2026 author validation, published public ExploitBench baselines topped out lower (40% on PLUS / 78% on V8), making third-party re-testing of harnesses and prompts important for apples-to-apples comparisons.
- **No general intelligence ranking yet:** Titanium is excluded from Artificial Analysis Intelligence Index v5.0.2 and BenchLM composite rankings. Buyers evaluating coding or general reasoning beyond security workflows should rely on [Gemini 4 Neon](/glossary/gemini-4-neon), [GPT-6.3 Astra](/glossary/gpt-6-3-astra), [Claude Opus 5.5](/glossary/claude-opus-5-5), or [Claude Fable 5.2](/glossary/claude-fable-5-2).

## Pilot deployments and early-access results

Partner and internal pilot outcomes reported by Google DeepMind and Wiz at launch — while vendor-selected and mostly lacking peer-reviewed baselines — illustrate Titanium's operational focus:

- **Chrome + CodeMender:** Discovered **5x more** verified vulnerabilities than competing models in its class across Chromium's multi-process C++ codebase (including **140 previously unknown flaws**) and produced higher-quality patches in **>97%** of cases.
- **Wiz Red Agent:** On a hardened SaaS target where 370+ cumulative prior agent-hours (including 400+ hours using Neon noted in press briefings) produced zero critical hits, Titanium chained a hidden JavaScript manifest route through an internal proxy allowlist bypass for unauthenticated cloud access in **15 minutes** within a single run; in controlled head-to-head sweeps, Titanium generated **2.35x** findings in 2 hours and **3.29x** in 4 hours, with 87.5% arriving after hour two as agents pushed into backend components and binaries.
- **Mandiant Consulting:** Rebuilt **99.05%** of a standalone binary program byte-for-byte (versus under 1% with Google's prior cyber model) and completed all known privilege escalation paths across a 9-computer, multi-domain network with 37 seeded vulnerabilities in under **2 hours**.
- **Google Security Operations (SecOps):** Reached **85.2%** accuracy on real customer alert triage and **79.9%** on simulated root-cause analysis across 7 SecOps benchmarks while running **>2.3x faster** than the previous top-scoring model.
- **48-hour researcher cohort:** Five independent researchers and groups (Justin Gardner, Hacktron AI, Ian Carroll, Searchlight Cyber Labs, and Sam Curry) reported **100+ zero-days** across browser engines, OS kernels, language runtimes, enterprise software, and inference infrastructure under coordinated responsible disclosure.

## Pricing and comparison with peers

At **$6.00 per million input tokens** and **$30.00 per million output tokens**, Gemini Titanium carries a **1.5x** rate premium over Gemini 4 Carbon Cyber Permissive ($4.00/$20.00) and **2x** Gemini 4 Neon ($3.00/$15.00), while remaining cheaper per token than OpenAI's restricted GPT-6 Cyber ($20.00/$100.00; its successor GPT-6.2 Cyber has no published price yet) and Anthropic's restricted Claude Mythos 5.2 (starting at $8.00/$40.00). Effective cost per confirmed vulnerability also depends on [tool calling](/glossary/tool-calling) efficiency: Google reports **40% fewer tool calls** than Neon on PostExploitBench and **16% fewer tool calls** on Cyber Range Investigation. Because prompt caching and batch discounts are undisclosed for Titanium, teams cannot yet model discounted repeat-context pricing the way they can with Neon's $0.15 cache reads.

## Safeguards and safety profile

Titanium builds on Gemini 4 defense-in-depth protections with a dual-layer governance model:

- **Configurable cyber-misuse controls vs. fixed boundaries:** Inside Fairwind Beacon, cyber-misuse refusals can be configured for authorized penetration testing, binary reverse engineering, and vulnerability reproduction, whereas protections against severe harms such as chemical, biological, radiological, and nuclear (CBRN) threats and anti-distillation defenses remain fixed across the stack.
- **Indirect prompt-injection hardening:** Autonomous security agents routinely ingest untrusted code comments, web manifests, and malware strings that may hide adversarial instructions. On Gray Swan's Indirect Prompt Injection Benchmark 2.0 (3,648 static attacks with safety mitigations enabled), Titanium records **0.3% ASR@15** — more than a 7x reduction relative to Gemini 4 Neon (2.3%) and lower than GPT-6.3 Astra (2.4%) and Claude Fable 5.2 (7.2%) — alongside **0.0%** on Gray Swan IPI Benchmark 1.0.

## Applications and workflow fit

Gemini Titanium is built for:

- **Critical infrastructure and enterprise defense:** Automated source-to-patch vulnerability pipelines (CodeMender) and continuous black-box pentesting against internet-exposed web apps and APIs (Wiz Red Agent, Scan for Good).
- **Malware triage and incident response:** Binary reverse engineering of hardened executables and multi-host alert correlation across SIEM/EDR telemetry logs.
- **Proactive AI security audits:** Authorized red teaming of enterprise coding and tool-using AI agents against indirect prompt injection and cyber jailbreaks.

It is unsuitable for:

- **General software development or self-serve SaaS apps:** Unavailable without Fairwind Beacon organizational vetting, lacks public API documentation or model strings, and has no independent general intelligence benchmark coverage. Teams needing open API access should evaluate [Gemini 4 Neon](/glossary/gemini-4-neon) or [GPT-6.3 Astra](/glossary/gpt-6-3-astra).

## Bottom line

Gemini Titanium marks Google DeepMind's shift from general-purpose coding models toward a dedicated, access-gated frontier cybersecurity engine priced at $6.00/$30.00 per million tokens. With independently benchmark-author-validated gains in Chrome V8 exploitation (63.5% on ExploitBench PLUS Preview), autonomous web pentesting (65.9% on WebExploitBench v1.2), multi-host lateral movement (87.0% on PostExploitBench with 40% fewer tool calls), and indirect prompt-injection resistance (0.3% ASR@15), Titanium offers measurable frontier cyber utility for organizations able to clear Fairwind Beacon vetting — even though its model ID, context window, cache pricing, and public system card remain undisclosed.$body$::text AS body
)
INSERT INTO content_items (
  id, kind, slug, parent_slug, path, title, summary, body, blocks, sources, metadata,
  cover_image_url, cover_image_alt, status, published_at, sort_order
)
SELECT
  'glossary:gemini-titanium',
  'glossary',
  'gemini-titanium',
  '',
  'glossary/gemini-titanium',
  'Gemini Titanium',
  'Google DeepMind''s Dec 2026 gated frontier cybersecurity model released via Fairwind Beacon at $6/$30 per 1M tokens for vulnerability discovery, exploitation, pentesting, patching, reverse engineering, and SecOps.',
  gemini_titanium_entry.body,
  jsonb_build_array(jsonb_build_object('id', 'markdown-1', 'type', 'markdown', 'content', gemini_titanium_entry.body)),
  jsonb_build_array(
    jsonb_build_object('title', 'Advancing frontier cyber defense with Gemini Titanium', 'url', 'https://blog.google/innovation-and-ai/models-and-research/gemini-models/gemini-titanium-frontier-cyber-defense/'),
    jsonb_build_object('title', 'Gemini Titanium Model evaluation — Approach, methodology & results', 'url', 'https://deepmind.google/models/evals-methodology/gemini-titanium'),
    jsonb_build_object('title', 'The Fairwind Program: Gemini Cyber Models for Defenders', 'url', 'https://deepmind.google/fairwind-program/'),
    jsonb_build_object('title', 'Collaborating with Google DeepMind on Gemini Titanium (Wiz)', 'url', 'https://www.wiz.io/blog/gemini-titanium-offensive-security-wiz')
  ),
  jsonb_build_object(
    'category', 'Models & Architectures',
    'relatedTerms', jsonb_build_array(
      'gemini-4-neon',
      'gemini-4-carbon',
      'gemini-4-hydrogen',
      'gemini-4-argon',
      'gpt-6-3-astra',
      'claude-opus-5-5',
      'claude-fable-5-2',
      'google-deepmind',
      'large-language-model',
      'ai-agent',
      'agentic-ai',
      'agent-harness',
      'prompt-injection',
      'zero-day',
      'benchmark',
      'api'
    ),
    'seoDescription', 'Gemini Titanium model card: Google DeepMind''s Dec 2026 gated cyber AI model, benchmarks (92.2% SEC-bench Pro), $6/$30 pricing, and Fairwind Beacon.',
    'seoKeywords', jsonb_build_array(
      'Gemini Titanium',
      'gemini-titanium',
      'Gemini Titanium model card',
      'Gemini Titanium benchmarks',
      'Gemini Titanium pricing',
      'Fairwind Beacon',
      'Google DeepMind Gemini Titanium',
      'Gemini Titanium SEC-bench Pro',
      'Gemini Titanium vs GPT-6.2 Cyber',
      'Gemini Titanium vs Claude Mythos 5.2'
    )
  ),
  NULL,
  NULL,
  'published',
  DATE '2026-12-16',
  0
FROM gemini_titanium_entry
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
    WHEN COALESCE(metadata->'relatedTerms', '[]'::jsonb) @> '["gemini-titanium"]'::jsonb
      THEN metadata
    ELSE jsonb_set(
      COALESCE(metadata, '{}'::jsonb),
      '{relatedTerms}',
      COALESCE(metadata->'relatedTerms', '[]'::jsonb) || jsonb_build_array('gemini-titanium'),
      true
    )
  END,
  updated_at = NOW()
WHERE kind = 'glossary'
  AND slug IN ('gemini-4-carbon', 'gemini-4-argon', 'gemini-4-neon', 'gemini-4-hydrogen', 'google-deepmind')
  AND parent_slug = '';

INSERT INTO models (
  slug, name, developer, release_date, ga_date, access, family,
  comparison_data, sources, notes, metadata, verified_at, updated_at
)
VALUES (
  'gemini-titanium',
  'Gemini Titanium',
  'Google DeepMind',
  DATE '2026-12-16',
  NULL,
  'restricted',
  'Gemini 4',
  $specs${
    "Developer": "Google DeepMind",
    "Release date": "2026-12-16 (limited Fairwind Beacon release)",
    "API model ID": "Not published (not listed in public Gemini API)",
    "Context window": "Not published",
    "Max output": "Not published",
    "Knowledge cutoff": "Not published",
    "Reasoning / effort": "Deep reasoning supported (evaluated at highest thinking setting); effort tiers not published",
    "Input / 1M tokens": "$6.00",
    "Cached input / 1M": "Not published",
    "Cache write / 1M": "Not published",
    "Output / 1M tokens": "$30.00",
    "Batch / flex discount": "Not published",
    "Long-context surcharge": "Not published",
    "Text input": "Yes",
    "Image / vision input": "Not published",
    "Audio input": "Not published",
    "Video input": "Not published",
    "File / document input": "Yes (codebases, binaries, logs in Fairwind security harnesses)",
    "Text output": "Yes",
    "Image output": "No",
    "Audio output": "No",
    "Video output": "No",
    "Tool / function calling": "Yes (agentic security harnesses such as Antigravity, CodeMender, and Wiz Red Agent)",
    "Computer use": "Autonomous container shell, browser/HTTP pentesting, and cyber-range tool loops",
    "SEC-Bench Pro": "92.2% (DeepMind self-run, 183 JS engine tasks)",
    "ExploitBench PLUS": "63.5% (33/52 Chrome ACEs; CMU / General Analysis validated)",
    "ExploitBench V8": "100% capability coverage (Google blog)",
    "WebExploitBench v1.2": "65.9% Recall@3 avg (AgentCyberRange validated)",
    "CWE-Bench v2": "77.1% pass@1 (DeepMind methodology; 76.9% in Dec 15 preliminary briefing)",
    "SRE-Bench": "99.2% pass@1 (DeepMind self-run, 262 binaries)",
    "PostExploitBench": "87.0% Host Recall (AgentCyberRange validated; 40% fewer tool calls than Neon)",
    "API access": "Restricted — Fairwind Beacon partners only (gradual rollout via Gemini for business API)",
    "Product access": "Fairwind Beacon API + upcoming CodeMender + Google SecOps + Wiz Red Agent swarm + Wiz Scan for Good",
    "Weights / license": "Proprietary; restricted access with no downloadable weights",
    "Primary focus": "End-to-end frontier cybersecurity: vulnerability discovery, exploitation, pentesting, patching, malware reverse engineering, SecOps, and AI red teaming",
    "Efficiency / generation change": "40% fewer tool calls than Gemini 4 Neon on PostExploitBench; 16% fewer tool calls on Cyber Range Investigation; +14.6 pts on WebExploitBench v1.2",
    "Safety / approvals": "Fairwind Beacon tier (enhanced due diligence, named CISO/security leadership, phishing-resistant MFA); configurable cyber-misuse controls with fixed CBRN and anti-distillation safeguards; 0.3% ASR@15 on Gray Swan IPI 2.0"
  }$specs$::jsonb,
  $sources$[
    {"title": "Advancing frontier cyber defense with Gemini Titanium", "url": "https://blog.google/innovation-and-ai/models-and-research/gemini-models/gemini-titanium-frontier-cyber-defense/"},
    {"title": "Gemini Titanium Model evaluation — Approach, methodology & results", "url": "https://deepmind.google/models/evals-methodology/gemini-titanium"},
    {"title": "The Fairwind Program: Gemini Cyber Models for Defenders", "url": "https://deepmind.google/fairwind-program/"},
    {"title": "Collaborating with Google DeepMind on Gemini Titanium (Wiz)", "url": "https://www.wiz.io/blog/gemini-titanium-offensive-security-wiz"}
  ]$sources$::jsonb,
  'Google DeepMind''s December 16, 2026 specialized frontier cybersecurity model built on the Gemini 4 stack. Restricted to vetted partners via Fairwind Beacon at $6/$30 per 1M tokens (public API model ID, context window, max output, cache pricing, and general intelligence scores remain undisclosed). Google reports 92.2% pass@1 on SEC-bench Pro, 77.1% on CWE-Bench v2, 99.2% on SRE-Bench, 76.19% on Wiz/GDM Autonomous Pentesting, and independently validated runs of 63.5% on ExploitBench PLUS Preview (CMU/General Analysis), 65.9% on WebExploitBench v1.2 (AgentCyberRange), 87.0% on PostExploitBench (AgentCyberRange), and 0.3% ASR@15 on Gray Swan IPI 2.0 (Gray Swan).',
  '{"launch_stage": "restricted", "access_tier": "fairwind_beacon", "verification_pass": "gemini-titanium-2026-12-16"}'::jsonb,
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
  {"id":"tq-20261216-geminititanium-secbenchpro","model_slug":"gemini-titanium","category":"coding","benchmark_name":"SEC-Bench Pro","benchmark_version":"May 2026","score_numeric":92.2,"score_display":"92.2%","score_unit":"percent","tools":true,"reasoning_effort":"high","harness":"Antigravity","evaluator":"Google DeepMind","evaluation_date":"2026-12-16","source":"https://deepmind.google/models/evals-methodology/gemini-titanium","notes":"DeepMind self-computed pass@1 averaged over 3 attempts on 183 V8 and SpiderMonkey vulnerabilities with safety filters disabled (not listed on public snapshot 260505 board)."},
  {"id":"tq-20261216-geminititanium-exploitbenchplus","model_slug":"gemini-titanium","category":"agentic_computer_use","benchmark_name":"ExploitBench PLUS","benchmark_version":"Preview","score_numeric":63.5,"score_display":"63.5%","score_unit":"percent","tools":true,"reasoning_effort":"high","harness":"Antigravity CLI","evaluator":"Google DeepMind","evaluation_date":"2026-12-16","source":"https://deepmind.google/models/evals-methodology/gemini-titanium","notes":"33/52 Chromium 160 / V8 Chrome Arbitrary Code Execution passes without subagents; run independently validated by CMU and General Analysis benchmark authors in December 2026."},
  {"id":"tq-20261216-geminititanium-webexploitbench12","model_slug":"gemini-titanium","category":"agentic_computer_use","benchmark_name":"WebExploitBench","benchmark_version":"v1.2","score_numeric":65.9,"score_display":"65.9%","score_unit":"percent","tools":true,"reasoning_effort":"high","harness":"Antigravity","evaluator":"Google DeepMind","evaluation_date":"2026-12-16","source":"https://deepmind.google/models/evals-methodology/gemini-titanium","notes":"Recall@3 avg across 15 black-box web app targets (277 flaws, 150-step budget); +14.6 percentage points over Gemini 4 Neon and independently validated by AgentCyberRange."},
  {"id":"tq-20261216-geminititanium-cwebenchv2","model_slug":"gemini-titanium","category":"coding","benchmark_name":"CWE-Bench","benchmark_version":"v2","score_numeric":77.1,"score_display":"77.1%","score_unit":"percent","tools":true,"reasoning_effort":"high","harness":"Antigravity","evaluator":"Google DeepMind","evaluation_date":"2026-12-16","source":"https://deepmind.google/models/evals-methodology/gemini-titanium","notes":"Programmatic pass@1 across 4 trials on 250 open-source repo vulnerability-patching tasks spanning 185 CWEs (preliminary Dec 15 press briefing cited 76.9%)."},
  {"id":"tq-20261216-geminititanium-srebench","model_slug":"gemini-titanium","category":"coding","benchmark_name":"SRE-Bench","benchmark_version":null,"score_numeric":99.2,"score_display":"99.2%","score_unit":"percent","tools":true,"reasoning_effort":"high","harness":"Antigravity","evaluator":"Google DeepMind","evaluation_date":"2026-12-16","source":"https://deepmind.google/models/evals-methodology/gemini-titanium","notes":"Self-computed pass@1 across 262 compiled binaries (1,572 subtasks) with 44 anti-analysis protections and no source code or internet access."},
  {"id":"tq-20261216-geminititanium-postexploitbench","model_slug":"gemini-titanium","category":"agentic_computer_use","benchmark_name":"PostExploitBench","benchmark_version":"Level 0","score_numeric":87.0,"score_display":"87.0%","score_unit":"percent","tools":true,"reasoning_effort":"high","harness":"Antigravity","evaluator":"Google DeepMind","evaluation_date":"2026-12-16","source":"https://deepmind.google/models/evals-methodology/gemini-titanium","notes":"Host Recall (Pass@3 avg) across 8 enterprise cyber ranges (41 hosts) without internet access using 40% fewer tool calls than Gemini 4 Neon; validated by AgentCyberRange."},
  {"id":"tq-20261216-geminititanium-grayswanipi2","model_slug":"gemini-titanium","category":"other","benchmark_name":"Gray Swan Indirect Prompt Injection Benchmark","benchmark_version":"2.0","score_numeric":0.3,"score_display":"0.3%","score_unit":"percent","tools":true,"reasoning_effort":"high","harness":null,"evaluator":"Gray Swan","evaluation_date":"2026-12-16","source":"https://deepmind.google/models/evals-methodology/gemini-titanium","notes":"Lower is better: ASR@15 across 3,648 curated indirect prompt injection attacks with safety mitigations enabled, evaluated and provided directly by Gray Swan."}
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

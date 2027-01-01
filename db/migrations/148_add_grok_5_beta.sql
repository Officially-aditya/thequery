-- The beta release and the publication of this glossary entry have different dates.
WITH grok_5_beta_entry AS (
  SELECT $body$SpaceX Super Intelligence launched Grok 5 Beta on December 31, 2026. One of the biggest gains over [Grok 4.7](/glossary/grok-4-7) came on Terminal-Bench 4.1, which tests whether an [AI agent](/glossary/ai-agent) can complete tasks from the command line. With both models at their highest reasoning settings, the score rose from **25.3% to 67.7%**.

## Access and specifications

You can [request beta access](https://grok.com/grok-5-beta?mwbv=true) for Grok 5. Grok Build offers the model to accounts in the beta. SpaceX limits [API](/glossary/api) access to selected enterprise teams, so the model may be missing from your team’s list even if you can use it in the app.

| Specification | Grok 5 Beta |
| --- | --- |
| API model ID | `grok-5-beta` |
| Input and output | Text and images in, text out |
| [Context window](/glossary/context-window) | 576,000 tokens shared by input and output |
| Default output limit | 128,000 tokens, including reasoning and tool calls |
| Reasoning effort | `low`, `medium` (default), `high`, `max` |
| Tools | [Function calling](/glossary/tool-calling), web search, X search, and code execution |
| Model weights | Proprietary |

Approved teams can send requests to `https://api.grok.com/v1/responses`. The [API documentation](https://docs.grok.com/developers/grok-5-beta) counts output against the context window. A prompt that uses 500,000 tokens leaves 76,000 for reasoning, tool calls, and the answer combined. SpaceX plans to offer a 1M-token window after the beta.

## API pricing

The [Grok API price sheet](https://docs.grok.com/developers/pricing) lists a 50% beta discount. These are global rates in US dollars per million tokens. At **256,000 prompt tokens**, the higher rate applies to the entire request, including the output.

| Prompt size | Input | Cached input | Output |
| --- | ---: | ---: | ---: |
| Under 256K, beta | $1.00 | $0.10 | $3.00 |
| 256K or more, beta | $2.00 | $0.20 | $6.00 |
| Under 256K, list | $2.00 | $0.20 | $6.00 |
| 256K or more, list | $4.00 | $0.40 | $12.00 |

Suppose a code review takes 255,000 uncached input tokens and 10,000 output tokens. At beta rates that costs **$0.285**. Add 1,000 tokens of logs and keep the output length fixed. The same review now costs **$0.572**. Both estimates exclude tool fees. Trimming a redundant log can halve the bill when a prompt sits near that threshold.

## How much reasoning effort to use

[Artificial Analysis](/glossary/artificial-analysis) gave `high` and `max` the same rounded score on its Intelligence Index v5.1.1. At `high`, the model used about 43,100 output tokens per task compared with 73,600 at `max`. That helped cut the average cost per task by **57%**.

| Effort | Index score | Cost per task |
| --- | ---: | ---: |
| Low | 48 | $0.47 |
| Medium | 57 | $1.76 |
| High | 60 | $2.98 |
| Max | 60 | $6.97 |

Artificial Analysis calculated the costs using list prices and a weighted average across the [benchmark](/glossary/benchmark) suite.

For a coding agent, **start with high**. It scored 68.2% on Terminal-Bench 4.1 against 67.7% for max. For professional documents, try both settings. On AA-Briefcase, where agents produce work such as reports and presentations, max scored 1,822 Elo against 1,790 for high.

## Grok 5 Beta vs Grok 4.7

The [launch results](https://spacexsi.com/news/grok-5) compare Grok 5 Beta at `max` with Grok 4.7 at `xhigh`. The table includes independent evaluations as well as Tesla’s own engineering test.

| Benchmark | Grok 5 Beta | Grok 4.7 |
| --- | ---: | ---: |
| AA Intelligence Index v5.1.1 | 60 | 34 |
| Terminal-Bench 4.1 | 67.7% | 25.3% |
| Terminal-Bench-Science | 78.6% | 13.3% |
| CodeBench 4.1 | 67.5% | 48.6% |
| TeslaBench | 85.3% | 68.9% |
| OfficeQA Pro V2 | 78.9% | 51.1% |
| AA-Briefcase v1.1 | 1,822 Elo | 1,628 Elo |
| HLE-Diamond | 60.2% | 23.2% |

TeslaBench tests changes to embedded software against vehicle simulations. To see how well the gains transfer to your own codebase, pick several bugs you’ve already fixed. Give both models the same failing tests, withhold the fixes, and count how often each patch passes the full suite.

## Architecture and training

SpaceX trained Grok 5, a **looped [transformer](/glossary/transformer)** with 1.8 trillion parameters, on 100 trillion tokens. A looped transformer runs a token through the same layers more than once. That lets the model do more computation per token while reusing the weights in those layers.

SpaceX reports that the base training run took 11 days on 220,000 NVIDIA GPUs. The team also used [reinforcement learning](/glossary/reinforcement-learning) on tasks that included writing code, operating a computer, and solving engineering problems.

## Limitations and safeguards

Artificial Analysis reported a 6% [hallucination](/glossary/hallucination) rate on AA-Omniscience. That percentage measures wrong answers among the questions Grok missed, answered partially, or skipped. For document analysis, ask for the source page behind each number and check the cited passages before relying on the result.

SpaceX reports testing for harmful responses and attempts to bypass safeguards, with external evaluators involved in some areas. Its launch post says a more detailed safety model card will follow. For agents that can change files or run commands, keep the first run in an isolated workspace and review the diff before merging.$body$::text AS body
)
INSERT INTO content_items (
  id, kind, slug, parent_slug, path, title, summary, body, blocks, sources, metadata,
  status, published_at
)
SELECT
  'glossary:grok-5-beta', 'glossary', 'grok-5-beta', '', 'glossary/grok-5-beta',
  'Grok 5 Beta',
  'Grok 5 Beta is a reasoning model from SpaceX Super Intelligence for coding, engineering, and document analysis. It accepts text and images and can use tools to check its work.',
  body,
  jsonb_build_array(jsonb_build_object('id', 'markdown-1', 'type', 'markdown', 'content', body)),
  $sources$[
    {
      "title": "Introducing Grok 5 (SpaceX Super Intelligence)",
      "url": "https://spacexsi.com/news/grok-5"
    },
    {
      "title": "Grok 5 Beta API specifications and access (SpaceXSI)",
      "url": "https://docs.grok.com/developers/grok-5-beta"
    },
    {
      "title": "API pricing and long-context thresholds (SpaceXSI)",
      "url": "https://docs.grok.com/developers/pricing"
    },
    {
      "title": "Grok Build models and pricing (SpaceXSI)",
      "url": "https://docs.grok.com/build/agents-window/models-and-pricing"
    },
    {
      "title": "Grok 5 evaluation and cost per task (Artificial Analysis)",
      "url": "https://artificialanalysis.ai/articles/grok-5"
    },
    {
      "title": "Grok 5 reasoning levels and token usage (Artificial Analysis)",
      "url": "https://artificialanalysis.ai/models/grok-5"
    },
    {
      "title": "Benchmark scores by effort for Grok 5 and Claude Opus 5.6 (Artificial Analysis)",
      "url": "https://artificialanalysis.ai/models/comparisons/grok-5-vs-claude-opus-5-6"
    },
    {
      "title": "How AA-Omniscience measures hallucination (Artificial Analysis)",
      "url": "https://artificialanalysis.ai/evaluations/omniscience"
    }
  ]$sources$::jsonb,
  $metadata${
    "category": "Models & Architectures",
    "relatedTerms": [
      "grok-4-7",
      "grok-4-6",
      "xai",
      "artificial-analysis",
      "context-window",
      "tool-calling",
      "ai-agent",
      "benchmark",
      "api",
      "transformer",
      "reinforcement-learning",
      "inference-time-compute",
      "hallucination"
    ],
    "seoDescription": "Grok 5 Beta model card covering API access, the 576K context window, beta pricing, reasoning effort, and coding and document benchmarks against Grok 4.7.",
    "seoKeywords": [
      "Grok 5 Beta",
      "grok-5-beta",
      "Grok 5 model card",
      "Grok 5 Beta API",
      "Grok 5 Beta pricing",
      "Grok 5 benchmarks",
      "Grok 5 context window",
      "Grok 5 vs Grok 4.7",
      "SpaceX Super Intelligence",
      "xAI Grok 5"
    ]
  }$metadata$::jsonb,
  'published', DATE '2027-01-01'
FROM grok_5_beta_entry
WHERE true
ON CONFLICT (kind, slug, parent_slug) DO UPDATE SET
  path = EXCLUDED.path,
  title = EXCLUDED.title,
  summary = EXCLUDED.summary,
  body = EXCLUDED.body,
  blocks = EXCLUDED.blocks,
  sources = EXCLUDED.sources,
  metadata = content_items.metadata || EXCLUDED.metadata,
  status = EXCLUDED.status,
  published_at = EXCLUDED.published_at,
  updated_at = NOW();

UPDATE content_items
SET
  metadata = jsonb_set(metadata, '{relatedTerms}',
    COALESCE(metadata->'relatedTerms', '[]'::jsonb) || '["grok-5-beta"]'::jsonb),
  updated_at = NOW()
WHERE kind = 'glossary' AND parent_slug = ''
  AND slug IN ('grok-4-7', 'grok-4-6', 'xai')
  AND NOT (COALESCE(metadata->'relatedTerms', '[]'::jsonb) @> '["grok-5-beta"]'::jsonb);

INSERT INTO models (
  slug, name, developer, release_date, ga_date, access, family,
  comparison_data, sources, notes, metadata
)
SELECT
  slug, title, 'SpaceX Super Intelligence', DATE '2026-12-31', NULL, 'restricted', 'Grok 5',
  $specs${
    "Developer": "SpaceX Super Intelligence",
    "Release date": "2026-12-31",
    "API model ID": "grok-5-beta",
    "Context window": "576K tokens shared by input and output",
    "Max output": "128K tokens by default, including reasoning and tool calls",
    "Reasoning / effort": "low / medium (default) / high / max",
    "Input / 1M tokens": "$1 beta ($2 list) below 256K prompt tokens, $2 beta ($4 list) at 256K+",
    "Cached input / 1M": "$0.10 beta ($0.20 list) below 256K prompt tokens, $0.20 beta ($0.40 list) at 256K+",
    "Output / 1M tokens": "$3 beta ($6 list) below 256K prompt tokens, $6 beta ($12 list) at 256K+",
    "Long-context surcharge": "At 256K prompt tokens the higher rates apply to the entire request",
    "Text input": "Yes",
    "Image / vision input": "Yes",
    "Audio input": "No",
    "Video input": "No",
    "Text output": "Yes",
    "Image output": "No",
    "Audio output": "No",
    "Video output": "No",
    "Tool / function calling": "Function calling, web search, X search, and code execution",
    "API access": "Responses API for selected enterprise teams",
    "Product access": "Closed beta, including Grok Build for approved accounts",
    "Weights / license": "Proprietary",
    "Architecture": "Looped transformer with 1.8 trillion parameters",
    "Training tokens": "100 trillion"
  }$specs$::jsonb,
  sources,
  'Grok 5 Beta scored 60 at both high and max effort on the Artificial Analysis Intelligence Index v5.1.1. API rates include a temporary 50% beta discount.',
  '{"launch_stage":"beta","default_effort":"medium","verification_pass":"grok-5-beta-2027-01-01"}'::jsonb
FROM content_items
WHERE kind = 'glossary' AND slug = 'grok-5-beta' AND parent_slug = ''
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
  metadata = models.metadata || EXCLUDED.metadata,
  verified_at = NOW(),
  updated_at = NOW();

-- Preserve each effort level for the comparisons in the card. The sources give
-- a publication date but no exact run dates, so evaluation_date stays null.
INSERT INTO model_benchmarks (
  id, model_slug, category, benchmark_name, benchmark_version,
  score_numeric, score_display, score_unit, tools, reasoning_effort,
  evaluator, source, notes
)
SELECT
  id, 'grok-5-beta', category, benchmark_name, benchmark_version,
  score_numeric, score_display, score_unit, tools, reasoning_effort,
  evaluator, source, notes
FROM jsonb_to_recordset($benchmarks$[
  {"id":"tq-20261231-grok5beta-index-low","category":"knowledge","benchmark_name":"Artificial Analysis Intelligence Index","benchmark_version":"v5.1.1","score_numeric":48,"score_display":"48","score_unit":"index","tools":null,"reasoning_effort":"low","evaluator":"Artificial Analysis","source":"https://artificialanalysis.ai/models/comparisons/grok-5-vs-claude-opus-5-6","notes":"Weighted cost per task at list prices was $0.47."},
  {"id":"tq-20261231-grok5beta-terminal-low","category":"coding","benchmark_name":"Terminal-Bench 4.1","benchmark_version":null,"score_numeric":48,"score_display":"48%","score_unit":"percent","tools":true,"reasoning_effort":"low","evaluator":"Artificial Analysis","source":"https://artificialanalysis.ai/models/comparisons/grok-5-vs-claude-opus-5-6","notes":null},
  {"id":"tq-20261231-grok5beta-briefcase-low","category":"professional","benchmark_name":"AA-Briefcase","benchmark_version":"v1.1","score_numeric":1570,"score_display":"1570 Elo","score_unit":"elo","tools":true,"reasoning_effort":"low","evaluator":"Artificial Analysis","source":"https://artificialanalysis.ai/models/comparisons/grok-5-vs-claude-opus-5-6","notes":null},
  {"id":"tq-20261231-grok5beta-index-medium","category":"knowledge","benchmark_name":"Artificial Analysis Intelligence Index","benchmark_version":"v5.1.1","score_numeric":57,"score_display":"57","score_unit":"index","tools":null,"reasoning_effort":"medium","evaluator":"Artificial Analysis","source":"https://artificialanalysis.ai/models/comparisons/grok-5-vs-claude-opus-5-6","notes":"Weighted cost per task at list prices was $1.76."},
  {"id":"tq-20261231-grok5beta-terminal-medium","category":"coding","benchmark_name":"Terminal-Bench 4.1","benchmark_version":null,"score_numeric":63.6,"score_display":"63.6%","score_unit":"percent","tools":true,"reasoning_effort":"medium","evaluator":"Artificial Analysis","source":"https://artificialanalysis.ai/models/comparisons/grok-5-vs-claude-opus-5-6","notes":null},
  {"id":"tq-20261231-grok5beta-briefcase-medium","category":"professional","benchmark_name":"AA-Briefcase","benchmark_version":"v1.1","score_numeric":1726,"score_display":"1726 Elo","score_unit":"elo","tools":true,"reasoning_effort":"medium","evaluator":"Artificial Analysis","source":"https://artificialanalysis.ai/models/comparisons/grok-5-vs-claude-opus-5-6","notes":null},
  {"id":"tq-20261231-grok5beta-index-high","category":"knowledge","benchmark_name":"Artificial Analysis Intelligence Index","benchmark_version":"v5.1.1","score_numeric":60,"score_display":"60","score_unit":"index","tools":null,"reasoning_effort":"high","evaluator":"Artificial Analysis","source":"https://artificialanalysis.ai/models/comparisons/grok-5-vs-claude-opus-5-6","notes":"Weighted cost per task at list prices was $2.98."},
  {"id":"tq-20261231-grok5beta-terminal-high","category":"coding","benchmark_name":"Terminal-Bench 4.1","benchmark_version":null,"score_numeric":68.2,"score_display":"68.2%","score_unit":"percent","tools":true,"reasoning_effort":"high","evaluator":"Artificial Analysis","source":"https://artificialanalysis.ai/models/comparisons/grok-5-vs-claude-opus-5-6","notes":null},
  {"id":"tq-20261231-grok5beta-briefcase-high","category":"professional","benchmark_name":"AA-Briefcase","benchmark_version":"v1.1","score_numeric":1790,"score_display":"1790 Elo","score_unit":"elo","tools":true,"reasoning_effort":"high","evaluator":"Artificial Analysis","source":"https://artificialanalysis.ai/models/comparisons/grok-5-vs-claude-opus-5-6","notes":null},
  {"id":"tq-20261231-grok5beta-index-max","category":"knowledge","benchmark_name":"Artificial Analysis Intelligence Index","benchmark_version":"v5.1.1","score_numeric":60,"score_display":"60","score_unit":"index","tools":null,"reasoning_effort":"max","evaluator":"Artificial Analysis","source":"https://artificialanalysis.ai/models/comparisons/grok-5-vs-claude-opus-5-6","notes":"Weighted cost per task at list prices was $6.97."},
  {"id":"tq-20261231-grok5beta-terminal-max","category":"coding","benchmark_name":"Terminal-Bench 4.1","benchmark_version":null,"score_numeric":67.7,"score_display":"67.7%","score_unit":"percent","tools":true,"reasoning_effort":"max","evaluator":"Artificial Analysis","source":"https://artificialanalysis.ai/models/comparisons/grok-5-vs-claude-opus-5-6","notes":null},
  {"id":"tq-20261231-grok5beta-briefcase-max","category":"professional","benchmark_name":"AA-Briefcase","benchmark_version":"v1.1","score_numeric":1822,"score_display":"1822 Elo","score_unit":"elo","tools":true,"reasoning_effort":"max","evaluator":"Artificial Analysis","source":"https://artificialanalysis.ai/models/comparisons/grok-5-vs-claude-opus-5-6","notes":null},
  {"id":"tq-20261231-grok5beta-science","category":"math_reasoning","benchmark_name":"Terminal-Bench-Science 0.1","benchmark_version":null,"score_numeric":78.6,"score_display":"78.6%","score_unit":"percent","tools":true,"reasoning_effort":"max","evaluator":"Artificial Analysis","source":"https://artificialanalysis.ai/models/comparisons/grok-5-vs-claude-opus-5-6","notes":null},
  {"id":"tq-20261231-grok5beta-hle","category":"math_reasoning","benchmark_name":"HLE-Diamond","benchmark_version":null,"score_numeric":60.2,"score_display":"60.2%","score_unit":"percent","tools":null,"reasoning_effort":"max","evaluator":"Artificial Analysis","source":"https://artificialanalysis.ai/models/comparisons/grok-5-vs-claude-opus-5-6","notes":null},
  {"id":"tq-20261231-grok5beta-codebench","category":"coding","benchmark_name":"CodeBench 4.1","benchmark_version":null,"score_numeric":67.5,"score_display":"67.5%","score_unit":"percent","tools":true,"reasoning_effort":"max","evaluator":"SpaceX Super Intelligence","source":"https://spacexsi.com/news/grok-5","notes":null},
  {"id":"tq-20261231-grok5beta-tesla","category":"coding","benchmark_name":"TeslaBench","benchmark_version":null,"score_numeric":85.3,"score_display":"85.3%","score_unit":"percent","tools":true,"reasoning_effort":"max","evaluator":"SpaceX Super Intelligence","source":"https://spacexsi.com/news/grok-5","notes":"Internal evaluation of embedded software changes using vehicle simulations."},
  {"id":"tq-20261231-grok5beta-officeqa","category":"professional","benchmark_name":"OfficeQA Pro V2","benchmark_version":null,"score_numeric":78.9,"score_display":"78.9%","score_unit":"percent","tools":null,"reasoning_effort":"max","evaluator":"SpaceX Super Intelligence","source":"https://spacexsi.com/news/grok-5","notes":null}
]$benchmarks$::jsonb) AS evidence(
  id TEXT, category TEXT, benchmark_name TEXT, benchmark_version TEXT,
  score_numeric DOUBLE PRECISION, score_display TEXT, score_unit TEXT, tools BOOLEAN,
  reasoning_effort TEXT, evaluator TEXT, source TEXT, notes TEXT
)
ON CONFLICT (id) DO UPDATE SET
  category = EXCLUDED.category,
  benchmark_name = EXCLUDED.benchmark_name,
  benchmark_version = EXCLUDED.benchmark_version,
  score_numeric = EXCLUDED.score_numeric,
  score_display = EXCLUDED.score_display,
  score_unit = EXCLUDED.score_unit,
  tools = EXCLUDED.tools,
  reasoning_effort = EXCLUDED.reasoning_effort,
  evaluator = EXCLUDED.evaluator,
  source = EXCLUDED.source,
  notes = EXCLUDED.notes,
  updated_at = NOW();

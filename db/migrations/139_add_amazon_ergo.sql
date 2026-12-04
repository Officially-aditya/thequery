-- Publish the Amazon Ergo model card in the glossary.
WITH amazon_ergo_entry AS (
  SELECT $body$Amazon released Ergo 1.0 on December 1, 2026 for software engineering and multi-step agent workflows. It accepts and returns text, including code, structured responses, and tool calls. AWS offers a managed endpoint on Amazon Bedrock, and Amazon publishes downloadable checkpoints on Hugging Face.

## Core profile

| Specification | Amazon Ergo 1.0 |
| --- | --- |
| Developer | Amazon |
| Release date | December 1, 2026 |
| Bedrock model ID | `amazon.ergo-1.0` |
| Architecture | [Mixture-of-experts](/glossary/mixture-of-experts) transformer |
| Parameters | 1.1 trillion total, 55 billion active per token |
| [Context window](/glossary/context-window) | 1,048,576 tokens |
| Maximum output | 131,072 tokens |
| Knowledge cutoff | May 2026 |
| Input and output | Text |
| Availability | Amazon Bedrock and downloadable checkpoints |
| Weights license | Amazon Ergo Open-Weights License |

Ergo routes each token through a subset of its experts, which reduces the computation per token. A deployed checkpoint still includes all the experts. In a coding workflow, an [agent harness](/glossary/agent-harness) can expose tools to inspect a repository, apply a patch, and run tests. [Tool calling](/glossary/tool-calling) lets Ergo request those actions and use their results in the next turn.

## Benchmarks

| Evaluation | Ergo result | Evaluator |
| --- | ---: | --- |
| DeepSWE, pass@1 | 74.2% | Amazon |
| FrontierSWE v2 | 31.5% | Amazon |
| Terminal-Bench 4.0, pass@1 | 46.2% | Amazon |
| ProgramBench, almost resolved | 23.5% | Amazon |
| Terminal-Bench Science 0.1, pass@1 | 21.3% | Amazon |
| FMR-Bench AI SWE, pass@1 | 65.4% | Amazon, internal tasks |
| FMR-Bench Ultra Long Horizon, pass@1 | 20.5% | Amazon, internal tasks |
| Artificial Analysis Intelligence Index v5.0.2 | 38 | Artificial Analysis |

Amazon ran the public coding evaluations in its launch table and built FMR-Bench from internal tasks. Pass@1 estimates the chance that a single attempt succeeds under the evaluation setup. Artificial Analysis's composite uses nine evaluations, including Terminal-Bench 4.1. An agent's tools, harness, and task budget can affect its results.

## Bedrock pricing and performance

AWS lists these rates in USD per million tokens. The same rates apply to the Standard, Flex, and Batch tiers.

| Inference profile | Input | Output | Cache read | Cache write (30 minutes) |
| --- | ---: | ---: | ---: | ---: |
| Global | \$1.00 | \$3.00 | \$0.03 | \$1.25 |
| US Geo | \$1.10 | \$3.30 | \$0.033 | \$1.375 |

Global routes requests across eligible AWS Regions and uses `global.amazon.ergo-1.0`. US Geo uses `us.amazon.ergo-1.0` and keeps routing within the United States. Bedrock requires a cross-Region profile for Ergo. The model supports streaming, explicit and implicit prompt caching, structured outputs, and client-side tool use.

Amazon reports more than 400 output tokens per second on its standard Trainium3 deployment. Artificial Analysis measured about 300 output tokens per second during launch week. Amazon also reported 2,200 output tokens per second for Turbo on Trainium3SR, which it announced in limited preview with pricing to follow.

## Self-hosting

Amazon publishes the checkpoint in MXFP4 (626 GB), MXFP8 (1.17 TB), and BF16 (2.22 TB). Those figures describe the weight downloads. Serving also requires memory for the attention cache and runtime. Amazon documents SGLang and vLLM support and specifies the BF16 checkpoint for inference or fine-tuning with Hugging Face Transformers.

The Amazon Ergo Open-Weights License allows modification, redistribution, and commercial use subject to its terms and acceptable-use policy.$body$::text AS body
)
INSERT INTO content_items (
  id, kind, slug, parent_slug, path, title, summary, body, blocks, sources, metadata,
  cover_image_url, cover_image_alt, status, published_at, sort_order
)
SELECT
  'glossary:amazon-ergo',
  'glossary',
  'amazon-ergo',
  '',
  'glossary/amazon-ergo',
  'Amazon Ergo',
  'Amazon''s open-weight reasoning model for coding and AI agents, with 1.1T total parameters, 55B active per token, and a 1M-token context window.',
  amazon_ergo_entry.body,
  jsonb_build_array(jsonb_build_object('id', 'markdown-1', 'type', 'markdown', 'content', amazon_ergo_entry.body)),
  jsonb_build_array(
    jsonb_build_object('title', 'Introducing Amazon Ergo', 'url', 'https://www.aboutamazon.com/amazon-ergo'),
    jsonb_build_object('title', 'Amazon Ergo-1.0 on Amazon Bedrock', 'url', 'https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-amazon-ergo-1-0.html'),
    jsonb_build_object('title', 'Amazon Ergo Bedrock pricing', 'url', 'https://aws.amazon.com/products/ergo/pricing/'),
    jsonb_build_object('title', 'Amazon-FMR Ergo weights and model card', 'url', 'https://huggingface.co/Amazon-FMR/Ergo'),
    jsonb_build_object('title', 'Amazon Ergo Open-Weights License', 'url', 'https://huggingface.co/Amazon-FMR/Ergo/blob/main/LICENSE.md'),
    jsonb_build_object('title', 'Amazon Ergo evaluation at Artificial Analysis', 'url', 'https://artificialanalysis.ai/models/amazon-ergo/')
  ),
  jsonb_build_object(
    'category', 'Models & Architectures',
    'relatedTerms', jsonb_build_array('mixture-of-experts', 'open-weight-model', 'context-window', 'agent-harness', 'tool-calling', 'ai-agent'),
    'seoDescription', 'Amazon Ergo model card covering the 1.1T-parameter open-weight model, 1M context, coding benchmarks, Bedrock pricing, and self-hosting.',
    'seoKeywords', jsonb_build_array('Amazon Ergo 1.0', 'amazon.ergo-1.0', 'Amazon Ergo Bedrock', 'Amazon Ergo open weights', 'Amazon Ergo context window')
  ),
  NULL,
  NULL,
  'published',
  DATE '2026-12-01',
  0
FROM amazon_ergo_entry
WHERE true
ON CONFLICT (kind, slug, parent_slug) DO UPDATE SET
  path = EXCLUDED.path,
  title = EXCLUDED.title,
  summary = EXCLUDED.summary,
  body = EXCLUDED.body,
  blocks = EXCLUDED.blocks,
  sources = EXCLUDED.sources,
  metadata = EXCLUDED.metadata,
  status = EXCLUDED.status,
  published_at = EXCLUDED.published_at,
  sort_order = EXCLUDED.sort_order,
  updated_at = NOW();

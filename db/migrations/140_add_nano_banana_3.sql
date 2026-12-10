-- Publish the Nano Banana 3 model card in the glossary.
WITH nano_banana_3_entry AS (
  SELECT $body$Google DeepMind released Nano Banana 3 on December 8, 2026. The model can generate an image from a prompt, isolate objects in an existing image, and build up edits over several turns. Google adapted it from Gemini 3.6 Flash and uses other Gemini models, including Gemini 4 Hydrogen, for some extended capabilities.

## Core profile

| Specification | Nano Banana 3 |
| --- | --- |
| Developer | Google DeepMind |
| Release date | December 8, 2026 |
| Gemini API model ID | `gemini-nano-banana-3` |
| Gemini API inputs | Text, images, and video |
| Gemini API outputs | Images and text |
| Gemini API token limits | 131,072 input and 65,536 output per request |
| Image resolution | Native 1K and 2K, with upscaling to 4K or 8K |
| Thinking levels | Minimal, medium (default), and high |
| Access | Proprietary hosted model |

DeepMind's technical card lists a model-level context window of up to 1 million tokens. The lower input limit in the table is the one Google publishes for requests to the Gemini Developer API.

## Object editing, layers, and SVG

The editor can target an object from a tap, a scribble, or a text description. Developers can also supply a black-and-white mask, where white marks the region the model is allowed to edit. A catalog team could use a mask to replace the surface under a product while preserving the product itself.

Layer decomposition turns a flattened image into three to six full-canvas PNG layers. It works like stacking clear sheets, with a separate layer for the backdrop and each group of foreground elements. When the model fills in an area that was hidden behind an object, it generates those missing pixels. The model can also generate or export individual assets as transparent PNGs.

The API and Google Flow can return a layered SVG. A poster headline in that file can remain editable text, while photographic elements can be embedded as raster layers. Google also documents direct upscaling for existing images and support for up to 14 reference images when composing a new one.

## Benchmarks

Google DeepMind tested Nano Banana 3 and Nano Banana 2.1 with thinking enabled. Its December 2026 evaluation reports Elo scores from side-by-side human comparisons, along with separate scores for transparency and precise editing.

| Google DeepMind evaluation | Nano Banana 3 | Nano Banana 2.1 | GPT-Image-2.5 Sunburst |
| --- | ---: | ---: | ---: |
| Character consistency (Elo) | 1,053 ± 14 | 960 ± 20 | 1,016 ± 9 |
| Layer decomposition (Elo) | 1,109 ± 24 | Unreported | 997 ± 17 |
| Color control (Elo) | 1,033 ± 20.5 | 879 ± 14.5 | 1,146 ± 17 |
| Stylization (Elo) | 1,040 ± 17.5 | 1,098 ± 13 | 970 ± 11.5 |
| Precise editing (score) | 0.824 | 0.701 | 0.794 |
| Transparency (score) | 0.930 | 0.429 | 0.922 |

Google's table gives Nano Banana 3 a higher precise-edit score than both comparison models. Nano Banana 2.1 scored higher on stylization and GPT-Image-2.5 Sunburst scored higher on color control.

On Arena's independent December 8 leaderboards, Nano Banana 3 placed second of 51 for multi-image editing (1,498 ± 11), fourth of 66 for single-image editing (1,480 ± 10), and seventh of 89 for text-to-image generation (1,356 ± 13). Each leaderboard measures user preferences on a different task.

## Gemini API pricing

Google lists these USD prices for square image outputs. Text and media inputs, and any generated text or thinking tokens, are billed separately.

| Resolution | Standard per image | Batch per image |
| --- | ---: | ---: |
| 1K (1,024 × 1,024) | $0.0336 | $0.0168 |
| 2K (2,048 × 2,048) | $0.0504 | $0.0252 |
| 4K (4,096 × 4,096) | $0.113 | $0.0567 |
| 8K (8,192 × 8,192) | $0.3402 | $0.1701 |

Standard rates per million tokens are $1.50 for input, $7.50 for text and thinking output, and $30 for image output. Batch rates are half the standard token rates. Layered SVGs are billed for text and generated raster output. The 1K image-output price matches Nano Banana 2.1.

## Availability and limitations

Google began rolling out Nano Banana 3 to free and paid Gemini app users aged 18 and older, with usage limits that vary by plan. Developers can call it through `generateContent` or the Interactions API on the paid Gemini Developer API tier. It is also rolling out through Google AI Studio, Google Flow, and Gemini for business, with features varying by product.

DeepMind reports that small text can blur at 1K, long passages of text can render poorly, and characters may change appearance across edits. Google says generated and edited images carry a SynthID watermark and C2PA Content Credentials, which document the image's origin and edit history.$body$::text AS body
)
INSERT INTO content_items (
  id, kind, slug, parent_slug, path, title, summary, body, blocks, sources, metadata,
  cover_image_url, cover_image_alt, status, published_at, sort_order
)
SELECT
  'glossary:nano-banana-3',
  'glossary',
  'nano-banana-3',
  '',
  'glossary/nano-banana-3',
  'Nano Banana 3',
  'Google DeepMind''s image generation and editing model with object-level edits, transparent PNGs, layered SVG output, and upscaling to 8K.',
  nano_banana_3_entry.body,
  jsonb_build_array(jsonb_build_object('id', 'markdown-1', 'type', 'markdown', 'content', nano_banana_3_entry.body)),
  jsonb_build_array(
    jsonb_build_object('title', 'Introducing Nano Banana 3', 'url', 'https://blog.google/innovation-and-ai/models-and-research/gemini-models/nano-banana-3/'),
    jsonb_build_object('title', 'Google DeepMind Nano Banana 3 model card', 'url', 'https://deepmind.google/models/model-cards/nano-banana-3/'),
    jsonb_build_object('title', 'Gemini Developer API model reference', 'url', 'https://aistudio.google.com/docs/models/gemini-nano-banana-3'),
    jsonb_build_object('title', 'Gemini API image generation and editing guide', 'url', 'https://aistudio.google.com/docs/image-generation'),
    jsonb_build_object('title', 'Nano Banana 3 Gemini API pricing', 'url', 'https://aistudio.google.com/docs/pricing#gemini-nano-banana-3'),
    jsonb_build_object('title', 'Arena multi-image editing results', 'url', 'https://arena.ai/leaderboard/image/image-edit/multi-image/models/gemini-nano-banana-3-jjha'),
    jsonb_build_object('title', 'Arena single-image editing results', 'url', 'https://arena.ai/leaderboard/image/image-edit/single-image/models/gemini-nano-banana-3-jjha'),
    jsonb_build_object('title', 'Arena text-to-image results', 'url', 'https://arena.ai/leaderboard/image/text-to-image/models/gemini-nano-banana-3-jjha')
  ),
  jsonb_build_object(
    'category', 'Models & Architectures',
    'relatedTerms', jsonb_build_array('google-deepmind', 'gemini-4-hydrogen', 'gpt-image-2', 'computer-vision', 'synthid', 'benchmark'),
    'seoDescription', 'Nano Banana 3 model card covering Google''s image editing, layered SVG, 8K upscaling, Gemini API pricing, and independent image benchmarks.',
    'seoKeywords', jsonb_build_array('Google Nano Banana 3', 'gemini-nano-banana-3', 'Nano Banana 3 API', 'Nano Banana 3 layered SVG', 'Nano Banana 3 8K')
  ),
  NULL,
  NULL,
  'published',
  DATE '2026-12-10',
  0
FROM nano_banana_3_entry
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

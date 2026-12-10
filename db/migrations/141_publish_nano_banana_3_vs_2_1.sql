-- Register both models for the comparison picker, then publish the authored page.
WITH model_versions (slug, name, release_date, api_id, output_tokens, image_output, product_access, focus) AS (
  VALUES
    ('nano-banana-3', 'Nano Banana 3', DATE '2026-12-08', 'gemini-nano-banana-3', 65536,
      'Up to 8K, with transparent PNGs and editable layered SVG',
      'Gemini app, Google AI Studio, Google Flow, and Gemini for business',
      'Object-level editing, layered assets, and 8K upscaling'),
    ('nano-banana-2-1', 'Nano Banana 2.1', DATE '2026-10-06', 'gemini-nano-banana-2.1', 32768,
      'Up to 4K', 'Google AI Studio and Gemini for business',
      'Prompt-based image generation and conversational edits')
)
INSERT INTO models (slug, name, developer, family, release_date, ga_date, access, comparison_data, sources)
SELECT
  slug, name, 'Google DeepMind', 'Nano Banana', release_date, release_date, 'proprietary',
  jsonb_build_object(
    'Developer', 'Google DeepMind',
    'Release date', release_date::text,
    'API model ID', api_id,
    'Context window', '131,072 input tokens in the Gemini Developer API',
    'Max output', output_tokens::text || ' tokens',
    'Reasoning / effort', 'Minimal, medium (default), and high',
    'Input / 1M tokens', '$1.50',
    'Output / 1M tokens', '$7.50 text and thinking, $30 images',
    'Batch / flex discount', '50% off on Batch',
    'Text input', 'Yes',
    'Image / vision input', 'Yes',
    'Video input', 'Yes',
    'Text output', 'Yes',
    'Image output', image_output,
    'API access', 'Paid Gemini Developer API',
    'Product access', product_access,
    'Weights / license', 'Proprietary hosted model',
    'Primary focus', focus
  ),
  jsonb_build_array(
    jsonb_build_object('title', name || ' Gemini API reference', 'url', 'https://aistudio.google.com/docs/models/' || api_id),
    jsonb_build_object('title', name || ' Gemini API pricing', 'url', 'https://aistudio.google.com/docs/pricing#' || api_id)
  )
FROM model_versions
WHERE true
ON CONFLICT (slug) DO UPDATE SET
  name = EXCLUDED.name,
  developer = EXCLUDED.developer,
  family = EXCLUDED.family,
  release_date = EXCLUDED.release_date,
  ga_date = EXCLUDED.ga_date,
  access = EXCLUDED.access,
  comparison_data = EXCLUDED.comparison_data,
  sources = EXCLUDED.sources,
  verified_at = NOW(),
  updated_at = NOW();

WITH copy AS (
  SELECT
    jsonb_build_array('Nano Banana 3', 'Nano Banana 2.1') AS model_names,
    $intro$[Nano Banana 3](/glossary/nano-banana-3) and Nano Banana 2.1 cost the same per image at 1K, 2K, and 4K on the Gemini Developer API. The December 8, 2026 release adds a different set of editing tools at those prices. You can mark the pixels to change, remove a background, split a flat image into layers, and export an SVG with editable text.

Nano Banana 3 ranked ahead of 2.1 on Arena's text-to-image and editing leaderboards at launch. Nano Banana 2.1 still scored higher on stylization in Google DeepMind's own evaluation. That matters for workflows built around a particular look.$intro$ AS intro,
    $editing$## What changes when you edit an image

Both models take a prompt and up to 14 reference images. Nano Banana 3 gives the editor more control over the part that changes. A binary mask works like a stencil. White pixels mark the area to edit, and the original image supplies the pixels outside that area. A product photographer can change the surface under a bottle while keeping the label and the bottle itself in place.

Nano Banana 3 can return a cutout as a PNG with actual transparent pixels. It can also separate a scene into three to six full-size PNG layers aligned to the same canvas. Each layer can move independently, like clear sheets stacked over a backdrop. The model generates any background pixels it needs to fill behind an extracted object. For graphics with copy, the layered SVG option can keep a headline editable as text while embedding photographic elements as images.

Google describes 1K and 2K as Nano Banana 3's native resolutions, with 4K and 8K available through upscaling. It can also upscale an existing image directly. Long passages and fine lettering can still render poorly, according to DeepMind's model card. The ability to export an editable headline is especially useful when that copy needs another review.$editing$ AS editing,
    $pricing$## What the API charges

At Google's listed Standard rates, 1,000 square 2K images cost $50.40 in image output on either model. The same output costs $25.20 on Batch. Input and any text or thinking output are additional charges, so two runs with the same number of images can still produce different bills.

Layered jobs can produce more than one billable image. Google Cloud gives the example of a four-layer 2K decomposition, which consumes 6,720 image-output tokens across four layers. A layered SVG can incur charges for generated raster layers and the SVG markup. Size and the number of returned layers both affect the bill.$pricing$ AS pricing,
    $evaluation$## What the benchmarks show

Google DeepMind tested both models with thinking enabled. Its Elo rows come from side-by-side human judgments on specific tasks. The rows labeled score use the model card's own scales. Nano Banana 3's precise-edit score rose from 0.701 to 0.824 and its character consistency rating increased by 93 Elo points. Nano Banana 2.1 led the stylization test by 58 Elo points.

Arena's rankings are based on user preferences in head-to-head comparisons. On its December 8 snapshot, Nano Banana 3 scored 82 points above 2.1 when editing from several images, 64 points above it on single-image editing, and 51 points above it on text-to-image generation. Each Arena leaderboard has its own score scale. Those votes capture which outputs users preferred on the submitted tasks, and Google's stylization test covers a narrower kind of edit.$evaluation$ AS evaluation,
    $choice$## Which version fits the job

Nano Banana 3 fits workflows that need transparent cutouts, precise regional edits, editable layers, or 8K delivery. An asset that will go through several rounds of edits can stay in layers through review, with upscaling reserved for the final export.

Nano Banana 2.1 still fits a prompt-based workflow whose approved outputs already match a brand or illustration style. Google says its API endpoint remains available with no announced shutdown date. For that kind of workflow, compare the same prompts and references at matching sizes and thinking levels. The approval rate, retry count, and cost per accepted image will show whether switching helps.$choice$ AS choice
)
INSERT INTO content_items (
  id, kind, slug, parent_slug, path, title, summary, body, blocks, sources, metadata,
  status, published_at, sort_order
)
SELECT
  'comparison:nano-banana-3-vs-nano-banana-2-1',
  'comparison',
  'nano-banana-3-vs-nano-banana-2-1',
  '',
  'comparisons/nano-banana-3-vs-nano-banana-2-1',
  'Nano Banana 3 vs Nano Banana 2.1',
  'Compare Nano Banana 3 and Nano Banana 2.1 on image editing, transparency, layered SVG, 8K output, Gemini API pricing, and benchmarks.',
  concat_ws(E'\n\n', copy.intro, copy.editing, copy.pricing, copy.evaluation, copy.choice),
  jsonb_build_array(
    jsonb_build_object('id', 'nano-banana-intro', 'type', 'markdown', 'content', copy.intro),
    jsonb_build_object('id', 'nano-banana-specs', 'type', 'spec_table', 'title', 'Specifications',
      'columns', copy.model_names, 'rows', $rows$[
        ["Developer", "Google DeepMind", "Google DeepMind"],
        ["Gemini API release date", "December 8, 2026", "October 6, 2026"],
        ["API model ID", "gemini-nano-banana-3", "gemini-nano-banana-2.1"],
        ["API input token limit", "131,072", "131,072"],
        ["API output token limit", "65,536", "32,768"],
        ["Thinking levels", "Minimal, medium (default), and high", "Minimal, medium (default), and high"],
        ["Reference images per prompt", "Up to 14", "Up to 14"],
        ["Gemini Developer API access", "Paid tier", "Paid tier"]
      ]$rows$::jsonb),
    jsonb_build_object('id', 'nano-banana-editing-features', 'type', 'spec_table', 'title', 'Editing and output formats',
      'columns', copy.model_names, 'rows', $rows$[
        ["Image output sizes", "1K and 2K native, upscaled to 4K or 8K", "1K, 2K, and 4K"],
        ["Multi-turn prompt editing", "Supported", "Supported"],
        ["Binary-mask editing", "Supported", "Unavailable"],
        ["Transparent PNG output", "Built-in alpha channel", "Unavailable as a native output"],
        ["Layer decomposition", "Three to six aligned PNG layers", "Unavailable"],
        ["Layered SVG", "Editable text, groups, and embedded raster layers", "Unavailable"],
        ["Dedicated upscaling", "2K, 4K, or 8K", "Unavailable"]
      ]$rows$::jsonb),
    jsonb_build_object('id', 'nano-banana-editing-notes', 'type', 'markdown', 'content', copy.editing),
    jsonb_build_object('id', 'nano-banana-prices', 'type', 'spec_table', 'title', 'Gemini API pricing in USD',
      'columns', copy.model_names, 'rows', $rows$[
        ["1K image (Standard / Batch)", "$0.0336 / $0.0168", "$0.0336 / $0.0168"],
        ["2K image (Standard / Batch)", "$0.0504 / $0.0252", "$0.0504 / $0.0252"],
        ["4K image (Standard / Batch)", "$0.113 / $0.0567", "$0.113 / $0.0567"],
        ["8K image (Standard / Batch)", "$0.3402 / $0.1701", "Unavailable"],
        ["Input per 1M tokens (Standard / Batch)", "$1.50 / $0.75", "$1.50 / $0.75"],
        ["Text and thinking per 1M output tokens (Standard / Batch)", "$7.50 / $3.75", "$7.50 / $3.75"],
        ["Images per 1M output tokens (Standard / Batch)", "$30 / $15", "$30 / $15"]
      ]$rows$::jsonb),
    jsonb_build_object('id', 'nano-banana-pricing-notes', 'type', 'markdown', 'content', copy.pricing),
    jsonb_build_object('id', 'nano-banana-deepmind-results', 'type', 'spec_table', 'title', 'Google DeepMind benchmarks',
      'columns', copy.model_names, 'rows', $rows$[
        ["Character consistency (Elo)", "1,053 ± 14", "960 ± 20"],
        ["Product consistency (Elo)", "1,053 ± 15", "979 ± 12"],
        ["Mask or ink-based editing (Elo)", "1,072 ± 16", "972 ± 14"],
        ["Stylization (Elo)", "1,040 ± 17.5", "**1,098 ± 13**"],
        ["Precise editing (score)", "0.824", "0.701"],
        ["Text rendering (score)", "0.716", "0.592"],
        ["Transparency (score)", "0.930", "0.429"]
      ]$rows$::jsonb),
    jsonb_build_object('id', 'nano-banana-arena-results', 'type', 'spec_table', 'title', 'Independent Arena results',
      'columns', copy.model_names, 'rows', $rows$[
        ["Text-to-image", "1,356 (#7 of 89)", "1,305 (#10 of 89)"],
        ["Single-image editing", "1,480 (#4 of 66)", "1,416 (#12 of 66)"],
        ["Multi-image editing", "1,498 (#2 of 51)", "1,416 (#10 of 51)"]
      ]$rows$::jsonb),
    jsonb_build_object('id', 'nano-banana-evaluation-notes', 'type', 'markdown', 'content', copy.evaluation),
    jsonb_build_object('id', 'nano-banana-workflow-fit', 'type', 'markdown', 'content', copy.choice)
  ),
  $sources$[
    {"title":"Nano Banana 3 Gemini API reference","url":"https://aistudio.google.com/docs/models/gemini-nano-banana-3"},
    {"title":"Nano Banana 2.1 Gemini API reference","url":"https://aistudio.google.com/docs/models/gemini-nano-banana-2.1"},
    {"title":"Gemini API image generation and editing guide","url":"https://aistudio.google.com/docs/image-generation"},
    {"title":"Gemini Developer API pricing for both models","url":"https://aistudio.google.com/docs/pricing#gemini-nano-banana-3"},
    {"title":"Nano Banana 3 Google Cloud image billing","url":"https://docs.cloud.google.com/gemini/platform/models/gemini/nano-banana-3#output-image-tokens"},
    {"title":"Google DeepMind model card and evaluation","url":"https://deepmind.google/models/model-cards/nano-banana-3/"},
    {"title":"Gemini API release notes","url":"https://aistudio.google.com/docs/changelog#12-08-2026"},
    {"title":"Arena text-to-image leaderboard results","url":"https://arena.ai/leaderboard/image/text-to-image/models/gemini-nano-banana-3-jjha"},
    {"title":"Arena single-image editing leaderboard results","url":"https://arena.ai/leaderboard/image/image-edit/single-image/models/gemini-nano-banana-3-jjha"},
    {"title":"Arena multi-image editing leaderboard results","url":"https://arena.ai/leaderboard/image/image-edit/multi-image/models/gemini-nano-banana-3-jjha"}
  ]$sources$::jsonb,
  jsonb_build_object('modelA', 'nano-banana-3', 'modelB', 'nano-banana-2-1'),
  'published', DATE '2026-12-10', 0
FROM copy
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

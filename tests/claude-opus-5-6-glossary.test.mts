import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import path from "node:path";
import test from "node:test";
import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import ReactMarkdown from "react-markdown";
import {
  prepareGlossaryMarkdown,
  rehypePlugins,
  remarkPlugins,
} from "../lib/glossary-linking.mjs";

const root = path.resolve(import.meta.dirname, "..");
const migrationPath = path.join(root, "db/migrations/145_add_claude_opus_5_6.sql");

const glossary = JSON.parse(await readFile(path.join(root, "data/glossary.json"), "utf8")) as Array<{
  name: string;
  slug: string;
  category: string;
  lastUpdated: string;
  shortDef: string;
  fullDef: string;
  references: Array<{ title: string; url: string }>;
  seoDescription: string;
  seoKeywords: string[];
  relatedTerms: string[];
}>;

test("Claude Opus 5.6 migration is registered and builds the glossary, model, and benchmark rows", async () => {
  const [runner, migration, contentLib, modelsLib, linksLib, nextConfig] = await Promise.all([
    readFile(path.join(root, "scripts/migrate.mjs"), "utf8"),
    readFile(migrationPath, "utf8"),
    readFile(path.join(root, "lib/content.ts"), "utf8"),
    readFile(path.join(root, "lib/models.ts"), "utf8"),
    readFile(path.join(root, "lib/glossary-links.ts"), "utf8"),
    readFile(path.join(root, "next.config.ts"), "utf8"),
  ]);

  assert.match(runner, /145_add_claude_opus_5_6/);
  assert.match(contentLib, /claude-opus-5-6-145/);
  assert.match(modelsLib, /model-catalog-options-v\d+/);
  assert.match(linksLib, /glossary-learn-more-v\d+/);
  assert.match(nextConfig, /\/glossary\/claude-opus-5\.6/);
  assert.match(nextConfig, /\/glossary\/opus-5-6/);
  assert.match(migration, /'glossary:claude-opus-5-6'/);
  assert.match(migration, /'claude-opus-5-6'/);
  assert.match(migration, /'glossary\/claude-opus-5-6'/);
  assert.match(migration, /'content', claude_opus_56_entry\.body/);
  assert.match(migration, /ON CONFLICT \(kind, slug, parent_slug\) DO UPDATE SET/);
  assert.match(migration, /DATE '2026-12-21'/);
  assert.match(migration, /'category', 'Models & Architectures'/);
  assert.match(migration, /'relatedTerms', jsonb_build_array/);
  assert.match(
    migration,
    /slug IN \('claude-opus-5-5', 'claude-fable-5-2', 'claude-opus-5', 'anthropic', 'claude-code'\)/,
  );
  assert.match(migration, /INSERT INTO models/);
  assert.match(migration, /'proprietary'/);
  assert.match(migration, /INSERT INTO model_benchmarks/);
});

test("Claude Opus 5.6 migration keeps the statement splitter intact", async () => {
  const migration = await readFile(migrationPath, "utf8");
  const statements = migration
    .split(/;\s*(?:\r?\n|$)/)
    .map((statement) => statement.trim())
    .filter(Boolean);

  assert.equal(statements.length, 4);
  assert.match(statements[0], /INSERT INTO content_items/);
  assert.match(statements[1], /UPDATE content_items/);
  assert.match(statements[2], /INSERT INTO models/);
  assert.match(statements[3], /INSERT INTO model_benchmarks/);
});

test("Claude Opus 5.6 seed body matches the migration body", async () => {
  const migration = await readFile(migrationPath, "utf8");
  const body = migration.match(/\$body\$([\s\S]*?)\$body\$::text AS body/)?.[1];
  const entry = glossary.find(({ slug }) => slug === "claude-opus-5-6");

  assert.ok(body);
  assert.ok(entry);
  assert.equal(entry.fullDef, body);
});

test("Claude Opus 5.6 entry carries specifications, benchmarks, pricing, CB-2 safeguards, and breaking changes", () => {
  const entry = glossary.find(({ slug }) => slug === "claude-opus-5-6");

  assert.ok(entry);
  assert.equal(entry.name, "Claude Opus 5.6");
  assert.equal(entry.category, "Models & Architectures");
  assert.equal(entry.lastUpdated, "2026-12-21");

  assert.match(entry.fullDef, /Claude Opus 5\.6 \(`claude-opus-5-6`\) is \[Anthropic\]\(\/glossary\/anthropic\)'s December 21, 2026 flagship Opus/);
  assert.match(entry.fullDef, /## Core profile/);
  assert.match(entry.fullDef, /## Lineup positioning and generation changes/);
  assert.match(entry.fullDef, /## Benchmark profile/);
  assert.match(entry.fullDef, /## Pricing and cache economics/);
  assert.match(entry.fullDef, /## Safeguards, CB-2 threshold, and alignment/);
  assert.match(entry.fullDef, /## API breaking changes and migration notes/);
  assert.match(entry.fullDef, /## Applications and workflow fit/);
  assert.match(entry.fullDef, /## Bottom line/);

  assert.match(entry.fullDef, /1,048,576/);
  assert.match(entry.fullDef, /128,000/);
  assert.match(entry.fullDef, /October 2026/);
  assert.match(entry.fullDef, /\$4\.00 input \/ \$20\.00 output/);
  assert.match(entry.fullDef, /\$0\.20/);
  assert.match(entry.fullDef, /57\.6%/);
  assert.match(entry.fullDef, /73\.0%/);
  assert.match(entry.fullDef, /79\.3%/);
  assert.match(entry.fullDef, /2,219/);
  assert.match(entry.fullDef, /70\.03%/);
  assert.match(entry.fullDef, /91\.4%/);
  assert.match(entry.fullDef, /82\.2%/);
  assert.match(entry.fullDef, /91\.2%/);
  assert.match(entry.fullDef, /CB-2/);
  assert.match(entry.fullDef, /Enterprise Frontier Safeguards/);
  assert.match(entry.fullDef, /schema_enforcement_failed/);
  assert.match(entry.fullDef, /computer_toolset_20260801/);
});

test("Claude Opus 5.6 markdown renders cleanly without accidental KaTeX spans", () => {
  const entry = glossary.find(({ slug }) => slug === "claude-opus-5-6");
  assert.ok(entry);

  const html = renderToStaticMarkup(
    React.createElement(
      ReactMarkdown,
      {
        remarkPlugins,
        rehypePlugins,
      },
      prepareGlossaryMarkdown(entry.fullDef),
    ),
  );

  assert.ok(!html.includes('class="katex"'), "unexpected KaTeX math rendering in Claude Opus 5.6 body");
});

test("Claude Opus 5.6 entry has no inline title or duplicated reference sections", () => {
  const entry = glossary.find(({ slug }) => slug === "claude-opus-5-6");
  assert.ok(entry);

  assert.ok(!/^# /.test(entry.fullDef));
  assert.ok(!entry.fullDef.includes("## References"));
  assert.ok(!entry.fullDef.includes("## Related Terms"));
  assert.ok(!entry.fullDef.includes("https://www.thequery.in/glossary/"));
  assert.equal(entry.references.length, 8);
});

test("Claude Opus 5.6 meets SEO length and keyword expectations", () => {
  const entry = glossary.find(({ slug }) => slug === "claude-opus-5-6");
  assert.ok(entry);

  assert.ok(entry.seoDescription.length >= 140, `Description too short: ${entry.seoDescription.length}`);
  assert.ok(entry.seoDescription.length <= 160, `Description too long: ${entry.seoDescription.length}`);
  assert.ok(entry.seoKeywords.includes("claude-opus-5-6"));
  assert.ok(entry.seoKeywords.includes("Claude Opus 5.6"));
});

test("Claude Opus 5.6 is recognized as a model card by page logic", () => {
  const entry = glossary.find(({ slug }) => slug === "claude-opus-5-6");
  assert.ok(entry);

  const MODEL_GLOSSARY_CATEGORY = "Models & Architectures";
  const MODEL_CARD_SIGNALS = [
    /\b(?:released|launched|introduced|announced)\b/i,
    /\bcontext window\b/i,
    /\b(?:input|output) tokens?\b/i,
    /\b(?:priced at|pricing|per million tokens?|cache reads?|cache writes?)\b/i,
    /\bbenchmarks?\b/i,
    /\bapi\b/i,
    /\b(?:open[- ]weights?|downloadable weights?|model weights?)\b/i,
    /\b(?:knowledge cutoff|max output|reasoning effort|tool calling)\b/i,
  ];
  const MODEL_CARD_STRONG_SIGNALS = [
    /\bcontext window\b/i,
    /\b(?:input|output) tokens?\b/i,
    /\b(?:priced at|pricing|per million tokens?|cache reads?|cache writes?)\b/i,
    /\b(?:open[- ]weights?|downloadable weights?|model weights?)\b/i,
    /\b(?:knowledge cutoff|max output|reasoning effort|tool calling)\b/i,
  ];

  const searchable = [
    entry.name,
    entry.shortDef,
    entry.fullDef,
    ...(entry.seoKeywords ?? []),
  ].join(" ");

  const signalCount = MODEL_CARD_SIGNALS.reduce(
    (count, signal) => count + (signal.test(searchable) ? 1 : 0),
    0,
  );
  assert.ok(signalCount >= 2);
  const hasStrongSignal = MODEL_CARD_STRONG_SIGNALS.some((signal) => signal.test(searchable));
  assert.ok(hasStrongSignal);
  assert.equal(entry.category, MODEL_GLOSSARY_CATEGORY);
});

test("every Claude Opus 5.6 related term and reciprocal link resolves in glossary or known database entries", () => {
  const entry = glossary.find(({ slug }) => slug === "claude-opus-5-6");
  const slugs = new Set(glossary.map((term) => term.slug));
  const databaseOnly = new Set(["claude-sonnet-5-5"]);

  assert.ok(entry);
  for (const slug of entry.relatedTerms) {
    assert.ok(slugs.has(slug) || databaseOnly.has(slug), `unresolved related term: ${slug}`);
  }

  for (const reciprocalSlug of ["claude-opus-5-5", "claude-fable-5-2", "claude-opus-5", "anthropic", "claude-code"]) {
    const reciprocal = glossary.find(({ slug }) => slug === reciprocalSlug);
    assert.ok(reciprocal, `missing reciprocal term: ${reciprocalSlug}`);
    assert.ok(
      reciprocal.relatedTerms.includes("claude-opus-5-6"),
      `${reciprocalSlug} is missing reciprocal claude-opus-5-6 link`,
    );
  }
});

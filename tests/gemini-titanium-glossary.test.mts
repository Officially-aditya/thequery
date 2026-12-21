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
const migrationPath = path.join(root, "db/migrations/143_add_gemini_titanium.sql");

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

test("Gemini Titanium migration is registered and builds the glossary, model, and benchmark rows", async () => {
  const [runner, migration, contentLib, modelsLib, linksLib] = await Promise.all([
    readFile(path.join(root, "scripts/migrate.mjs"), "utf8"),
    readFile(migrationPath, "utf8"),
    readFile(path.join(root, "lib/content.ts"), "utf8"),
    readFile(path.join(root, "lib/models.ts"), "utf8"),
    readFile(path.join(root, "lib/glossary-links.ts"), "utf8"),
  ]);

  assert.match(runner, /143_add_gemini_titanium/);
  assert.match(contentLib, /gemini-titanium-143/);
  assert.match(modelsLib, /model-catalog-options-v\d+/);
  assert.match(linksLib, /glossary-learn-more-v\d+/);
  assert.match(migration, /'glossary:gemini-titanium'/);
  assert.match(migration, /'gemini-titanium'/);
  assert.match(migration, /'glossary\/gemini-titanium'/);
  assert.match(migration, /'content', gemini_titanium_entry\.body/);
  assert.match(migration, /ON CONFLICT \(kind, slug, parent_slug\) DO UPDATE SET/);
  assert.match(migration, /DATE '2026-12-16'/);
  assert.match(migration, /'category', 'Models & Architectures'/);
  assert.match(migration, /'relatedTerms', jsonb_build_array/);
  assert.match(
    migration,
    /slug IN \('gemini-4-carbon', 'gemini-4-argon', 'gemini-4-neon', 'gemini-4-hydrogen', 'google-deepmind'\)/,
  );
  assert.match(migration, /INSERT INTO models/);
  assert.match(migration, /'restricted'/);
  assert.match(migration, /INSERT INTO model_benchmarks/);
});

test("Gemini Titanium migration keeps the statement splitter intact", async () => {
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

test("Gemini Titanium seed body matches the migration body", async () => {
  const migration = await readFile(migrationPath, "utf8");
  const body = migration.match(/\$body\$([\s\S]*?)\$body\$::text AS body/)?.[1];
  const entry = glossary.find(({ slug }) => slug === "gemini-titanium");

  assert.ok(body);
  assert.ok(entry);
  assert.equal(entry.fullDef, body);
});

test("Gemini Titanium entry carries Fairwind Beacon access, benchmarks, pricing, and undisclosed spec caveats", () => {
  const entry = glossary.find(({ slug }) => slug === "gemini-titanium");

  assert.ok(entry);
  assert.equal(entry.name, "Gemini Titanium");
  assert.equal(entry.category, "Models & Architectures");
  assert.equal(entry.lastUpdated, "2026-12-16");

  assert.match(entry.fullDef, /Gemini Titanium is \[Google DeepMind\]\(\/glossary\/google-deepmind\)'s specialized frontier cybersecurity AI model/);
  assert.match(entry.fullDef, /Fairwind Beacon/);
  assert.match(entry.fullDef, /## Core profile/);
  assert.match(entry.fullDef, /## Fairwind Beacon and access gating/);
  assert.match(entry.fullDef, /## Seven specialized cybersecurity capabilities/);
  assert.match(entry.fullDef, /## Benchmark profile and verification status/);
  assert.match(entry.fullDef, /## Pilot deployments and early-access results/);
  assert.match(entry.fullDef, /## Pricing and comparison with peers/);
  assert.match(entry.fullDef, /## Safeguards and safety profile/);
  assert.match(entry.fullDef, /## Applications and workflow fit/);
  assert.match(entry.fullDef, /## Bottom line/);

  assert.match(entry.fullDef, /SEC-bench Pro/);
  assert.match(entry.fullDef, /92\.2%/);
  assert.match(entry.fullDef, /ExploitBench PLUS/);
  assert.match(entry.fullDef, /63\.5%/);
  assert.match(entry.fullDef, /WebExploitBench v1\.2/);
  assert.match(entry.fullDef, /65\.9%/);
  assert.match(entry.fullDef, /76\.19%/);
  assert.match(entry.fullDef, /CWE-Bench v2/);
  assert.match(entry.fullDef, /77\.1%/);
  assert.match(entry.fullDef, /SRE-Bench/);
  assert.match(entry.fullDef, /99\.2%/);
  assert.match(entry.fullDef, /PostExploitBench/);
  assert.match(entry.fullDef, /87\.0%/);
  assert.match(entry.fullDef, /Gray Swan Indirect Prompt Injection 2\.0/);
  assert.match(entry.fullDef, /0\.3%/);
  assert.match(entry.fullDef, /\$6\.00 base input \/ \$30\.00 base output/);
  assert.match(entry.fullDef, /Not published by Google DeepMind/);
});

test("Gemini Titanium markdown renders cleanly without accidental KaTeX spans", () => {
  const entry = glossary.find(({ slug }) => slug === "gemini-titanium");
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

  assert.ok(!html.includes('class="katex"'), "unexpected KaTeX math rendering in Gemini Titanium body");
});

test("Gemini Titanium entry has no inline title or duplicated reference sections", () => {
  const entry = glossary.find(({ slug }) => slug === "gemini-titanium");
  assert.ok(entry);

  assert.ok(!/^# /.test(entry.fullDef));
  assert.ok(!entry.fullDef.includes("## References"));
  assert.ok(!entry.fullDef.includes("## Related Terms"));
  assert.ok(!entry.fullDef.includes("https://www.thequery.in/glossary/"));
  assert.equal(entry.references.length, 4);
});

test("Gemini Titanium meets SEO length and keyword expectations", () => {
  const entry = glossary.find(({ slug }) => slug === "gemini-titanium");
  assert.ok(entry);

  assert.ok(entry.seoDescription.length >= 140, `Description too short: ${entry.seoDescription.length}`);
  assert.ok(entry.seoDescription.length <= 160, `Description too long: ${entry.seoDescription.length}`);
  assert.ok(entry.seoKeywords.includes("gemini-titanium"));
  assert.ok(entry.seoKeywords.includes("Gemini Titanium"));
});

test("Gemini Titanium is recognized as a model card by page logic", () => {
  const entry = glossary.find(({ slug }) => slug === "gemini-titanium");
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

test("every Gemini Titanium related term and reciprocal link resolves in glossary or known database entries", () => {
  const entry = glossary.find(({ slug }) => slug === "gemini-titanium");
  const slugs = new Set(glossary.map((term) => term.slug));
  const databaseOnly = new Set(["gemini-4-argon", "gemini-4-carbon"]);

  assert.ok(entry);
  for (const slug of entry.relatedTerms) {
    assert.ok(slugs.has(slug) || databaseOnly.has(slug), `unresolved related term: ${slug}`);
  }

  for (const reciprocalSlug of ["gemini-4-hydrogen", "gemini-4-neon", "google-deepmind"]) {
    const reciprocal = glossary.find(({ slug }) => slug === reciprocalSlug);
    assert.ok(reciprocal, `missing reciprocal term: ${reciprocalSlug}`);
    assert.ok(
      reciprocal.relatedTerms.includes("gemini-titanium"),
      `${reciprocalSlug} is missing reciprocal gemini-titanium link`,
    );
  }
});

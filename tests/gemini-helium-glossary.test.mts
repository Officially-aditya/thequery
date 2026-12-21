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
const migrationPath = path.join(root, "db/migrations/144_add_gemini_helium.sql");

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

test("Gemini Helium migration is registered and builds the glossary, model, and benchmark rows", async () => {
  const [runner, migration, contentLib, modelsLib, linksLib, nextConfig] = await Promise.all([
    readFile(path.join(root, "scripts/migrate.mjs"), "utf8"),
    readFile(migrationPath, "utf8"),
    readFile(path.join(root, "lib/content.ts"), "utf8"),
    readFile(path.join(root, "lib/models.ts"), "utf8"),
    readFile(path.join(root, "lib/glossary-links.ts"), "utf8"),
    readFile(path.join(root, "next.config.ts"), "utf8"),
  ]);

  assert.match(runner, /144_add_gemini_helium/);
  assert.match(contentLib, /gemini-helium-144/);
  assert.match(modelsLib, /model-catalog-options-v\d+/);
  assert.match(linksLib, /glossary-learn-more-v\d+/);
  assert.match(nextConfig, /\/glossary\/gemini-4-helium/);
  assert.match(migration, /'glossary:gemini-helium'/);
  assert.match(migration, /'gemini-helium'/);
  assert.match(migration, /'glossary\/gemini-helium'/);
  assert.match(migration, /'content', gemini_helium_entry\.body/);
  assert.match(migration, /ON CONFLICT \(kind, slug, parent_slug\) DO UPDATE SET/);
  assert.match(migration, /DATE '2026-12-18'/);
  assert.match(migration, /'category', 'Models & Architectures'/);
  assert.match(migration, /'relatedTerms', jsonb_build_array/);
  assert.match(
    migration,
    /slug IN \('gemini-4-hydrogen', 'gemini-4-neon', 'gemini-4-carbon', 'gemini-4-argon', 'gemini-titanium', 'google-deepmind'\)/,
  );
  assert.match(migration, /INSERT INTO models/);
  assert.match(migration, /'proprietary'/);
  assert.match(migration, /INSERT INTO model_benchmarks/);
});

test("Gemini Helium migration keeps the statement splitter intact", async () => {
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

test("Gemini Helium seed body matches the migration body", async () => {
  const migration = await readFile(migrationPath, "utf8");
  const body = migration.match(/\$body\$([\s\S]*?)\$body\$::text AS body/)?.[1];
  const entry = glossary.find(({ slug }) => slug === "gemini-helium");

  assert.ok(body);
  assert.ok(entry);
  assert.equal(entry.fullDef, body);
});

test("Gemini Helium entry carries specifications, thinking levels, benchmarks, pricing, and FSF safety caveats", () => {
  const entry = glossary.find(({ slug }) => slug === "gemini-helium");

  assert.ok(entry);
  assert.equal(entry.name, "Gemini Helium");
  assert.equal(entry.category, "Models & Architectures");
  assert.equal(entry.lastUpdated, "2026-12-18");

  assert.match(entry.fullDef, /Gemini Helium \(`gemini-helium`\) is \[Google DeepMind\]\(\/glossary\/google-deepmind\)'s December 18, 2026/);
  assert.match(entry.fullDef, /## Core profile/);
  assert.match(entry.fullDef, /## Lineup positioning and relationship to Gemini 4 Hydrogen/);
  assert.match(entry.fullDef, /## Benchmark profile/);
  assert.match(entry.fullDef, /## Pricing and consumption tiers/);
  assert.match(entry.fullDef, /## Safeguards and Frontier Safety assessment/);
  assert.match(entry.fullDef, /## API behavior and migration notes/);
  assert.match(entry.fullDef, /## Applications and workflow fit/);
  assert.match(entry.fullDef, /## Bottom line/);

  assert.match(entry.fullDef, /1,048,576/);
  assert.match(entry.fullDef, /March 2026/);
  assert.match(entry.fullDef, /`minimal`/);
  assert.match(entry.fullDef, /`xhigh`/);
  assert.match(entry.fullDef, /\$1\.50/);
  assert.match(entry.fullDef, /\$7\.50/);
  assert.match(entry.fullDef, /\$0\.075/);
  assert.match(entry.fullDef, /63\.55%/);
  assert.match(entry.fullDef, /81\.1\/100/);
  assert.match(entry.fullDef, /86\.8%/);
  assert.match(entry.fullDef, /74\.3%/);
  assert.match(entry.fullDef, /52\.0%/);
  assert.match(entry.fullDef, /1\.3% ASR@15/);
  assert.match(entry.fullDef, /Biological Uplift CCL/);
  assert.match(entry.fullDef, /Cybersecurity Uplift CCL/);
});

test("Gemini Helium markdown renders cleanly without accidental KaTeX spans", () => {
  const entry = glossary.find(({ slug }) => slug === "gemini-helium");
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

  assert.ok(!html.includes('class="katex"'), "unexpected KaTeX math rendering in Gemini Helium body");
});

test("Gemini Helium entry has no inline title or duplicated reference sections", () => {
  const entry = glossary.find(({ slug }) => slug === "gemini-helium");
  assert.ok(entry);

  assert.ok(!/^# /.test(entry.fullDef));
  assert.ok(!entry.fullDef.includes("## References"));
  assert.ok(!entry.fullDef.includes("## Related Terms"));
  assert.ok(!entry.fullDef.includes("https://www.thequery.in/glossary/"));
  assert.equal(entry.references.length, 8);
});

test("Gemini Helium meets SEO length and keyword expectations", () => {
  const entry = glossary.find(({ slug }) => slug === "gemini-helium");
  assert.ok(entry);

  assert.ok(entry.seoDescription.length >= 140, `Description too short: ${entry.seoDescription.length}`);
  assert.ok(entry.seoDescription.length <= 160, `Description too long: ${entry.seoDescription.length}`);
  assert.ok(entry.seoKeywords.includes("gemini-helium"));
  assert.ok(entry.seoKeywords.includes("Gemini Helium"));
});

test("Gemini Helium is recognized as a model card by page logic", () => {
  const entry = glossary.find(({ slug }) => slug === "gemini-helium");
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

test("every Gemini Helium related term and reciprocal link resolves in glossary or known database entries", () => {
  const entry = glossary.find(({ slug }) => slug === "gemini-helium");
  const slugs = new Set(glossary.map((term) => term.slug));
  const databaseOnly = new Set(["gemini-4-argon", "gemini-4-carbon", "claude-sonnet-5-5"]);

  assert.ok(entry);
  for (const slug of entry.relatedTerms) {
    assert.ok(slugs.has(slug) || databaseOnly.has(slug), `unresolved related term: ${slug}`);
  }

  for (const reciprocalSlug of ["gemini-4-hydrogen", "gemini-4-neon", "gemini-titanium", "google-deepmind"]) {
    const reciprocal = glossary.find(({ slug }) => slug === reciprocalSlug);
    assert.ok(reciprocal, `missing reciprocal term: ${reciprocalSlug}`);
    assert.ok(
      reciprocal.relatedTerms.includes("gemini-helium"),
      `${reciprocalSlug} is missing reciprocal gemini-helium link`,
    );
  }
});

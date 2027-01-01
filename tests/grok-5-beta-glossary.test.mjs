import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";
import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import ReactMarkdown from "react-markdown";
import { prepareGlossaryMarkdown, rehypePlugins, remarkPlugins } from "../lib/glossary-linking.mjs";

const source = (file) => readFile(new URL(`../${file}`, import.meta.url), "utf8");
const migration = await source("db/migrations/148_add_grok_5_beta.sql");
const glossary = JSON.parse(await source("data/glossary.json"));
const entry = glossary.find(({ slug }) => slug === "grok-5-beta");
const payload = (tag) => migration.split(`$${tag}$`)[1];

test("Grok 5 Beta publishes the same model card as the glossary seed", async () => {
  assert.match(await source("scripts/migrate.mjs"), /148_add_grok_5_beta\.sql/);
  const statements = migration.split(/;\s*(?:\r?\n|$)/).filter((s) => s.trim());
  assert.equal(statements.length, 4);
  assert.match(statements[0], /'published', DATE '2027-01-01'/);
  assert.match(statements[1], /UPDATE content_items/);
  assert.match(statements[2], /DATE '2026-12-31', NULL, 'restricted', 'Grok 5'/);
  assert.match(statements[3], /INSERT INTO model_benchmarks/);
  assert.equal(glossary.filter((term) => term.slug === entry.slug).length, 1);
  assert.equal(entry.name, "Grok 5 Beta");
  assert.equal(entry.category, "Models & Architectures");
  assert.ok(migration.includes(entry.shortDef));
  assert.equal(payload("body"), entry.fullDef);
  assert.deepEqual(JSON.parse(payload("sources")), entry.references);
  const { category, relatedTerms, seoDescription, seoKeywords } = entry;
  assert.deepEqual(JSON.parse(payload("metadata")), { category, relatedTerms, seoDescription, seoKeywords });
  assert.ok(seoDescription.length >= 140 && seoDescription.length <= 160);
  assert.ok(seoKeywords.includes(entry.slug));
});

test("Grok 5 Beta renders separate specs, pricing, effort and comparison tables with literal prices", () => {
  const html = renderToStaticMarkup(
    React.createElement(ReactMarkdown, { remarkPlugins, rehypePlugins }, prepareGlossaryMarkdown(entry.fullDef)),
  );
  assert.equal(html.match(/<table>/g)?.length, 4);
  assert.doesNotMatch(html, /katex|<h1>/);
  assert.match(html, /576,000 tokens shared by input and output/);
  assert.match(html, /128,000 tokens, including reasoning and tool calls/);
  assert.match(html, /256,000 prompt tokens/);
  for (const amount of ["$0.10", "$0.20", "$0.40", "$0.285", "$0.572"]) {
    assert.ok(html.includes(`>${amount}<`), amount);
  }
});

test("Grok 5 Beta links resolve in both directions", () => {
  const slugs = new Set(glossary.map((term) => term.slug));
  for (const slug of entry.relatedTerms) assert.ok(slugs.has(slug), slug);
  for (const [, slug] of entry.fullDef.matchAll(/\(\/glossary\/([^)]+)\)/g)) {
    assert.ok(slugs.has(slug), slug);
  }
  for (const slug of ["grok-4-7", "grok-4-6", "xai"]) {
    const term = glossary.find((item) => item.slug === slug);
    assert.equal(term.relatedTerms.filter((link) => link === entry.slug).length, 1);
  }
});

test("Grok 5 Beta catalog preserves benchmark sources and effort-specific results", () => {
  const specs = JSON.parse(payload("specs"));
  assert.equal(specs["API model ID"], entry.slug);
  assert.match(specs["Context window"], /576K/);
  assert.match(specs["API access"], /selected enterprise teams/);
  const rows = JSON.parse(payload("benchmarks"));
  assert.equal(new Set(rows.map(({ id }) => id)).size, rows.length);
  for (const row of rows) {
    assert.ok(entry.references.some(({ url }) => url === row.source), row.benchmark_name);
  }
  const byEffort = (name) => Object.fromEntries(
    rows.filter((row) => row.benchmark_name === name).map((row) => [row.reasoning_effort, row.score_numeric]),
  );
  assert.deepEqual(byEffort("Artificial Analysis Intelligence Index"), { low: 48, medium: 57, high: 60, max: 60 });
  assert.deepEqual(byEffort("Terminal-Bench 4.1"), { low: 48, medium: 63.6, high: 68.2, max: 67.7 });
  assert.equal(byEffort("AA-Briefcase").max, 1822);
});

import "server-only";

import { unstable_cache } from "next/cache";
import { randomUUID } from "crypto";
import { getSql } from "./db";
import { normalizeBlocks, normalizeSources } from "./content-utils";
import type {
  ContentItem,
  ContentKind,
  ContentStatus,
  Source,
  ContentBlock,
} from "./content-types";

interface ContentRow {
  id: string;
  kind: ContentKind;
  slug: string;
  parent_slug: string;
  path: string;
  title: string;
  summary: string;
  body: string;
  blocks: unknown;
  sources: unknown;
  metadata: unknown;
  cover_image_url: string | null;
  cover_image_alt: string | null;
  status: ContentStatus;
  published_at: string | Date | null;
  sort_order: number;
  created_at: string;
  updated_at: string | Date;
}

type ContentSummaryRow = Pick<
  ContentRow,
  | "id"
  | "kind"
  | "slug"
  | "parent_slug"
  | "path"
  | "title"
  | "summary"
  | "metadata"
  | "cover_image_url"
  | "cover_image_alt"
  | "status"
  | "published_at"
  | "sort_order"
  | "created_at"
  | "updated_at"
>;

export interface ContentSummary {
  id: string;
  kind: ContentKind;
  slug: string;
  parentSlug: string | null;
  path: string;
  title: string;
  summary: string;
  metadata: Record<string, unknown>;
  coverImageUrl: string | null;
  coverImageAlt: string | null;
  status: ContentStatus;
  publishedAt: string | null;
  sortOrder: number;
  createdAt: string;
  updatedAt: string;
}

export interface ContentIndexItem {
  slug: string;
  title: string;
}

export interface UpsertContentInput {
  id?: string;
  kind: ContentKind;
  slug: string;
  parentSlug?: string | null;
  title: string;
  summary?: string;
  body?: string;
  blocks?: ContentBlock[];
  sources?: Source[];
  metadata?: Record<string, unknown>;
  coverImageUrl?: string | null;
  coverImageAlt?: string | null;
  status?: ContentStatus;
  publishedAt?: string | null;
  sortOrder?: number;
}

export function contentPath(kind: ContentKind, slug: string, parentSlug?: string | null): string {
  if (kind === "chapter") {
    if (!parentSlug) throw new Error("A chapter requires a parent book slug.");
    return `books/${parentSlug}/${slug}`;
  }
  const collection = kind === "glossary" ? "glossary" : `${kind}s`;
  return `${collection}/${slug}`;
}

function toObject(value: unknown): Record<string, unknown> {
  if (typeof value === "string") {
    try {
      return toObject(JSON.parse(value));
    } catch {
      return {};
    }
  }
  return value && typeof value === "object" && !Array.isArray(value)
    ? (value as Record<string, unknown>)
    : {};
}

function toDateOnly(value: unknown): string | null {
  if (value instanceof Date) {
    return Number.isNaN(value.getTime()) ? null : value.toISOString().slice(0, 10);
  }
  if (typeof value === "string" && value.trim()) {
    return value.slice(0, 10);
  }
  return null;
}

export function contentDisplayDate(publishedAt: string | null, updatedAt: string): string {
  return publishedAt ?? updatedAt.slice(0, 10) ?? new Date().toISOString().slice(0, 10);
}

function toContentItem(row: ContentRow): ContentItem {
  return {
    id: row.id,
    kind: row.kind,
    slug: row.slug,
    parentSlug: row.parent_slug || null,
    path: row.path,
    title: row.title,
    summary: row.summary,
    body: row.body,
    blocks: normalizeBlocks(typeof row.blocks === "string" ? JSON.parse(row.blocks) : row.blocks),
    sources: normalizeSources(typeof row.sources === "string" ? JSON.parse(row.sources) : row.sources),
    metadata: toObject(row.metadata),
    coverImageUrl: row.cover_image_url ?? null,
    coverImageAlt: row.cover_image_alt ?? null,
    status: row.status,
    publishedAt: toDateOnly(row.published_at),
    sortOrder: row.sort_order,
    createdAt: row.created_at,
    updatedAt: toDateOnly(row.updated_at) ?? new Date().toISOString().slice(0, 10),
  };
}

function toContentSummary(row: ContentSummaryRow): ContentSummary {
  return {
    id: row.id,
    kind: row.kind,
    slug: row.slug,
    parentSlug: row.parent_slug || null,
    path: row.path,
    title: row.title,
    summary: row.summary,
    metadata: toObject(row.metadata),
    coverImageUrl: row.cover_image_url ?? null,
    coverImageAlt: row.cover_image_alt ?? null,
    status: row.status,
    publishedAt: toDateOnly(row.published_at),
    sortOrder: row.sort_order,
    createdAt: row.created_at,
    updatedAt: toDateOnly(row.updated_at) ?? new Date().toISOString().slice(0, 10),
  };
}

async function queryContentItems(
  kind: ContentKind,
  parentSlug: string,
  includeDrafts: boolean,
): Promise<ContentItem[]> {
  const sql = getSql();
  const rows = includeDrafts
    ? await sql`
        SELECT * FROM content_items
        WHERE kind = ${kind} AND parent_slug = ${parentSlug}
        ORDER BY sort_order ASC, published_at DESC NULLS LAST, created_at DESC, title ASC
      `
    : await sql`
        SELECT * FROM content_items
        WHERE kind = ${kind} AND parent_slug = ${parentSlug} AND status = 'published'
        ORDER BY sort_order ASC, published_at DESC NULLS LAST, created_at DESC, title ASC
      `;

  return (rows as ContentRow[]).map(toContentItem);
}

async function queryContentItem(
  kind: ContentKind,
  slug: string,
  parentSlug: string,
  includeDrafts: boolean,
): Promise<ContentItem | null> {
  const sql = getSql();
  const rows = includeDrafts
    ? await sql`
        SELECT * FROM content_items
        WHERE kind = ${kind} AND slug = ${slug} AND parent_slug = ${parentSlug}
        LIMIT 1
      `
    : await sql`
        SELECT * FROM content_items
        WHERE kind = ${kind} AND slug = ${slug} AND parent_slug = ${parentSlug} AND status = 'published'
        LIMIT 1
      `;

  const row = (rows as ContentRow[])[0];
  return row ? toContentItem(row) : null;
}

async function queryContentSummaries(
  kind: ContentKind,
  parentSlug: string,
  includeDrafts: boolean,
): Promise<ContentSummary[]> {
  const sql = getSql();
  const rows = includeDrafts
    ? await sql`
        SELECT id, kind, slug, parent_slug, path, title, summary, metadata,
          cover_image_url, cover_image_alt, status, published_at, sort_order,
          created_at, updated_at
        FROM content_items
        WHERE kind = ${kind} AND parent_slug = ${parentSlug}
        ORDER BY sort_order ASC, published_at DESC NULLS LAST, created_at DESC, title ASC
      `
    : await sql`
        SELECT id, kind, slug, parent_slug, path, title, summary, metadata,
          cover_image_url, cover_image_alt, status, published_at, sort_order,
          created_at, updated_at
        FROM content_items
        WHERE kind = ${kind} AND parent_slug = ${parentSlug} AND status = 'published'
        ORDER BY sort_order ASC, published_at DESC NULLS LAST, created_at DESC, title ASC
      `;

  return (rows as ContentSummaryRow[]).map(toContentSummary);
}

async function queryContentIndex(kind: ContentKind): Promise<ContentIndexItem[]> {
  const sql = getSql();
  const rows = await sql`
    SELECT slug, title
    FROM content_items
    WHERE kind = ${kind} AND status = 'published'
    ORDER BY title ASC
  `;
  return rows as ContentIndexItem[];
}

export async function getContentItems(
  kind: ContentKind,
  options: { parentSlug?: string | null; includeDrafts?: boolean } = {},
): Promise<ContentItem[]> {
  const parentSlug = options.parentSlug ?? "";
  if (options.includeDrafts) return queryContentItems(kind, parentSlug, true);

  // Content migrations update rows outside the admin's tag invalidation.
  const cacheKey = ["content-items", kind, parentSlug];
  if (kind === "article") cacheKey.push("claude-desktop-147");
  if (kind === "glossary") cacheKey.push("core-glossary-examples-113", "gpt-6-3-astra-142", "gemini-titanium-143", "gemini-helium-144", "claude-opus-5-6-145", "claude-sonnet-5-6-146");
  if (kind === "guide") cacheKey.push("qwen-hardware-checks-114");
  if (kind === "comparison") cacheKey.push("nano-banana-comparison-141");

  return unstable_cache(
    () => queryContentItems(kind, parentSlug, false),
    cacheKey,
    { tags: [`content:${kind}`] },
  )();
}

export async function getContentItem(
  kind: ContentKind,
  slug: string,
  parentSlug?: string | null,
  includeDrafts = false,
): Promise<ContentItem | null> {
  const resolvedParentSlug = parentSlug ?? "";
  if (includeDrafts) return queryContentItem(kind, slug, resolvedParentSlug, true);

  const cacheKey = ["content-item-v2", kind, resolvedParentSlug, slug];
  if (kind === "glossary") cacheKey.push("core-glossary-examples-113", "gpt-6-3-astra-142", "gemini-titanium-143", "gemini-helium-144", "claude-opus-5-6-145", "claude-sonnet-5-6-146");
  if (kind === "guide" && slug === "qwen-3-8-27b-install-run") cacheKey.push("qwen-hardware-checks-114");
  if (kind === "comparison") cacheKey.push("nano-banana-comparison-141");

  return unstable_cache(
    () => queryContentItem(kind, slug, resolvedParentSlug, false),
    cacheKey,
    { tags: [`content:${kind}`] },
  )();
}

export async function getContentSummaries(
  kind: ContentKind,
  options: { parentSlug?: string | null; includeDrafts?: boolean } = {},
): Promise<ContentSummary[]> {
  const parentSlug = options.parentSlug ?? "";
  if (options.includeDrafts) return queryContentSummaries(kind, parentSlug, true);

  const cacheKey = ["content-summaries-v2", kind, parentSlug];
  if (kind === "article") cacheKey.push("claude-desktop-147");
  if (kind === "glossary") cacheKey.push("core-glossary-examples-113", "gpt-6-3-astra-142", "gemini-titanium-143", "gemini-helium-144", "claude-opus-5-6-145", "claude-sonnet-5-6-146");
  if (kind === "guide") cacheKey.push("qwen-hardware-checks-114");
  if (kind === "comparison") cacheKey.push("nano-banana-comparison-141");

  return unstable_cache(
    () => queryContentSummaries(kind, parentSlug, false),
    cacheKey,
    { tags: [`content:${kind}`] },
  )();
}

export async function getContentIndex(kind: ContentKind): Promise<ContentIndexItem[]> {
  const cacheKey = ["content-index", kind];
  if (kind === "glossary") cacheKey.push("gpt-6-3-astra-142", "gemini-titanium-143", "gemini-helium-144", "claude-opus-5-6-145", "claude-sonnet-5-6-146");
  if (kind === "comparison") cacheKey.push("nano-banana-comparison-141");
  return unstable_cache(
    () => queryContentIndex(kind),
    cacheKey,
    { tags: [`content:${kind}`] },
  )();
}

export async function upsertContent(input: UpsertContentInput): Promise<ContentItem> {
  const sql = getSql();
  const parentSlug = input.parentSlug ?? "";
  const path = contentPath(input.kind, input.slug, parentSlug);
  const rows = await sql`
    INSERT INTO content_items (
      id, kind, slug, parent_slug, path, title, summary, body, blocks, sources, metadata,
      cover_image_url, cover_image_alt, status, published_at, sort_order
    ) VALUES (
      ${input.id ?? randomUUID()}, ${input.kind}, ${input.slug}, ${parentSlug}, ${path},
      ${input.title}, ${input.summary ?? ""}, ${input.body ?? ""},
      ${JSON.stringify(input.blocks ?? [])}::jsonb,
      ${JSON.stringify(input.sources ?? [])}::jsonb,
      ${JSON.stringify(input.metadata ?? {})}::jsonb,
      ${input.coverImageUrl ?? null}, ${input.coverImageAlt ?? null},
      ${input.status ?? "published"}, ${input.publishedAt ?? null}, ${input.sortOrder ?? 0}
    )
    ON CONFLICT (kind, slug, parent_slug) DO UPDATE SET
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
      path = EXCLUDED.path,
      updated_at = NOW()
    RETURNING *
  `;

  return toContentItem((rows as ContentRow[])[0]);
}

export async function deleteContentItem(
  kind: ContentKind,
  slug: string,
  parentSlug?: string | null,
): Promise<void> {
  const sql = getSql();
  const resolvedParentSlug = parentSlug ?? "";

  if (kind === "book") {
    await sql`DELETE FROM content_items WHERE kind = 'chapter' AND parent_slug = ${slug}`;
  }

  await sql`
    DELETE FROM content_items
    WHERE kind = ${kind} AND slug = ${slug} AND parent_slug = ${resolvedParentSlug}
  `;
}

export async function getContentCounts(): Promise<Record<ContentKind, number>> {
  const sql = getSql();
  const rows = await sql`
    SELECT kind, COUNT(*)::int AS count
    FROM content_items
    GROUP BY kind
  `;
  const counts: Record<ContentKind, number> = {
    article: 0,
    guide: 0,
    glossary: 0,
    book: 0,
    chapter: 0,
    comparison: 0,
  };
  for (const row of rows as Array<{ kind: ContentKind; count: number }>) {
    counts[row.kind] = Number(row.count);
  }
  return counts;
}

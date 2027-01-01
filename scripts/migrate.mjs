import { readFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import { neon } from "@neondatabase/serverless";
import nextEnv from "@next/env";

const migrations = [
  { id: "001_initial", file: new URL("../db/migrations/001_initial.sql", import.meta.url) },
  { id: "002_add_cover_images", file: new URL("../db/migrations/002_add_cover_images.sql", import.meta.url) },
  { id: "003_update_dense_retrieval", file: new URL("../db/migrations/003_update_dense_retrieval.sql", import.meta.url) },
  { id: "004_update_cuda", file: new URL("../db/migrations/004_update_cuda.sql", import.meta.url) },
  { id: "005_update_benchmark", file: new URL("../db/migrations/005_update_benchmark.sql", import.meta.url) },
  { id: "006_update_lstm_and_neural_network", file: new URL("../db/migrations/006_update_lstm_and_neural_network.sql", import.meta.url) },
  { id: "007_update_gpqa_diamond_and_openclaw", file: new URL("../db/migrations/007_update_gpqa_diamond_and_openclaw.sql", import.meta.url) },
  { id: "008_add_claude_fable_51", file: new URL("../db/migrations/008_add_claude_fable_51.sql", import.meta.url) },
  { id: "009_add_comparisons", file: new URL("../db/migrations/009_add_comparisons.sql", import.meta.url) },
  { id: "010_comparison_template_capabilities", file: new URL("../db/migrations/010_comparison_template_capabilities.sql", import.meta.url) },
  { id: "011_model_catalog", file: new URL("../db/migrations/011_model_catalog.sql", import.meta.url) },
  { id: "012_correct_model_catalog_verification", file: new URL("../db/migrations/012_correct_model_catalog_verification.sql", import.meta.url) },
  { id: "013_expand_model_catalog_modalities", file: new URL("../db/migrations/013_expand_model_catalog_modalities.sql", import.meta.url) },
  { id: "014_canonicalize_existing_comparisons", file: new URL("../db/migrations/014_canonicalize_existing_comparisons.sql", import.meta.url) },
  { id: "015_comprehensive_model_catalog", file: new URL("../db/migrations/015_comprehensive_model_catalog.sql", import.meta.url) },
  { id: "016_enrich_openai_gpt56_gpt55_gpt54_small", file: new URL("../db/migrations/016_enrich_openai_gpt56_gpt55_gpt54_small.sql", import.meta.url) },
  { id: "017_compact_token_counts", file: new URL("../db/migrations/017_compact_token_counts.sql", import.meta.url) },
  { id: "018_enrich_astra_fable", file: new URL("../db/migrations/018_enrich_astra_fable.sql", import.meta.url) },
  { id: "019_enrich_gemini_core", file: new URL("../db/migrations/019_enrich_gemini_core.sql", import.meta.url) },
  { id: "020_enrich_gemini_specialized", file: new URL("../db/migrations/020_enrich_gemini_specialized.sql", import.meta.url) },
  { id: "021_enrich_muse_family", file: new URL("../db/migrations/021_enrich_muse_family.sql", import.meta.url) },
  { id: "022_refresh_enriched_comparisons", file: new URL("../db/migrations/022_refresh_enriched_comparisons.sql", import.meta.url) },
  { id: "023_backfill_agentic_benchmark_labels", file: new URL("../db/migrations/023_backfill_agentic_benchmark_labels.sql", import.meta.url) },
  { id: "024_simplify_benchmark_display", file: new URL("../db/migrations/024_simplify_benchmark_display.sql", import.meta.url) },
  { id: "025_enrich_muse_gemini_benchmarks", file: new URL("../db/migrations/025_enrich_muse_gemini_benchmarks.sql", import.meta.url) },
  { id: "026_seed_frontier_models", file: new URL("../db/migrations/026_seed_frontier_models.sql", import.meta.url) },
  { id: "027_enrich_anthropic_frontier", file: new URL("../db/migrations/027_enrich_anthropic_frontier.sql", import.meta.url) },
  { id: "028_enrich_fable_glm_kimi_grok", file: new URL("../db/migrations/028_enrich_fable_glm_kimi_grok.sql", import.meta.url) },
  { id: "029_enrich_qwen36_qwen38", file: new URL("../db/migrations/029_enrich_qwen36_qwen38.sql", import.meta.url) },
  { id: "030_enrich_mistral_small_medium", file: new URL("../db/migrations/030_enrich_mistral_small_medium.sql", import.meta.url) },
  { id: "031_enrich_zai_glm_catalog", file: new URL("../db/migrations/031_enrich_zai_glm_catalog.sql", import.meta.url) },
  { id: "032_enrich_qwen_remaining", file: new URL("../db/migrations/032_enrich_qwen_remaining.sql", import.meta.url) },
  { id: "033_enrich_gemma4_family", file: new URL("../db/migrations/033_enrich_gemma4_family.sql", import.meta.url) },
  { id: "034_enrich_openai_remaining", file: new URL("../db/migrations/034_enrich_openai_remaining.sql", import.meta.url) },
  { id: "035_enrich_anthropic_mythos", file: new URL("../db/migrations/035_enrich_anthropic_mythos.sql", import.meta.url) },
  { id: "036_enrich_remaining_catalog", file: new URL("../db/migrations/036_enrich_remaining_catalog.sql", import.meta.url) },
  { id: "037_deepen_muse_spark_comparisons", file: new URL("../db/migrations/037_deepen_muse_spark_comparisons.sql", import.meta.url) },
  { id: "010_update_knn_and_ann", file: new URL("../db/migrations/010_update_knn_and_ann.sql", import.meta.url) },
  { id: "038_expand_knn_regression", file: new URL("../db/migrations/038_expand_knn_regression.sql", import.meta.url) },
  { id: "039_update_subword_and_ann_cnn", file: new URL("../db/migrations/039_update_subword_and_ann_cnn.sql", import.meta.url) },
  { id: "040_deepseek_v41_flash", file: new URL("../db/migrations/040_deepseek_v41_flash.sql", import.meta.url) },
  { id: "041_fix_deepseek_comparison_meta", file: new URL("../db/migrations/041_fix_deepseek_comparison_meta.sql", import.meta.url) },
  { id: "042_publish_codex_provider_guide", file: new URL("../db/migrations/042_publish_codex_provider_guide.sql", import.meta.url) },
  { id: "043_codex_guide_note_callout", file: new URL("../db/migrations/043_codex_guide_note_callout.sql", import.meta.url) },
  { id: "044_codex_guide_rebuild_blocks", file: new URL("../db/migrations/044_codex_guide_rebuild_blocks.sql", import.meta.url) },
  { id: "045_revert_codex_note_callout", file: new URL("../db/migrations/045_revert_codex_note_callout.sql", import.meta.url) },
  { id: "046_codex_guide_callout_split", file: new URL("../db/migrations/046_codex_guide_callout_split.sql", import.meta.url) },
  { id: "047_add_grok_4_7", file: new URL("../db/migrations/047_add_grok_4_7.sql", import.meta.url) },
  { id: "048_add_grok_4_7_comparison", file: new URL("../db/migrations/048_add_grok_4_7_comparison.sql", import.meta.url) },
  { id: "049_publish_jev_article", file: new URL("../db/migrations/049_publish_jev_article.sql", import.meta.url) },
  { id: "050_fix_jev_article_meta", file: new URL("../db/migrations/050_fix_jev_article_meta.sql", import.meta.url) },
  { id: "051_add_claude_opus_5_5", file: new URL("../db/migrations/051_add_claude_opus_5_5.sql", import.meta.url) },
  { id: "052_add_opus_5_5_comparison", file: new URL("../db/migrations/052_add_opus_5_5_comparison.sql", import.meta.url) },
  { id: "053_publish_opus_55_article", file: new URL("../db/migrations/053_publish_opus_55_article.sql", import.meta.url) },
  { id: "054_add_gpt6_sol_luna_comparison", file: new URL("../db/migrations/054_add_gpt6_sol_luna_comparison.sql", import.meta.url) },
  { id: "055_publish_gpt6_sol_luna_article", file: new URL("../db/migrations/055_publish_gpt6_sol_luna_article.sql", import.meta.url) },
  { id: "056_update_gpt6_sol_comparison_official", file: new URL("../db/migrations/056_update_gpt6_sol_comparison_official.sql", import.meta.url) },
  { id: "057_update_gpt6_sol_comparison_clean_table", file: new URL("../db/migrations/057_update_gpt6_sol_comparison_clean_table.sql", import.meta.url) },
  { id: "058_update_gpt6_sol_comparison_two_column", file: new URL("../db/migrations/058_update_gpt6_sol_comparison_two_column.sql", import.meta.url) },
  { id: "059_update_gpt6_sol_comparison_official_specs", file: new URL("../db/migrations/059_update_gpt6_sol_comparison_official_specs.sql", import.meta.url) },
  { id: "060_publish_gpt6_sol_luna_glossary", file: new URL("../db/migrations/060_publish_gpt6_sol_luna_glossary.sql", import.meta.url) },
  { id: "061_update_gpt6_sol_glossary_comparison", file: new URL("../db/migrations/061_update_gpt6_sol_glossary_comparison.sql", import.meta.url) },
  { id: "062_update_gpt6_luna_glossary_comparison", file: new URL("../db/migrations/062_update_gpt6_luna_glossary_comparison.sql", import.meta.url) },
  { id: "063_fill_gpt6_sol_glossary_gaps", file: new URL("../db/migrations/063_fill_gpt6_sol_glossary_gaps.sql", import.meta.url) },
  { id: "064_remove_gpt6_sol_max_labels", file: new URL("../db/migrations/064_remove_gpt6_sol_max_labels.sql", import.meta.url) },
  { id: "065_remove_gpt6_luna_max_labels", file: new URL("../db/migrations/065_remove_gpt6_luna_max_labels.sql", import.meta.url) },
  { id: "066_fill_gpt6_luna_glossary_gaps", file: new URL("../db/migrations/066_fill_gpt6_luna_glossary_gaps.sql", import.meta.url) },
  { id: "067_enrich_gpt6_sol_luna_catalog_dedupe", file: new URL("../db/migrations/067_enrich_gpt6_sol_luna_catalog_dedupe.sql", import.meta.url) },
  { id: "068_canonicalize_agents_last_exam", file: new URL("../db/migrations/068_canonicalize_agents_last_exam.sql", import.meta.url) },
  { id: "069_add_secbenchpro_benchlm", file: new URL("../db/migrations/069_add_secbenchpro_benchlm.sql", import.meta.url) },
  { id: "070_canonicalize_coding_benchmark_names", file: new URL("../db/migrations/070_canonicalize_coding_benchmark_names.sql", import.meta.url) },
  { id: "071_remove_gpt6_sol_opus55_scorecard", file: new URL("../db/migrations/071_remove_gpt6_sol_opus55_scorecard.sql", import.meta.url) },
  { id: "072_rename_gpt6_astra_glossary", file: new URL("../db/migrations/072_rename_gpt6_astra_glossary.sql", import.meta.url) },
  { id: "073_add_glm_5_3_flash", file: new URL("../db/migrations/073_add_glm_5_3_flash.sql", import.meta.url) },
  { id: "074_expand_artificial_analysis_glossary", file: new URL("../db/migrations/074_expand_artificial_analysis_glossary.sql", import.meta.url) },
  { id: "075_add_gemini_3_8_flash", file: new URL("../db/migrations/075_add_gemini_3_8_flash.sql", import.meta.url) },
  { id: "076_merge_boosting_variants", file: new URL("../db/migrations/076_merge_boosting_variants.sql", import.meta.url) },
  { id: "077_muse_spark_13_cover_image", file: new URL("../db/migrations/077_muse_spark_13_cover_image.sql", import.meta.url) },
  { id: "078_remove_muse_spark_13_cover_image", file: new URL("../db/migrations/078_remove_muse_spark_13_cover_image.sql", import.meta.url) },
  { id: "079_fill_muse_spark_13_glossary_12_benchmarks", file: new URL("../db/migrations/079_fill_muse_spark_13_glossary_12_benchmarks.sql", import.meta.url) },
  { id: "080_remove_muse_spark_13_analogy_line", file: new URL("../db/migrations/080_remove_muse_spark_13_analogy_line.sql", import.meta.url) },
  { id: "081_update_muse_spark_13_aa_score_48", file: new URL("../db/migrations/081_update_muse_spark_13_aa_score_48.sql", import.meta.url) },
  { id: "082_remove_glossary_analogies", file: new URL("../db/migrations/082_remove_glossary_analogies.sql", import.meta.url) },
  { id: "083_merge_activation_variants", file: new URL("../db/migrations/083_merge_activation_variants.sql", import.meta.url) },
  { id: "084_fix_activation_math", file: new URL("../db/migrations/084_fix_activation_math.sql", import.meta.url) },
  { id: "085_expand_learning_rate_hub", file: new URL("../db/migrations/085_expand_learning_rate_hub.sql", import.meta.url) },
  { id: "086_remove_git_workflow_glossary", file: new URL("../db/migrations/086_remove_git_workflow_glossary.sql", import.meta.url) },
  { id: "087_merge_peft_variants", file: new URL("../db/migrations/087_merge_peft_variants.sql", import.meta.url) },
  { id: "088_add_claude_sonnet_5_5_comparison", file: new URL("../db/migrations/088_add_claude_sonnet_5_5_comparison.sql", import.meta.url) },
  { id: "089_add_cost_per_task_chart", file: new URL("../db/migrations/089_add_cost_per_task_chart.sql", import.meta.url) },
  { id: "090_add_gpt_6_1_sol", file: new URL("../db/migrations/090_add_gpt_6_1_sol.sql", import.meta.url) },
  { id: "091_add_gpt_6_1_sol_vs_gpt_6_sol_comparison", file: new URL("../db/migrations/091_add_gpt_6_1_sol_vs_gpt_6_sol_comparison.sql", import.meta.url) },
  { id: "092_expand_hermes_agent_glossary", file: new URL("../db/migrations/092_expand_hermes_agent_glossary.sql", import.meta.url) },
  { id: "093_add_mimo_v2_6", file: new URL("../db/migrations/093_add_mimo_v2_6.sql", import.meta.url) },
  { id: "094_add_mimo_v2_6_model_catalog", file: new URL("../db/migrations/094_add_mimo_v2_6_model_catalog.sql", import.meta.url) },
  { id: "095_add_mimo_v2_6_pro_vs_flash_comparison", file: new URL("../db/migrations/095_add_mimo_v2_6_pro_vs_flash_comparison.sql", import.meta.url) },
  { id: "096_add_gemini_4_argon", file: new URL("../db/migrations/096_add_gemini_4_argon.sql", import.meta.url) },
  { id: "097_dedupe_gemini_4_argon_seo_keywords", file: new URL("../db/migrations/097_dedupe_gemini_4_argon_seo_keywords.sql", import.meta.url) },
  { id: "098_trim_gemini_4_argon_related_terms", file: new URL("../db/migrations/098_trim_gemini_4_argon_related_terms.sql", import.meta.url) },
  { id: "099_rewrite_bi_encoder_glossary", file: new URL("../db/migrations/099_rewrite_bi_encoder_glossary.sql", import.meta.url) },
  { id: "100_publish_claude_haiku_5_5", file: new URL("../db/migrations/100_publish_claude_haiku_5_5.sql", import.meta.url) },
  { id: "101_fix_claude_haiku_5_5_update_date", file: new URL("../db/migrations/101_fix_claude_haiku_5_5_update_date.sql", import.meta.url) },
  { id: "102_add_claude_haiku_5_5_model_catalog", file: new URL("../db/migrations/102_add_claude_haiku_5_5_model_catalog.sql", import.meta.url) },
  { id: "103_update_luna_sol_terminal_bench_4", file: new URL("../db/migrations/103_update_luna_sol_terminal_bench_4.sql", import.meta.url) },
  { id: "104_expand_luna_sol_benchmark_evidence", file: new URL("../db/migrations/104_expand_luna_sol_benchmark_evidence.sql", import.meta.url) },
  { id: "105_add_mistral_large_4", file: new URL("../db/migrations/105_add_mistral_large_4.sql", import.meta.url) },
  { id: "106_consolidate_mistral_large_4_terminal_bench", file: new URL("../db/migrations/106_consolidate_mistral_large_4_terminal_bench.sql", import.meta.url) },
  { id: "107_compare_mistral_large_4_peers", file: new URL("../db/migrations/107_compare_mistral_large_4_peers.sql", import.meta.url) },
  { id: "108_add_decisions_api_glossary", file: new URL("../db/migrations/108_add_decisions_api_glossary.sql", import.meta.url) },
  { id: "108_publish_decisions_api_use_cases", file: new URL("../db/migrations/108_publish_decisions_api_use_cases.sql", import.meta.url) },
  { id: "109_define_decisions_api_category", file: new URL("../db/migrations/109_define_decisions_api_category.sql", import.meta.url) },
  { id: "110_expand_decisions_api_providers", file: new URL("../db/migrations/110_expand_decisions_api_providers.sql", import.meta.url) },
  { id: "111_publish_muse_wonder", file: new URL("../db/migrations/111_publish_muse_wonder.sql", import.meta.url) },
  { id: "112_correct_ai_agent_example_and_source", file: new URL("../db/migrations/112_correct_ai_agent_example_and_source.sql", import.meta.url) },
  { id: "113_expand_core_glossary_examples", file: new URL("../db/migrations/113_expand_core_glossary_examples.sql", import.meta.url) },
  { id: "114_update_qwen_guide_hardware_checks", file: new URL("../db/migrations/114_update_qwen_guide_hardware_checks.sql", import.meta.url) },
  { id: "115_add_gemini_4_argon_model_catalog", file: new URL("../db/migrations/115_add_gemini_4_argon_model_catalog.sql", import.meta.url) },
  { id: "116_add_gemini_4_argon_vs_claude_opus_5_5_comparison", file: new URL("../db/migrations/116_add_gemini_4_argon_vs_claude_opus_5_5_comparison.sql", import.meta.url) },
  { id: "117_add_muse_wonder_vs_gpt_6_1_sol_comparison", file: new URL("../db/migrations/117_add_muse_wonder_vs_gpt_6_1_sol_comparison.sql", import.meta.url) },
  { id: "118_admin_login_rate_limits", file: new URL("../db/migrations/118_admin_login_rate_limits.sql", import.meta.url) },
  { id: "119_publish_deepseek_v41_flash_1017", file: new URL("../db/migrations/119_publish_deepseek_v41_flash_1017.sql", import.meta.url) },
  { id: "120_publish_rea_security_compliance_article", file: new URL("../db/migrations/120_publish_rea_security_compliance_article.sql", import.meta.url) },
  { id: "121_add_minimax_m3_1_flash", file: new URL("../db/migrations/121_add_minimax_m3_1_flash.sql", import.meta.url) },
  { id: "122_add_kimi_k3_1_pro", file: new URL("../db/migrations/122_add_kimi_k3_1_pro.sql", import.meta.url) },
  { id: "123_add_kimi_k3_1_pro_vs_opus_5_5", file: new URL("../db/migrations/123_add_kimi_k3_1_pro_vs_opus_5_5.sql", import.meta.url) },
  { id: "124_publish_benchmark_contamination_article", file: new URL("../db/migrations/124_publish_benchmark_contamination_article.sql", import.meta.url) },
  { id: "125_add_gpt_6_1_terra", file: new URL("../db/migrations/125_add_gpt_6_1_terra.sql", import.meta.url) },
  { id: "126_publish_php2shell_postmortem", file: new URL("../db/migrations/126_publish_php2shell_postmortem.sql", import.meta.url) },
  { id: "127_publish_gemini_4_carbon", file: new URL("../db/migrations/127_publish_gemini_4_carbon.sql", import.meta.url) },
  { id: "128_dedupe_gemini_4_carbon_rendered_footer", file: new URL("../db/migrations/128_dedupe_gemini_4_carbon_rendered_footer.sql", import.meta.url) },
  { id: "129_shorten_gemini_4_carbon_meta_description", file: new URL("../db/migrations/129_shorten_gemini_4_carbon_meta_description.sql", import.meta.url) },
  { id: "130_add_claude_fable_5_2", file: new URL("../db/migrations/130_add_claude_fable_5_2.sql", import.meta.url) },
  { id: "131_add_gemini_4_hydrogen", file: new URL("../db/migrations/131_add_gemini_4_hydrogen.sql", import.meta.url) },
  { id: "132_publish_ai_subscription_subsidy_article", file: new URL("../db/migrations/132_publish_ai_subscription_subsidy_article.sql", import.meta.url) },
  { id: "133_add_gpt_6_2_astra", file: new URL("../db/migrations/133_add_gpt_6_2_astra.sql", import.meta.url) },
  { id: "134_add_gpt_6_2_sol", file: new URL("../db/migrations/134_add_gpt_6_2_sol.sql", import.meta.url) },
  { id: "135_add_gpt_6_2_astra_vs_sol_comparison", file: new URL("../db/migrations/135_add_gpt_6_2_astra_vs_sol_comparison.sql", import.meta.url) },
  { id: "136_correct_gpt_6_2_astra_sol_and_comparison", file: new URL("../db/migrations/136_correct_gpt_6_2_astra_sol_and_comparison.sql", import.meta.url) },
  { id: "137_add_gemini_4_neon", file: new URL("../db/migrations/137_add_gemini_4_neon.sql", import.meta.url) },
  { id: "138_publish_encryption_standards_article", file: new URL("../db/migrations/138_publish_encryption_standards_article.sql", import.meta.url) },
  { id: "139_add_amazon_ergo", file: new URL("../db/migrations/139_add_amazon_ergo.sql", import.meta.url) },
  { id: "140_add_nano_banana_3", file: new URL("../db/migrations/140_add_nano_banana_3.sql", import.meta.url) },
  { id: "141_publish_nano_banana_3_vs_2_1", file: new URL("../db/migrations/141_publish_nano_banana_3_vs_2_1.sql", import.meta.url) },
  { id: "142_add_gpt_6_3_astra", file: new URL("../db/migrations/142_add_gpt_6_3_astra.sql", import.meta.url) },
  { id: "143_add_gemini_titanium", file: new URL("../db/migrations/143_add_gemini_titanium.sql", import.meta.url) },
  { id: "144_add_gemini_helium", file: new URL("../db/migrations/144_add_gemini_helium.sql", import.meta.url) },
  { id: "145_add_claude_opus_5_6", file: new URL("../db/migrations/145_add_claude_opus_5_6.sql", import.meta.url) },
  { id: "146_add_claude_sonnet_5_6", file: new URL("../db/migrations/146_add_claude_sonnet_5_6.sql", import.meta.url) },
  { id: "147_publish_claude_desktop_umber_finch_article", file: new URL("../db/migrations/147_publish_claude_desktop_umber_finch_article.sql", import.meta.url) },
  { id: "148_add_grok_5_beta", file: new URL("../db/migrations/148_add_grok_5_beta.sql", import.meta.url) },
];

const { loadEnvConfig } = nextEnv;
loadEnvConfig(process.cwd());

function getSql() {
  if (!process.env.NEW_DATABASE_URL) {
    throw new Error("NEW_DATABASE_URL is required. Add your Neon connection string to .env.");
  }
  return neon(process.env.NEW_DATABASE_URL);
}

function splitStatements(sql) {
  return sql
    .split(/;\s*(?:\r?\n|$)/)
    .map((statement) => statement.trim())
    .filter(Boolean);
}

export async function migrate() {
  const sql = getSql();
  await sql.query(
    "CREATE TABLE IF NOT EXISTS schema_migrations (id TEXT PRIMARY KEY, applied_at TIMESTAMPTZ NOT NULL DEFAULT NOW())",
  );
  for (const migration of migrations) {
    const existing = await sql.query("SELECT id FROM schema_migrations WHERE id = $1", [migration.id]);
    if (existing.length > 0) {
      console.log(`Database migration ${migration.id} is already applied.`);
      continue;
    }

    const sqlSource = await readFile(migration.file, "utf8");
    for (const statement of splitStatements(sqlSource)) {
      await sql.query(statement);
    }
    await sql.query("INSERT INTO schema_migrations (id) VALUES ($1)", [migration.id]);
    console.log(`Applied database migration ${migration.id}.`);
  }
}

if (process.argv[1] && fileURLToPath(import.meta.url) === process.argv[1]) {
  migrate().catch((error) => {
    console.error(error instanceof Error ? error.message : error);
    process.exitCode = 1;
  });
}

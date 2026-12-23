export type LocaleOption = "en-IN" | "en-US";

export interface HealthResponse {
  status: "ok";
  pipeline_ready: boolean;
  gradium_configured: boolean;
  glossary_entries_count: number;
  custom_entries_count: number;
  available_domains: string[];
}

export interface DomainProbability {
  domain: string;
  probability: number;
}

export type RiskLevel = "low" | "medium" | "high";

export interface TokenRisk {
  token: string;
  risk_score: number;
  risk_level: RiskLevel;
  reasons: string[];
  context_window: string;
}

export interface TaggedSpan {
  raw: string;
  entity_type: string;
  spoken: string;
}

export interface AnalyzeRequest {
  text: string;
  locale: LocaleOption;
  domain_override?: string | null;
  save_history?: boolean;
}

export interface AnalyzeResponse {
  history_id?: string | null;
  created_at?: string | null;
  original_text: string;
  locale: string;
  predicted_domain: string;
  resolved_domain: string;
  confidence: number;
  top_domain_probabilities: DomainProbability[];
  overall_risk_score: number;
  token_risks: TokenRisk[];
  high_risk_tokens: TokenRisk[];
  medium_risk_tokens: TokenRisk[];
  sentences: string[];
  normalized_sentences: string[];
  spoken_script: string;
  ssml_script: string;
  tts_script: string;
  pronunciation_hints: Record<string, string>;
  critical_entities: string[];
  tagged_spans: TaggedSpan[];
  voice_profile: Record<string, string | number>;
}

export interface ExamplePassage {
  id: number | string;
  text: string;
  category: string;
}

export interface ConversationExample {
  id: number;
  role: string;
  text: string;
  interrupt_after_ms?: number | null;
}

export interface ExamplesResponse {
  passages: ExamplePassage[];
  conversations: ConversationExample[];
}

export interface GlossaryEntry {
  id: string;
  term: string;
  aliases: string[];
  domain: string;
  spoken_form: string;
  phonetic_hint: string;
  usage_context: string;
  case_sensitive: boolean;
  source: "built_in" | "user_custom" | string;
  created_at?: string | null;
  updated_at?: string | null;
}

export interface GlossaryListResponse {
  total: number;
  entries: GlossaryEntry[];
}

export interface CustomPronunciationPayload {
  term: string;
  spoken_form: string;
  phonetic_hint: string;
  domain: string;
  usage_context: string;
  aliases: string[];
  case_sensitive: boolean;
}

export interface CustomPronunciationResponse {
  entry: GlossaryEntry;
  total_glossary_entries: number;
}

export interface EvaluationMetrics {
  wer: number;
  normalized_wer: number;
  cer: number;
  entity_preservation: number;
  failed_entities: string[];
  needs_retry: boolean;
}

export interface SynthesizeRequest extends AnalyzeRequest {
  include_raw_ab: boolean;
  use_tts_script: boolean;
  enable_retry: boolean;
}

export interface SynthesizeResponse {
  run_id: string;
  created_at: string;
  analysis: AnalyzeResponse;
  enhanced_session_id: string;
  enhanced_stt: string;
  enhanced_eval: EvaluationMetrics;
  enhanced_audio_url: string;
  retry_triggered: boolean;
  selected_attempt: "initial" | "retry";
  initial_eval: EvaluationMetrics | null;
  retry_eval: EvaluationMetrics | null;
  raw_session_id: string | null;
  raw_stt: string | null;
  raw_eval: EvaluationMetrics | null;
  raw_audio_url: string | null;
  finding: Record<string, string> | null;
}

export interface RunSummary {
  id: string;
  created_at: string;
  mode: string;
  input_text: string;
  locale: string;
  domain: string;
  confidence: number;
  overall_risk: number;
  spoken_script: string;
  ssml_script?: string | null;
  tts_script: string;
  critical_entities?: string[];
  raw_session_id: string | null;
  enhanced_session_id: string | null;
  raw_stt: string | null;
  enhanced_stt: string | null;
  raw_eval: EvaluationMetrics | null;
  enhanced_eval: EvaluationMetrics | null;
  retry_triggered: boolean;
  selected_attempt: "initial" | "retry";
  initial_eval: EvaluationMetrics | null;
  retry_eval: EvaluationMetrics | null;
  raw_audio_url: string | null;
  enhanced_audio_url: string | null;
  finding: Record<string, string> | null;
}

export interface RunsListResponse {
  total: number;
  runs: RunSummary[];
}

export type InputMethod = "text" | "pdf" | "image" | "document";

export interface ExtractedSection {
  index: number;
  label: string;
  text: string;
  extraction_method: string;
  confidence: number | null;
  warnings: string[];
  preview_url: string | null;
}

export interface DocumentExtractResponse {
  document_id: string;
  filename: string;
  file_type: "pdf" | "image" | "docx" | "txt" | string;
  status: "ready" | "warning" | "empty";
  extracted_text: string;
  sections: ExtractedSection[];
  warnings: string[];
  file_url: string | null;
  max_pdf_pages: number;
}

export interface DocumentProcessRequest {
  document_id?: string | null;
  sections?: { index: number; label: string; text: string }[];
  selected_indices?: number[] | null;
  override_text?: string | null;
  locale: LocaleOption;
  domain_override?: string | null;
  save_history?: boolean;
}

export interface ProcessedSectionResult {
  index: number;
  label: string;
  original_text: string;
  spoken_script: string;
  tts_script: string;
  resolved_domain: string;
  pronunciation_hints: Record<string, string>;
  critical_entities: string[];
  tagged_spans: TaggedSpan[];
}

export interface DocumentProcessResponse {
  document_id: string | null;
  history_id: string | null;
  filename: string;
  file_type: string;
  analysis: AnalyzeResponse;
  sections: ProcessedSectionResult[];
}

export type PageId = "home" | "pronunciations" | "history" | "help";

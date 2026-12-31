/**
 * Backend API contracts for Modules 4 (Candidate–Job Matching)
 * and 5 (Candidate Recommendations & Ranking).
 * Mirrors `src/matching/schemas.py` and `src/recommendation/schemas.py`.
 */

export type MatchType = 'exact' | 'alias' | 'related'
export type ComponentStatus = 'available' | 'fallback' | 'unavailable'
export type CandidateSource = 'real' | 'synthetic' | 'both'

export interface C3SkillDetail {
  name: string
  skill_id: string | null
  esco_label: string | null
}

export interface CandidateProfile {
  candidate_id: string
  source_id?: string | null
  source_dataset?: string | null
  is_synthetic?: boolean
  category?: string | null
  role?: string | null
  seniority?: string | null
  years_experience?: number | null
  experience_is_estimated?: boolean
  experience_reference_date?: string | null
  internships?: Array<{ start?: string | null; end?: string | null; months?: number | null }>
  industry?: string | null
  education?: string | null
  education_items?: string[]
  job_titles?: string[]
  skills?: string[]
  esco_skill_ids?: string[]
  skill_details?: C3SkillDetail[]
  analysis_version?: string | null
  skills_extraction_origin?: string | null
  summary?: string | null
  experience_bullets?: string[]
  resume_text?: string | null
  metadata?: Record<string, unknown>
}

export interface JobOfferProfile {
  job_id: string
  job_title: string
  company_name?: string | null
  job_description?: string
  required_skills?: string[]
  optional_skills?: string[]
  mandatory_requirements?: string[]
  hard_requirements?: string[]
  min_years_experience?: number | null
  max_years_experience?: number | null
  seniority?: string | null
  education_required?: string | null
  metadata?: Record<string, unknown>
}

export interface SkillMatchDetail {
  job_skill: string
  candidate_skill: string
  canonical_label?: string | null
  esco_skill_id?: string | null
  match_type: MatchType
  credit: number
  is_mandatory: boolean
  relation_reason?: string | null
}

export interface ExperienceMatchResult {
  score: number | null
  status: ComponentStatus
  candidate_years: number | null
  required_min_years: number | null
  required_max_years: number | null
  candidate_seniority: string | null
  required_seniority: string | null
  years_score: number | null
  seniority_score: number | null
  is_estimated: boolean
  reference_date: string | null
  internships_count: number
  explanation: string
  warnings: string[]
}

export interface ComponentBreakdown {
  score: number | null
  status: ComponentStatus
  configured_weight: number
  effective_weight: number
  contribution: number | null
  is_fallback: boolean
  method: string | null
}

export interface MatchResult {
  candidate_id: string
  job_id: string
  final_score: number | null
  semantic_cosine_raw: number | null
  semantic_score: number | null
  semantic_calibration_mode: string
  semantic_provider_name: string
  lexical_fallback_score: number | null
  semantic_method: string
  skills_score: number | null
  experience_score: number | null
  mandatory_requirements_score: number | null
  matched_skills: Array<SkillMatchDetail | string>
  missing_skills: string[]
  to_verify_skills: string[]
  unmet_mandatory_requirements: string[]
  to_verify_mandatory_requirements: string[]
  hard_rejected: boolean
  hard_rejection_reasons: string[]
  explanation: string
  warnings: string[]
  scoring_breakdown: Record<string, ComponentBreakdown>
  experience_details: ExperienceMatchResult | null
  experience_is_estimated: boolean
  internships_count: number
  candidate_is_synthetic: boolean
  candidate_source_id: string | null
  candidate_analysis_version: string | null
  formula_version: string
  generated_at: string
}

export interface RecommendationItem {
  rank: number
  candidate_id: string
  source_id: string | null
  source_dataset: string | null
  is_synthetic: boolean
  category: string | null
  role: string | null
  seniority: string | null
  years_experience: number | null
  experience_is_estimated: boolean
  internships_count: number
  analysis_version: string | null
  final_score: number | null
  semantic_cosine_raw: number | null
  match: MatchResult
}

export interface RecommendationResponse {
  job_id: string
  job_title: string
  company_name: string | null
  top_k: number
  offset: number
  source: CandidateSource
  total_candidates_evaluated: number
  total_candidates_eligible: number
  recommendations: RecommendationItem[]
  warnings: string[]
  formula_version: string
  generated_at: string
}

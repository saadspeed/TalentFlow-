/* Centralized API service for TalentFlow AI */

export class ApiNotReadyError extends Error {
  constructor(message, { endpoint, method, expectedPayload, expectedResponse, status }) {
    super(message)
    this.name = 'ApiNotReadyError'
    this.endpoint = endpoint
    this.method = method
    this.expectedPayload = expectedPayload
    this.expectedResponse = expectedResponse
    this.status = status
  }
}

async function requestJson(url, options = {}) {
  const response = await fetch(url, {
    headers: {
      'Content-Type': 'application/json',
      ...(options.headers || {}),
    },
    ...options,
  })

  if (!response.ok) {
    let detail = `Erreur HTTP ${response.status}`
    try {
      const body = await response.json()
      if (body?.detail) detail = body.detail
    } catch {
      // Ignore non-JSON error body
    }
    const err = new Error(detail)
    err.status = response.status
    throw err
  }

  return response.json()
}

/* ============================================================================
 * 1. ENDPOINTS RÉELS EXISTANTS (FastAPI + PostgreSQL)
 * ============================================================================ */

export async function fetchCandidates({ limit = 20, offset = 0 } = {}) {
  const safeLimit = Math.min(Math.max(1, limit), 100)
  const safeOffset = Math.max(0, offset)
  return requestJson(`/api/candidates?limit=${safeLimit}&offset=${safeOffset}`)
}

export async function fetchJobs({ limit = 20, offset = 0 } = {}) {
  const safeLimit = Math.min(Math.max(1, limit), 100)
  const safeOffset = Math.max(0, offset)
  return requestJson(`/api/jobs?limit=${safeLimit}&offset=${safeOffset}`)
}

export async function checkBackendConnectivity() {
  try {
    const res = await fetch('/api/jobs?limit=1&offset=0')
    return res.ok
  } catch {
    return false
  }
}

/* ============================================================================
 * 2. ADAPTATEURS PRÉPARÉS POUR LES FUTURS ENDPOINTS BACKEND / IA
 *    (Ne simulent jamais de faux résultats si l'API n'est pas encore déployée)
 * ============================================================================ */

async function callFutureEndpoint({ endpoint, method, body, expectedPayload, expectedResponse }) {
  try {
    return await requestJson(endpoint, {
      method,
      body: body ? JSON.stringify(body) : undefined,
    })
  } catch (err) {
    if (err.status === 404 || err.status === 405 || err.status === 501 || err.status === 503 || !err.status) {
      throw new ApiNotReadyError(
        `Le service backend (${method} ${endpoint}) n'est pas encore disponible.`,
        { endpoint, method, expectedPayload, expectedResponse, status: err.status || 0 }
      )
    }
    throw err
  }
}

export function createJobOffer(payload) {
  return callFutureEndpoint({
    endpoint: '/api/jobs',
    method: 'POST',
    body: payload,
    expectedPayload: {
      job_title: 'Développeur Backend Python',
      company_name: 'TalentFlow Corp',
      job_description: 'Description complète du poste...',
      location: 'Paris / Hybride',
      contract_type: 'CDI',
    },
    expectedResponse: {
      job_id: 'job_00850',
      job_title: 'Développeur Backend Python',
      company_name: 'TalentFlow Corp',
      status: 'published',
    },
  })
}

export function updateJobOffer(jobId, payload) {
  return callFutureEndpoint({
    endpoint: `/api/jobs/${encodeURIComponent(jobId)}`,
    method: 'PUT',
    body: payload,
    expectedPayload: {
      job_title: 'Développeur Backend Python Senior',
      company_name: 'TalentFlow Corp',
      job_description: 'Description mise à jour...',
      status: 'published',
    },
    expectedResponse: {
      job_id: jobId,
      updated: true,
    },
  })
}

export function searchCandidatesSemantic({ query, category, limit = 20 }) {
  return callFutureEndpoint({
    endpoint: '/api/search',
    method: 'POST',
    body: { query, category: category || null, limit },
    expectedPayload: {
      query: 'Développeur Python avec SQL et expérience backend',
      category: 'INFORMATION_TECHNOLOGY',
      limit: 20,
    },
    expectedResponse: {
      query: '...',
      total: 12,
      results: [
        {
          candidate_id: 'cand_00142',
          category: 'INFORMATION_TECHNOLOGY',
          relevance_score: 0.89,
          explanation: 'Correspondance sur Python, SQL et architecture backend.',
          matched_skills: ['Python', 'SQL', 'FastAPI'],
        },
      ],
    },
  })
}

export async function fetchMatchingJobProfile(jobId) {
  return requestJson(`/api/matching/jobs/${encodeURIComponent(jobId)}`)
}

export async function fetchMatchingCandidateProfile(candidateId) {
  return requestJson(`/api/matching/candidates/${encodeURIComponent(candidateId)}`)
}

export async function computeCandidateJobMatch({ jobId, candidateId, job, candidate, config }) {
  try {
    let resolvedJob = job
    let resolvedCandidate = candidate
    if (!resolvedJob || !resolvedCandidate) {
      const [fetchedJob, fetchedCandidate] = await Promise.all([
        resolvedJob ? Promise.resolve(resolvedJob) : fetchMatchingJobProfile(jobId),
        resolvedCandidate
          ? Promise.resolve(resolvedCandidate)
          : fetchMatchingCandidateProfile(candidateId),
      ])
      resolvedJob = fetchedJob
      resolvedCandidate = fetchedCandidate
    }

    const body = {
      candidate: resolvedCandidate,
      job: resolvedJob,
      ...(config ? { config } : {}),
    }

    return await requestJson('/api/matching/compare', {
      method: 'POST',
      body: JSON.stringify(body),
    })
  } catch (err) {
    if (err.status === 501 || err.status === 503 || !err.status) {
      throw new ApiNotReadyError(
        'Le service backend (POST /api/matching/compare) n’est pas disponible.',
        {
          endpoint: '/api/matching/compare',
          method: 'POST',
          expectedPayload: { candidate: '{ CandidateProfile }', job: '{ JobOfferProfile }' },
          expectedResponse: {
            candidate_id: candidateId,
            job_id: jobId,
            final_score: 74.2,
            semantic_cosine_raw: 0.81,
            semantic_score: 81.0,
            skills_score: 75.0,
            experience_score: 100.0,
            mandatory_requirements_score: 100.0,
            matched_skills: [{ job_skill: 'Python', candidate_skill: 'Python', match_type: 'exact', credit: 1 }],
            missing_skills: [],
            to_verify_skills: ['Kubernetes'],
            explanation: 'Overall provisional score: 74.20/100...',
          },
          status: err.status || 0,
        }
      )
    }
    throw err
  }
}

export async function fetchJobRecommendations({
  jobId,
  topK,
  limit = 10,
  offset = 0,
  source = 'real',
  minScore,
  excludeHardRejected = false,
}) {
  const effectiveTopK = Math.min(Math.max(1, Number(topK ?? limit ?? 10)), 200)
  const params = new URLSearchParams({
    top_k: String(effectiveTopK),
    offset: String(Math.max(0, Number(offset || 0))),
    source,
  })
  if (typeof minScore === 'number' && !Number.isNaN(minScore)) {
    params.set('min_score', String(minScore))
  }
  if (excludeHardRejected) {
    params.set('exclude_hard_rejected', 'true')
  }

  try {
    return await requestJson(`/api/recommendations/${encodeURIComponent(jobId)}?${params.toString()}`)
  } catch (err) {
    if (err.status === 501 || err.status === 503 || !err.status) {
      throw new ApiNotReadyError(
        `Le service backend (GET /api/recommendations/${jobId}?top_k=${effectiveTopK}) n’est pas disponible.`,
        {
          endpoint: `/api/recommendations/${encodeURIComponent(jobId)}?top_k=${effectiveTopK}`,
          method: 'GET',
          expectedPayload: { path_param: 'job_id', query_param: `top_k=${effectiveTopK}` },
          expectedResponse: {
            job_id: jobId,
            recommendations: [
              {
                rank: 1,
                candidate_id: 'cand_00084',
                category: 'INFORMATION_TECHNOLOGY',
                final_score: 74.2,
                years_experience: 4.3,
                experience_is_estimated: true,
                internships_count: 1,
                match: {
                  matched_skills: [],
                  missing_skills: [],
                  to_verify_skills: [],
                  explanation: '...',
                },
              },
            ],
          },
          status: err.status || 0,
        }
      )
    }
    throw err
  }
}

export function generateInterviewGuide({ jobId, candidateId, interviewType }) {
  return callFutureEndpoint({
    endpoint: '/api/interviews/generate',
    method: 'POST',
    body: {
      job_id: jobId,
      candidate_id: candidateId,
      interview_type: interviewType,
    },
    expectedPayload: {
      job_id: jobId,
      candidate_id: candidateId,
      interview_type: 'technique',
    },
    expectedResponse: {
      categories: [
        {
          name: 'Compétences techniques',
          questions: [
            {
              question: 'Comment concevez-vous une API REST performante sous FastAPI ?',
              evaluation_criteria: 'Clarté sur la validation, les statuts HTTP et la gestion DB.',
            },
          ],
        },
      ],
    },
  })
}

export function askHrAssistant({ message, history = [] }) {
  return callFutureEndpoint({
    endpoint: '/api/assistant/chat',
    method: 'POST',
    body: { message, history },
    expectedPayload: {
      message: 'Quels profils Python sont disponibles pour le poste job_00012 ?',
      history: [],
    },
    expectedResponse: {
      reply: 'Voici une synthèse basée sur les modules connectés...',
      sources: [{ type: 'candidate', id: 'cand_00142' }],
    },
  })
}

export function fetchTrackingPipeline({ jobId } = {}) {
  const qs = jobId ? `?job_id=${encodeURIComponent(jobId)}` : ''
  return callFutureEndpoint({
    endpoint: `/api/tracking${qs}`,
    method: 'GET',
    expectedPayload: { query_param: 'job_id (optionnel)' },
    expectedResponse: {
      applications: [
        {
          application_id: 'app_0001',
          job_id: 'job_00001',
          candidate_id: 'cand_00012',
          stage: 'prescreening',
          updated_at: '2026-12-27T10:00:00Z',
        },
      ],
    },
  })
}

export function updateTrackingStage({ applicationId, stage }) {
  return callFutureEndpoint({
    endpoint: `/api/tracking/${encodeURIComponent(applicationId)}`,
    method: 'PATCH',
    body: { stage },
    expectedPayload: { stage: 'interview' },
    expectedResponse: { application_id: applicationId, stage },
  })
}

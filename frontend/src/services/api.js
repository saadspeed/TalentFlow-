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
      if (Array.isArray(body?.detail)) {
        detail = body.detail.map((d) => d.msg || JSON.stringify(d)).join(' · ')
      } else if (body?.detail) {
        detail = body.detail
      }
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

export async function fetchJobs({ limit = 20, offset = 0, status, search } = {}) {
  const safeLimit = Math.min(Math.max(1, limit), 100)
  const safeOffset = Math.max(0, offset)
  const params = new URLSearchParams({
    limit: String(safeLimit),
    offset: String(safeOffset),
  })
  if (status) params.set('status', status)
  if (search && search.trim()) params.set('search', search.trim())
  return requestJson(`/api/jobs?${params.toString()}`)
}

export async function fetchJobById(jobId) {
  return requestJson(`/api/jobs/${encodeURIComponent(jobId)}`)
}

export async function updateJobStatus(jobId, status) {
  return requestJson(`/api/jobs/${encodeURIComponent(jobId)}/status`, {
    method: 'PATCH',
    body: JSON.stringify({ status }),
  })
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

export function computeCandidateJobMatch({ jobId, candidateId }) {
  return callFutureEndpoint({
    endpoint: '/api/matching',
    method: 'POST',
    body: { job_id: jobId, candidate_id: candidateId },
    expectedPayload: {
      job_id: jobId,
      candidate_id: candidateId,
    },
    expectedResponse: {
      job_id: jobId,
      candidate_id: candidateId,
      score: 0.84,
      matched_skills: ['Python', 'SQL'],
      missing_skills: ['Kubernetes'],
      explanation: 'Forte adéquation technique sur le socle backend.',
    },
  })
}

export function fetchJobRecommendations({ jobId, limit = 10 }) {
  return callFutureEndpoint({
    endpoint: `/api/recommendations/${encodeURIComponent(jobId)}?limit=${limit}`,
    method: 'GET',
    expectedPayload: { path_param: 'job_id', query_param: 'limit=10' },
    expectedResponse: {
      job_id: jobId,
      recommendations: [
        {
          rank: 1,
          candidate_id: 'cand_00084',
          category: 'INFORMATION_TECHNOLOGY',
          score: 0.91,
          matched_skills: ['Python', 'PostgreSQL', 'Docker'],
          justification: 'Profil aligné avec les compétences essentielles du poste.',
        },
      ],
    },
  })
}

export function generateInterviewGuide({
  jobId,
  candidateId,
  interviewType = 'technical',
  language = 'fr',
  questionCount = 5,
}) {
  return requestJson('/api/interviews/generate', {
    method: 'POST',
    body: JSON.stringify({
      job_id: jobId,
      candidate_id: candidateId,
      interview_type: interviewType,
      language,
      question_count: Number(questionCount),
    }),
  })
}

export function fetchInterviewsHistory({ jobId, candidateId, limit = 20, offset = 0 } = {}) {
  const params = new URLSearchParams({
    limit: String(limit),
    offset: String(offset),
  })
  if (jobId) params.set('job_id', jobId)
  if (candidateId) params.set('candidate_id', candidateId)
  return requestJson(`/api/interviews?${params.toString()}`)
}

export function fetchInterviewById(interviewId) {
  return requestJson(`/api/interviews/${encodeURIComponent(interviewId)}`)
}

export function checkInterviewsLLMHealth() {
  return requestJson('/api/interviews/health')
}

export function askHrAssistant({ message, history = [], sessionId = null }) {
  const payload = { message, history }
  if (sessionId) {
    payload.session_id = sessionId
  }
  return callFutureEndpoint({
    endpoint: '/api/assistant/chat',
    method: 'POST',
    body: payload,
    expectedPayload: {
      message: 'Donne-moi les détails de job_00001.',
      history: [],
      session_id: null,
    },
    expectedResponse: {
      reply: 'Voici les informations vérifiées...',
      sources: [{ type: 'job', id: 'job_00001' }],
      session_id: 'sess_xxxxxxxx',
      status: 'completed',
      tool_calls_used: ['get_job'],
    },
  })
}

export async function fetchAssistantHealth() {
  return requestJson('/api/assistant/health')
}

export async function transcribeAssistantAudio(audioBlob, filename = 'recording.webm', language = null) {
  const form = new FormData()
  form.append('file', audioBlob, filename)
  if (language) {
    form.append('language', language)
  }

  const response = await fetch('/api/assistant/audio/transcribe', {
    method: 'POST',
    body: form,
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

export async function extractAssistantImageText(imageFile) {
  const form = new FormData()
  form.append('file', imageFile, imageFile.name || 'document.png')

  const response = await fetch('/api/assistant/image/extract', {
    method: 'POST',
    body: form,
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

export function fetchTrackingPipeline({ jobId, stage, search, limit = 100, offset = 0 } = {}) {
  const params = new URLSearchParams({
    limit: String(limit),
    offset: String(offset),
  })
  if (jobId) params.set('job_id', jobId)
  if (stage) params.set('stage', stage)
  if (search && search.trim()) params.set('search', search.trim())
  return callFutureEndpoint({
    endpoint: `/api/tracking?${params.toString()}`,
    method: 'GET',
    expectedPayload: { query_param: 'job_id, stage, search, limit, offset' },
    expectedResponse: {
      total: 1,
      applications: [
        {
          application_id: 'app_00001',
          job_id: 'job_00001',
          candidate_id: 'cand_00001',
          stage: 'received',
          updated_at: '2026-12-30T12:00:00Z',
        },
      ],
    },
  })
}

export function createApplication({ candidateId, jobId }) {
  return requestJson('/api/tracking', {
    method: 'POST',
    body: JSON.stringify({ candidate_id: candidateId, job_id: jobId }),
  })
}

export function fetchApplicationById(applicationId) {
  return requestJson(`/api/tracking/${encodeURIComponent(applicationId)}`)
}

export function fetchApplicationHistory(applicationId) {
  return requestJson(`/api/tracking/${encodeURIComponent(applicationId)}/history`)
}

export function updateTrackingStage({ applicationId, stage }) {
  return requestJson(`/api/tracking/${encodeURIComponent(applicationId)}`, {
    method: 'PATCH',
    body: JSON.stringify({ stage }),
  })
}

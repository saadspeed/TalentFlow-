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

export function askHrAssistant({ message, history = [], sessionId = null, documentContext = null }) {
  const payload = { message, history }
  if (sessionId) {
    payload.session_id = sessionId
  }
  if (documentContext) {
    payload.document_context = documentContext
  }
  return callFutureEndpoint({
    endpoint: '/api/assistant/chat',
    method: 'POST',
    body: payload,
    expectedPayload: {
      message: 'Donne-moi les détails de job_00001.',
      history: [],
      session_id: null,
      document_context: null,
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

export async function streamHrAssistant({
  message,
  history = [],
  sessionId = null,
  documentContext = null,
  signal = undefined,
  onEvent = () => {},
}) {
  const payload = { message, history }
  if (sessionId) payload.session_id = sessionId
  if (documentContext) payload.document_context = documentContext

  const response = await fetch('/api/assistant/chat/stream', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', Accept: 'text/event-stream' },
    body: JSON.stringify(payload),
    signal,
  })
  if (!response.ok || !response.body) {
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

  const reader = response.body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''

  while (true) {
    const { done, value } = await reader.read()
    if (done) break
    buffer += decoder.decode(value, { stream: true })

    const blocks = buffer.split('\n\n')
    buffer = blocks.pop() || ''

    for (const block of blocks) {
      const dataLine = block
        .split('\n')
        .find((line) => line.startsWith('data:'))
      if (!dataLine) continue
      const jsonText = dataLine.slice(5).trim()
      if (!jsonText) continue
      try {
        const parsed = JSON.parse(jsonText)
        onEvent(parsed)
      } catch {
        // Ignore malformed event chunk
      }
    }
  }
}

export async function submitAssistantFeedback({
  sessionId,
  responseId,
  helpful,
  category = null,
  comment = null,
  toolUsed = null,
  latencySeconds = null,
}) {
  return requestJson('/api/assistant/feedback', {
    method: 'POST',
    body: JSON.stringify({
      session_id: sessionId,
      response_id: responseId,
      helpful,
      category,
      comment,
      tool_used: toolUsed,
      latency_seconds: latencySeconds,
    }),
  })
}

export async function listHrKbDocuments() {
  return requestJson('/api/assistant/kb/documents')
}

export async function uploadHrKbDocument(file, shared = false) {
  const form = new FormData()
  form.append('file', file, file.name || 'hr_doc.pdf')
  form.append('shared', String(shared))
  const response = await fetch('/api/assistant/kb/documents', {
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

export async function deleteHrKbDocument(docId) {
  return requestJson(`/api/assistant/kb/documents/${encodeURIComponent(docId)}`, {
    method: 'DELETE',
  })
}

export async function searchHrKbDocuments(query, topK = 4) {
  return requestJson('/api/assistant/kb/search', {
    method: 'POST',
    body: JSON.stringify({ query, top_k: topK }),
  })
}

export async function fetchAssistantHealth() {
  return requestJson('/api/assistant/health')
}

export async function fetchAssistantHardware() {
  return requestJson('/api/assistant/hardware')
}

export async function updateAssistantHardwareProfile(profile) {
  return requestJson('/api/assistant/hardware/profile', {
    method: 'PUT',
    body: JSON.stringify({ profile }),
  })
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

export async function extractAssistantDocumentText(docFile) {
  const form = new FormData()
  form.append('file', docFile, docFile.name || 'document.pdf')

  const response = await fetch('/api/assistant/document/extract', {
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

import { useEffect, useMemo, useState } from 'react'
import { useSearchParams } from 'react-router-dom'
import {
  AlertTriangle,
  CheckCircle2,
  GitCompareArrows,
  HelpCircle,
  XCircle,
} from 'lucide-react'
import PageHeader from '../components/ui/PageHeader'
import StatusBadge from '../components/ui/StatusBadge'
import {
  BackendContractNotice,
  DemoModeBanner,
  ErrorBanner,
  LoadingState,
} from '../components/ui/DataState'
import { useDemoMode } from '../contexts/DemoModeContext'
import { getDemoMatchingResult } from '../data/demoData'
import {
  ApiNotReadyError,
  computeCandidateJobMatch,
  fetchCandidates,
  fetchJobs,
} from '../services/api'

function formatScore(value) {
  return typeof value === 'number' && Number.isFinite(value)
    ? `${value.toFixed(1)} / 100`
    : 'Non disponible'
}

function getNormalizedFinalScore(result) {
  if (typeof result.final_score === 'number' && Number.isFinite(result.final_score)) {
    return result.final_score
  }
  // Demo mode payloads still carry `score` in [0, 1]
  if (result.isDemo && typeof result.score === 'number' && Number.isFinite(result.score)) {
    return result.score * 100
  }
  return null
}

function renderMatchedSkillBadge(skill, idx) {
  if (typeof skill === 'string') {
    return (
      <StatusBadge key={`${skill}-${idx}`} variant="success">
        {skill}
      </StatusBadge>
    )
  }
  const label = skill.job_skill || skill.canonical_label || skill.candidate_skill || 'Compétence'
  const matchType = skill.match_type || 'exact'
  const hasAliasDiff =
    skill.candidate_skill &&
    skill.job_skill &&
    skill.candidate_skill.toLowerCase() !== skill.job_skill.toLowerCase()
  const title = [
    skill.canonical_label ? `ESCO : ${skill.canonical_label}` : null,
    skill.esco_skill_id ? `ID : ${skill.esco_skill_id}` : null,
    typeof skill.credit === 'number' ? `Crédit : ${skill.credit}` : null,
    skill.relation_reason || null,
  ]
    .filter(Boolean)
    .join(' · ')

  return (
    <span key={`${label}-${idx}`} title={title || undefined}>
      <StatusBadge variant={matchType === 'related' ? 'sage' : 'success'}>
        {label}
        {hasAliasDiff ? ` (${skill.candidate_skill})` : ''} · {matchType}
      </StatusBadge>
    </span>
  )
}

function formatExperience(details, fallbackEstimated) {
  if (!details) {
    return {
      label: 'Inconnue',
      hint: 'Aucune donnée exploitable',
      isEstimated: Boolean(fallbackEstimated),
      internships: 0,
    }
  }
  const years = details.candidate_years
  const label =
    typeof years === 'number' && Number.isFinite(years) ? `${years} an${years > 1 ? 's' : ''}` : 'Inconnue'
  const hint =
    typeof details.required_min_years === 'number'
      ? `Requis : ${details.required_min_years} an${details.required_min_years > 1 ? 's' : ''}+`
      : 'Expérience requise non précisée'
  return {
    label,
    hint,
    isEstimated: Boolean(details.is_estimated || fallbackEstimated),
    referenceDate: details.reference_date || null,
    internships: Number(details.internships_count || 0),
  }
}

export default function Matching() {
  const { demoMode, demoJobs } = useDemoMode()
  const [searchParams] = useSearchParams()
  const [jobs, setJobs] = useState([])
  const [candidates, setCandidates] = useState([])
  const [selectedJob, setSelectedJob] = useState(searchParams.get('job') || '')
  const [selectedCandidate, setSelectedCandidate] = useState(searchParams.get('candidate') || '')
  const [loadingLists, setLoadingLists] = useState(true)
  const [computing, setComputing] = useState(false)
  const [matchResult, setMatchResult] = useState(null)
  const [apiNotice, setApiNotice] = useState(null)
  const [error, setError] = useState('')

  useEffect(() => {
    let active = true
    Promise.all([
      fetchJobs({ limit: 100, offset: 0 }),
      fetchCandidates({ limit: 100, offset: 0 }),
    ])
      .then(([jobsRes, candRes]) => {
        if (!active) return
        const jData = jobsRes.data || []
        const cData = candRes.data || []
        setJobs(jData)
        setCandidates(cData)
        setSelectedJob((prev) => prev || jData[0]?.job_id || '')
        setSelectedCandidate((prev) => prev || cData[0]?.candidate_id || '')
      })
      .catch((err) => {
        if (active) setError(err.message)
      })
      .finally(() => {
        if (active) setLoadingLists(false)
      })
    return () => {
      active = false
    }
  }, [])

  const selectableJobs = useMemo(
    () => (demoMode ? [...demoJobs, ...jobs] : jobs),
    [demoMode, demoJobs, jobs]
  )

  const selectableCandidates = useMemo(() => {
    if (!selectedCandidate) return candidates
    if (candidates.some((c) => c.candidate_id === selectedCandidate)) return candidates
    return [{ candidate_id: selectedCandidate, category: 'Sélectionné' }, ...candidates]
  }, [candidates, selectedCandidate])

  async function handleCompare(e) {
    e.preventDefault()
    if (!selectedJob || !selectedCandidate) return
    setComputing(true)
    setError('')
    setApiNotice(null)
    setMatchResult(null)
    try {
      const res = await computeCandidateJobMatch({
        jobId: selectedJob,
        candidateId: selectedCandidate,
      })
      setMatchResult(res)
    } catch (err) {
      if (err instanceof ApiNotReadyError) {
        if (demoMode) {
          const jobObj = selectableJobs.find((j) => j.job_id === selectedJob)
          const candObj = selectableCandidates.find((c) => c.candidate_id === selectedCandidate)
          setMatchResult(
            getDemoMatchingResult({
              jobId: selectedJob,
              candidateId: selectedCandidate,
              jobTitle: jobObj?.job_title,
              category: candObj?.category,
            })
          )
        } else {
          setApiNotice(err)
        }
      } else {
        setError(err.message)
      }
    } finally {
      setComputing(false)
    }
  }

  const finalScore = matchResult ? getNormalizedFinalScore(matchResult) : null
  const expInfo = matchResult
    ? formatExperience(matchResult.experience_details, matchResult.experience_is_estimated)
    : null
  const matchedSkills = matchResult?.matched_skills || []
  const missingSkills = matchResult?.missing_skills || []
  const toVerifySkills = matchResult?.to_verify_skills || []
  const warnings = matchResult?.warnings || []

  return (
    <div className="stack-lg">
      <PageHeader
        eyebrow="Module 4 · Matching candidat–offre"
        title="Comparaison IA candidat–offre"
        description="Sélectionnez une offre réelle et un candidat réel pour comparer les scores C2/C3, les compétences correspondantes, manquantes confirmées et à vérifier."
      />

      {error && <ErrorBanner message={error} />}

      <section className="card">
        {loadingLists ? (
          <LoadingState message="Chargement des offres et candidats disponibles…" />
        ) : (
          <form onSubmit={handleCompare} className="grid-3" style={{ alignItems: 'end' }}>
            <div className="field">
              <label htmlFor="match-job">Offre d’emploi</label>
              <select
                id="match-job"
                className="select"
                value={selectedJob}
                onChange={(e) => setSelectedJob(e.target.value)}
              >
                {selectableJobs.map((j) => (
                  <option key={j.job_id} value={j.job_id}>
                    {j.job_id} — {j.job_title} ({j.company_name})
                  </option>
                ))}
              </select>
            </div>

            <div className="field">
              <label htmlFor="match-cand">Candidat</label>
              <select
                id="match-cand"
                className="select"
                value={selectedCandidate}
                onChange={(e) => setSelectedCandidate(e.target.value)}
              >
                {selectableCandidates.map((c) => (
                  <option key={c.candidate_id} value={c.candidate_id}>
                    {c.candidate_id} — {c.category}
                  </option>
                ))}
              </select>
            </div>

            <button
              type="submit"
              className="btn btn-primary"
              disabled={computing || !selectedJob || !selectedCandidate}
            >
              <GitCompareArrows size={16} />
              {computing ? 'Analyse en cours…' : 'Lancer le matching'}
            </button>
          </form>
        )}
      </section>

      {computing && (
        <LoadingState message="Calcul du matching réel (embeddings E5 + compétences C3/ESCO)…" />
      )}

      {apiNotice && (
        <BackendContractNotice
          title="Moteur de Matching IA indisponible"
          description="Vérifiez que le backend FastAPI est démarré sur le port 8001, ou activez le Mode Démo pour visualiser un exemple simulé."
          endpoint={apiNotice.endpoint}
          method={apiNotice.method}
          expectedPayload={apiNotice.expectedPayload}
          expectedResponse={apiNotice.expectedResponse}
        />
      )}

      {matchResult && (
        <section className="stack-md">
          {matchResult.isDemo && (
            <DemoModeBanner message="Score et compétences simulés en mode démonstration (aucun calcul IA backend connecté)." />
          )}

          <div className="card">
            <div className="card-header">
              <div>
                <span className="contract-label">
                  Score global de compatibilité {matchResult.isDemo ? '(Simulé)' : '(0–100)'}
                </span>
                <h3 style={{ fontSize: 28, color: 'var(--sage-700)', marginTop: 4 }}>
                  {formatScore(finalScore)}
                </h3>
              </div>
              <div className="toolbar" style={{ gap: 8 }}>
                <StatusBadge variant={matchResult.isDemo ? 'coral' : 'sage'}>
                  {matchResult.job_id} ↔ {matchResult.candidate_id}
                </StatusBadge>
                {matchResult.hard_rejected && (
                  <StatusBadge variant="error">Rejet strict</StatusBadge>
                )}
              </div>
            </div>
            {matchResult.explanation && (
              <p style={{ margin: 0, color: 'var(--text-secondary)' }}>{matchResult.explanation}</p>
            )}
          </div>

          {!matchResult.isDemo && (
            <div className="grid-4">
              <div className="stat-card">
                <div className="stat-card-top">
                  <span className="stat-label">Score sémantique</span>
                </div>
                <div className="stat-value" style={{ fontSize: 22 }}>
                  {matchResult.semantic_score !== null && matchResult.semantic_score !== undefined
                    ? formatScore(matchResult.semantic_score)
                    : matchResult.lexical_fallback_score !== null &&
                        matchResult.lexical_fallback_score !== undefined
                      ? `${matchResult.lexical_fallback_score.toFixed(1)} / 100 (TF-IDF)`
                      : 'Non disponible'}
                </div>
                <div className="stat-hint">
                  {typeof matchResult.semantic_cosine_raw === 'number'
                    ? `Cosinus brut E5 : ${matchResult.semantic_cosine_raw.toFixed(4)}`
                    : matchResult.semantic_method || 'Méthode inconnue'}
                </div>
              </div>

              <div className="stat-card">
                <div className="stat-card-top">
                  <span className="stat-label">Compétences</span>
                </div>
                <div className="stat-value" style={{ fontSize: 22 }}>
                  {formatScore(matchResult.skills_score)}
                </div>
                <div className="stat-hint">
                  {matchedSkills.length} match · {missingSkills.length} manq. ·{' '}
                  {toVerifySkills.length} à vérifier
                </div>
              </div>

              <div className="stat-card">
                <div className="stat-card-top">
                  <span className="stat-label">Expérience</span>
                </div>
                <div className="stat-value" style={{ fontSize: 22 }}>
                  {formatScore(matchResult.experience_score)}
                </div>
                <div className="stat-hint" style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}>
                  <span>{expInfo?.label}</span>
                  {expInfo?.isEstimated && (
                    <StatusBadge variant="warning">
                      Estimée{expInfo.referenceDate ? ` (${expInfo.referenceDate})` : ''}
                    </StatusBadge>
                  )}
                  {expInfo?.internships > 0 && (
                    <StatusBadge variant="neutral">
                      {expInfo.internships} stage{expInfo.internships > 1 ? 's' : ''} exclu
                      {expInfo.internships > 1 ? 's' : ''}
                    </StatusBadge>
                  )}
                </div>
              </div>

              <div className="stat-card">
                <div className="stat-card-top">
                  <span className="stat-label">Exigences obligatoires</span>
                </div>
                <div className="stat-value" style={{ fontSize: 22 }}>
                  {formatScore(matchResult.mandatory_requirements_score)}
                </div>
                <div className="stat-hint">
                  {(matchResult.unmet_mandatory_requirements || []).length} non satisfaite(s) ·{' '}
                  {(matchResult.to_verify_mandatory_requirements || []).length} à vérifier
                </div>
              </div>
            </div>
          )}

          <div className="grid-3">
            <div className="card">
              <div className="card-header">
                <h3>Compétences correspondantes</h3>
                <CheckCircle2 size={18} color="#2d6a4f" />
              </div>
              <div className="toolbar" style={{ gap: 8 }}>
                {matchedSkills.length === 0 ? (
                  <span style={{ color: 'var(--text-muted)', fontSize: 13 }}>Aucune détectée</span>
                ) : (
                  matchedSkills.map((s, idx) => renderMatchedSkillBadge(s, idx))
                )}
              </div>
            </div>

            <div className="card">
              <div className="card-header">
                <h3>Manquantes confirmées</h3>
                <XCircle size={18} color="#c5563d" />
              </div>
              <div className="toolbar" style={{ gap: 8 }}>
                {missingSkills.length === 0 ? (
                  <span style={{ color: 'var(--text-muted)', fontSize: 13 }}>
                    Aucun manque confirmé
                  </span>
                ) : (
                  missingSkills.map((s, idx) => (
                    <StatusBadge key={`${s}-${idx}`} variant="coral">
                      {s}
                    </StatusBadge>
                  ))
                )}
              </div>
            </div>

            <div className="card">
              <div className="card-header">
                <h3>À vérifier (C3)</h3>
                <HelpCircle size={18} color="#9a6700" />
              </div>
              <div className="toolbar" style={{ gap: 8 }}>
                {toVerifySkills.length === 0 ? (
                  <span style={{ color: 'var(--text-muted)', fontSize: 13 }}>
                    Aucune compétence à vérifier
                  </span>
                ) : (
                  toVerifySkills.map((s, idx) => (
                    <StatusBadge key={`${s}-${idx}`} variant="warning">
                      {s}
                    </StatusBadge>
                  ))
                )}
              </div>
              {toVerifySkills.length > 0 && (
                <p style={{ margin: '10px 0 0', fontSize: 12, color: 'var(--text-muted)' }}>
                  Compétences non détectées automatiquement dans le CV : absence non confirmée.
                </p>
              )}
            </div>
          </div>

          {warnings.length > 0 && (
            <div className="card" style={{ borderColor: 'var(--border-subtle, #e2e8f0)' }}>
              <div className="card-header" style={{ marginBottom: 8 }}>
                <h3 style={{ display: 'flex', alignItems: 'center', gap: 8, fontSize: 15 }}>
                  <AlertTriangle size={16} color="#9a6700" />
                  Notes techniques et avertissements
                </h3>
              </div>
              <ul style={{ margin: 0, paddingLeft: 18, color: 'var(--text-secondary)', fontSize: 13 }}>
                {warnings.map((w, idx) => (
                  <li key={`${idx}-${w.slice(0, 20)}`}>{w}</li>
                ))}
              </ul>
            </div>
          )}
        </section>
      )}
    </div>
  )
}

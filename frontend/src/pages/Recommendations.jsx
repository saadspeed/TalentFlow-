import { useEffect, useMemo, useState } from 'react'
import { Link, useSearchParams } from 'react-router-dom'
import { AlertTriangle, Check, Trophy, UserPlus } from 'lucide-react'
import PageHeader from '../components/ui/PageHeader'
import StatusBadge from '../components/ui/StatusBadge'
import {
  BackendContractNotice,
  DemoModeBanner,
  EmptyState,
  ErrorBanner,
  LoadingState,
} from '../components/ui/DataState'
import { useDemoMode } from '../contexts/DemoModeContext'
import { getDemoRecommendations } from '../data/demoData'
import {
  ApiNotReadyError,
  fetchJobRecommendations,
  fetchJobs,
} from '../services/api'

function formatScore(value) {
  return typeof value === 'number' && Number.isFinite(value)
    ? `${value.toFixed(1)} / 100`
    : 'Non disponible'
}

function getSkillLabel(skill) {
  if (typeof skill === 'string') return skill
  return skill.job_skill || skill.canonical_label || skill.candidate_skill || 'Compétence'
}

export default function Recommendations() {
  const { demoMode, demoJobs, shortlistToDemoPipeline, demoApplications } = useDemoMode()
  const [searchParams] = useSearchParams()
  const [jobs, setJobs] = useState([])
  const [selectedJob, setSelectedJob] = useState(searchParams.get('job') || '')
  const [topK, setTopK] = useState(10)
  const [loadingJobs, setLoadingJobs] = useState(true)
  const [loadingRecs, setLoadingRecs] = useState(false)
  const [recs, setRecs] = useState(null)
  const [meta, setMeta] = useState(null)
  const [isDemoRecs, setIsDemoRecs] = useState(false)
  const [apiNotice, setApiNotice] = useState(null)
  const [error, setError] = useState('')

  useEffect(() => {
    let active = true
    fetchJobs({ limit: 100, offset: 0 })
      .then((res) => {
        if (!active) return
        const data = res.data || []
        setJobs(data)
        setSelectedJob((prev) => prev || data[0]?.job_id || '')
      })
      .catch((err) => {
        if (active) setError(err.message)
      })
      .finally(() => {
        if (active) setLoadingJobs(false)
      })
    return () => {
      active = false
    }
  }, [])

  const selectableJobs = useMemo(
    () => (demoMode ? [...demoJobs, ...jobs] : jobs),
    [demoMode, demoJobs, jobs]
  )

  async function handleLoadRecommendations(e) {
    e.preventDefault()
    if (!selectedJob) return
    setLoadingRecs(true)
    setError('')
    setApiNotice(null)
    setRecs(null)
    setMeta(null)
    setIsDemoRecs(false)
    try {
      const res = await fetchJobRecommendations({ jobId: selectedJob, topK })
      setRecs(res.recommendations || [])
      setMeta({
        job_title: res.job_title,
        company_name: res.company_name,
        total_evaluated: res.total_candidates_evaluated,
        total_eligible: res.total_candidates_eligible,
        warnings: res.warnings || [],
        formula_version: res.formula_version,
      })
    } catch (err) {
      if (err instanceof ApiNotReadyError) {
        if (demoMode) {
          const jobObj = selectableJobs.find((j) => j.job_id === selectedJob)
          setRecs(getDemoRecommendations({ jobId: selectedJob, jobTitle: jobObj?.job_title }))
          setIsDemoRecs(true)
        } else {
          setApiNotice(err)
        }
      } else {
        setError(err.message)
      }
    } finally {
      setLoadingRecs(false)
    }
  }

  function isShortlisted(candidateId) {
    return demoApplications.some(
      (a) => a.job_id === selectedJob && a.candidate_id === candidateId
    )
  }

  return (
    <div className="stack-lg">
      <PageHeader
        eyebrow="Module 5 · Recommandation de talents"
        title="Candidats recommandés par offre"
        description="Obtenez le classement réel des meilleurs profils C3 classés par le moteur E5/ESCO avec scores, expérience et compétences à vérifier."
      />

      {error && <ErrorBanner message={error} />}

      <section className="card">
        {loadingJobs ? (
          <LoadingState message="Chargement des offres disponibles…" />
        ) : (
          <form onSubmit={handleLoadRecommendations} className="toolbar" style={{ alignItems: 'end' }}>
            <div className="field" style={{ flex: 1, minWidth: 260 }}>
              <label htmlFor="rec-job">Sélectionner une offre d’emploi</label>
              <select
                id="rec-job"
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
            <div className="field" style={{ width: 120 }}>
              <label htmlFor="rec-topk">Top K</label>
              <select
                id="rec-topk"
                className="select"
                value={topK}
                onChange={(e) => setTopK(Number(e.target.value))}
              >
                {[5, 10, 20, 50].map((k) => (
                  <option key={k} value={k}>
                    {k}
                  </option>
                ))}
              </select>
            </div>
            <button
              type="submit"
              className="btn btn-primary"
              disabled={loadingRecs || !selectedJob}
            >
              <Trophy size={16} />
              {loadingRecs ? 'Calcul…' : 'Afficher le classement'}
            </button>
          </form>
        )}
      </section>

      {loadingRecs && (
        <LoadingState message="Classement en cours sur les profils C3 (le premier appel charge et met en cache les embeddings E5)…" />
      )}

      {isDemoRecs && (
        <DemoModeBanner message="Classement simulé en mode démonstration. Vous pouvez présélectionner un profil pour l’envoyer dans le pipeline de suivi." />
      )}

      {meta && !isDemoRecs && (
        <section className="card">
          <div className="toolbar" style={{ justifyContent: 'space-between', flexWrap: 'wrap', gap: 10 }}>
            <div>
              <strong>{meta.job_title}</strong>
              {meta.company_name ? ` — ${meta.company_name}` : ''}
            </div>
            <div className="toolbar" style={{ gap: 8 }}>
              <StatusBadge variant="sage">
                {meta.total_evaluated} profils évalués
              </StatusBadge>
              {meta.formula_version && (
                <StatusBadge variant="neutral">{meta.formula_version}</StatusBadge>
              )}
            </div>
          </div>
          {meta.warnings.length > 0 && (
            <ul
              style={{
                margin: '10px 0 0',
                paddingLeft: 18,
                color: 'var(--text-secondary)',
                fontSize: 12.5,
              }}
            >
              {meta.warnings.map((w, idx) => (
                <li key={`${idx}-${w.slice(0, 20)}`}>{w}</li>
              ))}
            </ul>
          )}
        </section>
      )}

      {apiNotice && (
        <BackendContractNotice
          title="Moteur de recommandation indisponible"
          description="Vérifiez que le backend FastAPI est démarré sur le port 8001, ou activez le Mode Démo pour tester le classement simulé."
          endpoint={apiNotice.endpoint}
          method={apiNotice.method}
          expectedPayload={apiNotice.expectedPayload}
          expectedResponse={apiNotice.expectedResponse}
        />
      )}

      {!loadingRecs && recs !== null && recs.length === 0 && (
        <EmptyState
          icon={Trophy}
          title="Aucune recommandation disponible pour cette offre"
          description="Vérifiez que l’offre contient une description suffisamment détaillée ou ajustez les filtres."
        />
      )}

      {recs && recs.length > 0 && (
        <section className="stack-md">
          {recs.map((rec, idx) => {
            const shortlisted = isShortlisted(rec.candidate_id)
            const match = rec.match || null
            const rawFinal =
              typeof rec.final_score === 'number'
                ? rec.final_score
                : isDemoRecs && typeof rec.score === 'number'
                  ? rec.score * 100
                  : null
            const explanation = match?.explanation || rec.justification || ''
            const matchedSkills = match?.matched_skills || rec.matched_skills || []
            const missingSkills = match?.missing_skills || []
            const toVerifySkills = match?.to_verify_skills || []
            const years = rec.years_experience
            const isEstimated = Boolean(rec.experience_is_estimated)
            const internships = Number(rec.internships_count || 0)

            return (
              <article key={rec.candidate_id} className="card">
                <div className="card-header">
                  <div className="toolbar" style={{ gap: 8, flexWrap: 'wrap' }}>
                    <StatusBadge variant="coral">#{rec.rank || idx + 1}</StatusBadge>
                    <span className="mono-id">{rec.candidate_id}</span>
                    {rec.category && <StatusBadge variant="sage">{rec.category}</StatusBadge>}
                    {rec.role && <StatusBadge variant="neutral">{rec.role}</StatusBadge>}
                    {isDemoRecs && <StatusBadge variant="neutral">Démo</StatusBadge>}
                  </div>
                  {rawFinal !== null && (
                    <StatusBadge variant="success">Score : {formatScore(rawFinal)}</StatusBadge>
                  )}
                </div>

                {!isDemoRecs && (
                  <div className="toolbar" style={{ gap: 8, flexWrap: 'wrap', marginBottom: 10 }}>
                    {typeof rec.semantic_cosine_raw === 'number' && (
                      <StatusBadge variant="neutral">
                        Cosinus E5 : {rec.semantic_cosine_raw.toFixed(4)}
                      </StatusBadge>
                    )}
                    {typeof match?.skills_score === 'number' && (
                      <StatusBadge variant="neutral">
                        Compétences : {match.skills_score.toFixed(1)}/100
                      </StatusBadge>
                    )}
                    {typeof match?.experience_score === 'number' && (
                      <StatusBadge variant="neutral">
                        Score exp. : {match.experience_score.toFixed(1)}/100
                      </StatusBadge>
                    )}
                    {typeof match?.mandatory_requirements_score === 'number' && (
                      <StatusBadge variant="neutral">
                        Oblig. : {match.mandatory_requirements_score.toFixed(1)}/100
                      </StatusBadge>
                    )}
                    <StatusBadge variant={years === null || years === undefined ? 'neutral' : 'sage'}>
                      Exp. :{' '}
                      {typeof years === 'number'
                        ? `${years} an${years > 1 ? 's' : ''}`
                        : 'Inconnue'}
                    </StatusBadge>
                    {isEstimated && <StatusBadge variant="warning">Exp. estimée</StatusBadge>}
                    {internships > 0 && (
                      <StatusBadge variant="neutral">
                        {internships} stage{internships > 1 ? 's' : ''} exclu
                        {internships > 1 ? 's' : ''}
                      </StatusBadge>
                    )}
                  </div>
                )}

                {explanation && (
                  <p style={{ margin: '0 0 12px', fontSize: 13.5, color: 'var(--text-secondary)' }}>
                    {explanation}
                  </p>
                )}

                <div className="stack-sm" style={{ marginBottom: 12 }}>
                  <div className="toolbar" style={{ gap: 6, flexWrap: 'wrap' }}>
                    {matchedSkills.map((sk, skIdx) => (
                      <StatusBadge key={`${rec.candidate_id}-m-${skIdx}`} variant="success">
                        {getSkillLabel(sk)}
                        {typeof sk === 'object' && sk.match_type ? ` · ${sk.match_type}` : ''}
                      </StatusBadge>
                    ))}
                    {missingSkills.map((sk, skIdx) => (
                      <StatusBadge key={`${rec.candidate_id}-miss-${skIdx}`} variant="coral">
                        Manq. : {sk}
                      </StatusBadge>
                    ))}
                    {toVerifySkills.slice(0, 6).map((sk, skIdx) => (
                      <StatusBadge key={`${rec.candidate_id}-tv-${skIdx}`} variant="warning">
                        À vérifier : {sk}
                      </StatusBadge>
                    ))}
                    {toVerifySkills.length > 6 && (
                      <StatusBadge variant="warning">
                        +{toVerifySkills.length - 6} à vérifier
                      </StatusBadge>
                    )}
                  </div>
                  {toVerifySkills.length > 0 && (
                    <span
                      style={{
                        display: 'inline-flex',
                        alignItems: 'center',
                        gap: 4,
                        fontSize: 11.5,
                        color: 'var(--text-muted)',
                      }}
                    >
                      <AlertTriangle size={12} />
                      Les compétences « à vérifier » ne sont pas confirmées absentes.
                    </span>
                  )}
                </div>

                <div className="toolbar" style={{ justifyContent: 'flex-end', gap: 8 }}>
                  {isDemoRecs && (
                    <button
                      type="button"
                      className={`btn btn-sm ${shortlisted ? 'btn-secondary' : 'btn-accent'}`}
                      disabled={shortlisted}
                      onClick={() =>
                        shortlistToDemoPipeline({
                          jobId: selectedJob,
                          candidateId: rec.candidate_id,
                          category: rec.category,
                        })
                      }
                    >
                      {shortlisted ? (
                        <>
                          <Check size={14} /> Présélectionné
                        </>
                      ) : (
                        <>
                          <UserPlus size={14} /> Présélectionner
                        </>
                      )}
                    </button>
                  )}
                  <Link
                    to={`/matching?job=${encodeURIComponent(selectedJob)}&candidate=${encodeURIComponent(rec.candidate_id)}`}
                    className="btn btn-secondary btn-sm"
                  >
                    Détail matching
                  </Link>
                  <Link
                    to={`/interviews?job=${encodeURIComponent(selectedJob)}&candidate=${encodeURIComponent(rec.candidate_id)}`}
                    className="btn btn-primary btn-sm"
                  >
                    Préparer l’entretien
                  </Link>
                </div>
              </article>
            )
          })}
        </section>
      )}
    </div>
  )
}

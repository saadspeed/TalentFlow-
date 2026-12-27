import { useEffect, useMemo, useState } from 'react'
import { Link, useSearchParams } from 'react-router-dom'
import { Check, Trophy, UserPlus } from 'lucide-react'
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

export default function Recommendations() {
  const { demoMode, demoJobs, shortlistToDemoPipeline, demoApplications } = useDemoMode()
  const [searchParams] = useSearchParams()
  const [jobs, setJobs] = useState([])
  const [selectedJob, setSelectedJob] = useState(searchParams.get('job') || '')
  const [loadingJobs, setLoadingJobs] = useState(true)
  const [loadingRecs, setLoadingRecs] = useState(false)
  const [recs, setRecs] = useState(null)
  const [isDemoRecs, setIsDemoRecs] = useState(false)
  const [apiNotice, setApiNotice] = useState(null)
  const [error, setError] = useState('')

  useEffect(() => {
    let active = true
    fetchJobs({ limit: 50, offset: 0 })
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
    setIsDemoRecs(false)
    try {
      const res = await fetchJobRecommendations({ jobId: selectedJob, limit: 10 })
      setRecs(res.recommendations || [])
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
        description="Obtenez le classement des meilleurs profils pour un poste donné avec leurs compétences clés, justifications et ajout direct au suivi."
      />

      {error && <ErrorBanner message={error} />}

      <section className="card">
        {loadingJobs ? (
          <LoadingState message="Chargement des offres disponibles…" />
        ) : (
          <form onSubmit={handleLoadRecommendations} className="toolbar">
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
            <button
              type="submit"
              className="btn btn-primary"
              style={{ alignSelf: 'flex-end' }}
              disabled={loadingRecs || !selectedJob}
            >
              <Trophy size={16} />
              {loadingRecs ? 'Calcul…' : 'Afficher le classement'}
            </button>
          </form>
        )}
      </section>

      {isDemoRecs && (
        <DemoModeBanner message="Classement simulé en mode démonstration. Vous pouvez présélectionner un profil pour l’envoyer dans le pipeline de suivi." />
      )}

      {apiNotice && (
        <BackendContractNotice
          title="Moteur de recommandation en attente de connexion"
          description="Activez le Mode Démo (en haut à droite) pour tester le classement et la présélection, ou connectez GET /api/recommendations/{job_id}."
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
          description="Vérifiez que l’offre contient une description suffisamment détaillée."
        />
      )}

      {recs && recs.length > 0 && (
        <section className="stack-md">
          {recs.map((rec, idx) => {
            const shortlisted = isShortlisted(rec.candidate_id)
            return (
              <article key={rec.candidate_id} className="card">
                <div className="card-header">
                  <div className="toolbar" style={{ gap: 10 }}>
                    <StatusBadge variant="coral">#{rec.rank || idx + 1}</StatusBadge>
                    <span className="mono-id">{rec.candidate_id}</span>
                    {rec.category && <StatusBadge variant="sage">{rec.category}</StatusBadge>}
                    {isDemoRecs && <StatusBadge variant="neutral">Démo</StatusBadge>}
                  </div>
                  {typeof rec.score === 'number' && (
                    <StatusBadge variant="success">
                      Score : {Math.round(rec.score * 100)} %
                    </StatusBadge>
                  )}
                </div>
                {rec.justification && (
                  <p style={{ margin: '0 0 12px', fontSize: 13.5, color: 'var(--text-secondary)' }}>
                    {rec.justification}
                  </p>
                )}
                <div className="toolbar" style={{ justifyContent: 'space-between' }}>
                  <div className="toolbar" style={{ gap: 6 }}>
                    {(rec.matched_skills || []).map((sk) => (
                      <StatusBadge key={sk} variant="neutral">
                        {sk}
                      </StatusBadge>
                    ))}
                  </div>
                  <div className="toolbar" style={{ gap: 8 }}>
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
                </div>
              </article>
            )
          })}
        </section>
      )}
    </div>
  )
}

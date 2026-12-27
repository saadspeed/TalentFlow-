import { useCallback, useEffect, useMemo, useState } from 'react'
import { Workflow } from 'lucide-react'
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
import {
  ApiNotReadyError,
  fetchJobs,
  fetchTrackingPipeline,
  updateTrackingStage,
} from '../services/api'

const stages = [
  { id: 'received', label: 'Candidature reçue', tone: 'neutral' },
  { id: 'prescreening', label: 'Présélection', tone: 'sage' },
  { id: 'hr_interview', label: 'Entretien RH', tone: 'warning' },
  { id: 'tech_interview', label: 'Entretien Technique', tone: 'coral' },
  { id: 'decision', label: 'Offre / Décision', tone: 'success' },
]

export default function Tracking() {
  const { demoMode, demoJobs, demoApplications, moveDemoApplicationStage } = useDemoMode()
  const [jobs, setJobs] = useState([])
  const [selectedJob, setSelectedJob] = useState('')
  const [applications, setApplications] = useState([])
  const [usingDemo, setUsingDemo] = useState(false)
  const [loading, setLoading] = useState(true)
  const [apiNotice, setApiNotice] = useState(null)
  const [error, setError] = useState('')

  const reloadPipeline = useCallback(async () => {
    setLoading(true)
    setError('')
    setApiNotice(null)
    setUsingDemo(false)
    try {
      const [jobsRes, trackRes] = await Promise.all([
        fetchJobs({ limit: 50, offset: 0 }),
        fetchTrackingPipeline({ jobId: selectedJob || undefined }),
      ])
      setJobs(jobsRes.data || [])
      setApplications(trackRes.applications || [])
    } catch (err) {
      if (err instanceof ApiNotReadyError) {
        fetchJobs({ limit: 50, offset: 0 })
          .then((jRes) => setJobs(jRes.data || []))
          .catch(() => {})
        if (demoMode) {
          setUsingDemo(true)
        } else {
          setApiNotice(err)
        }
      } else {
        setError(err.message)
      }
    } finally {
      setLoading(false)
    }
  }, [demoMode, selectedJob])

  useEffect(() => {
    let active = true
    Promise.all([
      fetchJobs({ limit: 50, offset: 0 }),
      fetchTrackingPipeline({ jobId: selectedJob || undefined }),
    ])
      .then(([jobsRes, trackRes]) => {
        if (!active) return
        setJobs(jobsRes.data || [])
        setApplications(trackRes.applications || [])
        setUsingDemo(false)
        setApiNotice(null)
      })
      .catch((err) => {
        if (!active) return
        if (err instanceof ApiNotReadyError) {
          fetchJobs({ limit: 50, offset: 0 })
            .then((jRes) => {
              if (active) setJobs(jRes.data || [])
            })
            .catch(() => {})
          if (demoMode) {
            setUsingDemo(true)
            setApiNotice(null)
          } else {
            setUsingDemo(false)
            setApiNotice(err)
          }
        } else {
          setError(err.message)
        }
      })
      .finally(() => {
        if (active) setLoading(false)
      })
    return () => {
      active = false
    }
  }, [demoMode, selectedJob])

  const displayedApplications = useMemo(() => {
    if (!usingDemo) return applications
    if (!selectedJob) return demoApplications
    return demoApplications.filter((a) => a.job_id === selectedJob)
  }, [usingDemo, applications, demoApplications, selectedJob])

  const allSelectableJobs = useMemo(() => {
    return demoMode ? [...demoJobs, ...jobs] : jobs
  }, [demoMode, demoJobs, jobs])

  async function handleStageChange(applicationId, nextStage) {
    if (usingDemo) {
      moveDemoApplicationStage(applicationId, nextStage)
      return
    }
    try {
      await updateTrackingStage({ applicationId, stage: nextStage })
      await reloadPipeline()
    } catch (err) {
      setError(err.message)
    }
  }

  return (
    <div className="stack-lg">
      <PageHeader
        eyebrow="Module 8 · Suivi du recrutement"
        title="Pipeline des candidatures"
        description="Suivez l’avancement des candidatures par offre. Les profils importés du vivier ne sont pas confondus avec des candidatures actives."
      />

      {error && <ErrorBanner message={error} onRetry={reloadPipeline} />}

      {usingDemo && (
        <DemoModeBanner message="Pipeline interactif de démonstration : déplacez les candidats d’une étape à l’autre ou présélectionnez-en depuis les Recommandations." />
      )}

      <section className="card">
        <div className="toolbar" style={{ justifyContent: 'space-between' }}>
          <div className="field" style={{ minWidth: 280 }}>
            <label htmlFor="track-job">Filtrer par offre d’emploi</label>
            <select
              id="track-job"
              className="select"
              value={selectedJob}
              onChange={(e) => setSelectedJob(e.target.value)}
            >
              <option value="">Toutes les offres</option>
              {allSelectableJobs.map((j) => (
                <option key={j.job_id} value={j.job_id}>
                  {j.job_id} — {j.job_title}
                </option>
              ))}
            </select>
          </div>
          <StatusBadge variant={usingDemo ? 'coral' : 'neutral'}>
            {displayedApplications.length} candidature(s) {usingDemo ? '(Démo)' : 'suivie(s)'}
          </StatusBadge>
        </div>
      </section>

      {loading ? (
        <LoadingState message="Chargement du pipeline de recrutement…" />
      ) : apiNotice ? (
        <BackendContractNotice
          title="Workflow de suivi des candidatures en attente de backend"
          description="Activez le Mode Démo (en haut à droite) pour manipuler le Kanban de démonstration, ou connectez les routes ci-dessous."
          endpoint={apiNotice.endpoint}
          method={apiNotice.method}
          expectedPayload={apiNotice.expectedPayload}
          expectedResponse={apiNotice.expectedResponse}
        />
      ) : displayedApplications.length === 0 ? (
        <EmptyState
          icon={Workflow}
          title="Aucune candidature active pour cette sélection"
          description="Présélectionnez un candidat depuis la page Recommandations pour l’ajouter au pipeline."
        />
      ) : (
        <section className="kanban-board" aria-label="Étapes du pipeline de recrutement">
          {stages.map((st) => {
            const colItems = displayedApplications.filter((a) => a.stage === st.id)
            return (
              <div key={st.id} className="kanban-col">
                <div className="kanban-col-header">
                  <span>{st.label}</span>
                  <StatusBadge variant={st.tone}>{colItems.length}</StatusBadge>
                </div>
                {colItems.map((app) => (
                  <article key={app.application_id} className="card" style={{ padding: 14 }}>
                    <div className="toolbar" style={{ justifyContent: 'space-between', marginBottom: 8 }}>
                      <span className="mono-id">{app.candidate_id}</span>
                      <span style={{ fontSize: 11.5, color: 'var(--text-muted)' }}>
                        {app.job_id}
                      </span>
                    </div>
                    {app.category && (
                      <div style={{ marginBottom: 8 }}>
                        <StatusBadge variant="sage">{app.category}</StatusBadge>
                      </div>
                    )}
                    <select
                      className="select"
                      aria-label={`Changer l’étape de ${app.candidate_id}`}
                      value={app.stage}
                      onChange={(e) => handleStageChange(app.application_id, e.target.value)}
                    >
                      {stages.map((opt) => (
                        <option key={opt.id} value={opt.id}>
                          {opt.label}
                        </option>
                      ))}
                    </select>
                  </article>
                ))}
              </div>
            )
          })}
        </section>
      )}
    </div>
  )
}

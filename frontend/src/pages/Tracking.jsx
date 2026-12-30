import { useCallback, useEffect, useMemo, useState } from 'react'
import { ArrowRight, Clock, Plus, Search, UserPlus, Workflow } from 'lucide-react'
import PageHeader from '../components/ui/PageHeader'
import SlideOver from '../components/ui/SlideOver'
import StatusBadge from '../components/ui/StatusBadge'
import {
  DemoModeBanner,
  EmptyState,
  ErrorBanner,
  LoadingState,
} from '../components/ui/DataState'
import { useDemoMode } from '../contexts/DemoModeContext'
import {
  createApplication,
  fetchApplicationHistory,
  fetchCandidates,
  fetchJobs,
  fetchTrackingPipeline,
  updateTrackingStage,
} from '../services/api'

const stages = [
  { id: 'received', label: 'Candidature reçue', tone: 'neutral' },
  { id: 'prescreening', label: 'Présélection', tone: 'sage' },
  { id: 'hr_interview', label: 'Entretien RH', tone: 'warning' },
  { id: 'tech_interview', label: 'Entretien technique', tone: 'coral' },
  { id: 'decision', label: 'Décision', tone: 'success' },
]

const stageLabelMap = Object.fromEntries(stages.map((s) => [s.id, s.label]))

function formatDate(iso) {
  if (!iso) return '—'
  try {
    return new Intl.DateTimeFormat('fr-FR', {
      dateStyle: 'short',
      timeStyle: 'short',
    }).format(new Date(iso))
  } catch {
    return iso
  }
}

export default function Tracking() {
  const {
    demoMode,
    demoJobs,
    demoApplications,
    shortlistToDemoPipeline,
    moveDemoApplicationStage,
  } = useDemoMode()

  const [jobs, setJobs] = useState([])
  const [candidates, setCandidates] = useState([])
  const [selectedJob, setSelectedJob] = useState('')
  const [searchQuery, setSearchQuery] = useState('')
  const [applications, setApplications] = useState([])
  const [total, setTotal] = useState(0)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')

  // Add application drawer
  const [addOpen, setAddOpen] = useState(false)
  const [addJobId, setAddJobId] = useState('')
  const [addCandidateId, setAddCandidateId] = useState('')
  const [candidateSearch, setCandidateSearch] = useState('')
  const [adding, setAdding] = useState(false)
  const [addError, setAddError] = useState('')
  const [addSuccess, setAddSuccess] = useState('')

  // Detail & history drawer
  const [selectedApp, setSelectedApp] = useState(null)
  const [nextStage, setNextStage] = useState('received')
  const [updatingStage, setUpdatingStage] = useState(false)
  const [history, setHistory] = useState([])
  const [historyLoading, setHistoryLoading] = useState(false)
  const [detailFeedback, setDetailFeedback] = useState('')

  const reloadPipeline = useCallback(async () => {
    if (demoMode) return
    setLoading(true)
    setError('')
    try {
      const res = await fetchTrackingPipeline({
        jobId: selectedJob || undefined,
        search: searchQuery.trim() || undefined,
      })
      setApplications(res.applications || [])
      setTotal(res.total ?? (res.applications || []).length)
    } catch (err) {
      setError(err.message || 'Impossible de charger le suivi du recrutement.')
    } finally {
      setLoading(false)
    }
  }, [demoMode, selectedJob, searchQuery])

  // Load jobs & candidates lists once
  useEffect(() => {
    let active = true
    Promise.all([
      fetchJobs({ limit: 50, offset: 0 }),
      fetchCandidates({ limit: 100, offset: 0 }),
    ])
      .then(([jRes, cRes]) => {
        if (!active) return
        const jData = jRes.data || []
        const cData = cRes.data || []
        setJobs(jData)
        setCandidates(cData)
        setAddJobId((prev) => prev || jData[0]?.job_id || '')
        setAddCandidateId((prev) => prev || cData[0]?.candidate_id || '')
      })
      .catch(() => {
        // Handled by main error banner if tracking also fails
      })
    return () => {
      active = false
    }
  }, [])

  // Load tracking applications whenever filters or mode change
  useEffect(() => {
    if (demoMode) {
      setLoading(false)
      setError('')
      return
    }
    let active = true
    fetchTrackingPipeline({
      jobId: selectedJob || undefined,
      search: searchQuery.trim() || undefined,
    })
      .then((res) => {
        if (!active) return
        setApplications(res.applications || [])
        setTotal(res.total ?? (res.applications || []).length)
        setError('')
      })
      .catch((err) => {
        if (active) setError(err.message || 'Impossible de charger le suivi du recrutement.')
      })
      .finally(() => {
        if (active) setLoading(false)
      })
    return () => {
      active = false
    }
  }, [demoMode, selectedJob, searchQuery])

  const displayedApplications = useMemo(() => {
    if (!demoMode) return applications
    const q = searchQuery.trim().toLowerCase()
    return demoApplications.filter((a) => {
      const matchJob = !selectedJob || a.job_id === selectedJob
      const matchSearch =
        !q ||
        a.candidate_id.toLowerCase().includes(q) ||
        a.application_id.toLowerCase().includes(q)
      return matchJob && matchSearch
    })
  }, [demoMode, applications, demoApplications, selectedJob, searchQuery])

  const selectableJobs = useMemo(
    () => (demoMode ? [...demoJobs, ...jobs] : jobs),
    [demoMode, demoJobs, jobs]
  )

  const filteredCandidateOptions = useMemo(() => {
    const q = candidateSearch.trim().toLowerCase()
    if (!q) return candidates
    return candidates.filter(
      (c) =>
        c.candidate_id.toLowerCase().includes(q) ||
        (c.category || '').toLowerCase().includes(q)
    )
  }, [candidates, candidateSearch])

  function openAddDrawer() {
    setAddError('')
    setAddSuccess('')
    if (selectedJob) setAddJobId(selectedJob)
    setAddOpen(true)
  }

  async function handleAddApplication(e) {
    e.preventDefault()
    setAddError('')
    setAddSuccess('')
    const candId = (candidateSearch.trim().startsWith('cand_') && filteredCandidateOptions.length === 0)
      ? candidateSearch.trim()
      : addCandidateId

    if (!addJobId || !candId) {
      setAddError('Veuillez sélectionner une offre et un candidat.')
      return
    }

    if (demoMode) {
      const candObj = candidates.find((c) => c.candidate_id === candId)
      const ok = shortlistToDemoPipeline({
        jobId: addJobId,
        candidateId: candId,
        category: candObj?.category,
      })
      if (!ok) {
        setAddError(`Le candidat ${candId} est déjà présent sur l'offre ${addJobId} (Démo).`)
      } else {
        setAddSuccess(`[Mode Démo] Candidature ajoutée sur ${addJobId}.`)
      }
      return
    }

    setAdding(true)
    try {
      const created = await createApplication({ candidateId: candId, jobId: addJobId })
      setAddSuccess(
        `Candidature ${created.application_id} créée à l'étape « Candidature reçue ».`
      )
      await reloadPipeline()
    } catch (err) {
      setAddError(err.message || 'Impossible d’ajouter cette candidature.')
    } finally {
      setAdding(false)
    }
  }

  async function openDetailDrawer(app) {
    setSelectedApp(app)
    setNextStage(app.stage)
    setDetailFeedback('')
    setHistory([])

    if (demoMode || app.isDemo) return

    setHistoryLoading(true)
    try {
      const res = await fetchApplicationHistory(app.application_id)
      setHistory(res.history || [])
    } catch (err) {
      setDetailFeedback(err.message || 'Impossible de charger l’historique.')
    } finally {
      setHistoryLoading(false)
    }
  }

  async function handleStageUpdate(e) {
    e.preventDefault()
    if (!selectedApp) return

    if (demoMode || selectedApp.isDemo) {
      moveDemoApplicationStage(selectedApp.application_id, nextStage)
      setSelectedApp((prev) => (prev ? { ...prev, stage: nextStage } : prev))
      setDetailFeedback(`[Mode Démo] Étape mise à jour : ${stageLabelMap[nextStage]}.`)
      return
    }

    setUpdatingStage(true)
    setDetailFeedback('')
    try {
      const updated = await updateTrackingStage({
        applicationId: selectedApp.application_id,
        stage: nextStage,
      })
      setSelectedApp(updated)
      setDetailFeedback(`Étape enregistrée : ${stageLabelMap[updated.stage]}.`)
      const histRes = await fetchApplicationHistory(updated.application_id)
      setHistory(histRes.history || [])
      await reloadPipeline()
    } catch (err) {
      setDetailFeedback(err.message || 'Erreur lors de la mise à jour.')
    } finally {
      setUpdatingStage(false)
    }
  }

  return (
    <div className="stack-lg">
      <PageHeader
        eyebrow="Module 8 · Suivi du recrutement"
        title="Pipeline des candidatures"
        description="Associez des candidats réels à vos offres et suivez leur progression persistante dans PostgreSQL."
        actions={
          <button type="button" className="btn btn-primary" onClick={openAddDrawer}>
            <Plus size={16} />
            Ajouter une candidature
          </button>
        }
      />

      {error && <ErrorBanner message={error} onRetry={reloadPipeline} />}

      {demoMode && (
        <DemoModeBanner message="Mode Démo actif : les candidatures affichées et ajoutées restent locales dans le navigateur. Désactivez le Mode Démo pour travailler sur PostgreSQL." />
      )}

      <section className="card">
        <div className="toolbar">
          <div className="input-wrap">
            <Search size={16} className="input-icon" />
            <input
              type="search"
              className="input input-with-icon"
              placeholder="Rechercher par ID candidat (cand_00001) ou ID candidature…"
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              aria-label="Rechercher un candidat dans le pipeline"
            />
          </div>

          <select
            id="track-job"
            className="select"
            style={{ width: 'auto', minWidth: 260 }}
            value={selectedJob}
            onChange={(e) => setSelectedJob(e.target.value)}
            aria-label="Filtrer par offre d'emploi"
          >
            <option value="">Toutes les offres</option>
            {selectableJobs.map((j) => (
              <option key={j.job_id} value={j.job_id}>
                {j.job_id} — {j.job_title}
              </option>
            ))}
          </select>

          <StatusBadge variant={demoMode ? 'coral' : 'sage'}>
            {demoMode ? displayedApplications.length : total} candidature(s)
          </StatusBadge>
        </div>
      </section>

      {loading ? (
        <LoadingState message="Chargement du pipeline depuis PostgreSQL…" />
      ) : displayedApplications.length === 0 ? (
        <EmptyState
          icon={Workflow}
          title="Aucune candidature dans le pipeline"
          description="Cliquez sur « Ajouter une candidature » pour associer un candidat existant à une offre."
          action={
            <button type="button" className="btn btn-primary btn-sm" onClick={openAddDrawer}>
              <UserPlus size={15} />
              Ajouter une candidature
            </button>
          }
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
                  <article
                    key={app.application_id}
                    className="card"
                    style={{ padding: 14, cursor: 'pointer' }}
                    onClick={() => openDetailDrawer(app)}
                  >
                    <div
                      className="toolbar"
                      style={{ justifyContent: 'space-between', marginBottom: 6 }}
                    >
                      <span className="mono-id">{app.candidate_id}</span>
                      <span style={{ fontSize: 11, color: 'var(--text-muted)' }}>
                        {app.job_id}
                      </span>
                    </div>

                    {app.job_title && (
                      <strong
                        style={{
                          display: 'block',
                          fontSize: 13,
                          marginBottom: 6,
                          color: 'var(--text-primary)',
                        }}
                      >
                        {app.job_title}
                      </strong>
                    )}

                    <div
                      className="toolbar"
                      style={{ justifyContent: 'space-between', gap: 6 }}
                    >
                      {app.category && <StatusBadge variant="sage">{app.category}</StatusBadge>}
                      <span style={{ fontSize: 11, color: 'var(--text-muted)' }}>
                        {formatDate(app.updated_at)}
                      </span>
                    </div>
                  </article>
                ))}
              </div>
            )
          })}
        </section>
      )}

      {/* Drawer : Ajouter une candidature */}
      <SlideOver
        open={addOpen}
        onClose={() => setAddOpen(false)}
        title="Ajouter une candidature au pipeline"
        subtitle={demoMode ? 'Mode Démonstration' : 'Persistance PostgreSQL'}
      >
        <form className="stack-md" onSubmit={handleAddApplication}>
          <div className="field">
            <label htmlFor="add-job">Offre d’emploi *</label>
            <select
              id="add-job"
              className="select"
              value={addJobId}
              onChange={(e) => setAddJobId(e.target.value)}
            >
              {selectableJobs.map((j) => (
                <option key={j.job_id} value={j.job_id}>
                  {j.job_id} — {j.job_title} ({j.company_name})
                </option>
              ))}
            </select>
          </div>

          <div className="field">
            <label htmlFor="cand-search">Rechercher un candidat (ID ou catégorie)</label>
            <input
              id="cand-search"
              type="search"
              className="input"
              placeholder="Ex. cand_00001 ou INFORMATION_TECHNOLOGY"
              value={candidateSearch}
              onChange={(e) => {
                setCandidateSearch(e.target.value)
                const match = candidates.find(
                  (c) =>
                    c.candidate_id.toLowerCase().includes(e.target.value.trim().toLowerCase()) ||
                    (c.category || '').toLowerCase().includes(e.target.value.trim().toLowerCase())
                )
                if (match) setAddCandidateId(match.candidate_id)
              }}
            />
          </div>

          <div className="field">
            <label htmlFor="add-cand">Candidat sélectionné *</label>
            <select
              id="add-cand"
              className="select"
              value={addCandidateId}
              onChange={(e) => setAddCandidateId(e.target.value)}
            >
              {filteredCandidateOptions.map((c) => (
                <option key={c.candidate_id} value={c.candidate_id}>
                  {c.candidate_id} — {c.category}
                </option>
              ))}
            </select>
          </div>

          {addError && <ErrorBanner title="Ajout impossible" message={addError} />}

          {addSuccess && (
            <div
              className="badge badge-success"
              style={{ padding: '10px 14px', borderRadius: 10, whiteSpace: 'normal' }}
            >
              {addSuccess}
            </div>
          )}

          <div className="toolbar" style={{ justifyContent: 'flex-end' }}>
            <button type="button" className="btn btn-secondary" onClick={() => setAddOpen(false)}>
              Fermer
            </button>
            <button type="submit" className="btn btn-primary" disabled={adding}>
              <UserPlus size={15} />
              {adding ? 'Ajout…' : 'Ajouter au pipeline'}
            </button>
          </div>
        </form>
      </SlideOver>

      {/* Drawer : Détails, changement d'étape & historique */}
      <SlideOver
        open={Boolean(selectedApp)}
        onClose={() => setSelectedApp(null)}
        title={selectedApp ? `Candidature ${selectedApp.application_id}` : 'Candidature'}
        subtitle={
          selectedApp
            ? `${selectedApp.candidate_id} → ${selectedApp.job_id}`
            : ''
        }
      >
        {selectedApp && (
          <div className="stack-md">
            <div className="card" style={{ background: 'var(--bg-canvas)' }}>
              <div className="stack-md" style={{ gap: 10 }}>
                <div className="toolbar" style={{ justifyContent: 'space-between' }}>
                  <span className="mono-id">{selectedApp.candidate_id}</span>
                  {selectedApp.category && (
                    <StatusBadge variant="sage">{selectedApp.category}</StatusBadge>
                  )}
                </div>
                <div>
                  <span className="contract-label">Offre associée</span>
                  <strong>
                    {selectedApp.job_id}
                    {selectedApp.job_title ? ` — ${selectedApp.job_title}` : ''}
                  </strong>
                  {selectedApp.company_name && (
                    <div style={{ fontSize: 13, color: 'var(--text-secondary)' }}>
                      {selectedApp.company_name}
                    </div>
                  )}
                </div>
                <div>
                  <span className="contract-label">Étape actuelle</span>
                  <StatusBadge variant="coral">
                    {stageLabelMap[selectedApp.stage] || selectedApp.stage}
                  </StatusBadge>
                </div>
              </div>
            </div>

            <form onSubmit={handleStageUpdate} className="card">
              <div className="card-header">
                <h3>Changer d’étape</h3>
              </div>
              <div className="stack-md">
                <div className="field">
                  <label htmlFor="detail-stage">Nouvelle étape</label>
                  <select
                    id="detail-stage"
                    className="select"
                    value={nextStage}
                    onChange={(e) => setNextStage(e.target.value)}
                  >
                    {stages.map((s) => (
                      <option key={s.id} value={s.id}>
                        {s.label}
                      </option>
                    ))}
                  </select>
                </div>
                <button
                  type="submit"
                  className="btn btn-primary"
                  disabled={updatingStage || nextStage === selectedApp.stage}
                >
                  {updatingStage ? 'Enregistrement…' : 'Mettre à jour l’étape'}
                </button>
                {detailFeedback && (
                  <span style={{ fontSize: 13, color: 'var(--sage-700)', fontWeight: 600 }}>
                    {detailFeedback}
                  </span>
                )}
              </div>
            </form>

            <div className="card">
              <div className="card-header">
                <div className="toolbar" style={{ gap: 8 }}>
                  <Clock size={16} color="var(--sage-600)" />
                  <h3>Historique des changements</h3>
                </div>
              </div>

              {demoMode || selectedApp.isDemo ? (
                <p style={{ margin: 0, fontSize: 13, color: 'var(--text-muted)' }}>
                  L’historique détaillé est disponible sur les candidatures persistées en base PostgreSQL.
                </p>
              ) : historyLoading ? (
                <LoadingState message="Chargement de l’historique…" />
              ) : history.length === 0 ? (
                <p style={{ margin: 0, fontSize: 13, color: 'var(--text-muted)' }}>
                  Aucun changement enregistré.
                </p>
              ) : (
                <div className="stack-md" style={{ gap: 10 }}>
                  {history.map((h) => (
                    <div
                      key={h.history_id}
                      style={{
                        padding: '10px 12px',
                        borderRadius: 10,
                        background: 'var(--bg-canvas)',
                        border: '1px solid var(--border-subtle)',
                        fontSize: 13,
                      }}
                    >
                      <div className="toolbar" style={{ gap: 6, marginBottom: 4 }}>
                        {h.previous_stage ? (
                          <>
                            <StatusBadge variant="neutral">
                              {stageLabelMap[h.previous_stage] || h.previous_stage}
                            </StatusBadge>
                            <ArrowRight size={14} />
                          </>
                        ) : (
                          <span style={{ color: 'var(--text-muted)', fontSize: 12 }}>Création →</span>
                        )}
                        <StatusBadge variant="sage">
                          {stageLabelMap[h.new_stage] || h.new_stage}
                        </StatusBadge>
                      </div>
                      <span style={{ fontSize: 11.5, color: 'var(--text-muted)' }}>
                        {formatDate(h.changed_at)}
                      </span>
                    </div>
                  ))}
                </div>
              )}
            </div>
          </div>
        )}
      </SlideOver>
    </div>
  )
}

import { useCallback, useEffect, useMemo, useState } from 'react'
import { Link, useSearchParams } from 'react-router-dom'
import {
  BriefcaseBusiness,
  ChevronLeft,
  ChevronRight,
  Edit3,
  GitCompareArrows,
  Plus,
  Search,
  Trophy,
} from 'lucide-react'
import PageHeader from '../components/ui/PageHeader'
import SlideOver from '../components/ui/SlideOver'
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
  createJobOffer,
  fetchJobById,
  fetchJobs,
  updateJobOffer,
  updateJobStatus,
} from '../services/api'

const PAGE_SIZE = 20

const initialForm = {
  job_title: '',
  company_name: '',
  location: '',
  contract_type: 'CDI',
  job_description: '',
}

const statusLabels = {
  published: { label: 'Publiée', variant: 'success' },
  closed: { label: 'Fermée', variant: 'warning' },
  archived: { label: 'Archivée', variant: 'neutral' },
}

export default function Jobs() {
  const { demoMode, demoJobs, addDemoJob, updateDemoJob } = useDemoMode()
  const [searchParams, setSearchParams] = useSearchParams()
  const [jobs, setJobs] = useState([])
  const [total, setTotal] = useState(0)
  const [offset, setOffset] = useState(0)
  const [query, setQuery] = useState('')
  const [statusFilter, setStatusFilter] = useState('')
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')

  const [selectedJob, setSelectedJob] = useState(null)
  const [detailLoading, setDetailLoading] = useState(false)
  const [statusUpdating, setStatusUpdating] = useState(false)
  const [detailFeedback, setDetailFeedback] = useState('')

  const [formOpen, setFormOpen] = useState(() => searchParams.get('create') === '1')
  const [editingJobId, setEditingJobId] = useState(null)
  const [form, setForm] = useState(initialForm)
  const [formErrors, setFormErrors] = useState({})
  const [submitting, setSubmitting] = useState(false)
  const [apiNotice, setApiNotice] = useState(null)
  const [submitSuccess, setSubmitSuccess] = useState('')

  const reloadJobs = useCallback(async () => {
    setLoading(true)
    setError('')
    try {
      const res = await fetchJobs({
        limit: PAGE_SIZE,
        offset,
        status: statusFilter || undefined,
        search: query.trim() || undefined,
      })
      setJobs(res.data || [])
      setTotal(res.total ?? 0)
    } catch (err) {
      setError(err.message || 'Impossible de charger les offres.')
    } finally {
      setLoading(false)
    }
  }, [offset, query, statusFilter])

  useEffect(() => {
    let active = true
    fetchJobs({
      limit: PAGE_SIZE,
      offset,
      status: statusFilter || undefined,
      search: query.trim() || undefined,
    })
      .then((res) => {
        if (!active) return
        setJobs(res.data || [])
        setTotal(res.total ?? 0)
        setError('')
      })
      .catch((err) => {
        if (active) setError(err.message || 'Impossible de charger les offres.')
      })
      .finally(() => {
        if (active) setLoading(false)
      })
    return () => {
      active = false
    }
  }, [offset, query, statusFilter])

  const combinedJobs = useMemo(() => {
    if (!demoMode || offset > 0) return jobs
    return [...demoJobs, ...jobs]
  }, [demoMode, demoJobs, jobs, offset])

  async function openDetailDrawer(job) {
    setSelectedJob(job)
    setDetailFeedback('')
    if (job.isDemo) return

    setDetailLoading(true)
    try {
      const fullJob = await fetchJobById(job.job_id)
      setSelectedJob(fullJob)
    } catch (err) {
      setDetailFeedback(err.message || 'Impossible de charger le détail complet.')
    } finally {
      setDetailLoading(false)
    }
  }

  function openCreateDrawer() {
    setEditingJobId(null)
    setForm(initialForm)
    setFormErrors({})
    setApiNotice(null)
    setSubmitSuccess('')
    setFormOpen(true)
  }

  async function openEditDrawer(job) {
    setEditingJobId(job.job_id)
    setFormErrors({})
    setApiNotice(null)
    setSubmitSuccess('')
    setSelectedJob(null)

    let source = job
    if (!job.isDemo && !job.job_description) {
      try {
        source = await fetchJobById(job.job_id)
      } catch {
        // Fallback to summary fields if detail fetch fails
      }
    }

    setForm({
      job_title: source.job_title || '',
      company_name: source.company_name || '',
      location: source.location || '',
      contract_type: source.contract_type || 'CDI',
      job_description: source.job_description || '',
    })
    setFormOpen(true)
  }

  function closeFormDrawer() {
    setFormOpen(false)
    if (searchParams.get('create')) {
      searchParams.delete('create')
      setSearchParams(searchParams, { replace: true })
    }
  }

  function validateForm() {
    const errs = {}
    if (form.job_title.trim().length < 3) {
      errs.job_title = 'L’intitulé du poste doit contenir au moins 3 caractères.'
    }
    if (form.company_name.trim().length < 2) {
      errs.company_name = 'Le nom de l’entreprise est requis.'
    }
    if (form.job_description.trim().length < 20) {
      errs.job_description = 'Décrivez les missions et compétences attendues (min. 20 caractères).'
    }
    setFormErrors(errs)
    return Object.keys(errs).length === 0
  }

  async function handleSubmit(e) {
    e.preventDefault()
    setApiNotice(null)
    setSubmitSuccess('')
    if (!validateForm()) return

    setSubmitting(true)
    try {
      if (editingJobId) {
        if (editingJobId.startsWith('demo_job_')) {
          updateDemoJob(editingJobId, form)
          setSubmitSuccess(`Offre de démonstration ${editingJobId} mise à jour localement.`)
          return
        }
        const updated = await updateJobOffer(editingJobId, form)
        setSubmitSuccess(`L’offre ${updated.job_id} a été mise à jour dans PostgreSQL.`)
      } else {
        const created = await createJobOffer(form)
        setSubmitSuccess(`L’offre ${created.job_id} a été créée dans PostgreSQL.`)
        setOffset(0)
      }
      await reloadJobs()
    } catch (err) {
      if (err instanceof ApiNotReadyError && demoMode) {
        const created = addDemoJob(form)
        setSubmitSuccess(`[Mode Démo] Offre ${created.job_id} créée localement.`)
      } else if (err instanceof ApiNotReadyError) {
        setApiNotice(err)
      } else {
        setFormErrors({ submit: err.message })
      }
    } finally {
      setSubmitting(false)
    }
  }

  async function handleStatusChange(job, nextStatus) {
    if (job.isDemo) {
      updateDemoJob(job.job_id, { status: nextStatus })
      setSelectedJob((prev) => (prev && prev.job_id === job.job_id ? { ...prev, status: nextStatus } : prev))
      return
    }

    setStatusUpdating(true)
    setDetailFeedback('')
    try {
      const updated = await updateJobStatus(job.job_id, nextStatus)
      setSelectedJob(updated)
      setDetailFeedback(`Statut mis à jour : ${statusLabels[nextStatus]?.label || nextStatus}.`)
      await reloadJobs()
    } catch (err) {
      setDetailFeedback(err.message || 'Erreur lors du changement de statut.')
    } finally {
      setStatusUpdating(false)
    }
  }

  const currentPage = Math.floor(offset / PAGE_SIZE) + 1
  const totalPages = Math.max(1, Math.ceil(total / PAGE_SIZE))

  return (
    <div className="stack-lg">
      <PageHeader
        eyebrow="Module 1 · Gestion des offres"
        title="Offres d’emploi"
        description={`Consultez, créez et gérez les ${total.toLocaleString('fr-FR')} offres réelles en base PostgreSQL.`}
        actions={
          <button type="button" className="btn btn-primary" onClick={openCreateDrawer}>
            <Plus size={16} />
            Créer une offre
          </button>
        }
      />

      {demoMode && demoJobs.length > 0 && (
        <DemoModeBanner
          message={`${demoJobs.length} offre(s) de démonstration locale affichée(s) en tête de liste.`}
        />
      )}

      {error && <ErrorBanner message={error} onRetry={reloadJobs} />}

      <section className="card">
        <div className="toolbar" style={{ marginBottom: 16 }}>
          <div className="input-wrap">
            <Search size={16} className="input-icon" />
            <input
              type="search"
              className="input input-with-icon"
              placeholder="Rechercher dans toutes les offres par intitulé, entreprise ou ID…"
              value={query}
              onChange={(e) => {
                setQuery(e.target.value)
                setOffset(0)
              }}
              aria-label="Rechercher les offres"
            />
          </div>

          <select
            className="select"
            style={{ width: 'auto', minWidth: 180 }}
            value={statusFilter}
            onChange={(e) => {
              setStatusFilter(e.target.value)
              setOffset(0)
            }}
            aria-label="Filtrer par statut"
          >
            <option value="">Tous les statuts</option>
            <option value="published">Publiées</option>
            <option value="closed">Fermées</option>
            <option value="archived">Archivées</option>
          </select>

          <StatusBadge variant="sage">
            {total.toLocaleString('fr-FR')} offres PostgreSQL
          </StatusBadge>
        </div>

        {loading ? (
          <LoadingState message="Chargement des offres depuis PostgreSQL…" />
        ) : combinedJobs.length === 0 ? (
          <EmptyState
            icon={BriefcaseBusiness}
            title="Aucune offre correspondante"
            description="Modifiez votre recherche ou créez une nouvelle offre."
            action={
              (query || statusFilter) && (
                <button
                  type="button"
                  className="btn btn-secondary btn-sm"
                  onClick={() => {
                    setQuery('')
                    setStatusFilter('')
                    setOffset(0)
                  }}
                >
                  Réinitialiser les filtres
                </button>
              )
            }
          />
        ) : (
          <>
            <div className="table-wrapper">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>ID</th>
                    <th>Intitulé du poste</th>
                    <th>Entreprise</th>
                    <th>Statut</th>
                    <th>Actions rapides</th>
                  </tr>
                </thead>
                <tbody>
                  {combinedJobs.map((job) => {
                    const st = statusLabels[job.status] || statusLabels.published
                    return (
                      <tr
                        key={job.job_id}
                        className="clickable"
                        onClick={() => openDetailDrawer(job)}
                      >
                        <td>
                          <span className="mono-id">{job.job_id}</span>
                        </td>
                        <td>
                          <strong>{job.job_title}</strong>
                        </td>
                        <td>{job.company_name}</td>
                        <td>
                          <StatusBadge variant={st.variant}>
                            {job.isDemo ? `Démo · ${st.label}` : st.label}
                          </StatusBadge>
                        </td>
                        <td onClick={(e) => e.stopPropagation()}>
                          <div className="toolbar" style={{ gap: 8 }}>
                            <button
                              type="button"
                              className="btn btn-ghost btn-sm"
                              onClick={() => openDetailDrawer(job)}
                            >
                              Détails
                            </button>
                            <button
                              type="button"
                              className="btn btn-ghost btn-sm"
                              onClick={() => openEditDrawer(job)}
                            >
                              <Edit3 size={14} /> Modifier
                            </button>
                          </div>
                        </td>
                      </tr>
                    )
                  })}
                </tbody>
              </table>
            </div>

            <div className="pagination">
              <span>
                Page {currentPage} sur {totalPages} ({jobs.length} offres affichées)
              </span>
              <div className="toolbar" style={{ gap: 8 }}>
                <button
                  type="button"
                  className="btn btn-secondary btn-sm"
                  disabled={offset === 0}
                  onClick={() => setOffset(Math.max(0, offset - PAGE_SIZE))}
                >
                  <ChevronLeft size={15} /> Précédent
                </button>
                <button
                  type="button"
                  className="btn btn-secondary btn-sm"
                  disabled={offset + PAGE_SIZE >= total}
                  onClick={() => setOffset(offset + PAGE_SIZE)}
                >
                  Suivant <ChevronRight size={15} />
                </button>
              </div>
            </div>
          </>
        )}
      </section>

      {/* Détail d'une offre */}
      <SlideOver
        open={Boolean(selectedJob)}
        onClose={() => setSelectedJob(null)}
        title={selectedJob?.job_title || 'Détail de l’offre'}
        subtitle={selectedJob ? `${selectedJob.job_id} · ${selectedJob.company_name}` : ''}
      >
        {selectedJob && (
          <div className="stack-md">
            <div className="card" style={{ background: 'var(--bg-canvas)' }}>
              <div className="stack-md" style={{ gap: 10 }}>
                <div className="toolbar" style={{ justifyContent: 'space-between' }}>
                  <span className="mono-id">{selectedJob.job_id}</span>
                  <StatusBadge variant={(statusLabels[selectedJob.status] || statusLabels.published).variant}>
                    {(statusLabels[selectedJob.status] || statusLabels.published).label}
                  </StatusBadge>
                </div>
                <div>
                  <span className="contract-label">Entreprise</span>
                  <strong>{selectedJob.company_name}</strong>
                </div>
                {(selectedJob.location || selectedJob.contract_type) && (
                  <div>
                    <span className="contract-label">Contrat & Lieu</span>
                    <span>
                      {[selectedJob.contract_type, selectedJob.location].filter(Boolean).join(' · ')}
                    </span>
                  </div>
                )}
                <div>
                  <span className="contract-label">Description détaillée</span>
                  {detailLoading ? (
                    <LoadingState message="Chargement de la description…" />
                  ) : (
                    <p
                      style={{
                        margin: '4px 0 0',
                        fontSize: 13.5,
                        color: 'var(--text-secondary)',
                        whiteSpace: 'pre-line',
                      }}
                    >
                      {selectedJob.job_description || 'Aucune description disponible.'}
                    </p>
                  )}
                </div>
              </div>
            </div>

            {detailFeedback && (
              <div className="badge badge-sage" style={{ padding: '8px 12px', borderRadius: 8 }}>
                {detailFeedback}
              </div>
            )}

            <div className="toolbar" style={{ gap: 8 }}>
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                disabled={statusUpdating || selectedJob.status === 'published'}
                onClick={() => handleStatusChange(selectedJob, 'published')}
              >
                Publier
              </button>
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                disabled={statusUpdating || selectedJob.status === 'closed'}
                onClick={() => handleStatusChange(selectedJob, 'closed')}
              >
                Fermer
              </button>
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                disabled={statusUpdating || selectedJob.status === 'archived'}
                onClick={() => handleStatusChange(selectedJob, 'archived')}
              >
                Archiver
              </button>
            </div>

            <div className="stack-md" style={{ gap: 10 }}>
              <Link
                to={`/recommendations?job=${encodeURIComponent(selectedJob.job_id)}`}
                className="btn btn-primary"
              >
                <Trophy size={16} />
                Voir les candidats recommandés
              </Link>
              <Link
                to={`/matching?job=${encodeURIComponent(selectedJob.job_id)}`}
                className="btn btn-secondary"
              >
                <GitCompareArrows size={16} />
                Comparer avec un candidat
              </Link>
              <button
                type="button"
                className="btn btn-ghost"
                onClick={() => openEditDrawer(selectedJob)}
              >
                <Edit3 size={15} />
                Modifier cette offre
              </button>
            </div>
          </div>
        )}
      </SlideOver>

      {/* Formulaire de création / modification guidée */}
      <SlideOver
        open={formOpen}
        onClose={closeFormDrawer}
        title={editingJobId ? `Modifier l’offre ${editingJobId}` : 'Créer une nouvelle offre'}
        subtitle="Persistance PostgreSQL (talentflow_db)"
      >
        <form className="stack-md" onSubmit={handleSubmit} noValidate>
          <div className="field">
            <label htmlFor="job_title">Intitulé du poste *</label>
            <input
              id="job_title"
              className="input"
              placeholder="Ex. Développeur Backend Python / FastAPI"
              value={form.job_title}
              onChange={(e) => setForm({ ...form, job_title: e.target.value })}
            />
            {formErrors.job_title && <span className="field-error">{formErrors.job_title}</span>}
          </div>

          <div className="grid-2">
            <div className="field">
              <label htmlFor="company_name">Entreprise *</label>
              <input
                id="company_name"
                className="input"
                placeholder="Ex. TalentFlow"
                value={form.company_name}
                onChange={(e) => setForm({ ...form, company_name: e.target.value })}
              />
              {formErrors.company_name && (
                <span className="field-error">{formErrors.company_name}</span>
              )}
            </div>

            <div className="field">
              <label htmlFor="contract_type">Type de contrat</label>
              <select
                id="contract_type"
                className="select"
                value={form.contract_type}
                onChange={(e) => setForm({ ...form, contract_type: e.target.value })}
              >
                <option value="CDI">CDI</option>
                <option value="CDD">CDD</option>
                <option value="Freelance">Freelance</option>
                <option value="Stage">Stage / PFE</option>
              </select>
            </div>
          </div>

          <div className="field">
            <label htmlFor="location">Localisation</label>
            <input
              id="location"
              className="input"
              placeholder="Ex. Rabat / Hybride"
              value={form.location}
              onChange={(e) => setForm({ ...form, location: e.target.value })}
            />
          </div>

          <div className="field">
            <label htmlFor="job_description">Missions et compétences attendues *</label>
            <textarea
              id="job_description"
              className="textarea"
              rows={6}
              placeholder="Décrivez le contexte, les responsabilités, les compétences techniques et l’expérience souhaitée."
              value={form.job_description}
              onChange={(e) => setForm({ ...form, job_description: e.target.value })}
            />
            {formErrors.job_description && (
              <span className="field-error">{formErrors.job_description}</span>
            )}
          </div>

          {formErrors.submit && <ErrorBanner message={formErrors.submit} />}

          {submitSuccess && (
            <div
              className="badge badge-success"
              style={{ padding: '10px 14px', borderRadius: 10, whiteSpace: 'normal' }}
            >
              {submitSuccess}
            </div>
          )}

          {apiNotice && (
            <BackendContractNotice
              title="Enregistrement non disponible côté backend"
              description="Vérifiez que le serveur FastAPI est démarré et expose la route ci-dessous."
              endpoint={apiNotice.endpoint}
              method={apiNotice.method}
              expectedPayload={apiNotice.expectedPayload}
              expectedResponse={apiNotice.expectedResponse}
            />
          )}

          <div className="toolbar" style={{ justifyContent: 'flex-end', marginTop: 8 }}>
            <button type="button" className="btn btn-secondary" onClick={closeFormDrawer}>
              Fermer
            </button>
            <button type="submit" className="btn btn-primary" disabled={submitting}>
              {submitting
                ? 'Envoi…'
                : editingJobId
                  ? 'Enregistrer les modifications'
                  : 'Publier l’offre'}
            </button>
          </div>
        </form>
      </SlideOver>
    </div>
  )
}

import { useCallback, useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import {
  ArrowRight,
  BriefcaseBusiness,
  Plus,
  Search,
  Sparkles,
  Users,
} from 'lucide-react'
import StatCard from '../components/ui/StatCard'
import StatusBadge from '../components/ui/StatusBadge'
import { ErrorBanner, LoadingState } from '../components/ui/DataState'
import { fetchCandidates, fetchJobs } from '../services/api'

const workflowSteps = [
  { num: '01', title: 'Créer une offre', desc: 'Définir le poste et les besoins', path: '/jobs?create=1' },
  { num: '02', title: 'Trouver des talents', desc: 'Vivier & recherche naturelle', path: '/search' },
  { num: '03', title: 'Comparer (Matching)', desc: 'Évaluer candidat vs offre', path: '/matching' },
  { num: '04', title: 'Présélectionner', desc: 'Top profils recommandés', path: '/recommendations' },
  { num: '05', title: 'Préparer l’entretien', desc: 'Questions & grille IA', path: '/interviews' },
  { num: '06', title: 'Suivre le processus', desc: 'Avancement par étape', path: '/tracking' },
]

export default function Dashboard() {
  const [candidates, setCandidates] = useState([])
  const [jobs, setJobs] = useState([])
  const [candidateTotal, setCandidateTotal] = useState(0)
  const [jobTotal, setJobTotal] = useState(0)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')

  const loadData = useCallback(async () => {
    setLoading(true)
    setError('')
    try {
      const [candRes, jobsRes] = await Promise.all([
        fetchCandidates({ limit: 6, offset: 0 }),
        fetchJobs({ limit: 6, offset: 0 }),
      ])
      setCandidates(candRes.data || [])
      setJobs(jobsRes.data || [])
      setCandidateTotal(candRes.total ?? 0)
      setJobTotal(jobsRes.total ?? 0)
    } catch (err) {
      setError(err.message || 'Impossible de joindre le backend FastAPI.')
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => {
    let active = true
    Promise.all([
      fetchCandidates({ limit: 6, offset: 0 }),
      fetchJobs({ limit: 6, offset: 0 }),
    ])
      .then(([candRes, jobsRes]) => {
        if (!active) return
        setCandidates(candRes.data || [])
        setJobs(jobsRes.data || [])
        setCandidateTotal(candRes.total ?? 0)
        setJobTotal(jobsRes.total ?? 0)
        setError('')
      })
      .catch((err) => {
        if (active) setError(err.message || 'Impossible de joindre le backend FastAPI.')
      })
      .finally(() => {
        if (active) setLoading(false)
      })
    return () => {
      active = false
    }
  }, [])

  return (
    <div className="stack-lg">
      {/* Hero contextuel RH */}
      <section className="hero-banner">
        <div>
          <span className="badge badge-coral">Espace Recruteur · TalentFlow AI</span>
          <h2>Pilotez vos recrutements avec clarté et précision</h2>
          <p>
            Accédez directement à votre vivier de talents, consultez vos offres ouvertes et
            orchestrer chaque étape du recrutement depuis une interface unifiée.
          </p>
        </div>

        <div className="hero-actions">
          <Link to="/jobs?create=1" className="btn btn-accent">
            <Plus size={16} />
            Créer une offre
          </Link>
          <Link to="/search" className="btn btn-secondary">
            <Search size={16} />
            Recherche intelligente
          </Link>
        </div>
      </section>

      {/* Parcours RH guidé */}
      <section aria-label="Parcours de recrutement">
        <div className="workflow-strip">
          {workflowSteps.map((step) => (
            <Link key={step.num} to={step.path} className="workflow-step">
              <span className="workflow-step-num">Étape {step.num}</span>
              <span className="workflow-step-title">{step.title}</span>
              <span className="workflow-step-desc">{step.desc}</span>
            </Link>
          ))}
        </div>
      </section>

      {error && (
        <ErrorBanner
          title="Erreur de chargement des données"
          message={error}
          onRetry={loadData}
        />
      )}

      {/* KPIs réels issus des API FastAPI */}
      <section className="grid-2" aria-label="Indicateurs clés">
        <StatCard
          icon={Users}
          label="Candidats disponibles en base"
          value={loading ? '…' : candidateTotal.toLocaleString('fr-FR')}
          hint="Source réelle : GET /api/candidates (profils nettoyés et anonymisés)"
          tone="sage"
        />
        <StatCard
          icon={BriefcaseBusiness}
          label="Offres d'emploi enregistrées"
          value={loading ? '…' : jobTotal.toLocaleString('fr-FR')}
          hint="Source réelle : GET /api/jobs (base PostgreSQL talentflow_db)"
          tone="coral"
        />
      </section>

      {loading ? (
        <LoadingState message="Synchronisation avec PostgreSQL via FastAPI…" />
      ) : (
        <div className="grid-2">
          {/* Offres récentes */}
          <section className="card">
            <div className="card-header">
              <h3>Offres disponibles</h3>
              <Link to="/jobs" className="btn btn-ghost btn-sm">
                Tout voir <ArrowRight size={14} />
              </Link>
            </div>
            <div className="table-wrapper">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>ID</th>
                    <th>Poste</th>
                    <th>Entreprise</th>
                  </tr>
                </thead>
                <tbody>
                  {jobs.length === 0 ? (
                    <tr>
                      <td colSpan={3}>Aucune offre retournée par l’API.</td>
                    </tr>
                  ) : (
                    jobs.map((job) => (
                      <tr key={job.job_id}>
                        <td>
                          <span className="mono-id">{job.job_id}</span>
                        </td>
                        <td>
                          <strong>{job.job_title}</strong>
                        </td>
                        <td>{job.company_name}</td>
                      </tr>
                    ))
                  )}
                </tbody>
              </table>
            </div>
          </section>

          {/* Candidats récents */}
          <section className="card">
            <div className="card-header">
              <h3>Aperçu du vivier candidats</h3>
              <Link to="/candidates" className="btn btn-ghost btn-sm">
                Tout voir <ArrowRight size={14} />
              </Link>
            </div>
            <div className="table-wrapper">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Identifiant</th>
                    <th>Catégorie</th>
                    <th>Provenance</th>
                  </tr>
                </thead>
                <tbody>
                  {candidates.length === 0 ? (
                    <tr>
                      <td colSpan={3}>Aucun candidat retourné par l’API.</td>
                    </tr>
                  ) : (
                    candidates.map((c) => (
                      <tr key={c.candidate_id}>
                        <td>
                          <span className="mono-id">{c.candidate_id}</span>
                        </td>
                        <td>
                          <StatusBadge variant="sage">{c.category}</StatusBadge>
                        </td>
                        <td>{c.source_dataset}</td>
                      </tr>
                    ))
                  )}
                </tbody>
              </table>
            </div>
          </section>
        </div>
      )}

      {/* Actions rapides IA */}
      <section className="card">
        <div className="card-header">
          <h3>Accès rapide aux outils d’aide à la décision</h3>
          <StatusBadge variant="neutral">
            <Sparkles size={12} /> Prêt pour intégration IA
          </StatusBadge>
        </div>
        <div className="grid-3">
          <Link to="/matching" className="workflow-step">
            <span className="workflow-step-title">Comparer un candidat à une offre</span>
            <span className="workflow-step-desc">
              Analyser les compétences correspondantes et manquantes.
            </span>
          </Link>
          <Link to="/interviews" className="workflow-step">
            <span className="workflow-step-title">Préparer une trame d’entretien</span>
            <span className="workflow-step-desc">
              Générer des questions ciblées et critères d’évaluation.
            </span>
          </Link>
          <Link to="/assistant" className="workflow-step">
            <span className="workflow-step-title">Interroger l’Assistant IA</span>
            <span className="workflow-step-desc">
              Poser une question RH en langage naturel.
            </span>
          </Link>
        </div>
      </section>
    </div>
  )
}

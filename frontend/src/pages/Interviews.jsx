import { useCallback, useEffect, useMemo, useState } from 'react'
import { useSearchParams } from 'react-router-dom'
import { CalendarDays, ClipboardList, History, RefreshCw, Sparkles } from 'lucide-react'
import PageHeader from '../components/ui/PageHeader'
import StatusBadge from '../components/ui/StatusBadge'
import {
  DemoModeBanner,
  EmptyState,
  ErrorBanner,
  LoadingState,
} from '../components/ui/DataState'
import { useDemoMode } from '../contexts/DemoModeContext'
import { getDemoInterviewGuide } from '../data/demoData'
import {
  checkInterviewsLLMHealth,
  fetchCandidates,
  fetchInterviewById,
  fetchInterviewsHistory,
  fetchJobs,
  generateInterviewGuide,
} from '../services/api'

const interviewTypes = [
  { value: 'hr', label: 'RH' },
  { value: 'technical', label: 'Technique' },
  { value: 'mixed', label: 'Mixte' },
]

const typeLabelMap = {
  hr: 'RH',
  technical: 'Technique',
  mixed: 'Mixte',
}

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

export default function Interviews() {
  const { demoMode, demoJobs } = useDemoMode()
  const [searchParams] = useSearchParams()
  const [jobs, setJobs] = useState([])
  const [candidates, setCandidates] = useState([])
  const [selectedJob, setSelectedJob] = useState(searchParams.get('job') || '')
  const [selectedCandidate, setSelectedCandidate] = useState(searchParams.get('candidate') || '')
  const [interviewType, setInterviewType] = useState('technical')
  const [language, setLanguage] = useState('fr')
  const [questionCount, setQuestionCount] = useState(5)
  const [notes, setNotes] = useState('')

  const [llmHealth, setLlmHealth] = useState(null)
  const [loadingLists, setLoadingLists] = useState(true)
  const [generating, setGenerating] = useState(false)
  const [guide, setGuide] = useState(null)
  const [history, setHistory] = useState([])
  const [historyLoading, setHistoryLoading] = useState(false)
  const [error, setError] = useState('')

  const loadHistory = useCallback(async () => {
    if (demoMode) return
    setHistoryLoading(true)
    try {
      const res = await fetchInterviewsHistory({ limit: 20, offset: 0 })
      setHistory(res.interviews || [])
    } catch {
      // Non-blocking if history fetch fails
    } finally {
      setHistoryLoading(false)
    }
  }, [demoMode])

  useEffect(() => {
    let active = true
    Promise.all([
      fetchJobs({ limit: 50, offset: 0 }),
      fetchCandidates({ limit: 50, offset: 0 }),
      checkInterviewsLLMHealth().catch(() => null),
      demoMode ? Promise.resolve({ interviews: [] }) : fetchInterviewsHistory({ limit: 20, offset: 0 }).catch(() => ({ interviews: [] })),
    ])
      .then(([jRes, cRes, healthRes, histRes]) => {
        if (!active) return
        const jData = jRes.data || []
        const cData = cRes.data || []
        setJobs(jData)
        setCandidates(cData)
        setLlmHealth(healthRes)
        setHistory(histRes.interviews || [])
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
  }, [demoMode])

  const selectableJobs = useMemo(
    () => (demoMode ? [...demoJobs, ...jobs] : jobs),
    [demoMode, demoJobs, jobs]
  )

  async function runGeneration() {
    if (!selectedJob || !selectedCandidate) return
    setGenerating(true)
    setError('')

    if (demoMode) {
      setGuide(
        getDemoInterviewGuide({
          jobId: selectedJob,
          candidateId: selectedCandidate,
          interviewType,
        })
      )
      setGenerating(false)
      return
    }

    try {
      const res = await generateInterviewGuide({
        jobId: selectedJob,
        candidateId: selectedCandidate,
        interviewType,
        language,
        questionCount,
      })
      setGuide(res)
      await loadHistory()
    } catch (err) {
      setError(err.message || 'Impossible de générer l’entretien avec le LLM.')
    } finally {
      setGenerating(false)
    }
  }

  async function handleSelectHistoryItem(item) {
    setError('')
    try {
      const full = await fetchInterviewById(item.interview_id)
      setGuide(full)
    } catch (err) {
      setError(err.message || 'Impossible de charger cet entretien.')
    }
  }

  return (
    <div className="stack-lg">
      <PageHeader
        eyebrow="Module 6 · Préparation d'entretiens LLM"
        title="Entretiens IA & Trame d’évaluation"
        description="Générez des questions personnalisées à partir de l’offre et du CV réel via Ollama, puis enregistrez vos trames dans PostgreSQL."
        actions={
          llmHealth && (
            <StatusBadge variant={llmHealth.status === 'available' ? 'success' : 'warning'}>
              {llmHealth.status === 'available'
                ? `LLM prêt : ${llmHealth.model_name}`
                : `LLM indisponible (${llmHealth.model_name})`}
            </StatusBadge>
          )
        }
      />

      {llmHealth && llmHealth.status === 'unavailable' && !demoMode && (
        <ErrorBanner title="Service LLM indisponible" message={llmHealth.detail} />
      )}

      {error && <ErrorBanner title="Erreur de génération" message={error} />}

      <section className="card">
        {loadingLists ? (
          <LoadingState message="Chargement des offres, candidats et état LLM…" />
        ) : (
          <form
            onSubmit={(e) => {
              e.preventDefault()
              runGeneration()
            }}
            className="stack-md"
          >
            <div className="grid-2">
              <div className="field">
                <label htmlFor="int-job">Offre d’emploi</label>
                <select
                  id="int-job"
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
                <label htmlFor="int-cand">Candidat</label>
                <select
                  id="int-cand"
                  className="select"
                  value={selectedCandidate}
                  onChange={(e) => setSelectedCandidate(e.target.value)}
                >
                  {candidates.map((c) => (
                    <option key={c.candidate_id} value={c.candidate_id}>
                      {c.candidate_id} — {c.category}
                    </option>
                  ))}
                </select>
              </div>
            </div>

            <div className="grid-4" style={{ alignItems: 'end' }}>
              <div className="field">
                <label htmlFor="int-type">Type d’entretien</label>
                <select
                  id="int-type"
                  className="select"
                  value={interviewType}
                  onChange={(e) => setInterviewType(e.target.value)}
                >
                  {interviewTypes.map((t) => (
                    <option key={t.value} value={t.value}>
                      {t.label}
                    </option>
                  ))}
                </select>
              </div>

              <div className="field">
                <label htmlFor="int-lang">Langue</label>
                <select
                  id="int-lang"
                  className="select"
                  value={language}
                  onChange={(e) => setLanguage(e.target.value)}
                >
                  <option value="fr">Français</option>
                  <option value="en">English</option>
                </select>
              </div>

              <div className="field">
                <label htmlFor="int-count">Nombre de questions</label>
                <select
                  id="int-count"
                  className="select"
                  value={questionCount}
                  onChange={(e) => setQuestionCount(Number(e.target.value))}
                >
                  <option value={5}>5 questions</option>
                  <option value={10}>10 questions</option>
                  <option value={15}>15 questions</option>
                </select>
              </div>

              <button
                type="submit"
                className="btn btn-primary"
                disabled={generating || !selectedJob || !selectedCandidate}
              >
                <Sparkles size={16} />
                {generating ? 'Génération LLM en cours…' : 'Générer avec IA'}
              </button>
            </div>
          </form>
        )}
      </section>

      {generating && (
        <LoadingState message="Interrogation du modèle LLM local et structuration des questions…" />
      )}

      {guide?.categories && !generating && (
        <section className="stack-md">
          {guide.isDemo && (
            <DemoModeBanner message="Trame générée en mode démonstration. Désactivez le Mode Démo pour interroger le LLM Ollama réel." />
          )}

          <div className="card" style={{ background: 'var(--bg-subtle)' }}>
            <div className="toolbar" style={{ justifyContent: 'space-between' }}>
              <div className="toolbar" style={{ gap: 8 }}>
                {guide.interview_id && <span className="mono-id">{guide.interview_id}</span>}
                <StatusBadge variant="sage">
                  {guide.job_id} ↔ {guide.candidate_id}
                </StatusBadge>
                {guide.model_name && (
                  <StatusBadge variant="neutral">Modèle : {guide.model_name}</StatusBadge>
                )}
              </div>

              <button
                type="button"
                className="btn btn-secondary btn-sm"
                onClick={runGeneration}
                disabled={generating}
              >
                <RefreshCw size={14} />
                Régénérer
              </button>
            </div>
          </div>

          {guide.categories.map((cat) => (
            <div key={cat.name} className="card">
              <div className="card-header">
                <h3>{cat.name}</h3>
                <StatusBadge variant={guide.isDemo ? 'coral' : 'sage'}>
                  {(cat.questions || []).length} question(s)
                </StatusBadge>
              </div>
              <div className="stack-md">
                {(cat.questions || []).map((q, idx) => (
                  <div
                    key={idx}
                    style={{
                      padding: '12px 14px',
                      borderRadius: 10,
                      background: 'var(--bg-canvas)',
                      border: '1px solid var(--border-subtle)',
                    }}
                  >
                    <strong style={{ display: 'block', marginBottom: 4 }}>
                      {idx + 1}. {q.question}
                    </strong>
                    {q.evaluation_criteria && (
                      <span style={{ fontSize: 13, color: 'var(--text-secondary)' }}>
                        Critère d’évaluation : {q.evaluation_criteria}
                      </span>
                    )}
                  </div>
                ))}
              </div>
            </div>
          ))}
        </section>
      )}

      {/* Historique des entretiens enregistrés dans PostgreSQL */}
      {!demoMode && (
        <section className="card">
          <div className="card-header">
            <div className="toolbar" style={{ gap: 8 }}>
              <History size={18} color="var(--sage-600)" />
              <h3>Historique des entretiens enregistrés</h3>
            </div>
            <StatusBadge variant="sage">{history.length} enregistré(s)</StatusBadge>
          </div>

          {historyLoading ? (
            <LoadingState message="Chargement de l’historique…" />
          ) : history.length === 0 ? (
            <EmptyState
              icon={History}
              title="Aucun entretien enregistré"
              description="Générez un entretien ci-dessus pour le retrouver ici même après actualisation."
            />
          ) : (
            <div className="table-wrapper">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>ID</th>
                    <th>Offre</th>
                    <th>Candidat</th>
                    <th>Type</th>
                    <th>Questions</th>
                    <th>Modèle</th>
                    <th>Date</th>
                  </tr>
                </thead>
                <tbody>
                  {history.map((item) => (
                    <tr
                      key={item.interview_id}
                      className="clickable"
                      onClick={() => handleSelectHistoryItem(item)}
                    >
                      <td>
                        <span className="mono-id">{item.interview_id}</span>
                      </td>
                      <td>
                        <strong>{item.job_id}</strong>
                        {item.job_title ? ` · ${item.job_title}` : ''}
                      </td>
                      <td>
                        <span className="mono-id">{item.candidate_id}</span>
                      </td>
                      <td>
                        <StatusBadge variant="sage">
                          {typeLabelMap[item.interview_type] || item.interview_type} ({item.language.toUpperCase()})
                        </StatusBadge>
                      </td>
                      <td>{item.question_count}</td>
                      <td>{item.model_name}</td>
                      <td>{formatDate(item.created_at)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </section>
      )}

      {/* Espace de préparation manuel du recruteur */}
      <section className="card">
        <div className="card-header">
          <div className="toolbar" style={{ gap: 8 }}>
            <ClipboardList size={18} color="var(--sage-600)" />
            <h3>Notes de préparation du recruteur</h3>
          </div>
          <StatusBadge variant="neutral">
            <CalendarDays size={12} /> Session locale
          </StatusBadge>
        </div>
        <div className="field">
          <label htmlFor="prep-notes">Points à vérifier pendant l’échange</label>
          <textarea
            id="prep-notes"
            className="textarea"
            rows={4}
            placeholder="Notez ici vos questions complémentaires, points de vigilance ou remarques pour l’entretien…"
            value={notes}
            onChange={(e) => setNotes(e.target.value)}
          />
        </div>
      </section>
    </div>
  )
}

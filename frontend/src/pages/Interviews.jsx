import { useEffect, useMemo, useState } from 'react'
import { useSearchParams } from 'react-router-dom'
import { CalendarDays, ClipboardList, Sparkles } from 'lucide-react'
import PageHeader from '../components/ui/PageHeader'
import StatusBadge from '../components/ui/StatusBadge'
import {
  BackendContractNotice,
  DemoModeBanner,
  ErrorBanner,
  LoadingState,
} from '../components/ui/DataState'
import { useDemoMode } from '../contexts/DemoModeContext'
import { getDemoInterviewGuide } from '../data/demoData'
import {
  ApiNotReadyError,
  fetchCandidates,
  fetchJobs,
  generateInterviewGuide,
} from '../services/api'

const interviewTypes = [
  { value: 'technique', label: 'Entretien Technique' },
  { value: 'rh', label: 'Entretien RH & Motivation' },
  { value: 'mixte', label: 'Entretien Mixte (RH + Technique)' },
  { value: 'manager', label: 'Entretien Manager / Direction' },
]

export default function Interviews() {
  const { demoMode, demoJobs } = useDemoMode()
  const [searchParams] = useSearchParams()
  const [jobs, setJobs] = useState([])
  const [candidates, setCandidates] = useState([])
  const [selectedJob, setSelectedJob] = useState(searchParams.get('job') || '')
  const [selectedCandidate, setSelectedCandidate] = useState(searchParams.get('candidate') || '')
  const [interviewType, setInterviewType] = useState('technique')
  const [notes, setNotes] = useState('')

  const [loadingLists, setLoadingLists] = useState(true)
  const [generating, setGenerating] = useState(false)
  const [guide, setGuide] = useState(null)
  const [apiNotice, setApiNotice] = useState(null)
  const [error, setError] = useState('')

  useEffect(() => {
    let active = true
    Promise.all([
      fetchJobs({ limit: 50, offset: 0 }),
      fetchCandidates({ limit: 50, offset: 0 }),
    ])
      .then(([jRes, cRes]) => {
        if (!active) return
        const jData = jRes.data || []
        const cData = cRes.data || []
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

  async function handleGenerate(e) {
    e.preventDefault()
    if (!selectedJob || !selectedCandidate) return
    setGenerating(true)
    setError('')
    setApiNotice(null)
    setGuide(null)
    try {
      const res = await generateInterviewGuide({
        jobId: selectedJob,
        candidateId: selectedCandidate,
        interviewType,
      })
      setGuide(res)
    } catch (err) {
      if (err instanceof ApiNotReadyError) {
        if (demoMode) {
          setGuide(
            getDemoInterviewGuide({
              jobId: selectedJob,
              candidateId: selectedCandidate,
              interviewType,
            })
          )
        } else {
          setApiNotice(err)
        }
      } else {
        setError(err.message)
      }
    } finally {
      setGenerating(false)
    }
  }

  return (
    <div className="stack-lg">
      <PageHeader
        eyebrow="Module 6 · Préparation d'entretiens"
        title="Entretiens IA & Trame d’évaluation"
        description="Générez des questions ciblées par catégorie et consultez les critères d’évaluation pour structurer chaque entretien."
      />

      {error && <ErrorBanner message={error} />}

      <section className="card">
        {loadingLists ? (
          <LoadingState message="Chargement des offres et candidats…" />
        ) : (
          <form onSubmit={handleGenerate} className="grid-4" style={{ alignItems: 'end' }}>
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
                    {j.job_id} — {j.job_title}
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

            <button
              type="submit"
              className="btn btn-primary"
              disabled={generating || !selectedJob || !selectedCandidate}
            >
              <Sparkles size={16} />
              {generating ? 'Génération…' : 'Générer la trame'}
            </button>
          </form>
        )}
      </section>

      {apiNotice && (
        <BackendContractNotice
          title="Générateur d’entretiens IA en attente de connexion"
          description="Activez le Mode Démo (en haut à droite) pour tester une trame simulée, ou connectez POST /api/interviews/generate."
          endpoint={apiNotice.endpoint}
          method={apiNotice.method}
          expectedPayload={apiNotice.expectedPayload}
          expectedResponse={apiNotice.expectedResponse}
        />
      )}

      {guide?.categories && (
        <section className="stack-md">
          {guide.isDemo && (
            <DemoModeBanner message="Trame d’entretien générée en mode démonstration (modèle LLM non encore connecté)." />
          )}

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

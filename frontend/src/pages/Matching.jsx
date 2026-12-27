import { useEffect, useMemo, useState } from 'react'
import { useSearchParams } from 'react-router-dom'
import { CheckCircle2, GitCompareArrows, XCircle } from 'lucide-react'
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
      fetchJobs({ limit: 50, offset: 0 }),
      fetchCandidates({ limit: 50, offset: 0 }),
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
          const candObj = candidates.find((c) => c.candidate_id === selectedCandidate)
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

  return (
    <div className="stack-lg">
      <PageHeader
        eyebrow="Module 4 · Matching candidat–offre"
        title="Comparaison IA candidat–offre"
        description="Sélectionnez une offre réelle et un candidat réel pour comparer les compétences correspondantes, les manques et le score d’adéquation."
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
                {candidates.map((c) => (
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

      {apiNotice && (
        <BackendContractNotice
          title="Moteur de Matching IA en attente de connexion"
          description="Activez le Mode Démo (en haut à droite) pour visualiser un exemple de comparaison, ou connectez POST /api/matching."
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
                  Score de compatibilité {matchResult.isDemo ? '(Simulé)' : 'IA'}
                </span>
                <h3 style={{ fontSize: 28, color: 'var(--sage-700)', marginTop: 4 }}>
                  {typeof matchResult.score === 'number'
                    ? `${Math.round(matchResult.score * 100)} %`
                    : 'Score fourni par l’API'}
                </h3>
              </div>
              <StatusBadge variant={matchResult.isDemo ? 'coral' : 'sage'}>
                {matchResult.job_id} ↔ {matchResult.candidate_id}
              </StatusBadge>
            </div>
            {matchResult.explanation && (
              <p style={{ margin: 0, color: 'var(--text-secondary)' }}>{matchResult.explanation}</p>
            )}
          </div>

          <div className="grid-2">
            <div className="card">
              <div className="card-header">
                <h3>Compétences correspondantes</h3>
                <CheckCircle2 size={18} color="#2d6a4f" />
              </div>
              <div className="toolbar" style={{ gap: 8 }}>
                {(matchResult.matched_skills || []).length === 0 ? (
                  <span style={{ color: 'var(--text-muted)', fontSize: 13 }}>Aucune détectée</span>
                ) : (
                  matchResult.matched_skills.map((s) => (
                    <StatusBadge key={s} variant="success">
                      {s}
                    </StatusBadge>
                  ))
                )}
              </div>
            </div>

            <div className="card">
              <div className="card-header">
                <h3>Compétences manquantes</h3>
                <XCircle size={18} color="#c5563d" />
              </div>
              <div className="toolbar" style={{ gap: 8 }}>
                {(matchResult.missing_skills || []).length === 0 ? (
                  <span style={{ color: 'var(--text-muted)', fontSize: 13 }}>Aucun manque identifié</span>
                ) : (
                  matchResult.missing_skills.map((s) => (
                    <StatusBadge key={s} variant="coral">
                      {s}
                    </StatusBadge>
                  ))
                )}
              </div>
            </div>
          </div>
        </section>
      )}
    </div>
  )
}

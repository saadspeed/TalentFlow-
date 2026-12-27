import { useState } from 'react'
import { Link } from 'react-router-dom'
import { Search as SearchIcon, Sparkles, Users } from 'lucide-react'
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
import { getDemoSearchResults } from '../data/demoData'
import { ApiNotReadyError, searchCandidatesSemantic } from '../services/api'

const sampleQueries = [
  'Développeur Python avec SQL et expérience backend',
  'Data Scientist maîtrisant NLP, scikit-learn et Docker',
  'Responsable RH avec expérience en entretiens structurés',
]

export default function Search() {
  const { demoMode } = useDemoMode()
  const [query, setQuery] = useState('')
  const [category, setCategory] = useState('')
  const [results, setResults] = useState(null)
  const [isDemoResult, setIsDemoResult] = useState(false)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [apiNotice, setApiNotice] = useState(null)

  async function handleSearch(e) {
    e.preventDefault()
    if (!query.trim()) return
    setLoading(true)
    setError('')
    setApiNotice(null)
    setIsDemoResult(false)
    try {
      const res = await searchCandidatesSemantic({ query: query.trim(), category: category.trim() })
      setResults(res.results || [])
    } catch (err) {
      if (err instanceof ApiNotReadyError) {
        if (demoMode) {
          setResults(getDemoSearchResults({ query: query.trim(), category: category.trim() }))
          setIsDemoResult(true)
        } else {
          setApiNotice(err)
          setResults(null)
        }
      } else {
        setError(err.message)
      }
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="stack-lg">
      <PageHeader
        eyebrow="Module 2 · Recherche intelligente"
        title="Recherche sémantique des candidatures"
        description="Décrivez le profil recherché en langage naturel. Le moteur NLP identifiera les candidats les plus pertinents et expliquera pourquoi."
      />

      <section className="card">
        <form onSubmit={handleSearch} className="stack-md">
          <div className="toolbar">
            <div className="input-wrap">
              <SearchIcon size={17} className="input-icon" />
              <input
                type="search"
                className="input input-with-icon"
                placeholder="Ex. Je cherche un développeur Python avec SQL et une expérience backend…"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                aria-label="Requête de recherche intelligente"
              />
            </div>

            <input
              type="text"
              className="input"
              style={{ width: 230 }}
              placeholder="Catégorie (optionnel)"
              value={category}
              onChange={(e) => setCategory(e.target.value)}
              aria-label="Filtre de catégorie"
            />

            <button type="submit" className="btn btn-primary" disabled={loading || !query.trim()}>
              <Sparkles size={16} />
              {loading ? 'Recherche…' : 'Rechercher'}
            </button>
          </div>

          <div className="toolbar" style={{ gap: 8 }}>
            <span style={{ fontSize: 12, color: 'var(--text-muted)', fontWeight: 600 }}>
              Exemples :
            </span>
            {sampleQueries.map((sq) => (
              <button
                key={sq}
                type="button"
                className="btn btn-ghost btn-sm"
                onClick={() => setQuery(sq)}
              >
                « {sq} »
              </button>
            ))}
          </div>
        </form>
      </section>

      {error && <ErrorBanner message={error} />}

      {isDemoResult && (
        <DemoModeBanner message="Résultats de recherche sémantique simulés pour illustrer le classement et les explications IA." />
      )}

      {apiNotice && (
        <BackendContractNotice
          title="Moteur de recherche sémantique en attente de connexion"
          description="Activez le Mode Démo (en haut à droite) pour tester l’interface avec des résultats simulés, ou connectez POST /api/search."
          endpoint={apiNotice.endpoint}
          method={apiNotice.method}
          expectedPayload={apiNotice.expectedPayload}
          expectedResponse={apiNotice.expectedResponse}
        />
      )}

      {loading && <LoadingState message="Analyse sémantique de votre requête…" />}

      {!loading && results !== null && results.length === 0 && (
        <EmptyState
          icon={Users}
          title="Aucun profil correspondant"
          description="Essayez d’élargir votre description ou de retirer le filtre de catégorie."
        />
      )}

      {!loading && results && results.length > 0 && (
        <section className="stack-md">
          {results.map((item) => (
            <article key={item.candidate_id} className="card">
              <div className="card-header">
                <div className="toolbar" style={{ gap: 10 }}>
                  <span className="mono-id">{item.candidate_id}</span>
                  {item.category && <StatusBadge variant="sage">{item.category}</StatusBadge>}
                  {isDemoResult && <StatusBadge variant="coral">Démo</StatusBadge>}
                </div>
                {typeof item.relevance_score === 'number' && (
                  <StatusBadge variant="coral">
                    Pertinence : {Math.round(item.relevance_score * 100)} %
                  </StatusBadge>
                )}
              </div>
              {item.explanation && (
                <p style={{ margin: '0 0 12px', fontSize: 13.5, color: 'var(--text-secondary)' }}>
                  {item.explanation}
                </p>
              )}
              <div className="toolbar" style={{ justifyContent: 'space-between' }}>
                <div className="toolbar" style={{ gap: 6 }}>
                  {(item.matched_skills || []).map((sk) => (
                    <StatusBadge key={sk} variant="neutral">
                      {sk}
                    </StatusBadge>
                  ))}
                </div>
                <Link
                  to={`/matching?candidate=${encodeURIComponent(item.candidate_id)}`}
                  className="btn btn-secondary btn-sm"
                >
                  Comparer à une offre
                </Link>
              </div>
            </article>
          ))}
        </section>
      )}
    </div>
  )
}

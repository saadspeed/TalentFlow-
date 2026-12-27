import { useCallback, useEffect, useMemo, useState } from 'react'
import { Link } from 'react-router-dom'
import {
  CalendarDays,
  ChevronLeft,
  ChevronRight,
  FileSearch,
  GitCompareArrows,
  Search,
  Sparkles,
  Users,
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
import { getDemoCandidateAnalysis } from '../data/demoData'
import { fetchCandidates } from '../services/api'

const PAGE_SIZE = 20

export default function Candidates() {
  const { demoMode } = useDemoMode()
  const [candidates, setCandidates] = useState([])
  const [total, setTotal] = useState(0)
  const [offset, setOffset] = useState(0)
  const [query, setQuery] = useState('')
  const [categoryFilter, setCategoryFilter] = useState('ALL')
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [selected, setSelected] = useState(null)

  const reloadCandidates = useCallback(async () => {
    setLoading(true)
    setError('')
    try {
      const res = await fetchCandidates({ limit: PAGE_SIZE, offset })
      setCandidates(res.data || [])
      setTotal(res.total ?? 0)
    } catch (err) {
      setError(err.message || 'Impossible de charger les candidats.')
    } finally {
      setLoading(false)
    }
  }, [offset])

  useEffect(() => {
    let active = true
    fetchCandidates({ limit: PAGE_SIZE, offset })
      .then((res) => {
        if (!active) return
        setCandidates(res.data || [])
        setTotal(res.total ?? 0)
        setError('')
      })
      .catch((err) => {
        if (active) setError(err.message || 'Impossible de charger les candidats.')
      })
      .finally(() => {
        if (active) setLoading(false)
      })
    return () => {
      active = false
    }
  }, [offset])

  const categories = useMemo(() => {
    const set = new Set(candidates.map((c) => c.category).filter(Boolean))
    return ['ALL', ...Array.from(set).sort()]
  }, [candidates])

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase()
    return candidates.filter((c) => {
      const matchCat = categoryFilter === 'ALL' || c.category === categoryFilter
      const matchQuery =
        !q ||
        c.candidate_id?.toLowerCase().includes(q) ||
        c.category?.toLowerCase().includes(q) ||
        c.source_dataset?.toLowerCase().includes(q)
      return matchCat && matchQuery
    })
  }, [candidates, categoryFilter, query])

  const demoAnalysis = useMemo(() => {
    if (!selected || !demoMode) return null
    return getDemoCandidateAnalysis(selected)
  }, [selected, demoMode])

  const currentPage = Math.floor(offset / PAGE_SIZE) + 1
  const totalPages = Math.max(1, Math.ceil(total / PAGE_SIZE))

  return (
    <div className="stack-lg">
      <PageHeader
        eyebrow="Module 2 & 3 · Vivier & Analyse CV"
        title="Candidats"
        description={`Parcourez les ${total.toLocaleString('fr-FR')} profils anonymisés importés dans TalentFlow AI.`}
        actions={
          <Link to="/search" className="btn btn-primary">
            <Sparkles size={16} />
            Recherche intelligente
          </Link>
        }
      />

      {error && <ErrorBanner message={error} onRetry={reloadCandidates} />}

      <section className="card">
        <div className="toolbar" style={{ marginBottom: 16 }}>
          <div className="input-wrap">
            <Search size={16} className="input-icon" />
            <input
              type="search"
              className="input input-with-icon"
              placeholder="Filtrer cette page par ID (cand_00001), catégorie ou source…"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              aria-label="Filtrer les candidats"
            />
          </div>

          <select
            className="select"
            style={{ width: 'auto', minWidth: 220 }}
            value={categoryFilter}
            onChange={(e) => setCategoryFilter(e.target.value)}
            aria-label="Filtrer par catégorie"
          >
            {categories.map((cat) => (
              <option key={cat} value={cat}>
                {cat === 'ALL' ? 'Toutes les catégories' : cat}
              </option>
            ))}
          </select>
        </div>

        {loading ? (
          <LoadingState message="Chargement du vivier candidats…" />
        ) : filtered.length === 0 ? (
          <EmptyState
            icon={Users}
            title="Aucun candidat trouvé"
            description="Ajustez vos filtres ou parcourez la page suivante."
          />
        ) : (
          <>
            <div className="table-wrapper">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Identifiant technique</th>
                    <th>Domaine / Catégorie</th>
                    <th>Source dataset</th>
                    <th>Fiche</th>
                  </tr>
                </thead>
                <tbody>
                  {filtered.map((c) => (
                    <tr
                      key={c.candidate_id}
                      className="clickable"
                      onClick={() => setSelected(c)}
                    >
                      <td>
                        <span className="mono-id">{c.candidate_id}</span>
                      </td>
                      <td>
                        <StatusBadge variant="sage">{c.category}</StatusBadge>
                      </td>
                      <td>{c.source_dataset}</td>
                      <td onClick={(e) => e.stopPropagation()}>
                        <button
                          type="button"
                          className="btn btn-ghost btn-sm"
                          onClick={() => setSelected(c)}
                        >
                          <FileSearch size={14} /> Consulter
                        </button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            <div className="pagination">
              <span>
                Page {currentPage} sur {totalPages} ({candidates.length} affichés)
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

      {/* Fiche détaillée candidat */}
      <SlideOver
        open={Boolean(selected)}
        onClose={() => setSelected(null)}
        title={selected ? `Profil ${selected.candidate_id}` : 'Profil candidat'}
        subtitle={selected ? `Catégorie : ${selected.category}` : ''}
      >
        {selected && (
          <div className="stack-md">
            <div className="card" style={{ background: 'var(--bg-canvas)' }}>
              <div className="stack-md" style={{ gap: 10 }}>
                <div>
                  <span className="contract-label">Identifiant anonymisé (PostgreSQL)</span>
                  <span className="mono-id">{selected.candidate_id}</span>
                </div>
                <div>
                  <span className="contract-label">Catégorie professionnelle</span>
                  <StatusBadge variant="sage">{selected.category}</StatusBadge>
                </div>
                <div>
                  <span className="contract-label">Provenance</span>
                  <span>{selected.source_dataset}</span>
                </div>
              </div>
            </div>

            <div className="card">
              <div className="card-header">
                <h3>Compétences extraites & Analyse CV IA</h3>
                <StatusBadge variant={demoAnalysis ? 'coral' : 'warning'}>
                  {demoAnalysis ? 'Simulation Démo' : 'En attente NLP'}
                </StatusBadge>
              </div>

              {demoAnalysis ? (
                <div className="stack-md" style={{ gap: 12 }}>
                  <DemoModeBanner message="Analyse CV simulée à des fins de démonstration." />
                  <div>
                    <span className="contract-label">Compétences détectées</span>
                    <div className="toolbar" style={{ gap: 6 }}>
                      {demoAnalysis.skills.map((s) => (
                        <StatusBadge key={s} variant="sage">
                          {s}
                        </StatusBadge>
                      ))}
                    </div>
                  </div>
                  <div>
                    <span className="contract-label">Normalisation ESCO (aperçu)</span>
                    <div className="toolbar" style={{ gap: 6 }}>
                      {demoAnalysis.esco_normalized_skills.map((s) => (
                        <StatusBadge key={s} variant="neutral">
                          {s}
                        </StatusBadge>
                      ))}
                    </div>
                  </div>
                  <p style={{ margin: 0, fontSize: 13, color: 'var(--text-secondary)' }}>
                    {demoAnalysis.summary}
                  </p>
                </div>
              ) : (
                <BackendContractNotice
                  title="Analyse détaillée du CV en attente"
                  description="Activez le Mode Démo pour prévisualiser l’analyse CV, ou connectez le endpoint ci-dessous."
                  endpoint={`/api/candidates/${selected.candidate_id}/analysis`}
                  method="GET"
                  expectedResponse={{
                    candidate_id: selected.candidate_id,
                    skills: ['Python', 'SQL', 'Docker'],
                    esco_normalized_skills: ['Python (computer programming)', 'SQL'],
                    experience_years: 4,
                    education: ['Master Informatique'],
                  }}
                />
              )}
            </div>

            <div className="stack-md" style={{ gap: 10 }}>
              <Link
                to={`/matching?candidate=${encodeURIComponent(selected.candidate_id)}`}
                className="btn btn-primary"
              >
                <GitCompareArrows size={16} />
                Comparer avec une offre
              </Link>
              <Link
                to={`/interviews?candidate=${encodeURIComponent(selected.candidate_id)}`}
                className="btn btn-secondary"
              >
                <CalendarDays size={16} />
                Préparer un entretien
              </Link>
            </div>
          </div>
        )}
      </SlideOver>
    </div>
  )
}

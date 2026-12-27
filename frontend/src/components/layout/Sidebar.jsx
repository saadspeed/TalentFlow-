import { NavLink } from 'react-router-dom'
import {
  Bot,
  BriefcaseBusiness,
  CalendarDays,
  GitCompareArrows,
  LayoutDashboard,
  Search,
  Sparkles,
  Trophy,
  Users,
  Workflow,
  X,
} from 'lucide-react'

const navGroups = [
  {
    label: 'Pilotage',
    items: [{ label: 'Dashboard', path: '/', icon: LayoutDashboard }],
  },
  {
    label: 'Sourcing & Talents',
    items: [
      { label: 'Offres d’emploi', path: '/jobs', icon: BriefcaseBusiness },
      { label: 'Candidats', path: '/candidates', icon: Users },
      { label: 'Recherche IA', path: '/search', icon: Search },
    ],
  },
  {
    label: 'Évaluation & IA',
    items: [
      { label: 'Matching IA', path: '/matching', icon: GitCompareArrows },
      { label: 'Recommandations', path: '/recommendations', icon: Trophy },
      { label: 'Entretiens IA', path: '/interviews', icon: CalendarDays },
      { label: 'Assistant IA', path: '/assistant', icon: Bot },
    ],
  },
  {
    label: 'Processus RH',
    items: [{ label: 'Suivi recrutement', path: '/tracking', icon: Workflow }],
  },
]

export default function Sidebar({ mobileOpen, onCloseMobile }) {
  return (
    <>
      {mobileOpen && (
        <div className="sidebar-backdrop" onClick={onCloseMobile} aria-hidden="true" />
      )}
      <aside className={`sidebar ${mobileOpen ? 'open' : ''}`} aria-label="Menu latéral">
        <div className="sidebar-brand">
          <div className="brand-mark" aria-hidden="true">
            <Sparkles size={19} />
          </div>
          <div className="brand-text">
            <strong>TalentFlow</strong>
            <span>Recrutement RH & IA</span>
          </div>
          <button
            type="button"
            className="icon-btn sidebar-close-btn"
            onClick={onCloseMobile}
            aria-label="Fermer le menu"
          >
            <X size={18} />
          </button>
        </div>

        <nav className="sidebar-nav" aria-label="Navigation principale">
          {navGroups.map((group) => (
            <div className="sidebar-group" key={group.label}>
              <div className="sidebar-group-label">{group.label}</div>
              {group.items.map(({ label, path, icon: Icon }) => (
                <NavLink
                  key={path}
                  to={path}
                  end={path === '/'}
                  onClick={onCloseMobile}
                  className={({ isActive }) => `sidebar-link ${isActive ? 'active' : ''}`}
                >
                  <Icon size={18} className="sidebar-link-icon" />
                  <span>{label}</span>
                </NavLink>
              ))}
            </div>
          ))}
        </nav>

        <div className="sidebar-footer">
          <div className="sidebar-footer-card">
            <span className="sidebar-footer-title">Parcours RH</span>
            <p>Offre → Talents → Analyse → Entretien → Suivi</p>
          </div>
        </div>
      </aside>
    </>
  )
}

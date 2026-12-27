import { Link } from 'react-router-dom'
import { FlaskConical, Menu, Plus, Sparkles } from 'lucide-react'
import { useDemoMode } from '../../contexts/DemoModeContext'

export default function Topbar({ title, subtitle, apiConnected, onOpenMobile }) {
  const { demoMode, toggleDemoMode } = useDemoMode()

  return (
    <header className="topbar">
      <div className="topbar-left">
        <button
          type="button"
          className="icon-btn mobile-menu-btn"
          onClick={onOpenMobile}
          aria-label="Ouvrir le menu de navigation"
        >
          <Menu size={20} />
        </button>
        <div>
          <span className="topbar-eyebrow">{subtitle || 'Espace recruteur'}</span>
          <h1>{title}</h1>
        </div>
      </div>

      <div className="topbar-actions">
        <button
          type="button"
          className={`demo-toggle ${demoMode ? 'active' : ''}`}
          onClick={toggleDemoMode}
          aria-pressed={demoMode}
          title="Activer ou désactiver les simulations IA de démonstration"
        >
          <FlaskConical size={14} />
          <span>{demoMode ? 'Mode Démo : ON' : 'Mode Démo : OFF'}</span>
        </button>

        <div
          className={`api-pill ${apiConnected ? 'online' : 'offline'}`}
          title={
            apiConnected
              ? 'Connexion active avec FastAPI'
              : 'Backend FastAPI non joignable actuellement'
          }
        >
          <span className="status-dot" />
          <span>{apiConnected ? 'API connectée' : 'API hors ligne'}</span>
        </div>

        <Link to="/search" className="btn btn-secondary btn-sm hide-sm">
          <Sparkles size={15} />
          Recherche IA
        </Link>

        <Link to="/jobs?create=1" className="btn btn-primary btn-sm">
          <Plus size={15} />
          Créer une offre
        </Link>
      </div>
    </header>
  )
}

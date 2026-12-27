import { useEffect, useState } from 'react'
import { BrowserRouter, Route, Routes, useLocation } from 'react-router-dom'
import Sidebar from './components/layout/Sidebar'
import Topbar from './components/layout/Topbar'
import { DemoModeProvider } from './contexts/DemoModeContext'
import Assistant from './pages/Assistant'
import Candidates from './pages/Candidates'
import Dashboard from './pages/Dashboard'
import Interviews from './pages/Interviews'
import Jobs from './pages/Jobs'
import Matching from './pages/Matching'
import Recommendations from './pages/Recommendations'
import Search from './pages/Search'
import Tracking from './pages/Tracking'
import { checkBackendConnectivity } from './services/api'
import './App.css'

const routeMeta = {
  '/': { title: 'Tableau de bord RH', subtitle: 'Pilotage du recrutement' },
  '/jobs': { title: 'Offres d’emploi', subtitle: 'Étape 1 · Création et gestion des postes' },
  '/candidates': { title: 'Vivier de candidats', subtitle: 'Étape 2 · Consultation et analyse des profils' },
  '/search': { title: 'Recherche intelligente', subtitle: 'Étape 2 · Sourcing en langage naturel' },
  '/matching': { title: 'Matching candidat–offre', subtitle: 'Étape 3 · Comparaison ciblée' },
  '/recommendations': { title: 'Candidats recommandés', subtitle: 'Étape 4 · Présélection par offre' },
  '/interviews': { title: 'Préparation d’entretiens', subtitle: 'Étape 5 · Guides et critères d’évaluation' },
  '/assistant': { title: 'Assistant IA RH', subtitle: 'Copilote conversationnel centralisé' },
  '/tracking': { title: 'Suivi du recrutement', subtitle: 'Étape 6 · Pipeline des candidatures' },
}

function AppLayout() {
  const location = useLocation()
  const [mobileOpen, setMobileOpen] = useState(false)
  const [apiConnected, setApiConnected] = useState(false)

  useEffect(() => {
    let active = true
    checkBackendConnectivity().then((ok) => {
      if (active) setApiConnected(ok)
    })
    return () => {
      active = false
    }
  }, [location.pathname])

  const meta = routeMeta[location.pathname] || {
    title: 'TalentFlow AI',
    subtitle: 'Espace recruteur',
  }

  return (
    <div className="app-layout">
      <Sidebar mobileOpen={mobileOpen} onCloseMobile={() => setMobileOpen(false)} />

      <div className="main-area">
        <Topbar
          title={meta.title}
          subtitle={meta.subtitle}
          apiConnected={apiConnected}
          onOpenMobile={() => setMobileOpen(true)}
        />

        <main className="page-content">
          <Routes>
            <Route path="/" element={<Dashboard />} />
            <Route path="/jobs" element={<Jobs />} />
            <Route path="/candidates" element={<Candidates />} />
            <Route path="/search" element={<Search />} />
            <Route path="/matching" element={<Matching />} />
            <Route path="/recommendations" element={<Recommendations />} />
            <Route path="/interviews" element={<Interviews />} />
            <Route path="/assistant" element={<Assistant />} />
            <Route path="/tracking" element={<Tracking />} />
          </Routes>
        </main>
      </div>
    </div>
  )
}

export default function App() {
  return (
    <DemoModeProvider>
      <BrowserRouter>
        <AppLayout />
      </BrowserRouter>
    </DemoModeProvider>
  )
}

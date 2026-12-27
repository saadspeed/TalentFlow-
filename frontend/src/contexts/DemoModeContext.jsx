import { createContext, useContext, useEffect, useState } from 'react'
import { initialDemoApplications } from '../data/demoData'

const DemoModeContext = createContext(null)

export function DemoModeProvider({ children }) {
  const [demoMode, setDemoMode] = useState(() => {
    try {
      const saved = localStorage.getItem('talentflow_demo_mode')
      return saved === null ? true : saved === 'true'
    } catch {
      return true
    }
  })

  // Offres créées/modifiées localement en mode démo (séparées des 849 offres PostgreSQL)
  const [demoJobs, setDemoJobs] = useState([])
  // Candidatures du pipeline en mode démo (séparées du vivier)
  const [demoApplications, setDemoApplications] = useState(initialDemoApplications)

  useEffect(() => {
    try {
      localStorage.setItem('talentflow_demo_mode', String(demoMode))
    } catch {
      // Ignore storage errors
    }
  }, [demoMode])

  function addDemoJob(job) {
    const newJob = {
      ...job,
      job_id: `demo_job_${String(demoJobs.length + 1).padStart(3, '0')}`,
      status: job.status || 'published',
      isDemo: true,
    }
    setDemoJobs((prev) => [newJob, ...prev])
    return newJob
  }

  function updateDemoJob(jobId, updates) {
    let updated = false
    setDemoJobs((prev) =>
      prev.map((j) => {
        if (j.job_id === jobId) {
          updated = true
          return { ...j, ...updates }
        }
        return j
      })
    )
    return updated
  }

  function shortlistToDemoPipeline({ jobId, candidateId, category }) {
    const exists = demoApplications.some(
      (a) => a.job_id === jobId && a.candidate_id === candidateId
    )
    if (exists) return false
    setDemoApplications((prev) => [
      {
        application_id: `demo_app_${Date.now()}`,
        job_id: jobId,
        candidate_id: candidateId,
        category: category || 'PROFILES_IA',
        stage: 'prescreening',
        updated_at: new Date().toISOString(),
        isDemo: true,
      },
      ...prev,
    ])
    return true
  }

  function moveDemoApplicationStage(applicationId, stage) {
    setDemoApplications((prev) =>
      prev.map((a) =>
        a.application_id === applicationId
          ? { ...a, stage, updated_at: new Date().toISOString() }
          : a
      )
    )
  }

  return (
    <DemoModeContext.Provider
      value={{
        demoMode,
        setDemoMode,
        toggleDemoMode: () => setDemoMode((v) => !v),
        demoJobs,
        addDemoJob,
        updateDemoJob,
        demoApplications,
        shortlistToDemoPipeline,
        moveDemoApplicationStage,
      }}
    >
      {children}
    </DemoModeContext.Provider>
  )
}

export function useDemoMode() {
  const ctx = useContext(DemoModeContext)
  if (!ctx) {
    throw new Error('useDemoMode doit être utilisé dans DemoModeProvider')
  }
  return ctx
}

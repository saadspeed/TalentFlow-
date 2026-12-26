import { useEffect, useState } from 'react'
import './App.css'

function App() {
  const [candidates, setCandidates] = useState([])
  const [jobs, setJobs] = useState([])
  const [candidateTotal, setCandidateTotal] = useState(0)
  const [jobTotal, setJobTotal] = useState(0)
  const [error, setError] = useState('')

  useEffect(() => {
    async function loadData() {
      try {
        const [candidatesResponse, jobsResponse] = await Promise.all([
          fetch('/api/candidates'),
          fetch('/api/jobs'),
        ])

        if (!candidatesResponse.ok || !jobsResponse.ok) {
          throw new Error('Erreur de connexion API')
        }

        const candidatesData = await candidatesResponse.json()
        const jobsData = await jobsResponse.json()

        setCandidates(candidatesData.data)
        setJobs(jobsData.data)
        setCandidateTotal(candidatesData.total)
        setJobTotal(jobsData.total)
      } catch (err) {
        setError(err.message)
      }
    }

    loadData()
  }, [])

  return (
    <main className="dashboard">
      <header>
        <h1>TalentFlow AI</h1>
        <p>Plateforme intelligente de recrutement</p>
      </header>

      {error && <p className="error">{error}</p>}

      <section className="stats">
        <article>
          <h2>{candidateTotal.toLocaleString('fr-FR')}</h2>
          <p>Candidats</p>
        </article>
        <article>
          <h2>{jobTotal.toLocaleString('fr-FR')}</h2>
          <p>Offres d'emploi</p>
        </article>
      </section>

      <section>
        <h2>Candidats</h2>
        <table>
          <thead>
            <tr>
              <th>ID</th>
              <th>Catégorie</th>
              <th>Source</th>
            </tr>
          </thead>
          <tbody>
            {candidates.map((c) => (
              <tr key={c.candidate_id}>
                <td>{c.candidate_id}</td>
                <td>{c.category}</td>
                <td>{c.source_dataset}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </section>

      <section>
        <h2>Offres d'emploi</h2>
        <table>
          <thead>
            <tr>
              <th>ID</th>
              <th>Poste</th>
              <th>Entreprise</th>
            </tr>
          </thead>
          <tbody>
            {jobs.map((j) => (
              <tr key={j.job_id}>
                <td>{j.job_id}</td>
                <td>{j.job_title}</td>
                <td>{j.company_name}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </section>
    </main>
  )
}

export default App
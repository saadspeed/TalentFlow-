/* Données simulées réalistes pour le Mode Démonstration (clairement identifiées comme démo) */

const SKILL_POOLS = {
  INFORMATION_TECHNOLOGY: ['Python', 'SQL', 'FastAPI', 'Docker', 'PostgreSQL', 'Git', 'REST API'],
  DATA_SCIENCE: ['Python', 'Pandas', 'Scikit-learn', 'SQL', 'NLP', 'MLflow', 'Docker'],
  ENGINEERING: ['AutoCAD', 'Gestion de projet', 'Python', 'MATLAB', 'Qualité ISO'],
  HR: ['Recrutement', 'GPEC', 'Entretiens structurés', 'SIRH', 'Droit du travail'],
  FINANCE: ['Analyse financière', 'Excel avancé', 'SQL', 'Power BI', 'Audit'],
  SALES: ['Prospection B2B', 'CRM', 'Négociation', 'Account Management'],
  DEFAULT: ['Communication', 'Travail en équipe', 'Analyse', 'Gestion de projet'],
}

function pickSkillsForCategory(category) {
  const key = (category || '').toUpperCase()
  return SKILL_POOLS[key] || SKILL_POOLS.DEFAULT
}

export function getDemoCandidateAnalysis(candidate) {
  const skills = pickSkillsForCategory(candidate?.category)
  return {
    candidate_id: candidate?.candidate_id || 'cand_00001',
    skills,
    esco_normalized_skills: skills.slice(0, 4).map((s) => `${s} (ESCO)`),
    experience_years: 4,
    education: ['Formation supérieure (simulée en mode démo)'],
    summary:
      'Profil analysé en mode démonstration. Les compétences ci-dessus illustrent le rendu attendu du futur module CV Analysis.',
    isDemo: true,
  }
}

export function getDemoSearchResults({ query, category }) {
  const q = (query || '').toLowerCase()
  const base = [
    {
      candidate_id: 'cand_00142',
      category: category || 'INFORMATION_TECHNOLOGY',
      relevance_score: 0.92,
      matched_skills: ['Python', 'SQL', 'FastAPI', 'PostgreSQL'],
      explanation:
        'Forte proximité sémantique avec la requête : expérience backend Python/SQL et conception d’API.',
    },
    {
      candidate_id: 'cand_00318',
      category: category || 'DATA_SCIENCE',
      relevance_score: 0.85,
      matched_skills: ['Python', 'SQL', 'Docker', 'NLP'],
      explanation:
        'Maîtrise solide de Python et des bases SQL, avec exposition aux pipelines de données.',
    },
    {
      candidate_id: 'cand_00791',
      category: category || 'INFORMATION_TECHNOLOGY',
      relevance_score: 0.78,
      matched_skills: ['Python', 'REST API', 'Git'],
      explanation:
        'Profil polyvalent correspondant aux critères principaux de développement backend.',
    },
  ]

  if (q.includes('rh') || q.includes('recrut')) {
    return [
      {
        candidate_id: 'cand_00512',
        category: 'HR',
        relevance_score: 0.91,
        matched_skills: ['Recrutement', 'Entretiens structurés', 'SIRH'],
        explanation: 'Expérience confirmée en sourcing et conduite d’entretiens RH.',
      },
    ]
  }
  return base
}

export function getDemoMatchingResult({ jobId, candidateId, jobTitle, category }) {
  const skills = pickSkillsForCategory(category)
  return {
    job_id: jobId,
    candidate_id: candidateId,
    score: 0.84,
    matched_skills: skills.slice(0, 4),
    missing_skills: ['Kubernetes', 'Terraform'],
    explanation: `[Mode Démonstration] Bonne adéquation entre le profil ${candidateId} (${category || 'N/A'}) et le poste « ${jobTitle || jobId} » sur les compétences principales.`,
    isDemo: true,
  }
}

export function getDemoRecommendations({ jobId, jobTitle }) {
  return [
    {
      rank: 1,
      candidate_id: 'cand_00084',
      category: 'INFORMATION_TECHNOLOGY',
      score: 0.91,
      matched_skills: ['Python', 'PostgreSQL', 'FastAPI', 'Docker'],
      justification: `Profil très aligné avec les exigences du poste « ${jobTitle || jobId} ».`,
    },
    {
      rank: 2,
      candidate_id: 'cand_00142',
      category: 'DATA_SCIENCE',
      score: 0.86,
      matched_skills: ['Python', 'SQL', 'NLP', 'MLflow'],
      justification: 'Solide expérience analytique et maîtrise des outils de données.',
    },
    {
      rank: 3,
      candidate_id: 'cand_00295',
      category: 'INFORMATION_TECHNOLOGY',
      score: 0.79,
      matched_skills: ['SQL', 'REST API', 'Git'],
      justification: 'Bon socle technique ; montée en compétence rapide envisageable.',
    },
  ]
}

export function getDemoInterviewGuide({ jobId, candidateId, interviewType }) {
  const typeLabel = interviewType || 'technique'
  return {
    job_id: jobId,
    candidate_id: candidateId,
    interview_type: typeLabel,
    categories: [
      {
        name: 'Compétences cœur de métier',
        questions: [
          {
            question: `Pour le poste ${jobId}, comment structurez-vous votre démarche face à une problématique complexe ?`,
            evaluation_criteria: 'Méthode, clarté de raisonnement et capacité à prioriser.',
          },
          {
            question: 'Pouvez-vous détailler un projet récent et les choix techniques ou métier retenus ?',
            evaluation_criteria: 'Maîtrise concrète, impact mesurable et esprit critique.',
          },
        ],
      },
      {
        name: 'Collaboration & posture professionnelle',
        questions: [
          {
            question: 'Comment gérez-vous un désaccord technique ou une priorité urgente avec une équipe ?',
            evaluation_criteria: 'Écoute active, communication constructive et recherche de compromis.',
          },
        ],
      },
    ],
    isDemo: true,
  }
}

export function getDemoAssistantReply(message) {
  const lower = message.toLowerCase()
  if (lower.includes('python') || lower.includes('backend') || lower.includes('data')) {
    return {
      reply:
        '[Mode Démonstration] Pour ce type de besoin, vous pouvez combiner la Recherche IA (« Python SQL backend ») puis lancer un Matching sur les 3 meilleurs profils identifiés (ex. cand_00084, cand_00142) avant de générer une trame d’entretien technique.',
      sources: [
        { type: 'démo_candidat', id: 'cand_00084' },
        { type: 'démo_candidat', id: 'cand_00142' },
      ],
    }
  }
  return {
    reply:
      '[Mode Démonstration] Voici une proposition d’action RH : 1) Vérifiez les critères clés de votre offre, 2) Consultez les recommandations associées, 3) Préparez votre grille d’entretien structurée. Dès que le LLM backend sera connecté, cette réponse s’appuiera sur vos données réelles en base.',
    sources: [{ type: 'mode', id: 'démonstration' }],
  }
}

export const initialDemoApplications = [
  {
    application_id: 'demo_app_001',
    job_id: 'job_00001',
    candidate_id: 'cand_00084',
    category: 'INFORMATION_TECHNOLOGY',
    stage: 'prescreening',
    updated_at: '2026-12-27T09:30:00Z',
    isDemo: true,
  },
  {
    application_id: 'demo_app_002',
    job_id: 'job_00001',
    candidate_id: 'cand_00142',
    category: 'DATA_SCIENCE',
    stage: 'hr_interview',
    updated_at: '2026-12-27T10:15:00Z',
    isDemo: true,
  },
  {
    application_id: 'demo_app_003',
    job_id: 'job_00002',
    candidate_id: 'cand_00295',
    category: 'INFORMATION_TECHNOLOGY',
    stage: 'tech_interview',
    updated_at: '2026-12-27T11:00:00Z',
    isDemo: true,
  },
]

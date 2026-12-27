import { AlertCircle, Clock, FlaskConical, Inbox, Loader2, RefreshCw } from 'lucide-react'

export function LoadingState({ message = 'Chargement des données…' }) {
  return (
    <div className="state-box state-loading" role="status" aria-live="polite">
      <Loader2 size={22} className="spin" />
      <span>{message}</span>
    </div>
  )
}

export function ErrorBanner({ title = 'Connexion impossible', message, onRetry }) {
  return (
    <div className="alert-banner alert-error" role="alert">
      <AlertCircle size={20} className="alert-icon" />
      <div className="alert-body">
        <strong>{title}</strong>
        <p>{message}</p>
      </div>
      {onRetry && (
        <button type="button" className="btn btn-secondary btn-sm" onClick={onRetry}>
          <RefreshCw size={14} />
          Réessayer
        </button>
      )}
    </div>
  )
}

export function EmptyState({ icon: Icon = Inbox, title, description, action }) {
  return (
    <div className="state-box state-empty">
      <div className="state-empty-icon" aria-hidden="true">
        <Icon size={24} />
      </div>
      <h3>{title}</h3>
      {description && <p>{description}</p>}
      {action && <div className="state-empty-action">{action}</div>}
    </div>
  )
}

export function BackendContractNotice({
  title = 'Module IA en attente de connexion backend',
  description,
  endpoint,
  method = 'POST',
  expectedPayload,
  expectedResponse,
}) {
  return (
    <div className="contract-notice" role="status">
      <div className="contract-notice-header">
        <Clock size={18} className="contract-notice-icon" />
        <div>
          <strong>{title}</strong>
          <p>{description}</p>
        </div>
      </div>

      {endpoint && (
        <details className="contract-details">
          <summary>Voir le contrat API attendu ({method} {endpoint})</summary>
          <div className="contract-code-grid">
            {expectedPayload && (
              <div>
                <span className="contract-label">Requête attendue</span>
                <pre>{JSON.stringify(expectedPayload, null, 2)}</pre>
              </div>
            )}
            {expectedResponse && (
              <div>
                <span className="contract-label">Réponse attendue</span>
                <pre>{JSON.stringify(expectedResponse, null, 2)}</pre>
              </div>
            )}
          </div>
        </details>
      )}
    </div>
  )
}

export function DemoModeBanner({ message }) {
  return (
    <div className="demo-banner" role="note">
      <FlaskConical size={16} />
      <span>
        <strong>Mode Démonstration (données simulées) :</strong>{' '}
        {message ||
          'Ces résultats sont simulés pour tester l’expérience RH en attendant la connexion du modèle IA backend.'}
      </span>
    </div>
  )
}

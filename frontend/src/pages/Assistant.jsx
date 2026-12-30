import { useEffect, useState } from 'react'
import { Bot, RotateCcw, Send, Sparkles, Wrench } from 'lucide-react'
import PageHeader from '../components/ui/PageHeader'
import StatusBadge from '../components/ui/StatusBadge'
import { BackendContractNotice } from '../components/ui/DataState'
import {
  ApiNotReadyError,
  askHrAssistant,
  fetchAssistantHealth,
} from '../services/api'

const suggestedPrompts = [
  'Liste les offres d’emploi disponibles.',
  'Donne-moi les détails de job_00001.',
  'Analyse cand_02233.',
]

const WELCOME_MESSAGE = {
  id: 'welcome',
  role: 'assistant',
  text: 'Bonjour ! Je suis l’assistant IA centralisé de TalentFlow AI (Llama 3.1 8B + LangGraph). Posez-moi une question sur vos offres d’emploi ou vos recrutements.',
}

export default function Assistant() {
  const [messages, setMessages] = useState([WELCOME_MESSAGE])
  const [sessionId, setSessionId] = useState(null)
  const [input, setInput] = useState('')
  const [sending, setSending] = useState(false)
  const [apiNotice, setApiNotice] = useState(null)
  const [health, setHealth] = useState(null)

  useEffect(() => {
    let active = true
    fetchAssistantHealth()
      .then((data) => {
        if (active) setHealth(data)
      })
      .catch(() => {
        if (active) setHealth({ status: 'offline' })
      })
    return () => {
      active = false
    }
  }, [])

  function resetConversation() {
    if (sending) return
    setMessages([WELCOME_MESSAGE])
    setSessionId(null)
    setApiNotice(null)
  }

  async function sendMessage(text) {
    const trimmed = text.trim()
    if (!trimmed || sending) return

    const userMsg = { id: `u_${Date.now()}`, role: 'user', text: trimmed }
    const priorHistory = messages
      .filter((m) => m.id !== 'welcome' && !m.isError)
      .map((m) => ({ role: m.role, content: m.text }))

    setMessages((prev) => [...prev, userMsg])
    setInput('')
    setSending(true)
    setApiNotice(null)

    try {
      const res = await askHrAssistant({
        message: trimmed,
        history: priorHistory,
        sessionId,
      })

      if (res.session_id) {
        setSessionId(res.session_id)
      }

      setMessages((prev) => [
        ...prev,
        {
          id: `a_${Date.now()}`,
          role: 'assistant',
          text: res.reply || 'Réponse reçue.',
          sources: res.sources || [],
          tools: res.tool_calls_used || [],
          status: res.status || 'completed',
          latency: res.latency_seconds,
          model: res.model,
        },
      ])
    } catch (err) {
      if (err instanceof ApiNotReadyError) {
        setApiNotice(err)
      }
      setMessages((prev) => [
        ...prev,
        {
          id: `err_${Date.now()}`,
          role: 'assistant',
          isError: true,
          text: `Erreur lors de l’appel à l’assistant backend : ${err.message}`,
        },
      ])
    } finally {
      setSending(false)
    }
  }

  const healthVariant =
    health?.status === 'ready'
      ? 'sage'
      : health?.status === 'degraded'
        ? 'warning'
        : 'coral'

  const healthLabel =
    health?.status === 'ready'
      ? `${health.model || 'llama3.1:8b'} · PostgreSQL OK`
      : health?.status === 'degraded'
        ? 'Assistant en mode dégradé'
        : 'Backend assistant indisponible'

  return (
    <div className="stack-lg">
      <PageHeader
        eyebrow="Module 7 · Assistant IA centralisé"
        title="Assistant RH conversationnel"
        description="Interrogez l’agent LangGraph (Llama 3.1 8B) connecté à PostgreSQL pour consulter vos offres et préparer vos décisions de recrutement."
        actions={
          <div className="toolbar" style={{ gap: 8 }}>
            <StatusBadge variant={healthVariant}>
              <Bot size={13} /> {healthLabel}
            </StatusBadge>
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              onClick={resetConversation}
              disabled={sending}
              title="Démarrer une nouvelle session conversationnelle"
            >
              <RotateCcw size={13} />
              Nouvelle session
            </button>
          </div>
        }
      />

      <div className="toolbar" style={{ gap: 8 }}>
        <span style={{ fontSize: 12.5, fontWeight: 600, color: 'var(--text-muted)' }}>
          Suggestions :
        </span>
        {suggestedPrompts.map((prompt) => (
          <button
            key={prompt}
            type="button"
            className="btn btn-secondary btn-sm"
            onClick={() => sendMessage(prompt)}
            disabled={sending}
          >
            <Sparkles size={13} />
            {prompt}
          </button>
        ))}
        {sessionId && (
          <span style={{ fontSize: 11.5, color: 'var(--text-muted)', marginLeft: 'auto' }}>
            Session : <code>{sessionId}</code>
          </span>
        )}
      </div>

      <section className="chat-box" aria-label="Conversation avec l'assistant IA">
        <div className="chat-messages">
          {messages.map((m) => (
            <div key={m.id} className={`chat-bubble ${m.role}`}>
              <div style={{ whiteSpace: 'pre-wrap' }}>{m.text}</div>

              {((m.sources && m.sources.length > 0) ||
                (m.tools && m.tools.length > 0) ||
                typeof m.latency === 'number') && (
                <div className="toolbar" style={{ gap: 6, marginTop: 8, flexWrap: 'wrap' }}>
                  {m.tools &&
                    m.tools.map((tool, i) => (
                      <StatusBadge key={`t_${i}`} variant="sage">
                        <Wrench size={11} /> {tool}
                      </StatusBadge>
                    ))}
                  {m.sources &&
                    m.sources.map((src, i) => (
                      <StatusBadge key={`s_${i}`} variant="neutral">
                        {src.type}: {src.id}
                      </StatusBadge>
                    ))}
                  {typeof m.latency === 'number' && (
                    <span style={{ fontSize: 11, color: 'var(--text-muted)' }}>
                      {m.latency.toFixed(2)} s
                    </span>
                  )}
                </div>
              )}
            </div>
          ))}
          {sending && (
            <div className="chat-bubble assistant">
              Llama 3.1 8B analyse votre demande (exécution locale CPU)…
            </div>
          )}
        </div>

        <form
          className="chat-input-bar"
          onSubmit={(e) => {
            e.preventDefault()
            sendMessage(input)
          }}
        >
          <input
            type="text"
            className="input"
            placeholder="Posez votre question RH…"
            value={input}
            onChange={(e) => setInput(e.target.value)}
            aria-label="Message pour l'assistant IA"
          />
          <button type="submit" className="btn btn-primary" disabled={sending || !input.trim()}>
            <Send size={15} />
            Envoyer
          </button>
        </form>
      </section>

      {apiNotice && (
        <BackendContractNotice
          title="Agent Assistant IA indisponible"
          description="Vérifiez que FastAPI (port 8001 pour le proxy Vite) et Ollama sont démarrés."
          endpoint={apiNotice.endpoint}
          method={apiNotice.method}
          expectedPayload={apiNotice.expectedPayload}
          expectedResponse={apiNotice.expectedResponse}
        />
      )}
    </div>
  )
}

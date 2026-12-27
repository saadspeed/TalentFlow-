import { useState } from 'react'
import { Bot, Send, Sparkles } from 'lucide-react'
import PageHeader from '../components/ui/PageHeader'
import StatusBadge from '../components/ui/StatusBadge'
import { BackendContractNotice, DemoModeBanner } from '../components/ui/DataState'
import { useDemoMode } from '../contexts/DemoModeContext'
import { getDemoAssistantReply } from '../data/demoData'
import { ApiNotReadyError, askHrAssistant } from '../services/api'

const suggestedPrompts = [
  'Quels candidats correspondent le mieux à un poste de Data Analyst ?',
  'Résume les compétences clés attendues pour l’offre job_00001.',
  'Quelles questions poser pour évaluer un profil Backend Python ?',
]

export default function Assistant() {
  const { demoMode } = useDemoMode()
  const [messages, setMessages] = useState([
    {
      id: 'welcome',
      role: 'assistant',
      text: 'Bonjour ! Je suis l’assistant IA centralisé de TalentFlow AI. Posez-moi une question sur vos offres, vos candidats ou la préparation d’entretiens.',
    },
  ])
  const [input, setInput] = useState('')
  const [sending, setSending] = useState(false)
  const [apiNotice, setApiNotice] = useState(null)

  async function sendMessage(text) {
    const trimmed = text.trim()
    if (!trimmed || sending) return

    const userMsg = { id: `u_${Date.now()}`, role: 'user', text: trimmed }
    const nextHistory = [...messages, userMsg]
    setMessages(nextHistory)
    setInput('')
    setSending(true)
    setApiNotice(null)

    try {
      const res = await askHrAssistant({
        message: trimmed,
        history: nextHistory.map((m) => ({ role: m.role, content: m.text })),
      })
      setMessages((prev) => [
        ...prev,
        {
          id: `a_${Date.now()}`,
          role: 'assistant',
          text: res.reply || 'Réponse reçue.',
          sources: res.sources || [],
        },
      ])
    } catch (err) {
      if (err instanceof ApiNotReadyError) {
        if (demoMode) {
          const demo = getDemoAssistantReply(trimmed)
          setMessages((prev) => [
            ...prev,
            {
              id: `demo_${Date.now()}`,
              role: 'assistant',
              text: demo.reply,
              sources: demo.sources,
              isDemo: true,
            },
          ])
        } else {
          setApiNotice(err)
          setMessages((prev) => [
            ...prev,
            {
              id: `sys_${Date.now()}`,
              role: 'assistant',
              text: 'L’assistant LLM backend n’est pas encore connecté (POST /api/assistant/chat). Activez le Mode Démo pour simuler une conversation.',
            },
          ])
        }
      } else {
        setMessages((prev) => [
          ...prev,
          {
            id: `err_${Date.now()}`,
            role: 'assistant',
            text: `Erreur lors de l’appel à l’assistant : ${err.message}`,
          },
        ])
      }
    } finally {
      setSending(false)
    }
  }

  return (
    <div className="stack-lg">
      <PageHeader
        eyebrow="Module 7 · Assistant IA centralisé"
        title="Assistant RH conversationnel"
        description="Interrogez l’agent IA pour synthétiser des profils, comparer des candidatures ou préparer vos décisions de recrutement."
        actions={
          <StatusBadge variant={demoMode ? 'coral' : 'sage'}>
            <Bot size={13} /> {demoMode ? 'Mode Démo actif' : 'Agent LLM backend'}
          </StatusBadge>
        }
      />

      {demoMode && (
        <DemoModeBanner message="Les réponses de l’assistant sont simulées localement tant que POST /api/assistant/chat n’est pas connecté au LLM." />
      )}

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
      </div>

      <section className="chat-box" aria-label="Conversation avec l'assistant IA">
        <div className="chat-messages">
          {messages.map((m) => (
            <div key={m.id} className={`chat-bubble ${m.role}`}>
              <div>{m.text}</div>
              {m.sources && m.sources.length > 0 && (
                <div className="toolbar" style={{ gap: 6, marginTop: 8 }}>
                  {m.sources.map((src, i) => (
                    <StatusBadge key={i} variant="neutral">
                      {src.type}: {src.id}
                    </StatusBadge>
                  ))}
                </div>
              )}
            </div>
          ))}
          {sending && (
            <div className="chat-bubble assistant">Rédaction de la réponse en cours…</div>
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
          title="Agent Assistant IA en attente de connexion backend"
          description="L’interface conversationnelle est prête à afficher les réponses et sources structurées dès que POST /api/assistant/chat sera exposé."
          endpoint={apiNotice.endpoint}
          method={apiNotice.method}
          expectedPayload={apiNotice.expectedPayload}
          expectedResponse={apiNotice.expectedResponse}
        />
      )}
    </div>
  )
}

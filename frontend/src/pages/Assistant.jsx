import { useCallback, useEffect, useRef, useState } from 'react'
import {
  AlertCircle,
  Bot,
  Cpu,
  FileText,
  Mic,
  Paperclip,
  RefreshCw,
  RotateCcw,
  Send,
  Sparkles,
  Square,
  ThumbsDown,
  ThumbsUp,
  Volume2,
  VolumeX,
  Wrench,
  X,
} from 'lucide-react'
import PageHeader from '../components/ui/PageHeader'
import StatusBadge from '../components/ui/StatusBadge'
import { BackendContractNotice } from '../components/ui/DataState'
import { useDemoMode } from '../contexts/DemoModeContext'
import {
  ApiNotReadyError,
  deleteHrKbDocument,
  extractAssistantDocumentText,
  fetchAssistantHardware,
  fetchAssistantHealth,
  listHrKbDocuments,
  searchHrKbDocuments,
  streamHrAssistant,
  submitAssistantFeedback,
  transcribeAssistantAudio,
  updateAssistantHardwareProfile,
  uploadHrKbDocument,
} from '../services/api'

const suggestedPrompts = [
  'Bonjour, présente-moi tes fonctionnalités.',
  'Donne-moi les offres d’emploi disponibles.',
  'Donne-moi les détails de job_00001.',
  'Trouve trois développeurs Python, puis analyse le CV du premier candidat.',
]

const ALLOWED_DOC_MIMES = new Set([
  'application/pdf',
  'application/vnd.openxmlformats-officedocument.wordprocessingml.document',
  'text/plain',
  'image/png',
  'image/jpeg',
  'image/webp',
])
const ALLOWED_DOC_EXTS = ['.pdf', '.docx', '.txt', '.png', '.jpg', '.jpeg', '.webp']
const IMAGE_EXTS = ['.png', '.jpg', '.jpeg', '.webp']
const MAX_DOC_BYTES = 10 * 1024 * 1024

const WELCOME_MESSAGE = {
  id: 'welcome',
  role: 'assistant',
  text: 'Bonjour ! Je suis l’assistant IA centralisé de TalentFlow AI (Llama 3.1 8B + LangGraph). Vous pouvez m’écrire, dicter une question au microphone ou joindre une image de document (OCR local).',
}

export default function Assistant() {
  const { setDemoMode } = useDemoMode()
  const [messages, setMessages] = useState([WELCOME_MESSAGE])
  const [sessionId, setSessionId] = useState(null)
  const [input, setInput] = useState('')
  const [sending, setSending] = useState(false)
  const [apiNotice, setApiNotice] = useState(null)
  const [health, setHealth] = useState({ status: 'checking' })

  // Multimodal — Image OCR state
  const fileInputRef = useRef(null)
  const [selectedImage, setSelectedImage] = useState(null) // { file, previewUrl, name, sizeBytes }
  const [extractingImage, setExtractingImage] = useState(false)
  const [ocrResult, setOcrResult] = useState(null) // { sanitized_text, mean_confidence, latency_seconds }
  const [ocrEditableText, setOcrEditableText] = useState('')

  // Multimodal — Audio STT state
  const mediaRecorderRef = useRef(null)
  const mediaStreamRef = useRef(null)
  const audioChunksRef = useRef([])
  const recordingCanceledRef = useRef(false)
  const timerRef = useRef(null)
  const [recording, setRecording] = useState(false)
  const [recordingSeconds, setRecordingSeconds] = useState(0)
  const [transcribing, setTranscribing] = useState(false)
  const [mediaNotice, setMediaNotice] = useState(null) // { type: 'info' | 'error', text: string }

  // Multimodal — Voice output (Browser SpeechSynthesis)
  const [speakingMessageId, setSpeakingMessageId] = useState(null)
  const speechSupported = typeof window !== 'undefined' && 'speechSynthesis' in window

  // Hardware-aware adaptive performance panel
  const [showHardware, setShowHardware] = useState(false)
  const [hardwareInfo, setHardwareInfo] = useState(null)
  const [hardwareLoading, setHardwareLoading] = useState(false)
  const [hardwareError, setHardwareError] = useState('')

  // Live Agent Tracking & SSE Streaming
  const streamAbortRef = useRef(null)
  const [liveSteps, setLiveSteps] = useState([]) // [{ id, label, module, status, duration }]

  // HR Knowledge Base (RAG) persistent panel — strictly separate from temporary attachments
  const kbFileInputRef = useRef(null)
  const [showKb, setShowKb] = useState(false)
  const [kbDocs, setKbDocs] = useState([])
  const [kbQuery, setKbQuery] = useState('')
  const [kbHits, setKbHits] = useState([])
  const [kbLoading, setKbLoading] = useState(false)
  const [kbError, setKbError] = useState('')

  async function refreshKbDocs() {
    setKbLoading(true)
    setKbError('')
    try {
      const docs = await listHrKbDocuments()
      setKbDocs(Array.isArray(docs) ? docs : [])
    } catch (err) {
      setKbError(`Base documentaire indisponible : ${err.message}`)
    } finally {
      setKbLoading(false)
    }
  }

  async function handleKbUpload(event) {
    const file = event.target.files?.[0]
    if (!file) return
    event.target.value = ''
    setKbLoading(true)
    setKbError('')
    try {
      await uploadHrKbDocument(file, false)
      await refreshKbDocs()
    } catch (err) {
      setKbError(`Échec d’indexation : ${err.message}`)
      setKbLoading(false)
    }
  }

  async function handleKbDelete(docId) {
    setKbLoading(true)
    setKbError('')
    try {
      await deleteHrKbDocument(docId)
      setKbHits([])
      await refreshKbDocs()
    } catch (err) {
      setKbError(`Suppression impossible : ${err.message}`)
      setKbLoading(false)
    }
  }

  async function handleKbSearch(e) {
    e.preventDefault()
    if (!kbQuery.trim()) return
    setKbLoading(true)
    setKbError('')
    try {
      const hits = await searchHrKbDocuments(kbQuery.trim(), 4)
      setKbHits(Array.isArray(hits) ? hits : [])
    } catch (err) {
      setKbError(`Recherche documentaire impossible : ${err.message}`)
    } finally {
      setKbLoading(false)
    }
  }

  // Recruiter Feedback Loop (idempotent per message)
  const [feedbackMap, setFeedbackMap] = useState({}) // { [msgId]: { helpful, category, saved } }

  async function handleSendFeedback(msg, helpful, category = null) {
    if (!sessionId || !msg?.id) return
    setFeedbackMap((prev) => ({ ...prev, [msg.id]: { helpful, category, saved: false } }))
    try {
      await submitAssistantFeedback({
        sessionId,
        responseId: msg.id,
        helpful,
        category: helpful ? null : (category || 'other'),
        toolUsed: Array.isArray(msg.tools) && msg.tools.length > 0 ? msg.tools[0] : null,
        latencySeconds: typeof msg.latency === 'number' ? msg.latency : null,
      })
      setFeedbackMap((prev) => ({ ...prev, [msg.id]: { helpful, category, saved: true } }))
    } catch (err) {
      setMediaNotice({ type: 'error', text: `Feedback non enregistré : ${err.message}` })
    }
  }

  const loadHardware = useCallback(async () => {
    setHardwareLoading(true)
    setHardwareError('')
    try {
      const data = await fetchAssistantHardware()
      setHardwareInfo(data)
    } catch (err) {
      setHardwareError(`Détection matérielle indisponible : ${err.message}`)
    } finally {
      setHardwareLoading(false)
    }
  }, [])

  async function handleSelectProfile(profile) {
    setHardwareLoading(true)
    setHardwareError('')
    try {
      const data = await updateAssistantHardwareProfile(profile)
      setHardwareInfo((prev) => ({ ...(prev || {}), ...data }))
    } catch (err) {
      setHardwareError(`Impossible de changer le profil : ${err.message}`)
    } finally {
      setHardwareLoading(false)
    }
  }

  const refreshHealth = useCallback(async () => {
    setHealth((prev) => (prev?.status === 'ready' ? prev : { status: 'checking' }))
    try {
      const data = await fetchAssistantHealth()
      setHealth(data)
      if (data?.status === 'ready') {
        setDemoMode(false)
      }
    } catch {
      setHealth({ status: 'offline' })
    }
  }, [setDemoMode])

  useEffect(() => {
    refreshHealth()
  }, [refreshHealth])

  // Clean up object URLs, active recording, and speech synthesis on unmount
  useEffect(() => {
    return () => {
      if (timerRef.current) clearInterval(timerRef.current)
      if (mediaStreamRef.current) {
        mediaStreamRef.current.getTracks().forEach((t) => t.stop())
      }
      if (typeof window !== 'undefined' && 'speechSynthesis' in window) {
        window.speechSynthesis.cancel()
      }
    }
  }, [])

  function clearSelectedImage() {
    if (selectedImage?.previewUrl) {
      URL.revokeObjectURL(selectedImage.previewUrl)
    }
    setSelectedImage(null)
    setOcrResult(null)
    setOcrEditableText('')
    if (fileInputRef.current) {
      fileInputRef.current.value = ''
    }
  }

  async function handleImageSelected(event) {
    const file = event.target.files?.[0]
    if (!file) return

    setMediaNotice(null)
    const lowerName = (file.name || '').toLowerCase()
    if (lowerName.endsWith('.doc') || lowerName.endsWith('.docm')) {
      setMediaNotice({
        type: 'error',
        text: 'Les anciens fichiers .doc et les fichiers à macros .docm ne sont pas supportés. Convertissez-les en .docx ou .pdf.',
      })
      event.target.value = ''
      return
    }
    const validExt = ALLOWED_DOC_EXTS.some((ext) => lowerName.endsWith(ext))
    const validMime = !file.type || ALLOWED_DOC_MIMES.has(file.type.toLowerCase())

    if (!validExt || !validMime) {
      setMediaNotice({
        type: 'error',
        text: 'Format non supporté. Formats autorisés : PDF, DOCX, TXT, PNG, JPG, JPEG, WEBP.',
      })
      event.target.value = ''
      return
    }

    if (file.size > MAX_DOC_BYTES) {
      setMediaNotice({
        type: 'error',
        text: 'Fichier trop volumineux (maximum 10 Mo).',
      })
      event.target.value = ''
      return
    }

    if (selectedImage?.previewUrl) {
      URL.revokeObjectURL(selectedImage.previewUrl)
    }

    const isImg = IMAGE_EXTS.some((ext) => lowerName.endsWith(ext))
    const previewUrl = isImg ? URL.createObjectURL(file) : null
    setSelectedImage({
      file,
      previewUrl,
      isImage: isImg,
      name: file.name,
      sizeBytes: file.size,
    })
    setOcrResult(null)
    setOcrEditableText('')
    setExtractingImage(true)

    try {
      const res = await extractAssistantDocumentText(file)
      setOcrResult(res)
      const extracted = (res.sanitized_text || '').trim()
      setOcrEditableText(extracted)
      if (!extracted) {
        setMediaNotice({
          type: 'info',
          text: 'Aucun texte détecté dans ce document. Llama 3.1 8B étant un modèle textuel, il ne peut pas analyser visuellement une image sans texte.',
        })
      } else {
        const pageLabel = res.page_count > 1 ? `, ${res.page_count} pages` : ''
        const warnLabel = res.warnings?.length ? ` · ${res.warnings[0]}` : ''
        setMediaNotice({
          type: 'info',
          text: `Texte extrait (${extracted.length} caractères${pageLabel}, ~${res.estimated_tokens} tokens, ${res.latency_seconds} s). Vous pouvez le corriger avant l’envoi.${warnLabel}`,
        })
      }
    } catch (err) {
      setMediaNotice({
        type: 'error',
        text: `Extraction impossible : ${err.message}`,
      })
    } finally {
      setExtractingImage(false)
    }
  }

  function stopMediaTracks() {
    if (timerRef.current) {
      clearInterval(timerRef.current)
      timerRef.current = null
    }
    if (mediaStreamRef.current) {
      mediaStreamRef.current.getTracks().forEach((t) => t.stop())
      mediaStreamRef.current = null
    }
  }

  async function startRecording() {
    if (recording || transcribing || sending) return
    setMediaNotice(null)

    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia || typeof MediaRecorder === 'undefined') {
      setMediaNotice({
        type: 'error',
        text: 'Votre navigateur ne prend pas en charge l’enregistrement audio (MediaRecorder).',
      })
      return
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true })
      mediaStreamRef.current = stream
      audioChunksRef.current = []
      recordingCanceledRef.current = false

      const preferredMime = MediaRecorder.isTypeSupported('audio/webm;codecs=opus')
        ? 'audio/webm;codecs=opus'
        : MediaRecorder.isTypeSupported('audio/webm')
          ? 'audio/webm'
          : ''

      const recorder = preferredMime
        ? new MediaRecorder(stream, { mimeType: preferredMime })
        : new MediaRecorder(stream)

      mediaRecorderRef.current = recorder
      recorder.ondataavailable = (e) => {
        if (e.data && e.data.size > 0) {
          audioChunksRef.current.push(e.data)
        }
      }

      recorder.onstop = async () => {
        stopMediaTracks()
        setRecording(false)
        setRecordingSeconds(0)

        if (recordingCanceledRef.current) {
          audioChunksRef.current = []
          setMediaNotice({ type: 'info', text: 'Enregistrement vocal annulé.' })
          return
        }

        const blob = new Blob(audioChunksRef.current, {
          type: recorder.mimeType || 'audio/webm',
        })
        audioChunksRef.current = []

        if (!blob.size) {
          setMediaNotice({ type: 'error', text: 'Enregistrement audio vide.' })
          return
        }

        setTranscribing(true)
        setMediaNotice({
          type: 'info',
          text: 'Transcription locale en cours (Faster-Whisper CPU)…',
        })
        try {
          const ext = blob.type.includes('mp4') ? 'm4a' : blob.type.includes('wav') ? 'wav' : 'webm'
          const res = await transcribeAssistantAudio(blob, `voice.${ext}`)
          const text = (res.normalized_text || res.text || '').trim()
          if (!text) {
            setMediaNotice({
              type: 'info',
              text: 'Aucune parole détectée dans l’enregistrement audio.',
            })
          } else {
            setInput((prev) => (prev.trim() ? `${prev.trim()} ${text}` : text))
            setMediaNotice({
              type: 'info',
              text: `Transcription prête (${res.detected_language || 'auto'}, ${res.latency_seconds} s). Vérifiez ou corrigez le texte avant de cliquer sur Envoyer.`,
            })
          }
        } catch (err) {
          setMediaNotice({
            type: 'error',
            text: `Erreur de transcription audio : ${err.message}`,
          })
        } finally {
          setTranscribing(false)
        }
      }

      recorder.start()
      setRecording(true)
      setRecordingSeconds(0)
      timerRef.current = setInterval(() => {
        setRecordingSeconds((s) => s + 1)
      }, 1000)
    } catch (err) {
      stopMediaTracks()
      const denied = err?.name === 'NotAllowedError' || err?.name === 'PermissionDeniedError'
      setMediaNotice({
        type: 'error',
        text: denied
          ? 'Autorisation microphone refusée. Activez le microphone dans les paramètres du navigateur.'
          : `Impossible d’accéder au microphone : ${err?.message || 'erreur matérielle'}.`,
      })
    }
  }

  function stopAndTranscribeRecording() {
    if (mediaRecorderRef.current && recording) {
      recordingCanceledRef.current = false
      mediaRecorderRef.current.stop()
    }
  }

  function cancelRecording() {
    if (mediaRecorderRef.current && recording) {
      recordingCanceledRef.current = true
      mediaRecorderRef.current.stop()
    }
  }

  function toggleSpeakMessage(message) {
    if (!speechSupported) {
      setMediaNotice({
        type: 'error',
        text: 'La synthèse vocale (SpeechSynthesis) n’est pas disponible sur ce navigateur.',
      })
      return
    }

    if (speakingMessageId === message.id) {
      window.speechSynthesis.cancel()
      setSpeakingMessageId(null)
      return
    }

    window.speechSynthesis.cancel()
    const utterance = new SpeechSynthesisUtterance(message.text)
    utterance.lang = 'fr-FR'
    utterance.onend = () => setSpeakingMessageId(null)
    utterance.onerror = () => setSpeakingMessageId(null)
    setSpeakingMessageId(message.id)
    window.speechSynthesis.speak(utterance)
  }

  function resetConversation() {
    if (sending || recording || transcribing) return
    if (speechSupported) window.speechSynthesis.cancel()
    setSpeakingMessageId(null)
    clearSelectedImage()
    setMediaNotice(null)
    setMessages([WELCOME_MESSAGE])
    setSessionId(null)
    setApiNotice(null)
  }

  function cancelActiveStream() {
    if (streamAbortRef.current) {
      streamAbortRef.current.abort()
      streamAbortRef.current = null
    }
  }

  async function sendMessage(rawText) {
    const trimmed = (rawText || '').trim()
    const trimmedOcr = ocrEditableText.trim()

    if (sending || extractingImage || transcribing) return
    if (!trimmed && !trimmedOcr) {
      if (selectedImage && !trimmedOcr) {
        setMediaNotice({
          type: 'error',
          text: 'Aucun texte n’a été extrait de l’image. Saisissez une question ou choisissez une image contenant du texte.',
        })
      }
      return
    }

    const userQuestion = trimmed || 'Analyse les informations extraites de ce document.'
    const documentContext = trimmedOcr
      ? {
          filename: selectedImage?.name || 'document.txt',
          document_type: ocrResult?.document_type || (selectedImage?.isImage ? 'image' : 'txt'),
          extracted_text: trimmedOcr,
          page_count: ocrResult?.page_count || 1,
          extraction_method: ocrResult?.extraction_method || 'local',
          metadata: {
            size_bytes: selectedImage?.sizeBytes || 0,
            ocr_pages_count: ocrResult?.ocr_pages_count || 0,
            table_count: ocrResult?.table_count || 0,
          },
        }
      : null

    const assistantMsgId = `a_${Date.now()}`
    const userMsg = {
      id: `u_${Date.now()}`,
      role: 'user',
      text: trimmed || `Document analysé (${selectedImage?.name || 'pièce jointe'})`,
      imageName: selectedImage?.name || null,
      ocrSnippet: trimmedOcr ? trimmedOcr.slice(0, 180) : null,
    }

    const priorHistory = messages
      .filter((m) => m.id !== 'welcome' && !m.isError)
      .map((m) => ({ role: m.role, content: m.text }))

    setMessages((prev) => [
      ...prev,
      userMsg,
      {
        id: assistantMsgId,
        role: 'assistant',
        text: '',
        streaming: true,
        sources: [],
        tools: [],
        status: 'running',
      },
    ])
    setInput('')
    clearSelectedImage()
    setMediaNotice(null)
    setSending(true)
    setApiNotice(null)
    setLiveSteps([])

    const controller = new AbortController()
    streamAbortRef.current = controller
    let streamedText = ''

    try {
      await streamHrAssistant({
        message: userQuestion,
        history: priorHistory,
        sessionId,
        documentContext,
        signal: controller.signal,
        onEvent: (ev) => {
          if (ev.session_id) setSessionId(ev.session_id)

          if (ev.event_type === 'response_token') {
            streamedText += ev.message || ''
            setMessages((prev) =>
              prev.map((m) =>
                m.id === assistantMsgId ? { ...m, text: streamedText } : m
              )
            )
            return
          }

          if (ev.event_type === 'response_completed') {
            const meta = ev.metadata || {}
            const parsedSources = Array.isArray(meta.sources)
              ? meta.sources.map((s) => {
                  const [type, ...rest] = String(s).split(':')
                  return { type, id: rest.join(':') }
                })
              : []
            setMessages((prev) =>
              prev.map((m) =>
                m.id === assistantMsgId
                  ? {
                      ...m,
                      text: streamedText || 'Réponse reçue.',
                      streaming: false,
                      sources: parsedSources,
                      tools: meta.tool_calls_used || [],
                      status: meta.status || ev.status || 'completed',
                      latency: meta.latency_seconds ?? ev.duration_seconds,
                      model: meta.model,
                      explanations: Array.isArray(meta.explanations) ? meta.explanations : [],
                    }
                  : m
              )
            )
          }

          if (ev.event_type === 'error') {
            setMessages((prev) =>
              prev.map((m) =>
                m.id === assistantMsgId
                  ? {
                      ...m,
                      streaming: false,
                      isError: true,
                      text: streamedText || `Erreur : ${ev.message || 'erreur d’exécution'}`,
                    }
                  : m
              )
            )
          }

          if (ev.event_type !== 'heartbeat' && ev.event_type !== 'response_token') {
            const stepKey = `${ev.step || ev.event_type}`
            setLiveSteps((prev) => {
              const existingIdx = prev.findIndex((s) => s.id === stepKey)
              const entry = {
                id: stepKey,
                label: ev.message || ev.step || ev.event_type,
                module: ev.module || null,
                status: ev.status || 'running',
                duration: ev.duration_seconds,
              }
              if (existingIdx >= 0) {
                const copy = [...prev]
                copy[existingIdx] = entry
                return copy
              }
              return [...prev, entry]
            })
          }
        },
      })
    } catch (err) {
      if (err?.name === 'AbortError') {
        setMessages((prev) =>
          prev.map((m) =>
            m.id === assistantMsgId
              ? {
                  ...m,
                  streaming: false,
                  text: streamedText || 'Requête annulée par l’utilisateur.',
                }
              : m
          )
        )
      } else {
        if (err instanceof ApiNotReadyError) setApiNotice(err)
        setMessages((prev) =>
          prev.map((m) =>
            m.id === assistantMsgId
              ? {
                  ...m,
                  streaming: false,
                  isError: true,
                  text: `Erreur lors de l’appel à l’assistant backend : ${err.message}`,
                }
              : m
          )
        )
      }
    } finally {
      streamAbortRef.current = null
      setSending(false)
    }
  }

  const connectedAdaptersCount = health?.adapters
    ? Object.values(health.adapters).filter((v) => v === 'connected').length
    : 0
  const totalAdaptersCount = health?.adapters
    ? Object.keys(health.adapters).length
    : 0

  const healthVariant =
    health?.status === 'ready'
      ? 'sage'
      : health?.status === 'checking'
        ? 'neutral'
        : health?.status === 'degraded'
          ? 'warning'
          : 'coral'

  const healthLabel =
    health?.status === 'ready'
      ? `${health.model || 'llama3.1:8b'} · PostgreSQL OK${
          totalAdaptersCount > 0 ? ` · ${connectedAdaptersCount}/${totalAdaptersCount} outils` : ''
        }`
      : health?.status === 'checking'
        ? 'Vérification du backend assistant…'
        : health?.status === 'degraded'
          ? 'Assistant en mode dégradé'
          : 'Backend assistant indisponible'

  const canSend =
    !sending &&
    !extractingImage &&
    !transcribing &&
    !recording &&
    (Boolean(input.trim()) || Boolean(ocrEditableText.trim()))

  return (
    <div className="stack-lg">
      <PageHeader
        eyebrow="Module 7 · Assistant IA centralisé (Texte · Audio · Image OCR)"
        title="Assistant RH conversationnel"
        description="Interrogez l’agent LangGraph (Llama 3.1 8B) par texte, dictée vocale (Whisper local) ou document image (Tesseract OCR local)."
        actions={
          <div className="toolbar" style={{ gap: 8 }}>
            <StatusBadge variant={healthVariant}>
              <Bot size={13} /> {healthLabel}
            </StatusBadge>
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              onClick={() => {
                const next = !showKb
                setShowKb(next)
                if (next) refreshKbDocs()
              }}
              title="Gérer la base de connaissances RH (RAG)"
            >
              <FileText size={13} />
              Base RH
            </button>
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              onClick={() => {
                const next = !showHardware
                setShowHardware(next)
                if (next && !hardwareInfo) loadHardware()
              }}
              title="Afficher les informations matérielles et profils de performance"
            >
              <Cpu size={13} />
              Performance
            </button>
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              onClick={refreshHealth}
              disabled={sending || health?.status === 'checking'}
              title="Vérifier l'état du backend assistant"
            >
              <RefreshCw size={13} />
              Actualiser
            </button>
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              onClick={resetConversation}
              disabled={sending || recording || transcribing}
              title="Démarrer une nouvelle session conversationnelle"
            >
              <RotateCcw size={13} />
              Nouvelle session
            </button>
          </div>
        }
      />

      {showKb && (
        <section
          className="card"
          style={{ padding: 14, display: 'flex', flexDirection: 'column', gap: 10 }}
          aria-label="Base de connaissances RH"
        >
          <div className="toolbar" style={{ justifyContent: 'space-between', flexWrap: 'wrap', gap: 8 }}>
            <strong style={{ fontSize: 13.5, display: 'flex', alignItems: 'center', gap: 6 }}>
              <FileText size={14} /> Base de connaissances RH (RAG isolé — distinct des pièces jointes temporaires)
            </strong>
            <div className="toolbar" style={{ gap: 6 }}>
              <input
                ref={kbFileInputRef}
                type="file"
                accept=".pdf,.docx,.txt"
                style={{ display: 'none' }}
                onChange={handleKbUpload}
                aria-label="Indexer un document RH"
              />
              <button
                type="button"
                className="btn btn-primary btn-sm"
                disabled={kbLoading}
                onClick={() => kbFileInputRef.current?.click()}
              >
                + Indexer un document
              </button>
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                disabled={kbLoading}
                onClick={refreshKbDocs}
              >
                Actualiser
              </button>
            </div>
          </div>

          {kbError && <div style={{ fontSize: 12.5, color: '#b91c1c' }}>{kbError}</div>}

          <form onSubmit={handleKbSearch} className="toolbar" style={{ gap: 6 }}>
            <input
              type="text"
              className="input"
              value={kbQuery}
              onChange={(e) => setKbQuery(e.target.value)}
              placeholder="Rechercher dans vos guides et politiques RH…"
              aria-label="Recherche base documentaire RH"
            />
            <button type="submit" className="btn btn-secondary btn-sm" disabled={kbLoading || !kbQuery.trim()}>
              Rechercher
            </button>
          </form>

          {kbDocs.length === 0 ? (
            <div style={{ fontSize: 12.5, color: 'var(--text-muted)' }}>
              Aucun document RH indexé pour votre compte.
            </div>
          ) : (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
              {kbDocs.map((d) => (
                <div key={d.doc_id} className="toolbar" style={{ justifyContent: 'space-between', fontSize: 12.5 }}>
                  <span>
                    <strong>{d.filename}</strong> · {d.document_type} · {d.chunk_count} passages · {d.page_count} p.
                  </span>
                  <button
                    type="button"
                    className="btn btn-secondary btn-sm"
                    disabled={kbLoading}
                    onClick={() => handleKbDelete(d.doc_id)}
                  >
                    Supprimer
                  </button>
                </div>
              ))}
            </div>
          )}

          {kbHits.length > 0 && (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 6, marginTop: 4 }}>
              {kbHits.map((h) => (
                <div
                  key={h.chunk_id}
                  style={{
                    border: '1px solid var(--border)',
                    borderRadius: 6,
                    padding: '6px 8px',
                    fontSize: 12,
                  }}
                >
                  <strong>{h.source_ref}</strong> (score BM25 : {h.score})
                  <div style={{ color: 'var(--text-muted)', marginTop: 2 }}>{h.passage}</div>
                </div>
              ))}
            </div>
          )}
        </section>
      )}

      {showHardware && (
        <section
          className="card"
          style={{ padding: 14, display: 'flex', flexDirection: 'column', gap: 10 }}
          aria-label="Performance et matériel"
        >
          <div className="toolbar" style={{ justifyContent: 'space-between', flexWrap: 'wrap', gap: 8 }}>
            <strong style={{ fontSize: 13.5, display: 'flex', alignItems: 'center', gap: 6 }}>
              <Cpu size={14} /> Performance et matériel
            </strong>
            <div className="toolbar" style={{ gap: 6, flexWrap: 'wrap' }}>
              {[
                { id: 'AUTO', label: 'Automatique' },
                { id: 'ECO', label: 'Économique' },
                { id: 'BALANCED', label: 'Équilibré' },
                { id: 'PERFORMANCE', label: 'Performance' },
              ].map((opt) => (
                <button
                  key={opt.id}
                  type="button"
                  className={
                    hardwareInfo?.performance?.requested_profile === opt.id
                      ? 'btn btn-primary btn-sm'
                      : 'btn btn-secondary btn-sm'
                  }
                  disabled={hardwareLoading}
                  onClick={() => handleSelectProfile(opt.id)}
                >
                  {opt.label}
                </button>
              ))}
            </div>
          </div>

          {hardwareError && (
            <div style={{ fontSize: 12.5, color: '#b91c1c' }}>{hardwareError}</div>
          )}

          {hardwareInfo && (
            <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8, fontSize: 12.5 }}>
              <StatusBadge variant="neutral">
                CPU : {hardwareInfo.hardware?.cpu?.physical_cores}/{hardwareInfo.hardware?.cpu?.logical_cores} cœurs
              </StatusBadge>
              <StatusBadge variant="neutral">
                RAM dispo : {hardwareInfo.hardware?.memory?.available_gb} / {hardwareInfo.hardware?.memory?.total_gb} Go
              </StatusBadge>
              <StatusBadge variant="neutral">
                GPU : {hardwareInfo.hardware?.gpus?.[0]?.name || 'Aucun GPU dédié'}
                {hardwareInfo.hardware?.gpus?.[0]?.vram_free_mb
                  ? ` (${Math.round(hardwareInfo.hardware.gpus[0].vram_free_mb / 1024)} Go VRAM libre)`
                  : ''}
              </StatusBadge>
              <StatusBadge variant="sage">
                Mode : {hardwareInfo.performance?.execution_mode}
              </StatusBadge>
              <StatusBadge variant="neutral">
                LLM : {hardwareInfo.active_model || 'llama3.1:8b'} · Ollama {hardwareInfo.hardware?.ollama?.reachable ? `v${hardwareInfo.hardware.ollama.version || ''}` : 'hors ligne'}
              </StatusBadge>
              {hardwareInfo.performance?.fallback_reason && (
                <div style={{ width: '100%', fontSize: 12, color: '#b45309' }}>
                  {hardwareInfo.performance.fallback_reason}
                </div>
              )}
            </div>
          )}
        </section>
      )}

      <div className="toolbar" style={{ gap: 8, flexWrap: 'wrap' }}>
        <span style={{ fontSize: 12.5, fontWeight: 600, color: 'var(--text-muted)' }}>
          Suggestions :
        </span>
        {suggestedPrompts.map((prompt) => (
          <button
            key={prompt}
            type="button"
            className="btn btn-secondary btn-sm"
            onClick={() => sendMessage(prompt)}
            disabled={sending || recording || transcribing}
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

              {m.imageName && (
                <div className="toolbar" style={{ gap: 6, marginTop: 6 }}>
                  <StatusBadge variant="neutral">
                    <FileText size={11} /> OCR : {m.imageName}
                  </StatusBadge>
                </div>
              )}

              {Array.isArray(m.explanations) && m.explanations.length > 0 && (
                <div style={{ marginTop: 8, display: 'flex', flexDirection: 'column', gap: 6 }}>
                  {m.explanations.map((ex, idx) => (
                    <div
                      key={`${ex.entity_id}-${ex.source_tool}-${idx}`}
                      style={{
                        border: '1px solid var(--border)',
                        borderRadius: 8,
                        padding: '8px 10px',
                        background: 'var(--bg-subtle, rgba(0,0,0,0.02))',
                        fontSize: 12,
                        display: 'flex',
                        flexDirection: 'column',
                        gap: 4,
                      }}
                    >
                      <div style={{ display: 'flex', justifyContent: 'space-between', gap: 8, flexWrap: 'wrap' }}>
                        <strong>{ex.entity_id}</strong>
                        <StatusBadge variant="neutral">
                          {ex.score_type}
                          {ex.score_value !== null && ex.score_value !== undefined
                            ? ` : ${ex.score_value}${ex.score_scale ? ` (${ex.score_scale})` : ''}`
                            : ''}
                        </StatusBadge>
                      </div>
                      {Array.isArray(ex.criteria) && ex.criteria.length > 0 && (
                        <div style={{ display: 'flex', flexDirection: 'column', gap: 3 }}>
                          {ex.criteria.map((cr) => (
                            <div key={cr.label} style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                              <span style={{ minWidth: 110 }}>{cr.label}</span>
                              <div style={{ flex: 1, height: 6, background: 'var(--border)', borderRadius: 4, overflow: 'hidden' }}>
                                <div
                                  style={{
                                    width: `${Math.min(100, Math.max(0, (cr.value / (cr.scale_max || 1)) * 100))}%`,
                                    height: '100%',
                                    background: '#3b82f6',
                                  }}
                                />
                              </div>
                              <span>{cr.value}</span>
                            </div>
                          ))}
                        </div>
                      )}
                      {Array.isArray(ex.verified_strengths) && ex.verified_strengths.length > 0 && (
                        <div style={{ color: '#166534' }}>
                          Points vérifiés : {ex.verified_strengths.join(', ')}
                        </div>
                      )}
                      {Array.isArray(ex.confirmed_missing) && ex.confirmed_missing.length > 0 && (
                        <div style={{ color: '#991b1b' }}>
                          Manquants confirmés : {ex.confirmed_missing.join(', ')}
                        </div>
                      )}
                      {Array.isArray(ex.unavailable_fields) && ex.unavailable_fields.length > 0 && (
                        <div style={{ color: 'var(--text-muted)' }}>
                          Non renseignés / à vérifier : {ex.unavailable_fields.join(', ')}
                        </div>
                      )}
                    </div>
                  ))}
                </div>
              )}

              {(m.role === 'assistant' && m.id !== 'welcome') && (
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
                  {!m.isError && !m.streaming && sessionId && (
                    <div style={{ display: 'flex', alignItems: 'center', gap: 4 }}>
                      <button
                        type="button"
                        className={feedbackMap[m.id]?.helpful === true ? 'btn btn-primary btn-sm' : 'btn btn-secondary btn-sm'}
                        style={{ padding: '2px 7px', fontSize: 11 }}
                        onClick={() => handleSendFeedback(m, true, null)}
                        title="Réponse utile"
                        aria-label="Réponse utile"
                      >
                        <ThumbsUp size={11} />
                      </button>
                      <button
                        type="button"
                        className={feedbackMap[m.id]?.helpful === false ? 'btn btn-primary btn-sm' : 'btn btn-secondary btn-sm'}
                        style={{ padding: '2px 7px', fontSize: 11 }}
                        onClick={() => handleSendFeedback(m, false, feedbackMap[m.id]?.category || 'other')}
                        title="Réponse non utile"
                        aria-label="Réponse non utile"
                      >
                        <ThumbsDown size={11} />
                      </button>
                      {feedbackMap[m.id]?.helpful === false && (
                        <select
                          value={feedbackMap[m.id]?.category || 'other'}
                          onChange={(e) => handleSendFeedback(m, false, e.target.value)}
                          aria-label="Catégorie du problème"
                          style={{ fontSize: 11, padding: '2px 4px', borderRadius: 4, border: '1px solid var(--border)' }}
                        >
                          <option value="wrong_tool">Mauvais outil</option>
                          <option value="incorrect_result">Résultat incorrect</option>
                          <option value="incomplete_response">Incomplète</option>
                          <option value="too_slow">Trop lente</option>
                          <option value="context_misunderstood">Contexte mal compris</option>
                          <option value="missing_source">Source manquante</option>
                          <option value="other">Autre</option>
                        </select>
                      )}
                      {feedbackMap[m.id]?.saved && (
                        <span style={{ fontSize: 10.5, color: '#166534' }}>Enregistré</span>
                      )}
                    </div>
                  )}
                  {speechSupported && !m.isError && (
                    <button
                      type="button"
                      className="btn btn-secondary btn-sm"
                      style={{ marginLeft: 'auto', padding: '2px 8px', fontSize: 11.5 }}
                      onClick={() => toggleSpeakMessage(m)}
                      aria-label={
                        speakingMessageId === m.id
                          ? 'Arrêter la lecture vocale'
                          : 'Écouter la réponse'
                      }
                    >
                      {speakingMessageId === m.id ? (
                        <>
                          <VolumeX size={12} /> Arrêter
                        </>
                      ) : (
                        <>
                          <Volume2 size={12} /> Écouter
                        </>
                      )}
                    </button>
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

        {/* Zone d'état multimodale au-dessus de la barre de saisie */}
        {mediaNotice && (
          <div
            style={{
              display: 'flex',
              alignItems: 'center',
              gap: 8,
              padding: '8px 14px',
              borderTop: '1px solid var(--border)',
              background:
                mediaNotice.type === 'error' ? 'rgba(220, 38, 38, 0.08)' : 'rgba(15, 118, 110, 0.07)',
              color: mediaNotice.type === 'error' ? '#b91c1c' : 'var(--text-main)',
              fontSize: 12.5,
            }}
            role="status"
          >
            <AlertCircle size={14} />
            <span style={{ flex: 1 }}>{mediaNotice.text}</span>
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              style={{ padding: '2px 6px' }}
              onClick={() => setMediaNotice(null)}
              aria-label="Fermer la notification"
            >
              <X size={12} />
            </button>
          </div>
        )}

        {recording && (
          <div
            style={{
              display: 'flex',
              alignItems: 'center',
              gap: 10,
              padding: '10px 14px',
              borderTop: '1px solid var(--border)',
              background: 'rgba(220, 38, 38, 0.08)',
              fontSize: 13,
            }}
          >
            <StatusBadge variant="coral">
              <Mic size={12} /> Enregistrement en cours ({recordingSeconds} s)
            </StatusBadge>
            <button
              type="button"
              className="btn btn-primary btn-sm"
              onClick={stopAndTranscribeRecording}
            >
              <Square size={12} /> Arrêter et transcrire
            </button>
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              onClick={cancelRecording}
            >
              <X size={12} /> Annuler
            </button>
          </div>
        )}

        {selectedImage && (
          <div
            style={{
              display: 'flex',
              flexDirection: 'column',
              gap: 8,
              padding: '10px 14px',
              borderTop: '1px solid var(--border)',
              background: 'var(--bg-subtle, rgba(0, 0, 0, 0.02))',
            }}
          >
            <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
              {selectedImage.isImage && selectedImage.previewUrl ? (
                <img
                  src={selectedImage.previewUrl}
                  alt={selectedImage.name}
                  style={{
                    width: 56,
                    height: 56,
                    objectFit: 'cover',
                    borderRadius: 8,
                    border: '1px solid var(--border)',
                  }}
                />
              ) : (
                <div
                  style={{
                    width: 48,
                    height: 48,
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'center',
                    borderRadius: 8,
                    border: '1px solid var(--border)',
                    background: 'var(--bg-card, #fff)',
                  }}
                >
                  <FileText size={22} />
                </div>
              )}
              <div style={{ flex: 1, minWidth: 0 }}>
                <div style={{ fontSize: 13, fontWeight: 600, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                  {selectedImage.name}
                </div>
                <div style={{ fontSize: 11.5, color: 'var(--text-muted)' }}>
                  {(selectedImage.sizeBytes / 1024).toFixed(1)} Ko ·{' '}
                  {extractingImage
                    ? 'Extraction du texte en cours…'
                    : ocrResult
                      ? `Extrait (${ocrResult.document_type || 'doc'}, ${ocrResult.page_count || 1} p., ~${ocrResult.estimated_tokens || 0} tok, ${ocrResult.latency_seconds} s)`
                      : 'Prêt'}
                </div>
              </div>
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                onClick={clearSelectedImage}
                disabled={extractingImage}
                title="Supprimer la pièce jointe"
                aria-label="Supprimer la pièce jointe"
              >
                <X size={13} /> Retirer
              </button>
            </div>

            {ocrResult && (
              <textarea
                className="input"
                rows={3}
                value={ocrEditableText}
                onChange={(e) => setOcrEditableText(e.target.value)}
                placeholder="Texte extrait par OCR (modifiable avant envoi à Llama 3.1 8B)…"
                aria-label="Texte OCR extrait modifiable"
                style={{ fontSize: 12.5, resize: 'vertical' }}
              />
            )}
          </div>
        )}

        <form
          className="chat-input-bar"
          onSubmit={(e) => {
            e.preventDefault()
            sendMessage(input)
          }}
        >
          <input
            ref={fileInputRef}
            type="file"
            accept=".pdf,.docx,.txt,.png,.jpg,.jpeg,.webp,application/pdf,application/vnd.openxmlformats-officedocument.wordprocessingml.document,text/plain,image/png,image/jpeg,image/webp"
            style={{ display: 'none' }}
            onChange={handleImageSelected}
            aria-label="Joindre un document ou une image"
          />

          <button
            type="button"
            className="btn btn-secondary"
            onClick={() => fileInputRef.current?.click()}
            disabled={sending || extractingImage || recording || transcribing}
            title="Joindre un document ou une image (PDF, DOCX, TXT, PNG, JPG, JPEG, WEBP)"
            aria-label="Joindre un document ou une image"
          >
            <Paperclip size={16} />
          </button>

          <button
            type="button"
            className={recording ? 'btn btn-primary' : 'btn btn-secondary'}
            onClick={recording ? stopAndTranscribeRecording : startRecording}
            disabled={sending || extractingImage || transcribing}
            title={recording ? 'Arrêter et transcrire' : 'Dicter un message au microphone'}
            aria-label={recording ? 'Arrêter l’enregistrement' : 'Enregistrement vocal'}
          >
            {recording ? <Square size={16} /> : <Mic size={16} />}
          </button>

          <input
            type="text"
            className="input"
            placeholder={
              transcribing
                ? 'Transcription vocale en cours…'
                : extractingImage
                  ? 'Extraction OCR de l’image…'
                  : 'Posez votre question RH (texte, voix ou image)…'
            }
            value={input}
            onChange={(e) => setInput(e.target.value)}
            aria-label="Message pour l'assistant IA"
          />

          <button type="submit" className="btn btn-primary" disabled={!canSend}>
            <Send size={15} />
            Envoyer
          </button>
          {sending && (
            <button
              type="button"
              className="btn btn-secondary"
              onClick={cancelActiveStream}
              title="Annuler la génération en cours"
              aria-label="Annuler la génération"
            >
              <X size={15} />
              Annuler
            </button>
          )}
        </form>
      </section>

      {liveSteps.length > 0 && (
        <section
          className="card"
          style={{ padding: 12, display: 'flex', flexDirection: 'column', gap: 6 }}
          aria-label="Suivi temps réel de l'agent"
        >
          <strong style={{ fontSize: 12.5 }}>Suivi d’exécution en direct (Live Agent Tracking)</strong>
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}>
            {liveSteps.map((s) => (
              <StatusBadge
                key={s.id}
                variant={
                  s.status === 'completed'
                    ? 'sage'
                    : s.status === 'running'
                      ? 'neutral'
                      : 'coral'
                }
              >
                {s.module ? `${s.module} · ` : ''}
                {s.label}
                {typeof s.duration === 'number' ? ` (${s.duration} s)` : ''}
              </StatusBadge>
            ))}
          </div>
        </section>
      )}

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

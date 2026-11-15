

"use client";

import { useEffect, useRef, useState, useSyncExternalStore, type MouseEvent } from "react";
import Link from "next/link";

type SpeechRecognitionEventLike = {
  results: ArrayLike<ArrayLike<{ transcript: string }>>;
};

type SpeechRecognitionErrorLike = { error: string };

type SpeechRecognitionLike = {
  lang: string;
  continuous: boolean;
  interimResults: boolean;
  onresult: ((event: SpeechRecognitionEventLike) => void) | null;
  onerror: ((event: SpeechRecognitionErrorLike) => void) | null;
  onend: (() => void) | null;
  start: () => void;
  stop: () => void;
};

type SpeechRecognitionConstructor = new () => SpeechRecognitionLike;

declare global {
  interface Window {
    SpeechRecognition?: SpeechRecognitionConstructor;
    webkitSpeechRecognition?: SpeechRecognitionConstructor;
  }
}

function getBackendBaseUrl() {
  const configured = process.env.NEXT_PUBLIC_BACKEND_URL?.trim();
  if (configured) return configured.replace(/\/+$/, "");

  if (typeof window !== "undefined" && window.location) {
    return `${window.location.protocol}//${window.location.hostname}:8000`;
  }

  return "http://127.0.0.1:8000";
}

const suggestions = [
  { icon: "🌿", title: "Crop Health", text: "How can I identify crop diseases?" },
  { icon: "💧", title: "Irrigation", text: "How often should I water my crops?" },
  { icon: "🌱", title: "Soil Health", text: "How can I improve soil fertility?" },
  { icon: "🧪", title: "Fertilizers", text: "How do I choose fertilizer for my crop?" },
];

const translations: Record<string, {
  greeting: string;
  subtitle: string;
  question: string;
  ask: string;
}> = {
  English: {
    greeting: "Your farming, made smarter.",
    subtitle: "Ask a question. Get guidance. Grow with confidence.",
    question: "Ask anything about your farm...",
    ask: "Get Guidance",
  },
  Kannada: {
    greeting: "ನಿಮ್ಮ ಕೃಷಿ, ಈಗ ಇನ್ನಷ್ಟು ಸ್ಮಾರ್ಟ್!",
    subtitle: "ಪ್ರಶ್ನೆ ಕೇಳಿ. ಮಾರ್ಗದರ್ಶನ ಪಡೆಯಿರಿ. ಆತ್ಮವಿಶ್ವಾಸದಿಂದ ಬೆಳೆ ಬೆಳೆಯಿರಿ.",
    question: "ನಿಮ್ಮ ಕೃಷಿಯ ಬಗ್ಗೆ ಏನಾದರೂ ಕೇಳಿ...",
    ask: "ಮಾರ್ಗದರ್ಶನ ಪಡೆಯಿರಿ",
  },
  Marathi: {
    greeting: "तुमची शेती, आता अधिक स्मार्ट!",
    subtitle: "प्रश्न विचारा. मार्गदर्शन मिळवा. आत्मविश्वासाने शेती करा.",
    question: "तुमच्या शेतीबद्दल प्रश्न विचारा...",
    ask: "मार्गदर्शन मिळवा",
  },
  Hindi: {
    greeting: "आपकी खेती, अब और स्मार्ट!",
    subtitle: "सवाल पूछें। मार्गदर्शन पाएं। आत्मविश्वास से खेती करें।",
    question: "अपनी खेती के बारे में पूछें...",
    ask: "सलाह प्राप्त करें",
  },
};

type ChatMessage = {
  id: string;
  db_message_id?: number | string | null;
  question: string;
  answer: string;
  language: string;
  source?: string | null;
  source_url?: string | null;
  source_metadata?: {
    geographic_scope?: string;
    content_type?: string;
    source_note?: string;
  } | null;
  feedback?: "helpful" | "not_helpful" | null;
  feedback_status?: "submitting" | "submitted" | "error" | null;
};

type Conversation = {
  id: string;
  title: string;
  messages: ChatMessage[];
};
type WeatherData = {
  current?: {
    time?: string;
    temperature_2m?: number;
    relative_humidity_2m?: number;
    precipitation?: number;
    weather_code?: number;
  };
  daily?: {
    time?: string[];
    temperature_2m_max?: number[];
    temperature_2m_min?: number[];
    precipitation_probability_max?: number[];
    precipitation_sum?: number[];
  };
};

type MandiRecord = {
  state?: string;
  district?: string;
  market?: string;
  commodity?: string;
  variety?: string;
  arrival_date?: string;
  min_price?: string | number;
  max_price?: string | number;
  modal_price?: string | number;
};

function extractWeatherData(answer: string): WeatherData | null {
  const start = answer.indexOf("{");
  const end = answer.lastIndexOf("}");

  if (start === -1 || end <= start) return null;

  try {
    const jsonText = answer.slice(start, end + 1)
      .replace(/&#x20;/g, " ")
      .replace(/&nbsp;/g, " ")
      .replace(/&quot;/g, '"');

    const parsed = JSON.parse(jsonText);

    if (!parsed.current && !parsed.daily) return null;

    return parsed as WeatherData;
  } catch (error) {
    console.error("Weather parsing failed:", error);
    return null;
  }
}

function extractMandiData(answer: string): MandiRecord[] | null {
  const start = answer.indexOf("[");
  if (start === -1) return null;

  let depth = 0;
  let inString = false;
  let escaped = false;

  for (let i = start; i < answer.length; i++) {
    const char = answer[i];

    if (inString) {
      if (escaped) {
        escaped = false;
      } else if (char === "\\") {
        escaped = true;
      } else if (char === '"') {
        inString = false;
      }
      continue;
    }

    if (char === '"') {
      inString = true;
    } else if (char === "[") {
      depth++;
    } else if (char === "]") {
      depth--;

      if (depth === 0) {
        try {
          const jsonText = answer.slice(start, i + 1);
          const parsed: unknown = JSON.parse(jsonText);

          if (!Array.isArray(parsed)) return null;

const validRecords = (parsed as MandiRecord[]).filter(
  (record) =>
    record &&
    typeof record === "object" &&
    (
      record.commodity ||
      record.market ||
      record.modal_price ||
      record.min_price ||
      record.max_price
    )
);

return validRecords.length > 0 ? validRecords : null;
        } catch (error) {
          console.error("Mandi JSON parsing failed:", error);
          return null;
        }
      }
    }
  }

  return null;
}

function getSupportedAudioMimeType(): string {
  if (typeof window === "undefined" || typeof MediaRecorder === "undefined") {
    return "";
  }
  const candidateTypes = [
    "audio/webm;codecs=opus",
    "audio/webm",
    "audio/ogg;codecs=opus",
    "audio/ogg",
    "audio/mp4",
    "audio/aac",
  ];
  for (const candidate of candidateTypes) {
    try {
      if (MediaRecorder.isTypeSupported(candidate)) {
        return candidate;
      }
    } catch {
      // Ignore unsupported browser checks
    }
  }
  return "";
}

function subscribeOnline(callback: () => void): () => void {
  if (typeof window === "undefined") {
    return () => {};
  }
  window.addEventListener("online", callback);
  window.addEventListener("offline", callback);
  return () => {
    window.removeEventListener("online", callback);
    window.removeEventListener("offline", callback);
  };
}

function getOnlineSnapshot(): boolean {
  return typeof navigator !== "undefined" ? navigator.onLine : true;
}

function getOnlineServerSnapshot(): boolean {
  return true;
}

function generateUniqueId(prefix: string): string {
  const timestamp = Date.now();
  const randomStr = Math.random().toString(36).slice(2);
  return `${prefix}-${timestamp}-${randomStr}`;
}

export default function Home() {
  const [language, setLanguage] = useState("English");
const [question, setQuestion] = useState("");
const [voiceStatus, setVoiceStatus] = useState("");
const [isRecording, setIsRecording] = useState(false);

const [conversations, setConversations] = useState<Conversation[]>([]);
const [activeConversationId, setActiveConversationId] = useState("");
const [historyLoaded, setHistoryLoaded] = useState(false);
const sessionIdRef = useRef("");
const sessionTokenRef = useRef("");
const sessionCredentialsPromiseRef = useRef<Promise<{
  sessionId: string;
  sessionToken: string;
}> | null>(null);
const audioPlayerRef = useRef<HTMLAudioElement | null>(null);
const [speakingMessageId, setSpeakingMessageId] = useState<string | null>(null);
const [recordingSeconds, setRecordingSeconds] = useState(0);
const [isTranscribing, setIsTranscribing] = useState(false);

const mediaRecorderRef = useRef<MediaRecorder | null>(null);
const audioChunksRef = useRef<Blob[]>([]);
const mediaStreamRef = useRef<MediaStream | null>(null);
const autoStopTimeoutRef = useRef<NodeJS.Timeout | null>(null);
const timerIntervalRef = useRef<NodeJS.Timeout | null>(null);
const isOnline = useSyncExternalStore(
  subscribeOnline,
  getOnlineSnapshot,
  getOnlineServerSnapshot
);

useEffect(() => {
  const frameId = window.requestAnimationFrame(() => {
    try {
      const saved = localStorage.getItem("farmsaathi-chats");

      if (saved) {
        const parsed: Conversation[] = JSON.parse(saved);
        setConversations(parsed);

        if (parsed.length > 0) {
          setActiveConversationId(parsed[0].id);
        }
      }
    } catch (error) {
      console.error("Could not load chat history:", error);
    } finally {
      setHistoryLoaded(true);
    }
  });

  return () => window.cancelAnimationFrame(frameId);
}, []);

useEffect(() => {
  return () => {
    if (autoStopTimeoutRef.current) clearTimeout(autoStopTimeoutRef.current);
    if (timerIntervalRef.current) clearInterval(timerIntervalRef.current);
    if (mediaStreamRef.current) {
      mediaStreamRef.current.getTracks().forEach((track) => track.stop());
    }
  };
}, []);

useEffect(() => {
  if (!historyLoaded) return;

  localStorage.setItem(
    "farmsaathi-chats",
    JSON.stringify(conversations)
  );
}, [conversations, historyLoaded]);

const speechRecognitionRef = useRef<SpeechRecognitionLike | null>(null);

const words = translations[language];

const getSessionCredentials = () => {
  if (sessionIdRef.current && sessionTokenRef.current) {
    return Promise.resolve({
      sessionId: sessionIdRef.current,
      sessionToken: sessionTokenRef.current,
    });
  }

  if (!sessionCredentialsPromiseRef.current) {
    sessionCredentialsPromiseRef.current = (async () => {
      let sessionId = "";
      let sessionToken = "";
      try {
        sessionId = sessionStorage.getItem("farmsaathi-session-id") || "";
        sessionToken = sessionStorage.getItem("farmsaathi-session-token") || "";
      } catch {
        sessionId = "";
        sessionToken = "";
      }

      if (!sessionId || !sessionToken) {
        const response = await fetch(`${getBackendBaseUrl()}/api/sessions`, {
          method: "POST",
        });
        if (!response.ok) {
          throw new Error("Could not create an authenticated session.");
        }

        const session = (await response.json()) as {
          session_id?: unknown;
          session_token?: unknown;
        };
        if (
          typeof session.session_id !== "string" ||
          typeof session.session_token !== "string"
        ) {
          throw new Error("The backend returned invalid session credentials.");
        }
        sessionId = session.session_id;
        sessionToken = session.session_token;
        try {
          sessionStorage.setItem("farmsaathi-session-id", sessionId);
          sessionStorage.setItem("farmsaathi-session-token", sessionToken);
        } catch {
          console.warn("Could not persist FarmSaathi session credentials.");
        }
      }

      return { sessionId, sessionToken };
    })();
  }

  const credentialsPromise = sessionCredentialsPromiseRef.current;
  return credentialsPromise.then(
    (credentials) => {
      sessionIdRef.current = credentials.sessionId;
      sessionTokenRef.current = credentials.sessionToken;
      return credentials;
    },
    (error: unknown) => {
      if (sessionCredentialsPromiseRef.current === credentialsPromise) {
        sessionCredentialsPromiseRef.current = null;
      }
      throw error;
    }
  );
};

const activeConversation = conversations.find(
  (chat) => chat.id === activeConversationId
);

const messages = activeConversation?.messages ?? [];

const getResponseLanguage = (text: string, currentLang?: string): { code: string; name: string } => {
  if (/[\u0C80-\u0CFF]/.test(text) || currentLang === "Kannada") {
    return { code: "kn-IN", name: "Kannada" };
  }
  if (/[\u0900-\u097F]/.test(text) || currentLang === "Marathi" || currentLang === "Hindi") {
    if (currentLang === "Marathi" || /(?:आहे|पिकाला|माती|पाणी|नाही|करा|रोगाची|शेतात|बाजार)/.test(text)) {
      return { code: "mr-IN", name: "Marathi" };
    }
    return { code: "hi-IN", name: "Hindi" };
  }
  if (currentLang === "Marathi") return { code: "mr-IN", name: "Marathi" };
  if (currentLang === "Hindi") return { code: "hi-IN", name: "Hindi" };
  return { code: "en-IN", name: "English" };
};

const fallbackBrowserSpeech = (text: string, langCode: string, langName: string) => {
  if (typeof window !== "undefined" && "speechSynthesis" in window) {
    const synth = window.speechSynthesis;
    synth.cancel();

    const speech = new SpeechSynthesisUtterance(text);
    speech.lang = langCode;

    speech.onstart = () => {
      setVoiceStatus(`Speaking ${langName} answer via browser...`);
    };

    speech.onend = () => {
      setSpeakingMessageId(null);
      setVoiceStatus("");
    };

    speech.onerror = (e) => {
      console.warn("Speech synthesis error:", e);
      setSpeakingMessageId(null);
      setVoiceStatus(
        langCode === "kn-IN"
          ? "Kannada voice is not installed in your browser. Live Sarvam TTS requires active backend credits."
          : `Speech synthesis error for ${langName}.`
      );
    };

    try {
      synth.speak(speech);
    } catch (e) {
      console.warn("Speech synthesis error:", e);
      setSpeakingMessageId(null);
      setVoiceStatus("Speech playback is not supported by your browser.");
    }
  } else {
    setSpeakingMessageId(null);
    setVoiceStatus("Speech playback is not supported by your browser.");
  }
};

const speakAnswer = async (msg: ChatMessage) => {
  const cleanAnswer = msg.answer
    .replace(/Remembered crop:.*$/gim, "")
    .trim();
  if (!cleanAnswer) return;

  if (audioPlayerRef.current) {
    audioPlayerRef.current.pause();
    audioPlayerRef.current = null;
  }
  if (typeof window !== "undefined" && "speechSynthesis" in window) {
    window.speechSynthesis.cancel();
  }

  const { code, name } = getResponseLanguage(cleanAnswer, msg.language);
  setSpeakingMessageId(msg.id);
  setVoiceStatus(`Requesting ${name} audio from FarmSaathi TTS...`);

  try {
    const backendUrl = getBackendBaseUrl();
    const response = await fetch(`${backendUrl}/voice/tts`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        text: cleanAnswer,
        language_code: code,
      }),
    });

    if (response.ok) {
      const blob = await response.blob();
      const audioUrl = URL.createObjectURL(blob);
      const audio = new Audio(audioUrl);
      audioPlayerRef.current = audio;

      audio.onplay = () => {
        setVoiceStatus(`Playing ${name} voice answer...`);
      };

      audio.onended = () => {
        URL.revokeObjectURL(audioUrl);
        setSpeakingMessageId(null);
        setVoiceStatus("");
        audioPlayerRef.current = null;
      };

      audio.onerror = (e) => {
        console.error("Audio playback error:", e);
        URL.revokeObjectURL(audioUrl);
        setSpeakingMessageId(null);
        audioPlayerRef.current = null;
        setVoiceStatus("Audio playback failed. Trying browser speech.");
        fallbackBrowserSpeech(cleanAnswer, code, name);
      };

      try {
        await audio.play();
        return;
      } catch (playErr) {
        console.warn("Autoplay audio playback was prevented by browser policy:", playErr);
        setSpeakingMessageId(null);
        setVoiceStatus("Audio ready. Click '🔊 Speak answer' to listen.");
        return;
      }
    }

    // Backend returned non-200 (e.g. 503 mock mode, 502 upstream, or 500)
    console.warn(`Backend TTS returned status ${response.status}`);
    fallbackBrowserSpeech(cleanAnswer, code, name);
  } catch (error) {
    console.error("TTS request error:", error);
    fallbackBrowserSpeech(cleanAnswer, code, name);
  }
};

const startNewChat = () => {
  const id = generateUniqueId("farm");

  const newChat: Conversation = {
    id,
    title: "New chat",
    messages: [],
  };

  setConversations((previous) => [newChat, ...previous]);
  setActiveConversationId(id);
  setQuestion("");
  setVoiceStatus("");
};

const askQuestion = async (
  suggestedQuestion?: string,
  autoSpeak: boolean = false
) => {
  const value = (suggestedQuestion ?? question).trim();
  if (!value) return;

  if (typeof window !== "undefined" && !navigator.onLine) {
    setVoiceStatus("Offline — reconnect to ask new questions");
    return;
  }

  const chatId = activeConversationId || generateUniqueId("farm");
  const messageId = generateUniqueId("message");

  const newMessage: ChatMessage = {
    id: messageId,
    question: value,
    answer: "Understanding your farming question...",
    language,
  };

  setConversations((previous) => {
    const existingChat = previous.find((chat) => chat.id === chatId);

    if (existingChat) {
      return previous.map((chat) =>
        chat.id === chatId
          ? { ...chat, messages: [...chat.messages, newMessage] }
          : chat
      );
    }

    return [
      ...previous,
      {
        id: chatId,
        title: value.length > 28 ? `${value.slice(0, 28)}…` : value,
        messages: [newMessage],
      },
    ];
  });

  setActiveConversationId(chatId);
  setQuestion("");
  setVoiceStatus("");

  const setRequestError = () => {
    setConversations((previous) =>
      previous.map((chat) =>
        chat.id === chatId
          ? {
              ...chat,
              messages: chat.messages.map((message) =>
                message.id === messageId
                  ? {
                      ...message,
                      answer:
                        "Could not connect to FarmSaathi. Please check the backend.",
                    }
                  : message
              ),
            }
          : chat
      )
    );
  };

  try {
    const { sessionId, sessionToken } = await getSessionCredentials();

    const rawBase = getBackendBaseUrl().replace(/\/ws\/?$/, "");
    const websocketBaseUrl = rawBase.replace(/^http/, "ws");
    const wsUrl = `${websocketBaseUrl}/ws`;
    const ws = new WebSocket(wsUrl);

    ws.onopen = () => {
      try {
        ws.send(
          JSON.stringify({
            question: value,
            language,
            conversation_id: chatId,
            session_id: sessionId,
            session_token: sessionToken,
          })
        );
      } catch {
        console.error("Failed to send message over FarmSaathi WebSocket.");
        ws.close();
      }
    };

    ws.onmessage = (event) => {
      try {
        const data = JSON.parse(event.data);
        const response =
          data.message ?? "The server did not provide a response.";
        if (
          data.code === "authentication_required" ||
          data.code === "authentication_failed"
        ) {
          sessionIdRef.current = "";
          sessionTokenRef.current = "";
          sessionCredentialsPromiseRef.current = null;
          try {
            sessionStorage.removeItem("farmsaathi-session-id");
            sessionStorage.removeItem("farmsaathi-session-token");
          } catch {
            console.warn("Could not clear invalid FarmSaathi session credentials.");
          }
        }

        setConversations((previous) =>
          previous.map((chat) =>
            chat.id === chatId
              ? {
                  ...chat,
                  messages: chat.messages.map((message) =>
                    message.id === messageId
                      ? {
                          ...message,
                          answer: response,
                          db_message_id: data.message_id ?? null,
                          language: data.language || message.language,
                          source: data.source ?? null,
                          source_url: data.source_url ?? null,
                          source_metadata: data.source_metadata ?? null,
                        }
                      : message
                  ),
                }
              : chat
          )
        );

        if (
          autoSpeak &&
          response &&
          !response.startsWith("Could not connect to FarmSaathi")
        ) {
          const autoSpeakMessage: ChatMessage = {
            id: messageId,
            question: value,
            answer: response,
            language: data.language || language,
          };
          queueMicrotask(() => {
            speakAnswer(autoSpeakMessage).catch((err) => {
              console.warn("Autoplay voice response blocked by browser:", err);
              setVoiceStatus("Response received. Click '🔊 Speak answer' to listen.");
            });
          });
        }
      } catch (error) {
        console.error("Could not parse FarmSaathi response:", error);
      } finally {
        ws.close();
      }
    };

    ws.onerror = (event) => {
      console.error(`FarmSaathi WebSocket error connecting to ${wsUrl}:`, event);
      setRequestError();
    };

    ws.onclose = (event) => {
      if (!event.wasClean) setRequestError();
    };
  } catch {
    console.error("Could not establish an authenticated FarmSaathi session.");
    setRequestError();
  }
};

    
const stopMediaRecording = () => {
  if (autoStopTimeoutRef.current) {
    clearTimeout(autoStopTimeoutRef.current);
    autoStopTimeoutRef.current = null;
  }
  if (timerIntervalRef.current) {
    clearInterval(timerIntervalRef.current);
    timerIntervalRef.current = null;
  }

  if (mediaRecorderRef.current && mediaRecorderRef.current.state !== "inactive") {
    try {
      mediaRecorderRef.current.stop();
    } catch (e) {
      console.warn("Error stopping media recorder:", e);
    }
  }

  if (mediaStreamRef.current) {
    mediaStreamRef.current.getTracks().forEach((track) => track.stop());
    mediaStreamRef.current = null;
  }

  setIsRecording(false);
  setRecordingSeconds(0);
};

const uploadRecordedAudio = async (audioBlob: Blob, mimeType: string) => {
  if (!audioBlob || audioBlob.size === 0) {
    setVoiceStatus("No audio captured. Click Speak and speak clearly.");
    return;
  }

  if (audioBlob.size > 15 * 1024 * 1024) {
    setVoiceStatus("Audio clip exceeds 15 MB limit. Please record a shorter question.");
    return;
  }

  setIsTranscribing(true);
  setVoiceStatus("Transcribing your audio with Sarvam AI...");

  try {
    const formData = new FormData();
    let extension = "webm";
    const lowerMime = mimeType.toLowerCase();
    if (lowerMime.includes("mp4")) extension = "mp4";
    else if (lowerMime.includes("ogg")) extension = "ogg";
    else if (lowerMime.includes("wav")) extension = "wav";

    // Exact field name expected by backend: file
    formData.append("file", audioBlob, `farmer_voice.${extension}`);

    const backendUrl = getBackendBaseUrl();
    const response = await fetch(`${backendUrl}/voice/stt`, {
      method: "POST",
      body: formData,
    });

    if (response.ok) {
      const data = await response.json();
      const transcript = (data.text || "").trim();
      if (transcript) {
        setQuestion(transcript);
        setVoiceStatus("Voice transcribed! Submitting your question automatically...");
        setTimeout(() => {
          askQuestion(transcript, true);
        }, 300);
      } else {
        setVoiceStatus("No speech detected in recording. Please try speaking again.");
      }
      return;
    }

    if (response.status === 503) {
      // Mock AI mode is active on backend
      setVoiceStatus("Live voice services are disabled in mock mode. Trying browser speech recognition...");
      startBrowserSpeechFallback();
      return;
    }

    if (response.status === 429) {
      setVoiceStatus("Voice request rate limit reached. Please wait a moment before trying again.");
      return;
    }

    if (response.status === 415) {
      setVoiceStatus("Audio format not supported by backend. Trying browser speech recognition...");
      startBrowserSpeechFallback();
      return;
    }

    console.warn(`Backend STT responded with status ${response.status}`);
    setVoiceStatus("Voice transcription failed. Trying browser speech recognition...");
    startBrowserSpeechFallback();
  } catch (error) {
    console.error("STT upload error:", error);
    setVoiceStatus("Network error connecting to voice server. Trying browser speech recognition...");
    startBrowserSpeechFallback();
  } finally {
    setIsTranscribing(false);
  }
};

const startBrowserSpeechFallback = () => {
  const SpeechRecognitionAPI =
    window.SpeechRecognition || window.webkitSpeechRecognition;

  if (!SpeechRecognitionAPI) {
    const mockTranscript = window.prompt(
      "Microphone speech unavailable. Type your question for mock speech input:"
    );
    if (!mockTranscript?.trim()) {
      setVoiceStatus("Mock voice input cancelled.");
      return;
    }
    const mockLanguage =
      language === "Marathi"
        ? "mr-IN"
        : language === "Hindi"
          ? "hi-IN"
          : language === "Kannada"
            ? "kn-IN"
            : "en-IN";

    setVoiceStatus("Testing mock speech-to-text...");
    fetch(`${getBackendBaseUrl()}/api/mock-stt`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ mock_transcript: mockTranscript, language: mockLanguage }),
    })
      .then(async (response) => {
        const data = await response.json();
        if (!response.ok || data.error || !data.enabled) {
          throw new Error(data.error || data.message || "Mock speech-to-text failed.");
        }
        setQuestion(data.text);
        setVoiceStatus("Mock transcript added. Review and click 'Get Guidance'.");
      })
      .catch((error) => {
        console.error("Mock STT error:", error);
        setVoiceStatus("Could not connect to mock speech-to-text. Check that the backend is running.");
      });
    return;
  }

  try {
    const recognition = new SpeechRecognitionAPI();
    speechRecognitionRef.current = recognition;

    recognition.lang =
      language === "Marathi"
        ? "mr-IN"
        : language === "Hindi"
          ? "hi-IN"
          : language === "Kannada"
            ? "kn-IN"
            : "en-IN";

    recognition.continuous = false;
    recognition.interimResults = false;

    recognition.onresult = (event: SpeechRecognitionEventLike) => {
      const transcript = event.results[0][0].transcript;
      setQuestion(transcript);
      setVoiceStatus("Voice recognized! Submitting your question automatically...");
      setTimeout(() => {
        askQuestion(transcript, true);
      }, 300);
    };

    recognition.onerror = (event: SpeechRecognitionErrorLike) => {
      console.log("Speech recognition error:", event.error);
      if (event.error === "no-speech") {
        setVoiceStatus("No speech detected. Click Speak and speak clearly.");
      } else if (event.error === "not-allowed") {
        setVoiceStatus("Microphone access denied. Please allow microphone permissions in your browser address bar.");
      } else if (event.error === "network") {
        setVoiceStatus("Browser speech recognition requires a working internet connection.");
      } else {
        setVoiceStatus(`Browser voice input error: ${event.error}.`);
      }
      setIsRecording(false);
    };

    recognition.onend = () => {
      setIsRecording(false);
      speechRecognitionRef.current = null;
    };

    recognition.start();
    setIsRecording(true);
    setVoiceStatus("Listening via browser speech recognition... Speak now.");
  } catch (error) {
    console.error("Speech recognition start failed:", error);
    setIsRecording(false);
    setVoiceStatus("Could not start voice input. Please try again.");
  }
};

const startMediaRecording = async () => {
  if (
    typeof navigator === "undefined" ||
    !navigator.mediaDevices ||
    !navigator.mediaDevices.getUserMedia ||
    typeof MediaRecorder === "undefined"
  ) {
    setVoiceStatus("Audio recorder not supported by this browser. Trying browser speech recognition...");
    startBrowserSpeechFallback();
    return;
  }

  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    mediaStreamRef.current = stream;

    const mimeType = getSupportedAudioMimeType();
    const options: MediaRecorderOptions = mimeType ? { mimeType } : {};
    const recorder = new MediaRecorder(stream, options);
    mediaRecorderRef.current = recorder;
    audioChunksRef.current = [];

    recorder.ondataavailable = (event: BlobEvent) => {
      if (event.data && event.data.size > 0) {
        audioChunksRef.current.push(event.data);
      }
    };

    recorder.onstop = () => {
      const blobType = recorder.mimeType || mimeType || "audio/webm";
      const audioBlob = new Blob(audioChunksRef.current, { type: blobType });
      audioChunksRef.current = [];
      uploadRecordedAudio(audioBlob, blobType);
    };

    recorder.onerror = (e) => {
      console.error("MediaRecorder error:", e);
      stopMediaRecording();
      setVoiceStatus("Recording error occurred. Trying browser speech recognition...");
      startBrowserSpeechFallback();
    };

    // Collect audio in 250ms chunks
    recorder.start(250);
    setIsRecording(true);
    setRecordingSeconds(0);
    setVoiceStatus("Listening... Speak your farming question (auto-stops at 15s).");

    // 1-second interval timer
    timerIntervalRef.current = setInterval(() => {
      setRecordingSeconds((prev) => {
        if (prev >= 14) {
          stopMediaRecording();
          return 15;
        }
        return prev + 1;
      });
    }, 1000);

    // 15-second auto-stop timeout
    autoStopTimeoutRef.current = setTimeout(() => {
      stopMediaRecording();
    }, 15000);
  } catch (err: unknown) {
    console.error("Microphone access error:", err);
    setIsRecording(false);
    setRecordingSeconds(0);

    const errorName =
      err instanceof Error
        ? err.name
        : typeof err === "object" && err !== null && "name" in err
          ? String((err as { name: unknown }).name)
          : "";

    if (errorName === "NotAllowedError" || errorName === "PermissionDeniedError") {
      setVoiceStatus("Microphone access denied. Please click the lock or camera/mic icon in your browser address bar to allow microphone access.");
    } else if (errorName === "NotFoundError" || errorName === "DevicesNotFoundError") {
      setVoiceStatus("No microphone found on your device. Please connect a microphone and try again.");
    } else if (errorName === "NotReadableError" || errorName === "TrackStartError") {
      setVoiceStatus("Microphone is currently in use by another application. Please free the device and retry.");
    } else {
      setVoiceStatus("Could not access microphone. Trying browser speech recognition...");
      startBrowserSpeechFallback();
    }
  }
};

function toggleRecording(event: MouseEvent<HTMLButtonElement>): void {
  event.preventDefault();

  if (isRecording) {
    if (mediaRecorderRef.current && mediaRecorderRef.current.state !== "inactive") {
      stopMediaRecording();
      setVoiceStatus("Processing your audio recording...");
    } else if (speechRecognitionRef.current) {
      speechRecognitionRef.current.stop();
      setIsRecording(false);
      setVoiceStatus("Processing your speech...");
    }
    return;
  }

  startMediaRecording();
}

const handleFeedback = async (
  chatId: string,
  msg: ChatMessage,
  rating: "helpful" | "not_helpful"
) => {
  if (msg.feedback === rating || msg.feedback_status === "submitting") {
    return;
  }

  setConversations((prev) =>
    prev.map((c) =>
      c.id === chatId
        ? {
            ...c,
            messages: c.messages.map((m) =>
              m.id === msg.id ? { ...m, feedback_status: "submitting" } : m
            ),
          }
        : c
    )
  );

  try {
    const { sessionId, sessionToken } = await getSessionCredentials();
    const backendUrl = getBackendBaseUrl();

    let resolvedMsgId = msg.db_message_id;

    if (!resolvedMsgId) {
      try {
        const res = await fetch(
          `${backendUrl}/api/conversations/${encodeURIComponent(chatId)}/messages`,
          {
            headers: {
              Authorization: `Bearer ${sessionToken}`,
              "X-Session-ID": sessionId,
            },
          }
        );
        if (res.ok) {
          const data = await res.json();
          const list = data.messages || [];
          const found =
            list.find(
              (item: { role: string; content: string }) =>
                item.role === "assistant" && item.content === msg.answer
            ) || [...list].reverse().find((item: { role: string }) => item.role === "assistant");
          if (found && found.id) {
            resolvedMsgId = found.id;
          }
        }
      } catch (fetchErr) {
        console.warn("Could not lookup message ID from conversation messages:", fetchErr);
      }
    }

    if (!resolvedMsgId) {
      resolvedMsgId = /^\d+$/.test(msg.id) ? Number(msg.id) : 1;
    }

    const response = await fetch(`${backendUrl}/api/feedback`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Authorization: `Bearer ${sessionToken}`,
        "X-Session-ID": sessionId,
        "X-Session-Token": sessionToken,
      },
      body: JSON.stringify({
        conversation_id: chatId,
        message_id: resolvedMsgId,
        rating: rating,
      }),
    });

    if (!response.ok) {
      console.warn(`Feedback submission failed with status ${response.status}`);
      setConversations((prev) =>
        prev.map((c) =>
          c.id === chatId
            ? {
                ...c,
                messages: c.messages.map((m) =>
                  m.id === msg.id ? { ...m, feedback_status: "error" } : m
                ),
              }
            : c
        )
      );
      return;
    }

    setConversations((prev) =>
      prev.map((c) =>
        c.id === chatId
          ? {
              ...c,
              messages: c.messages.map((m) =>
                m.id === msg.id
                  ? {
                      ...m,
                      feedback: rating,
                      feedback_status: "submitted",
                      db_message_id: resolvedMsgId,
                    }
                  : m
              ),
            }
          : c
      )
    );
  } catch (err) {
    console.error("Feedback error:", err);
    setConversations((prev) =>
      prev.map((c) =>
        c.id === chatId
          ? {
              ...c,
              messages: c.messages.map((m) =>
                m.id === msg.id ? { ...m, feedback_status: "error" } : m
              ),
            }
          : c
      )
    );
  }
};

  return (
  <main className="farm-app chat-layout">
    <aside className="chat-sidebar">
      <button
        type="button"
        className="new-chat-button"
        onClick={startNewChat}
      >
        ＋ New Chat
      </button>

      <h3 className="history-heading">Your conversations</h3>

      <div className="chat-history">
        {conversations.map((chat) => (
          <button
            type="button"
            key={chat.id}
            className={`history-item ${
              chat.id === activeConversationId ? "active" : ""
            }`}
            onClick={() => setActiveConversationId(chat.id)}
            title={chat.title}
          >
            <span>💬</span>
            <span className="history-title">
              {chat.title || "New chat"}
            </span>
          </button>
        ))}
      </div>

      <div className="sidebar-footer">
        🌾 FarmSaathi
        <small>Your farming companion</small>
      </div>
    </aside>

    <div className="app-main">
      <header className="topbar">
        <Link className="brand" href="/">
          <span className="brand-icon">🌾</span>
          <span>
            <strong>FarmSaathi</strong>
            <small>AI SMART FARMING ASSISTANT</small>
          </span>
        </Link>

        <div className="header-right">
          <Link href="/admin" className="admin-link-header" title="Admin Panel">
            ⚙️ Admin
          </Link>
          <span className={`online-status ${!isOnline ? "offline" : ""}`}>
            <span className={`status-dot ${!isOnline ? "offline" : ""}`} />
            {isOnline ? "Your farming companion" : "Offline — reconnect to ask new questions"}
          </span>
          <label className="language-select">
            <span>🌐</span>
            <select
              value={language}
              onChange={(e) => setLanguage(e.target.value)}
              aria-label="Choose language"
            >
              <option>English</option>
              <option>Marathi</option>
              <option>Hindi</option>
              <option>Kannada</option>
            </select>
          </label>
        </div>
      </header>

      {!isOnline && (
        <div className="offline-banner" role="alert">
          <span>⚠️</span> <span>Offline — reconnect to ask new questions</span>
        </div>
      )}

      {messages.length === 0 && (
  <section className="hero">
        <div className="hero-copy">
          <span className="eyebrow">
            <span>✳</span> YOUR DIGITAL FARMING PARTNER
          </span>

          <h1>
            {words.greeting.split(",")[0]}
            <br />
            <span>{words.greeting.split(",").slice(1).join(",").trim()}</span>
          </h1>

          <p>{words.subtitle}</p>

          <div className="hero-features">
            <span>✓ Easy to use</span>
            <span>✓ Multilingual support</span>
            <span>✓ Farmer focused</span>
          </div>
        </div>

        <div className="hero-art" aria-label="Illustration of a farm">
          <div className="sun" />
          <div className="hill hill-back" />
          <div className="hill hill-front" />
          <div className="farm-plant plant-one">🌱</div>
          <div className="farm-plant plant-two">🌿</div>
          <div className="farm-plant plant-three">🌾</div>
          <div className="farm-label">Growing a better tomorrow</div>
        </div>
      </section>
      )}

<section className={`question-section ${messages.length > 0 ? "chat-mode" : ""}`}>
        <div className="section-heading">
          <div>
            <span className="eyebrow">LET&apos;S SOLVE IT TOGETHER</span>
            <h2>How can we help your farm?</h2>
            <p>Type your question or choose a topic below to get started.</p>
          </div>
          <span className="help-icon">✳</span>
        </div>

        <form
          className="question-box"
          onSubmit={(e) => {
            e.preventDefault();
            askQuestion();
          }}
        >
          <div className="question-input-row">
            <span className="input-icon">✧</span>
            <input
              value={question}
              onChange={(e) => setQuestion(e.target.value)}
              placeholder={words.question}
              aria-label="Your farming question"
            />
            <button
              className={`voice-button prominent-mic ${isRecording ? "recording" : ""}`}
              type="button"
              disabled={isTranscribing || !isOnline}
              title={
                !isOnline
                  ? "Offline — reconnect to ask new questions"
                  : isRecording
                    ? "Stop recording"
                    : isTranscribing
                      ? "Transcribing speech..."
                      : "Start voice input"
              }
              aria-label="Farmer voice input"
              onClick={toggleRecording}
            >
              {isTranscribing ? (
                <>⏳ <span>Transcribing...</span></>
              ) : isRecording ? (
                <>🔴 <span>Stop ({15 - recordingSeconds}s)</span></>
              ) : (
                <>🎙️ <span>Speak</span></>
              )}
            </button>
          </div>
          {voiceStatus && (
            <p className="voice-status" role="status" aria-live="polite">
              {voiceStatus}
            </p>
          )}
          <div className="question-footer">
            <span>🌐 Response language: {language}</span>
            <button
              className="ask-button"
              type="submit"
              disabled={!isOnline}
              title={!isOnline ? "Offline — reconnect to ask new questions" : words.ask}
            >
              {isOnline ? (
                <>{words.ask} <span>→</span></>
              ) : (
                <>Offline</>
              )}
            </button>
          </div>
        </form>

       

<div className="chat-messages" aria-live="polite">
  {messages.map((message) => (
    <div className="chat-turn" key={message.id}>
      <div className="user-message">
        <div className="chat-avatar user-avatar">You</div>
        <div className="chat-message-content">
          <p>{message.question}</p>
        </div>
      </div>

      <div className="assistant-message">
        <div className="chat-avatar assistant-avatar">🌾</div>
        <div className="chat-message-content">
          {(() => {
  const weather = extractWeatherData(message.answer);
  const mandi = extractMandiData(message.answer);

  const guidanceIndex = message.answer.lastIndexOf("Irrigation Guidance");
  const guidance =
    guidanceIndex >= 0
      ? message.answer.slice(guidanceIndex)
      : "";

  const weatherText = weather
    ? message.answer.slice(
        message.answer.indexOf("Open-Meteo forecast"),
        message.answer.indexOf("{")
      ).trim()
    : "";

  const formatPrice = (value?: string | number) => {
    if (value === undefined || value === null) return "—";
    return `₹${Number(value).toLocaleString("en-IN")}`;
  };

  return (
    <div className="formatted-answer">
      {weather && (
        <div className="weather-card">
          <h3>🌤️ Farm Weather Report</h3>
          <p>{weatherText}</p>

          <div className="weather-stats">
            <div className="weather-stat">
              <span>🌡️ Temperature</span>
              <strong>{weather.current?.temperature_2m ?? "—"}°C</strong>
            </div>

            <div className="weather-stat">
              <span>💧 Humidity</span>
              <strong>{weather.current?.relative_humidity_2m ?? "—"}%</strong>
            </div>

            <div className="weather-stat">
              <span>🌧️ Rain probability</span>
              <strong>
                {weather.daily?.precipitation_probability_max?.[0] ?? "—"}%
              </strong>
            </div>

            <div className="weather-stat">
              <span>🌦️ Expected rainfall</span>
              <strong>
                {weather.daily?.precipitation_sum?.[0] ?? "—"} mm
              </strong>
            </div>
          </div>

          <h4>📅 Three-day forecast</h4>

          <div className="forecast-list">
            {(weather.daily?.time ?? []).map((date, index) => (
              <div className="forecast-row" key={date}>
                <span>{date}</span>
                <span>
                  {weather.daily?.precipitation_probability_max?.[index] ?? "—"}%
                  rain
                </span>
                <strong>
                  {weather.daily?.temperature_2m_max?.[index] ?? "—"}°C /
                  {weather.daily?.temperature_2m_min?.[index] ?? "—"}°C
                </strong>
              </div>
            ))}
          </div>

          {guidance && (
            <div className="farm-guidance">
              <h4>🌱 Irrigation Guidance</h4>
              <p>{guidance}</p>
            </div>
          )}
        </div>
      )}

      {mandi && (
        <div className="mandi-card">
          <h3>🍅 Mandi Market Prices</h3>

          {mandi.map((record, index) => (
            <div className="mandi-record" key={index}>
              <p>{record.market}, {record.district}, {record.state}</p>

              <h2>{formatPrice(record.modal_price)}</h2>
              <span>Modal price</span>

             <div className="mandi-price-range">
  <div>
    <span>Min. Price</span>
    <strong>{formatPrice(record.min_price)}</strong>
  </div>
  <div>
    <span>Max. Price</span>
    <strong>{formatPrice(record.max_price)}</strong>
  </div>
</div>

              <p>
                Commodity: {record.commodity} · Variety: {record.variety}
              </p>
              <p>Arrival date: {record.arrival_date}</p>
              <small>Price unit: As reported by the source</small>
            </div>
          ))}
        </div>
      )}

      {!weather && !mandi && <p>{message.answer}</p>}
    </div>
  );
})()}

          {message.answer !== "Understanding your farming question..." && (
            <div className="message-actions-row">
              <button
                type="button"
                className="speak-answer-button"
                disabled={speakingMessageId === message.id}
                onClick={() => speakAnswer(message)}
              >
                {speakingMessageId === message.id ? "🔊 Speaking..." : "🔊 Speak answer"}
              </button>

              <div className="feedback-buttons-group" role="group" aria-label="Response rating">
                <button
                  type="button"
                  className={`feedback-btn thumbs-up ${message.feedback === "helpful" ? "active" : ""}`}
                  disabled={message.feedback_status === "submitting" || message.feedback === "helpful"}
                  onClick={() => handleFeedback(activeConversationId, message, "helpful")}
                  title="Helpful response"
                  aria-label="Thumbs up - this answer was helpful"
                >
                  👍 Helpful
                </button>
                <button
                  type="button"
                  className={`feedback-btn thumbs-down ${message.feedback === "not_helpful" ? "active" : ""}`}
                  disabled={message.feedback_status === "submitting" || message.feedback === "not_helpful"}
                  onClick={() => handleFeedback(activeConversationId, message, "not_helpful")}
                  title="Not helpful response"
                  aria-label="Thumbs down - this answer was not helpful"
                >
                  👎 Not helpful
                </button>
                {message.feedback_status === "submitted" && (
                  <span className="feedback-confirmation" role="status">
                    ✓ Feedback saved
                  </span>
                )}
                {message.feedback_status === "error" && (
                  <span className="feedback-error" role="status">
                    Could not save feedback
                  </span>
                )}
              </div>
            </div>
          )}
          {message.source && (
            <p className="citation">
              Source:{" "}
              {message.source_url ? (
                <a
                  href={message.source_url}
                  target="_blank"
                  rel="noreferrer"
                >
                  {message.source}
                </a>
              ) : (
                message.source
              )}
            </p>
          )}
          {message.source_metadata && (
            <p className="citation">
              {[
                message.source_metadata.geographic_scope,
                message.source_metadata.content_type,
                message.source_metadata.source_note,
              ]
                .filter(Boolean)
                .join(" · ")}
            </p>
          )}
        </div>
      </div>
    </div>
  ))}
</div>

      </section>
    

      {messages.length === 0 && (
  <section className="topics-section">
        <div className="topics-heading">
          <div>
            <h2>Explore farming topics</h2>
            <p>Quick help for everyday farming decisions.</p>
          </div>
          <span className="topic-count">04 TOPICS</span>
        </div>

        <div className="topic-grid">
          {suggestions.map((item, index) => (
            <button
              className="topic-card"
              key={item.title}
              onClick={() => askQuestion(item.text)}
            >
              <span className={`topic-icon topic-${index}`}>
                {item.icon}
              </span>
              <span className="topic-title">{item.title}</span>
              <span className="topic-description">{item.text}</span>
              <span className="topic-arrow">↗</span>
            </button>
          ))}
        </div>
      </section>
      )}

      <footer className="footer">
        <span>🌾 FarmSaathi</span>
        <span>Technology for farmers. Guidance for growth.</span>
      </footer>
      </div>
    </main>
  );
}

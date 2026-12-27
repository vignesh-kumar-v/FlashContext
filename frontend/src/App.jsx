import { useState, useRef, useEffect, useCallback } from "react";
import katex from "katex";
import "katex/dist/katex.min.css";

const isHttps = window.location.protocol === "https:";
const wsProto = isHttps ? "wss" : "ws";
const rawWs = import.meta.env.VITE_API_WS;
const API_WS = rawWs
  ? rawWs.startsWith("/")
    ? `${wsProto}://${window.location.host}${rawWs}`
    : rawWs
  : `${wsProto}://${window.location.hostname}:8000/ws`;
const API_HTTP =
  import.meta.env.VITE_API_HTTP ||
  `${isHttps ? "https" : "http"}://${window.location.hostname}:8000`;

function generateId() {
  return Math.random().toString(36).slice(2, 10);
}

const STEP_LABELS = {
  extracting_keywords: "Extracting keywords",
  fetching_papers: "Searching ArXiv",
  downloading_pdfs: "Downloading relevant papers",
  initializing_qdrant: "Initializing vector DB",
  chunking_storing: "Chunking & embedding",
  searching_qdrant: "Searching knowledge base",
  reranking: "Reranking sources",
  generating_response: "Generating answer",
  done: "Done",
  error: "Error",
};

const STEP_ICONS = {
  extracting_keywords: "🔍",
  fetching_papers: "📚",
  downloading_pdfs: "⬇️",
  initializing_qdrant: "🗄️",
  chunking_storing: "🧩",
  searching_qdrant: "🔎",
  reranking: "🎯",
  generating_response: "✍️",
  done: "✅",
  error: "❌",
};

function renderContent(text) {
  if (!text) return text;
  const parts = [];
  let remaining = text;
  let key = 0;

  while (remaining.length > 0) {
    const codeMatch = remaining.match(/```([\w+-]*)\n?([\s\S]*?)```/);
    if (!codeMatch) {
      parts.push(<span key={key++}>{renderMarkdown(remaining)}</span>);
      break;
    }

    if (codeMatch.index > 0) {
      parts.push(<span key={key++}>{renderMarkdown(remaining.slice(0, codeMatch.index))}</span>);
    }

    const lang = codeMatch[1] || "plaintext";
    const code = codeMatch[2].replace(/\n$/, "");
    parts.push(<CodeBlock key={key++} language={lang} code={code} />);

    remaining = remaining.slice(codeMatch.index + codeMatch[0].length);
  }

  return parts;
}

function renderMarkdown(text) {
  if (!text) return text;
  const lines = text.split("\n");
  const elements = [];
  let key = 0;
  let i = 0;

  while (i < lines.length) {
    const line = lines[i];

    // Heading
    const headingMatch = line.match(/^(#{1,3})\s+(.+)/);
    if (headingMatch) {
      const level = headingMatch[1].length;
      const content = headingMatch[2];
      const sizes = { 1: "text-lg", 2: "text-base", 3: "text-sm" };
      const margins = { 1: "mt-4 mb-2", 2: "mt-3 mb-1.5", 3: "mt-2 mb-1" };
      elements.push(
        <div key={key++} className={`${margins[level]} ${sizes[level]} font-semibold text-gray-100`}>
          {renderInlineMarkdown(content)}
        </div>
      );
      i++;
      continue;
    }

    // Numbered list
    const numberedMatch = line.match(/^(\d+)\.\s+(.+)/);
    if (numberedMatch) {
      const items = [];
      while (i < lines.length) {
        const m = lines[i].match(/^(\d+)\.\s+(.+)/);
        if (!m) break;
        items.push(m[2]);
        i++;
      }
      elements.push(
        <ol key={key++} className="list-decimal list-inside space-y-1 my-2 text-sm text-gray-200">
          {items.map((item, idx) => (
            <li key={idx} className="pl-1">{renderInlineMarkdown(item)}</li>
          ))}
        </ol>
      );
      continue;
    }

    // Bullet list
    const bulletMatch = line.match(/^[\*\-]\s+(.+)/);
    if (bulletMatch) {
      const items = [];
      while (i < lines.length) {
        const m = lines[i].match(/^[\*\-]\s+(.+)/);
        if (!m) break;
        items.push(m[1]);
        i++;
      }
      elements.push(
        <ul key={key++} className="list-disc list-inside space-y-1 my-2 text-sm text-gray-200">
          {items.map((item, idx) => (
            <li key={idx} className="pl-1">{renderInlineMarkdown(item)}</li>
          ))}
        </ul>
      );
      continue;
    }

    // Empty line
    if (line.trim() === "") {
      elements.push(<div key={key++} className="h-2" />);
      i++;
      continue;
    }

    // Regular paragraph
    elements.push(
      <p key={key++} className="text-sm text-gray-200 leading-relaxed">
        {renderInlineMarkdown(line)}
      </p>
    );
    i++;
  }

  return elements;
}

function renderInlineMarkdown(text) {
  if (!text) return text;
  const parts = [];
  let remaining = text;
  let key = 0;

  while (remaining.length > 0) {
    // Bold
    const boldMatch = remaining.match(/\*\*(.+?)\*\*/);
    // Italic (but not bullet)
    const italicMatch = remaining.match(/(?<!\*)\*(?!\*)(.+?)\*(?!\*)/);
    // Inline code
    const codeMatch = remaining.match(/`([^`]+)`/);

    const matches = [boldMatch, italicMatch, codeMatch].filter(Boolean);
    const firstMatch = matches.reduce((earliest, m) =>
      !earliest || m.index < earliest.index ? m : earliest, null);

    if (!firstMatch) {
      parts.push(<span key={key++}>{renderLatex(remaining)}</span>);
      break;
    }

    if (firstMatch.index > 0) {
      parts.push(<span key={key++}>{renderLatex(remaining.slice(0, firstMatch.index))}</span>);
    }

    if (firstMatch === boldMatch) {
      parts.push(<strong key={key++} className="font-semibold text-gray-100">{renderLatex(boldMatch[1])}</strong>);
    } else if (firstMatch === italicMatch) {
      parts.push(<em key={key++} className="italic text-gray-300">{renderLatex(italicMatch[1])}</em>);
    } else if (firstMatch === codeMatch) {
      parts.push(
        <code key={key++} className="font-mono text-xs bg-gray-800/70 text-rose-300 px-1.5 py-0.5 rounded">
          {codeMatch[1]}
        </code>
      );
    }

    remaining = remaining.slice(firstMatch.index + firstMatch[0].length);
  }

  return parts;
}

function renderLatex(text) {
  if (!text) return text;
  const hasLatex = text.includes("$") || text.includes("\\(") || text.includes("\\[");
  if (!hasLatex) return text;
  const parts = [];
  let remaining = text;
  let key = 0;
  let iterations = 0;
  const MAX_ITERATIONS = 500;

  while (remaining.length > 0 && iterations < MAX_ITERATIONS) {
    iterations++;
    const displayDollar = remaining.match(/\$\$([\s\S]*?)\$\$/);
    const inlineDollar = remaining.match(/(?<!\$)\$(?!\$)(?!\s)(?![\d.,]+\$)([^$\n]*?[^\s$])\$(?!\$|\d)/);
    const displayBracket = remaining.match(/\\\[([\s\S]*?)\\\]/);
    const inlineBracket = remaining.match(/\\\(([\s\S]*?)\\\)/);

    const matches = [
      { match: displayDollar, isDisplay: true },
      { match: inlineDollar, isDisplay: false },
      { match: displayBracket, isDisplay: true },
      { match: inlineBracket, isDisplay: false },
    ].filter(m => m.match);

    if (matches.length === 0) {
      parts.push(<span key={key++}>{remaining}</span>);
      break;
    }

    const first = matches.reduce((earliest, m) =>
      !earliest || m.match.index < earliest.match.index ? m : earliest);

    const { match, isDisplay } = first;

    if (match.index > 0) {
      parts.push(<span key={key++}>{remaining.slice(0, match.index)}</span>);
    }

    try {
      const html = katex.renderToString(match[1], {
        displayMode: isDisplay,
        throwOnError: false,
        trust: false,
        maxExpand: 1000,
      });
      parts.push(
        <span
          key={key++}
          className={isDisplay ? "block text-center my-3" : ""}
          dangerouslySetInnerHTML={{ __html: html }}
        />
      );
    } catch {
      parts.push(<span key={key++} className="font-mono text-sm">{match[0]}</span>);
    }

    remaining = remaining.slice(match.index + match[0].length);
  }

  if (iterations >= MAX_ITERATIONS) {
    parts.push(<span key={key++}>{remaining}</span>);
  }

  return parts;
}

function CodeBlock({ language, code }) {
  const [copied, setCopied] = useState(false);
  const copyTimeoutRef = useRef(null);

  useEffect(() => () => clearTimeout(copyTimeoutRef.current), []);

  const handleCopy = () => {
    navigator.clipboard
      .writeText(code)
      .then(() => {
        setCopied(true);
        clearTimeout(copyTimeoutRef.current);
        copyTimeoutRef.current = setTimeout(() => setCopied(false), 2000);
      })
      .catch(() => {});
  };

  return (
    <div className="my-3 rounded-xl overflow-hidden border border-gray-700/50">
      <div className="flex items-center justify-between px-4 py-2 bg-gray-800/80">
        <span className="text-xs text-gray-500 font-mono">{language}</span>
        <button
          type="button"
          aria-label={copied ? "Code copied" : "Copy code"}
          onClick={handleCopy}
          className="flex items-center gap-1.5 text-xs text-gray-500 hover:text-gray-200 transition-colors"
        >
          {copied ? (
            <>
              <svg className="w-3.5 h-3.5 text-emerald-400" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2}>
                <path strokeLinecap="round" strokeLinejoin="round" d="M5 13l4 4L19 7" />
              </svg>
              <span className="text-emerald-400">Copied</span>
            </>
          ) : (
            <>
              <svg className="w-3.5 h-3.5" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2}>
                <path strokeLinecap="round" strokeLinejoin="round" d="M8 16H6a2 2 0 01-2-2V6a2 2 0 012-2h8a2 2 0 012 2v2m-6 12h8a2 2 0 002-2v-8a2 2 0 00-2-2h-8a2 2 0 00-2 2v8a2 2 0 002 2z" />
              </svg>
              <span>Copy</span>
            </>
          )}
        </button>
      </div>
      <pre className="px-4 py-3 bg-gray-900/60 overflow-x-auto text-xs leading-relaxed">
        <code className="font-mono text-gray-300">{code}</code>
      </pre>
    </div>
  );
}

function SourceList({ sources }) {
  if (!sources || sources.length === 0) return null;

  return (
    <div className="mt-2 space-y-1">
      <p className="text-xs text-gray-500 font-medium mb-1">
        Sources
        {sources[0]?.reranker && sources[0].reranker !== "none" && (
          <span className="ml-1.5 text-gray-600">
            · reranked by {sources[0].reranker}
          </span>
        )}
      </p>
      {sources.map((s, i) => {
        // vector_rank is the position this chunk held before reranking, so a
        // positive delta means the cross-encoder pulled it up the list.
        const promotion =
          typeof s.vector_rank === "number" ? s.vector_rank - i : 0;
        return (
          <div
            key={i}
            className="glass rounded-lg px-3 py-1.5 text-xs flex items-center justify-between gap-2"
          >
            <span className="text-gray-300 truncate min-w-0">
              <span className="text-gray-600 mr-1.5">[{i + 1}]</span>
              {s.title}
              {s.section && s.section !== "Unknown" && (
                <span className="text-gray-600"> · {s.section}</span>
              )}
            </span>
            <span className="flex items-center gap-1.5 shrink-0">
              {promotion > 0 && (
                <span
                  className="text-emerald-400/80 font-mono"
                  title={`Promoted ${promotion} place${promotion > 1 ? "s" : ""} by reranking`}
                >
                  ↑{promotion}
                </span>
              )}
              <span className="text-rose-400 font-mono">
                {typeof s.score === "number" ? s.score.toFixed(3) : "—"}
              </span>
            </span>
          </div>
        );
      })}
    </div>
  );
}

const STORAGE_KEY_SESSIONS = "flashcontext.sessions.v1";
const STORAGE_KEY_ACTIVE = "flashcontext.activeSession.v1";

function formatSessionTitle(text, maxLen = 42) {
  if (typeof text !== "string") return "";
  const cleaned = text.replace(/\s+/g, " ").trim();
  if (!cleaned) return "";
  const capitalized = cleaned.charAt(0).toUpperCase() + cleaned.slice(1);
  if (capitalized.length <= maxLen) return capitalized;
  const sliced = capitalized.slice(0, maxLen);
  const lastSpace = sliced.lastIndexOf(" ");
  const trimmed = lastSpace > maxLen * 0.6 ? sliced.slice(0, lastSpace) : sliced;
  return `${trimmed.replace(/[.,;:!?-]+$/, "")}…`;
}

function getSessionTitle(session) {
  if (!session) return "New session";
  if (typeof session.title === "string" && session.title.trim()) {
    return session.title.trim();
  }
  const firstUserMsg = session.messages?.find(
    (m) => m?.role === "user" && typeof m.content === "string" && m.content.trim()
  );
  if (firstUserMsg) {
    return formatSessionTitle(firstUserMsg.content);
  }
  return "New session";
}

function createSession() {
  return {
    id: generateId(),
    title: "",
    messages: [],
    dbReady: false,
    showWelcome: true,
  };
}

function loadPersistedState() {
  try {
    const raw = localStorage.getItem(STORAGE_KEY_SESSIONS);
    if (raw) {
      const parsed = JSON.parse(raw);
      if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
        const valid = {};
        for (const [id, entry] of Object.entries(parsed)) {
          if (
            entry &&
            typeof entry === "object" &&
            typeof entry.id === "string" &&
            Array.isArray(entry.messages)
          ) {
            const firstUserMsg = entry.messages.find(
              (m) => m?.role === "user" && typeof m.content === "string" && m.content.trim()
            );
            const title =
              typeof entry.title === "string" && entry.title.trim()
                ? entry.title.trim()
                : firstUserMsg
                  ? formatSessionTitle(firstUserMsg.content)
                  : "";
            valid[id] = {
              id: entry.id,
              title,
              messages: entry.messages,
              dbReady: Boolean(entry.dbReady),
              showWelcome:
                typeof entry.showWelcome === "boolean"
                  ? entry.showWelcome
                  : entry.messages.length === 0,
            };
          }
        }
        const ids = Object.keys(valid);
        if (ids.length > 0) {
          const savedActive = localStorage.getItem(STORAGE_KEY_ACTIVE);
          const active = savedActive && savedActive in valid ? savedActive : ids[0];
          return { sessions: valid, activeSession: active };
        }
      }
    }
  } catch {
    // Ignore malformed or unavailable localStorage and start fresh.
  }
  const initial = createSession();
  return { sessions: { [initial.id]: initial }, activeSession: initial.id };
}

export default function App() {
  const initialStateRef = useRef(null);
  if (!initialStateRef.current) {
    initialStateRef.current = loadPersistedState();
  }
  const [sessions, setSessions] = useState(initialStateRef.current.sessions);
  const [activeSession, setActiveSession] = useState(
    initialStateRef.current.activeSession
  );
  const [input, setInput] = useState("");
  const [status, setStatus] = useState("idle");
  const [progress, setProgress] = useState(null);
  const [streamingText, setStreamingText] = useState("");
  const [error, setError] = useState(null);
  const wsRef = useRef(null);
  const chatRef = useRef(null);
  const inputRef = useRef(null);
  const streamedTextRef = useRef("");

  const session = sessions[activeSession];
  const sessionId = activeSession;

  useEffect(() => {
    try {
      localStorage.setItem(STORAGE_KEY_SESSIONS, JSON.stringify(sessions));
      localStorage.setItem(STORAGE_KEY_ACTIVE, activeSession);
    } catch {
      // Ignore quota or privacy-mode storage errors.
    }
  }, [sessions, activeSession]);

  useEffect(() => {
    let cancelled = false;
    fetch(`${API_HTTP}/sessions`)
      .then((r) => (r.ok ? r.json() : null))
      .then((items) => {
        if (cancelled || !Array.isArray(items) || items.length === 0) return;
        setSessions((prev) => {
          let changed = false;
          const next = { ...prev };
          for (const item of items) {
            const id = item?.session_id;
            if (typeof id !== "string" || !id) continue;
            const remoteTitle =
              typeof item?.title === "string" && item.title.trim()
                ? formatSessionTitle(item.title)
                : "";
            if (id in next) {
              const updates = {};
              if (!next[id].dbReady) updates.dbReady = true;
              if (!next[id].title && remoteTitle) updates.title = remoteTitle;
              if (Object.keys(updates).length > 0) {
                next[id] = { ...next[id], ...updates };
                changed = true;
              }
            } else {
              next[id] = {
                id,
                title: remoteTitle,
                messages: [],
                dbReady: true,
                showWelcome: false,
              };
              changed = true;
            }
          }
          return changed ? next : prev;
        });
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, []);

  const updateSession = useCallback((updater) => {
    setSessions((prev) => ({
      ...prev,
      [activeSession]: { ...prev[activeSession], ...updater },
    }));
  }, [activeSession]);

  const newSession = useCallback(() => {
    if (status !== "idle") return;
    const s = createSession();
    setSessions((prev) => ({ ...prev, [s.id]: s }));
    setActiveSession(s.id);
    setInput("");
    setProgress(null);
    setStreamingText("");
    setError(null);
  }, [status]);

  const switchSession = useCallback((id) => {
    if (status !== "idle" || id === activeSession) return;
    setActiveSession(id);
    setInput("");
    setProgress(null);
    setStreamingText("");
    setError(null);
  }, [status, activeSession]);

  const removeSessionsFromState = useCallback((ids) => {
    const idSet = new Set(ids);
    const remaining = {};
    const removed = {};
    for (const [k, v] of Object.entries(sessions)) {
      if (idSet.has(k)) {
        removed[k] = v;
      } else {
        remaining[k] = v;
      }
    }
    const remainingIds = Object.keys(remaining);
    const prevActive = activeSession;

    if (remainingIds.length === 0) {
      const fresh = createSession();
      setSessions({ [fresh.id]: fresh });
      setActiveSession(fresh.id);
      setInput("");
      setProgress(null);
      setStreamingText("");
      return { removed, prevActive, createdFreshId: fresh.id };
    }

    setSessions(remaining);
    if (idSet.has(activeSession)) {
      setActiveSession(remainingIds[0]);
      setInput("");
      setProgress(null);
      setStreamingText("");
    }
    return { removed, prevActive, createdFreshId: null };
  }, [sessions, activeSession]);

  const restoreSessions = useCallback(({ removed, prevActive, createdFreshId }) => {
    if (!removed || Object.keys(removed).length === 0) return;
    setSessions((prev) => {
      const next = { ...prev };
      if (
        createdFreshId &&
        next[createdFreshId] &&
        next[createdFreshId].messages.length === 0 &&
        !next[createdFreshId].dbReady
      ) {
        delete next[createdFreshId];
      }
      for (const [k, v] of Object.entries(removed)) {
        if (!(k in next)) next[k] = v;
      }
      return next;
    });
    if (prevActive in removed) {
      setActiveSession(prevActive);
    }
  }, []);

  const deleteSession = useCallback(async (id) => {
    if (status !== "idle") return;
    const snapshot = removeSessionsFromState([id]);
    setError(null);
    try {
      const res = await fetch(`${API_HTTP}/sessions/${encodeURIComponent(id)}`, {
        method: "DELETE",
      });
      if (!res.ok) {
        throw new Error(`HTTP ${res.status}`);
      }
    } catch (err) {
      restoreSessions(snapshot);
      setError(`Failed to delete session "${id}" (${err?.message || "network error"}). Session restored.`);
    }
  }, [status, removeSessionsFromState, restoreSessions]);

  const deleteSessions = useCallback(async (ids) => {
    if (status !== "idle" || ids.length === 0) return;
    const uniqueIds = [...new Set(ids)];
    const snapshot = removeSessionsFromState(uniqueIds);
    setError(null);
    try {
      const res = await fetch(`${API_HTTP}/sessions/delete`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ session_ids: uniqueIds }),
      });
      if (!res.ok) {
        throw new Error(`HTTP ${res.status}`);
      }
    } catch (err) {
      restoreSessions(snapshot);
      setError(`Failed to delete ${uniqueIds.length} session(s) (${err?.message || "network error"}). Sessions restored.`);
    }
  }, [status, removeSessionsFromState, restoreSessions]);

  useEffect(() => {
    chatRef.current?.scrollTo({ top: chatRef.current.scrollHeight, behavior: "smooth" });
  }, [session?.messages, streamingText, progress]);

  useEffect(() => {
    if (status === "idle" && session?.dbReady) {
      inputRef.current?.focus();
    }
  }, [status, session?.dbReady]);

  // Append to whichever session sent the message, reading the freshest state.
  // Rebuilding the array from a captured `session` would drop anything that
  // landed while the request was in flight.
  const appendMessage = useCallback((targetId, message) => {
    setSessions((prev) => {
      const target = prev[targetId];
      if (!target) return prev;
      const shouldSetTitle =
        !target.title && message?.role === "user" && typeof message.content === "string";
      return {
        ...prev,
        [targetId]: {
          ...target,
          title: shouldSetTitle ? formatSessionTitle(message.content) : target.title,
          messages: [...target.messages, message],
        },
      };
    });
  }, []);

  const sendMessage = useCallback(
    (type, query) => {
      if (!query.trim() || status !== "idle") return;

      const targetId = activeSession;
      appendMessage(targetId, { id: generateId(), role: "user", content: query });
      updateSession({ showWelcome: false });

      setInput("");
      setStatus(type === "scrape" ? "scraping" : "querying");
      setProgress(null);
      streamedTextRef.current = "";
      setStreamingText("");

      let settled = false;
      const ws = new WebSocket(API_WS);
      wsRef.current = ws;

      const finish = () => {
        settled = true;
        if (wsRef.current === ws) {
          wsRef.current = null;
        }
        setStatus("idle");
        setProgress(null);
        streamedTextRef.current = "";
        setStreamingText("");
      };

      ws.onopen = () => {
        if (wsRef.current !== ws) {
          ws.close();
          return;
        }
        ws.send(JSON.stringify({ type, query, session_id: targetId }));
      };

      ws.onmessage = (e) => {
        if (wsRef.current !== ws) return;
        let data;
        try {
          data = JSON.parse(e.data);
        } catch {
          return;
        }

        if (data.token) {
          streamedTextRef.current += data.token;
          setStreamingText(streamedTextRef.current);
          return;
        }

        if (data.status === "PROGRESS") {
          setProgress(data.progress);
          return;
        }

        if (data.status === "SUCCESS") {
          if (type === "scrape") {
            setSessions((prev) =>
              prev[targetId] ? { ...prev, [targetId]: { ...prev[targetId], dbReady: true } } : prev
            );
            appendMessage(targetId, {
              id: generateId(),
              role: "assistant",
              content:
                "Papers fetched and indexed. You can now ask questions about this topic.",
              sources: null,
            });
          } else {
            const result = data.result || {};
            appendMessage(targetId, {
              id: generateId(),
              role: "assistant",
              content: result.answer || streamedTextRef.current,
              sources: result.sources || [],
            });
          }
          finish();
          ws.close();
          return;
        }

        if (data.status === "FAILURE" || data.status === "ERROR") {
          appendMessage(targetId, {
            id: generateId(),
            role: "assistant",
            content: `Error: ${data.result?.error || "Something went wrong"}`,
            sources: null,
          });
          finish();
          ws.close();
        }
      };

      ws.onerror = () => {
        if (wsRef.current !== ws) return;
        if (!settled) {
          appendMessage(targetId, {
            id: generateId(),
            role: "assistant",
            content: "Connection error. Is the backend running?",
            sources: null,
          });
          finish();
        }
        ws.close();
      };

      ws.onclose = () => {
        if (wsRef.current !== ws) return;
        if (!settled) {
          appendMessage(targetId, {
            id: generateId(),
            role: "assistant",
            content: "Connection closed unexpectedly.",
            sources: null,
          });
          finish();
        }
      };
    },
    [status, activeSession, appendMessage, updateSession]
  );

  // Don't leave a socket open when the tab unmounts mid-answer.
  useEffect(() => () => wsRef.current?.close(), []);

  const handleScrape = () => sendMessage("scrape", input);
  const handleQuery = () => sendMessage("query", input);
  const handleKeyDown = (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      session.dbReady ? handleQuery() : handleScrape();
    }
  };

  return (
    <div className="h-screen flex flex-col overflow-hidden">
      <Header
        sessionId={sessionId}
        dbReady={session.dbReady}
        onNewSession={newSession}
        sessions={sessions}
        activeSession={activeSession}
        onSwitchSession={switchSession}
        onDeleteSession={deleteSession}
        onDeleteSessions={deleteSessions}
        busy={status !== "idle"}
      />
      <ChatArea
        messages={session.messages}
        status={status}
        progress={progress}
        chatRef={chatRef}
        showWelcome={session.showWelcome}
        streamingText={streamingText}
        error={error}
        onDismissError={() => setError(null)}
        onSelectSuggestion={(suggestion) => {
          setInput(suggestion);
          inputRef.current?.focus();
        }}
      />
      <InputBar
        input={input}
        setInput={setInput}
        onSend={session.dbReady ? handleQuery : handleScrape}
        onKeyDown={handleKeyDown}
        status={status}
        dbReady={session.dbReady}
        inputRef={inputRef}
      />
    </div>
  );
}

function BrandLogo({ size = "md", className = "" }) {
  const sizes = {
    sm: "w-8 h-8 rounded-lg",
    md: "w-9 h-9 rounded-xl",
    lg: "w-20 h-20 rounded-2xl shadow-[0_0_32px_rgba(244,63,94,0.28)]",
  };
  return (
    <img
      src="/logo.png"
      alt="FlashContext"
      className={`${sizes[size] || sizes.md} object-cover select-none shrink-0 ${className}`}
      draggable={false}
    />
  );
}

function Header({
  sessionId,
  dbReady,
  onNewSession,
  sessions,
  activeSession,
  onSwitchSession,
  onDeleteSession,
  onDeleteSessions,
  busy,
}) {
  const [open, setOpen] = useState(false);
  const [selectedIds, setSelectedIds] = useState([]);
  const [confirmBulk, setConfirmBulk] = useState(false);
  const [animating, setAnimating] = useState(false);
  const [dropletInfo, setDropletInfo] = useState(null);
  const [sessionsPulse, setSessionsPulse] = useState(false);
  const [showSessions, setShowSessions] = useState(() => Object.keys(sessions).length > 1);
  
  const [config, setConfig] = useState(null);

  const newSessionBtnRef = useRef(null);
  const sessionsBtnRef = useRef(null);
  const dropletTimersRef = useRef({ raf1: null, raf2: null, t1: null, t2: null });
  const sessionList = Object.values(sessions);

  useEffect(() => {
    if (sessionList.length > 1) {
      setShowSessions(true);
    }
  }, [sessionList.length]);
  const allSelected =
    sessionList.length > 0 && selectedIds.length === sessionList.length;

  const clearDropletTimers = useCallback(() => {
    const timers = dropletTimersRef.current;
    if (timers.raf1 !== null) cancelAnimationFrame(timers.raf1);
    if (timers.raf2 !== null) cancelAnimationFrame(timers.raf2);
    if (timers.t1 !== null) clearTimeout(timers.t1);
    if (timers.t2 !== null) clearTimeout(timers.t2);
    timers.raf1 = null;
    timers.raf2 = null;
    timers.t1 = null;
    timers.t2 = null;
  }, []);

  useEffect(() => clearDropletTimers, [clearDropletTimers]);

  useEffect(() => {
    if (!open) {
      setSelectedIds([]);
      setConfirmBulk(false);
    }
  }, [open]);

  useEffect(() => {
    if (!open) return;
    const handleKeyDown = (e) => {
      if (e.key === "Escape") {
        setOpen(false);
        sessionsBtnRef.current?.focus();
      }
    };
    document.addEventListener("keydown", handleKeyDown);
    return () => document.removeEventListener("keydown", handleKeyDown);
  }, [open]);

  useEffect(() => {
    setSelectedIds((prev) => prev.filter((id) => id in sessions));
  }, [sessions]);

  const toggleSelect = (id) => {
    setConfirmBulk(false);
    setSelectedIds((prev) =>
      prev.includes(id) ? prev.filter((item) => item !== id) : [...prev, id]
    );
  };

  const toggleSelectAll = () => {
    setConfirmBulk(false);
    setSelectedIds(allSelected ? [] : sessionList.map((s) => s.id));
  };

  const handleBulkDelete = () => {
    const targets =
      selectedIds.length > 0 ? selectedIds : sessionList.map((s) => s.id);
    if (!confirmBulk) {
      setConfirmBulk(true);
      return;
    }
    onDeleteSessions(targets);
    setSelectedIds([]);
    setConfirmBulk(false);
    if (targets.length >= sessionList.length - 1) {
      setOpen(false);
    }
  };

  useEffect(() => {
    let cancelled = false;
    fetch(`${API_HTTP}/config`)
      .then((r) => (r.ok ? r.json() : null))
      .then((c) => !cancelled && c && setConfig(c))
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, []);

  const handleNewSession = () => {
    if (busy) return;
    if (!newSessionBtnRef.current || animating) {
      if (!animating) onNewSession();
      return; 
    }
    
    const fromRect = newSessionBtnRef.current.getBoundingClientRect();
    
    setAnimating(true);
    setDropletInfo({
      startX: fromRect.left + fromRect.width / 2,
      startY: fromRect.top + fromRect.height / 2,
      startW: fromRect.width,
      startH: fromRect.height,
      phase: 'start'
    });
    
    onNewSession();
    setShowSessions(true);
  };

  useEffect(() => {
    if (animating && dropletInfo && dropletInfo.phase === 'start' && sessionsBtnRef.current) {
      const toRect = sessionsBtnRef.current.getBoundingClientRect();
      clearDropletTimers();
      const timers = dropletTimersRef.current;

      timers.raf1 = requestAnimationFrame(() => {
        timers.raf2 = requestAnimationFrame(() => {
          setDropletInfo(prev => (prev ? {
            ...prev,
            targetX: toRect.left + toRect.width / 2,
            targetY: toRect.top + toRect.height / 2,
            targetW: toRect.width,
            targetH: toRect.height,
            phase: 'moving'
          } : null));
        });
      });

      timers.t1 = setTimeout(() => {
        setDropletInfo(prev => (prev ? { ...prev, phase: 'arrived' } : null));
        setSessionsPulse(true);
      }, 450);

      timers.t2 = setTimeout(() => {
        setAnimating(false);
        setDropletInfo(null);
        setSessionsPulse(false);
      }, 750);
    }
  }, [animating, dropletInfo, sessionList.length, clearDropletTimers]);

  let dropletStyle = {};
  if (dropletInfo && dropletInfo.phase) {
    const isMoving = dropletInfo.phase === 'moving';
    const isArrived = dropletInfo.phase === 'arrived';
    
    const x = isMoving || isArrived ? dropletInfo.targetX : dropletInfo.startX;
    const y = isMoving || isArrived ? dropletInfo.targetY : dropletInfo.startY;
    
    const w = isArrived ? dropletInfo.targetW : 32;
    const h = isArrived ? dropletInfo.targetH : 32;
    
    dropletStyle = {
      position: 'fixed',
      top: 0, left: 0,
      width: w,
      height: h,
      opacity: isArrived ? 0 : 1,
      transform: `translate(${x - w/2}px, ${y - h/2}px) ${isMoving ? 'scaleX(1.3)' : 'scaleX(1)'}`,
      transition: isArrived 
        ? 'all 0.2s ease-out' 
        : 'transform 0.45s cubic-bezier(0.34, 1.56, 0.64, 1), opacity 0.2s ease-in, width 0.2s, height 0.2s',
      borderRadius: '9999px',
      background: 'radial-gradient(circle at 30% 30%, rgba(255, 228, 230, 0.9), rgba(244, 63, 94, 0.8))',
      backdropFilter: 'blur(10px)',
      border: '1px solid rgba(251, 113, 133, 0.8)',
      boxShadow: '0 0 20px rgba(244, 63, 94, 0.6)',
      zIndex: 50,
      pointerEvents: 'none'
    };
  }

  return (
    <header className="glass shrink-0 px-6 py-3 flex items-center justify-between z-10">
      {dropletInfo && <div style={dropletStyle} />}
      
      <div className="flex items-center gap-3">
        <BrandLogo size="md" />
        <h1 className="text-lg font-semibold tracking-tight">
          <span className="gradient-text">Flash</span>
          <span className="text-gray-300">Context</span>
        </h1>
      </div>
      
      <div className="flex items-center gap-3 text-sm">
        {config?.rerank_enabled && (
          <span
            className="hidden sm:flex glass rounded-full px-3 py-1.5 text-[10px] text-gray-400 items-center gap-1.5"
            title={`Reranker: ${config.rerank_model}\nRetrieve top-${config.retrieve_top_k}, keep top-${config.rerank_top_n}`}
          >
            <span className="w-1.5 h-1.5 rounded-full bg-emerald-400 pulse-dot" />
            rerank {config.retrieve_top_k}→{config.rerank_top_n}
          </span>
        )}
        {sessionList.length > 1 && showSessions && (
          <div className="relative">
            <button
              ref={sessionsBtnRef}
              type="button"
              aria-expanded={open}
              aria-haspopup="menu"
              onClick={() => setOpen(!open)}
              className={`glass-hover glass rounded-full px-4 py-2 text-xs text-gray-300 hover:text-white transition-all flex items-center gap-1.5 ${
                sessionsPulse ? 'scale-110 bg-rose-500/30 text-white shadow-[0_0_20px_rgba(244,63,94,0.6)]' : 'scale-100'
              } ${
                animating && dropletInfo?.phase === 'start' && sessionList.length === 2 ? 'opacity-0' : 'opacity-100'
              }`}
              style={{ transitionDuration: sessionsPulse ? '0.2s' : '0.4s' }}
            >
              <svg className="w-3.5 h-3.5" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2}>
                <path strokeLinecap="round" strokeLinejoin="round" d="M8 7h12m0 0l-4-4m4 4l-4 4m0 6H4m0 0l4 4m-4-4l4-4" />
              </svg>
              Sessions ({sessionList.length})
            </button>
            {open && (
              <>
                <div className="fixed inset-0 z-10" onClick={() => setOpen(false)} />
                <div className="absolute right-0 top-full mt-1 w-72 glass rounded-xl py-1 z-20 shadow-2xl bubble-separate">
                  <div className="max-h-64 overflow-y-auto">
                    {sessionList.map((s) => {
                      const checked = selectedIds.includes(s.id);
                      const label = getSessionTitle(s);
                      return (
                        <div
                          key={s.id}
                          className={`group px-3 py-2 text-xs flex items-center gap-2 transition-colors ${
                            s.id === activeSession
                              ? "bg-rose-500/20 text-rose-300"
                              : "text-gray-400 hover:bg-gray-800/50 hover:text-gray-200"
                          }`}
                        >
                          <input
                            type="checkbox"
                            checked={checked}
                            disabled={busy}
                            onChange={() => toggleSelect(s.id)}
                            aria-label={`Select session ${label}`}
                            className="w-3.5 h-3.5 rounded border-gray-600 bg-gray-900/60 accent-rose-500 cursor-pointer shrink-0 disabled:opacity-40"
                          />
                          <button
                            type="button"
                            onClick={() => { onSwitchSession(s.id); setOpen(false); }}
                            title={`${label} (${s.id})`}
                            className="flex-1 min-w-0 text-left flex items-center justify-between gap-2"
                          >
                            <span className="flex items-center gap-2 min-w-0">
                              <span className="truncate font-medium">
                                {label}
                              </span>
                              {s.dbReady && <span className="w-1.5 h-1.5 rounded-full bg-emerald-400 shrink-0" />}
                            </span>
                            <span className="text-gray-600 text-[10px] shrink-0">
                              {s.messages.length} msgs
                            </span>
                          </button>
                          <button
                            type="button"
                            disabled={busy}
                            onClick={(e) => {
                              e.stopPropagation();
                              onDeleteSession(s.id);
                              if (sessionList.length <= 2) setOpen(false);
                            }}
                            title={`Delete session ${label}`}
                            aria-label={`Delete session ${label}`}
                            className="p-1 rounded text-gray-500 hover:text-rose-400 hover:bg-rose-500/15 transition-colors shrink-0 disabled:opacity-40"
                          >
                            <svg className="w-3.5 h-3.5" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2}>
                              <path strokeLinecap="round" strokeLinejoin="round" d="M19 7l-.867 12.142A2 2 0 0116.138 21H7.862a2 2 0 01-1.995-1.858L5 7m5 4v6m4-6v6m1-10V4a1 1 0 00-1-1h-4a1 1 0 00-1 1v3M4 7h16" />
                            </svg>
                          </button>
                        </div>
                      );
                    })}
                  </div>
                  <div className="border-t border-gray-700/40 mt-1 pt-1.5 pb-1 px-3 flex items-center justify-between gap-2 text-[11px]">
                    <button
                      type="button"
                      disabled={busy}
                      onClick={toggleSelectAll}
                      className="text-gray-400 hover:text-gray-200 transition-colors disabled:opacity-40"
                    >
                      {allSelected ? "Clear selection" : "Select all"}
                    </button>
                    <button
                      type="button"
                      disabled={busy}
                      onClick={handleBulkDelete}
                      className={`px-2 py-0.5 rounded font-medium transition-colors disabled:opacity-40 ${
                        confirmBulk
                          ? "bg-rose-600 text-white hover:bg-rose-500"
                          : "text-rose-400 hover:bg-rose-500/15"
                      }`}
                    >
                      {confirmBulk
                        ? selectedIds.length > 0
                          ? `Confirm (${selectedIds.length})`
                          : "Confirm all"
                        : selectedIds.length > 0
                          ? `Delete (${selectedIds.length})`
                          : "Delete all"}
                    </button>
                  </div>
                </div>
              </>
            )}
          </div>
        )}
        <div className="flex items-center gap-1 text-gray-400 min-w-0">
          <span
            title={`Session ID: ${sessionId}`}
            className="text-[11px] font-medium bg-gray-800/50 px-2.5 py-1 rounded-full text-rose-300 max-w-[180px] truncate"
          >
            {getSessionTitle(sessions[activeSession])}
          </span>
          <button
            type="button"
            disabled={busy}
            onClick={() => onDeleteSession(sessionId)}
            title={`Delete session ${getSessionTitle(sessions[activeSession])}`}
            aria-label={`Delete session ${getSessionTitle(sessions[activeSession])}`}
            className="p-1 rounded text-gray-500 hover:text-rose-400 hover:bg-rose-500/15 transition-colors disabled:opacity-40"
          >
            <svg className="w-3.5 h-3.5" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2}>
              <path strokeLinecap="round" strokeLinejoin="round" d="M19 7l-.867 12.142A2 2 0 0116.138 21H7.862a2 2 0 01-1.995-1.858L5 7m5 4v6m4-6v6m1-10V4a1 1 0 00-1-1h-4a1 1 0 00-1 1v3M4 7h16" />
            </svg>
          </button>
        </div>
        <button
          ref={newSessionBtnRef}
          type="button"
          disabled={busy}
          onClick={handleNewSession}
          className={`glass-hover glass rounded-full px-4 py-2 text-xs text-gray-300 hover:text-white transition-all flex items-center gap-1.5 relative disabled:opacity-40 disabled:cursor-not-allowed ${
            animating ? 'scale-90 opacity-80' : 'scale-100'
          }`}
          style={{ transitionDuration: '0.3s' }}
        >
          <svg className="w-3.5 h-3.5" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2}>
            <path strokeLinecap="round" strokeLinejoin="round" d="M12 4v16m8-8H4" />
          </svg>
          <span className="font-medium">New Session</span>
        </button>
      </div>
    </header>
  );
}

function ChatArea({ messages, status, progress, chatRef, showWelcome, streamingText, error, onDismissError, onSelectSuggestion }) {
  return (
    <main ref={chatRef} className="flex-1 overflow-y-auto px-4 py-6 space-y-4">
      {error && (
        <div
          role="alert"
          className="max-w-3xl mx-auto rounded-xl border border-rose-500/40 bg-rose-950/60 px-4 py-2.5 text-xs text-rose-200 flex items-center justify-between gap-3 slide-up"
        >
          <span>{error}</span>
          <button
            type="button"
            onClick={onDismissError}
            aria-label="Dismiss error"
            className="text-rose-300 hover:text-white transition-colors shrink-0"
          >
            <svg className="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2}>
              <path strokeLinecap="round" strokeLinejoin="round" d="M6 18L18 6M6 6l12 12" />
            </svg>
          </button>
        </div>
      )}
      {showWelcome && messages.length === 0 && (
        <WelcomeMessage onSelectSuggestion={onSelectSuggestion} />
      )}
      {messages.map((msg) => (
        <Message key={msg.id} msg={msg} />
      ))}
      {streamingText && <StreamingMessage text={streamingText} />}
      {status !== "idle" && !streamingText && (
        status === "scraping" ? (
          <ProgressCard status={status} progress={progress} />
        ) : (
          <LoadingBubble progress={progress} />
        )
      )}
    </main>
  );
}

function WelcomeMessage({ onSelectSuggestion }) {
  return (
    <div className="flex flex-col items-center justify-center h-full text-center fade-in">
      <div className="mb-6">
        <BrandLogo size="lg" />
      </div>
      <h2 className="text-2xl font-semibold text-gray-100 mb-3">
        What are you working on today?
      </h2>
      <p className="text-gray-500 max-w-md text-sm leading-relaxed">
        Tell me your research topic and I'll fetch relevant papers, index them, and answer your questions.
      </p>
      <div className="mt-8 flex flex-wrap gap-3 justify-center max-w-lg">
        {[
          "Diffusion models for image generation",
          "Transformer attention mechanisms",
          "Reinforcement learning from human feedback",
          "Graph neural networks for drug discovery",
        ].map((suggestion) => (
          <button
            key={suggestion}
            type="button"
            onClick={() => onSelectSuggestion?.(suggestion)}
            className="glass-hover glass rounded-full px-4 py-2 text-xs text-gray-400 hover:text-gray-200 transition-all cursor-pointer"
          >
            {suggestion}
          </button>
        ))}
      </div>
    </div>
  );
}

function Message({ msg }) {
  const isUser = msg.role === "user";
  return (
    <div className={`flex gap-3 slide-up ${isUser ? "justify-end" : "justify-start"}`}>
      {!isUser && (
        <BrandLogo size="sm" className="mt-0.5" />
      )}
      <div className={`max-w-[75%] ${isUser ? "order-first" : ""}`}>
        <div
          className={`rounded-2xl px-4 py-3 text-sm leading-relaxed ${
            isUser
              ? "bg-rose-600/30 border border-rose-500/20 text-gray-100"
              : "glass text-gray-200"
          }`}
        >
          <div className={isUser ? "whitespace-pre-wrap" : ""}>{isUser ? msg.content : renderContent(msg.content)}</div>
        </div>
        <SourceList sources={msg.sources} />
      </div>
    </div>
  );
}

function StreamingMessage({ text }) {
  return (
    <div className="flex gap-3 slide-up">
      <BrandLogo size="sm" className="mt-0.5" />
      <div className="max-w-[75%]">
        <div className="glass rounded-2xl px-4 py-3 text-sm leading-relaxed text-gray-200 relative overflow-hidden">
          <div className="whitespace-pre-wrap">
            {text}
            <span className="inline-block w-2 h-4 bg-rose-400 ml-0.5 align-middle animate-pulse rounded-sm" />
          </div>
          <div
            className="absolute bottom-0 left-0 right-0 h-px"
            style={{
              background: "linear-gradient(90deg, transparent, #fb7185, #e11d48, transparent)",
              animation: "shimmer 2s ease-in-out infinite",
            }}
          />
        </div>
      </div>
    </div>
  );
}

function ProgressCard({ status, progress }) {
  const step = progress?.step || "";
  const detail = progress?.detail || "";

  const steps = ["extracting_keywords", "fetching_papers", "downloading_pdfs", "initializing_qdrant", "chunking_storing", "done"];

  const currentIdx = steps.indexOf(step);
  const progressPct = step === "done" ? 100 : step === "error" ? 0 : Math.max(5, ((currentIdx) / steps.length) * 100);

  return (
    <div className="flex gap-3 slide-up">
      <div className="w-8 h-8 rounded-lg bg-gradient-to-br from-rose-500 to-rose-600 flex items-center justify-center shrink-0 mt-0.5">
        <svg className="w-4 h-4 text-white animate-spin" fill="none" viewBox="0 0 24 24">
          <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" />
          <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4z" />
        </svg>
      </div>
      <div className="glass rounded-2xl px-5 py-4 flex-1 max-w-md">
        <p className="text-sm font-medium text-gray-200 mb-3">Fetching & indexing papers</p>

        <div className="w-full h-2 bg-gray-800 rounded-full overflow-hidden mb-3">
          <div
            className="h-full rounded-full transition-all duration-700 ease-out"
            style={{
              width: `${progressPct}%`,
              background: "linear-gradient(90deg, #fb7185, #e11d48, #f472b6)",
            }}
          />
        </div>

        <div className="flex gap-1.5 mb-3">
          {steps.map((s, i) => {
            const done = i < currentIdx;
            const active = i === currentIdx;
            return (
              <div
                key={s}
                className="flex-1 h-1 rounded-full transition-all duration-500"
                style={{
                  background: done
                    ? "linear-gradient(90deg, #fb7185, #e11d48)"
                    : active
                    ? "#f43f5e"
                    : "#374151",
                }}
              />
            );
          })}
        </div>

        <div className="flex items-center gap-2">
          <span className="text-sm">{STEP_ICONS[step] || "⏳"}</span>
          <span className="text-sm text-gray-300">{STEP_LABELS[step] || step}</span>
        </div>
        {detail && (
          <p className="text-xs text-rose-400 mt-1.5 ml-7 typing-cursor">{detail.replace(/\s*\(\d+\/\d+\)\.\.\.$/, "")}</p>
        )}
      </div>
    </div>
  );
}

function LoadingBubble({ progress }) {
  const step = progress?.step;
  const label = (step && STEP_LABELS[step]) || "Searching & generating";

  return (
    <div className="flex gap-3 slide-up">
      <div className="w-8 h-8 rounded-lg bg-gradient-to-br from-rose-500 to-rose-600 flex items-center justify-center shrink-0 mt-0.5">
        <svg className="w-4 h-4 text-white animate-spin" fill="none" viewBox="0 0 24 24">
          <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" />
          <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4z" />
        </svg>
      </div>
      <div className="glass rounded-2xl px-4 py-3">
        <p className="text-sm text-gray-300 flex items-center gap-2">
          <span>{step ? STEP_ICONS[step] : "⏳"}</span>
          <span>{label}...</span>
        </p>
        {progress?.detail && (
          <p className="text-xs text-rose-400 mt-1">{progress.detail}</p>
        )}
      </div>
    </div>
  );
}

function InputBar({ input, setInput, onSend, onKeyDown, status, dbReady, inputRef }) {
  const busy = status !== "idle";
  const placeholder = dbReady
    ? "Ask a question about the papers..."
    : "Tell me what you're working on...";

  return (
    <footer className="glass shrink-0 px-4 py-3 z-10">
      <div className="max-w-3xl mx-auto flex gap-2">
        <div className="flex-1 relative gradient-border rounded-xl">
          <textarea
            ref={inputRef}
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={onKeyDown}
            placeholder={placeholder}
            disabled={busy}
            rows={1}
            className="w-full bg-gray-900/80 rounded-xl px-4 py-3 text-sm text-gray-100 placeholder-gray-600 resize-none outline-none disabled:opacity-50"
          />
        </div>
        <button
          type="button"
          aria-label={busy ? "Processing request" : dbReady ? "Send question" : "Fetch and index papers"}
          onClick={onSend}
          disabled={busy || !input.trim()}
          className="shrink-0 w-11 h-11 rounded-xl bg-gradient-to-br from-rose-500 to-rose-600 flex items-center justify-center disabled:opacity-40 disabled:cursor-not-allowed hover:from-rose-400 hover:to-rose-500 transition-all"
        >
          {busy ? (
            <svg className="w-5 h-5 text-white animate-spin" fill="none" viewBox="0 0 24 24">
              <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" />
              <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4z" />
            </svg>
          ) : (
            <svg className="w-5 h-5 text-white" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2}>
              <path strokeLinecap="round" strokeLinejoin="round" d="M6 12L3.269 3.126A59.768 59.768 0 0121.485 12 59.77 59.77 0 013.27 20.876L5.999 12zm0 0h7.5" />
            </svg>
          )}
        </button>
      </div>
      <p className="text-center text-xs text-gray-600 mt-2">
        {dbReady ? "DB populated — asking questions" : "First message will fetch and index papers"}
      </p>
    </footer>
  );
}

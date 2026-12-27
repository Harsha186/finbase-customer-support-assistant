import { useState, useRef, useEffect } from "react";

const API_URL = import.meta.env.VITE_API_URL || "http://127.0.0.1:8000";

const SUGGESTIONS = [
  "What is the FD interest rate for senior citizens?",
  "When will a failed UPI payment be reversed?",
  "What are the annual fees for FinBase Luxe card?",
  "What is the foreclosure charge if I close my loan in 18 months?",
  "What documents are required for Video KYC?",
  "Does FinBase offer a 30-year home loan?"
];

export default function App() {
  const [sessionId] = useState(() => "sess_" + Math.random().toString(36).slice(2, 9));
  const [messages, setMessages] = useState([
    {
      role: "assistant",
      text: "Hello! I am the FinBase Customer Support Assistant. Ask me anything about Fixed Deposits, UPI & Payments, Credit Cards, Savings Accounts, Personal Loans, or KYC & Security.",
      sources: []
    }
  ]);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const bottomRef = useRef(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, loading]);

  const sendMessage = async (questionText) => {
    const q = (questionText ?? input).trim();
    if (!q || loading) return;

    setMessages((prev) => [...prev, { role: "user", text: q }]);
    setInput("");
    setLoading(true);

    try {
      const res = await fetch(`${API_URL}/api/chat`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question: q, conversation_id: sessionId })
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Server error");

      setMessages((prev) => [
        ...prev,
        {
          role: "assistant",
          text: data.answer,
          sources: data.sources || [],
          grounded: data.grounded
        }
      ]);
    } catch (err) {
      setMessages((prev) => [
        ...prev,
        { role: "assistant", text: `Error: ${err.message}`, sources: [], isError: true }
      ]);
    } finally {
      setLoading(false);
    }
  };

  const resetChat = async () => {
    await fetch(`${API_URL}/api/reset?conversation_id=${sessionId}`, { method: "POST" });
    setMessages([
      {
        role: "assistant",
        text: "Conversation cleared. How can I help you with FinBase products today?",
        sources: []
      }
    ]);
  };

  return (
    <div style={{ maxWidth: 860, margin: "0 auto", fontFamily: "system-ui, sans-serif", height: "100vh", display: "flex", flexDirection: "column", background: "#f8fafc" }}>
      {/* Header */}
      <header style={{ padding: "16px 24px", background: "#0f172a", color: "#fff", display: "flex", justifyContent: "space-between", alignItems: "center" }}>
        <div>
          <h1 style={{ margin: 0, fontSize: 20 }}>FinBase Support Assistant</h1>
          <span style={{ fontSize: 12, color: "#38bdf8" }}>● Online • Grounded Policy RAG</span>
        </div>
        <button onClick={resetChat} style={{ background: "#1e293b", color: "#e2e8f0", border: "1px solid #334155", padding: "6px 12px", borderRadius: 6, cursor: "pointer" }}>
          New Chat
        </button>
      </header>

      {/* Suggested Prompts */}
      <div style={{ padding: "10px 16px", background: "#e2e8f0", display: "flex", gap: 8, overflowX: "auto" }}>
        {SUGGESTIONS.map((s, i) => (
          <button
            key={i}
            onClick={() => sendMessage(s)}
            style={{ whiteSpace: "nowrap", fontSize: 12, padding: "6px 10px", borderRadius: 16, border: "1px solid #cbd5e1", background: "#fff", cursor: "pointer" }}
          >
            {s}
          </button>
        ))}
      </div>

      {/* Chat Window */}
      <div style={{ flex: 1, overflowY: "auto", padding: 20, display: "flex", flexDirection: "column", gap: 16 }}>
        {messages.map((m, idx) => (
          <div key={idx} style={{ alignSelf: m.role === "user" ? "flex-end" : "flex-start", maxWidth: "80%" }}>
            <div style={{
              padding: "12px 16px",
              borderRadius: 12,
              background: m.role === "user" ? "#2563eb" : m.isError ? "#fee2e2" : "#fff",
              color: m.role === "user" ? "#fff" : m.isError ? "#991b1b" : "#0f172a",
              boxShadow: "0 1px 3px rgba(0,0,0,0.08)",
              whiteSpace: "pre-wrap",
              lineHeight: 1.5
            }}>
              {m.text}
            </div>

            {/* Source Citations */}
            {m.sources && m.sources.length > 0 && (
              <div style={{ marginTop: 8, display: "flex", flexWrap: "wrap", gap: 6 }}>
                {m.sources.map((src, sIdx) => (
                  <div key={sIdx} style={{ fontSize: 11, background: "#eff6ff", border: "1px solid #bfdbfe", color: "#1e40af", padding: "4px 8px", borderRadius: 6 }}>
                    <strong>{src.document}</strong> • {src.section} (p.{src.page}) • Match: {Math.round(src.relevance_score * 100)}%
                  </div>
                ))}
              </div>
            )}
          </div>
        ))}
        {loading && <div style={{ color: "#64748b", fontSize: 14 }}>Searching FinBase policies...</div>}
        <div ref={bottomRef} />
      </div>

      {/* Input Form */}
      <form
        onSubmit={(e) => { e.preventDefault(); sendMessage(); }}
        style={{ padding: 16, background: "#fff", borderTop: "1px solid #e2e8f0", display: "flex", gap: 10 }}
      >
        <input
          value={input}
          onChange={(e) => setInput(e.target.value)}
          placeholder="Ask about FD rates, UPI limits, loan foreclosure, KYC..."
          style={{ flex: 1, padding: "12px 14px", borderRadius: 8, border: "1px solid #cbd5e1", fontSize: 15 }}
        />
        <button
          type="submit"
          disabled={loading}
          style={{ padding: "12px 20px", borderRadius: 8, border: "none", background: "#2563eb", color: "#fff", fontWeight: 600, cursor: "pointer" }}
        >
          Send
        </button>
      </form>
    </div>
  );
}
import { useEffect, useMemo, useRef, useState } from 'react';
import './App.css';
import { chat } from './lib/api';
import { MessageList } from './components/MessageList';
import { SourceList } from './components/SourceList';
import { FollowUps } from './components/FollowUps';
import { ChatInput } from './components/ChatInput';

function getOrCreateSessionId() {
  const key = 'comp377_sessionId';
  let id = localStorage.getItem(key);
  if (!id) {
    id = crypto.randomUUID ? crypto.randomUUID() : Math.random().toString(36).slice(2);
    localStorage.setItem(key, id);
  }
  return id;
}

export default function App() {
  const [messages, setMessages] = useState([
    { role: 'assistant', text: 'Hi! Ask me about accessible education policies and accommodations in Ontario.' }
  ]);
  const [answer, setAnswer] = useState(null);
  const [sources, setSources] = useState([]);
  const [followUps, setFollowUps] = useState([]);
  const [busy, setBusy] = useState(false);
  const sessionId = useMemo(() => getOrCreateSessionId(), []);
  const bottomRef = useRef(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages, answer]);

  async function send(userMsg) {
    setMessages((m) => [...m, { role: 'user', text: userMsg }]);
    setBusy(true);
    try {
      const res = await chat({ sessionId, message: userMsg });
      setAnswer(res.answer);
      setSources(res.sources || []);
      setFollowUps(res.followUps || []);
      setMessages((m) => [...m, { role: 'assistant', text: res.answer }]);
    } catch (err) {
      setMessages((m) => [...m, { role: 'assistant', text: `Error: ${err.message}` }]);
    } finally {
      setBusy(false);
    }
  }

  function pickFollowUp(q) {
    // Place the follow-up as a user message and send it
    send(q);
  }

  return (
    <div className="container">
      <header>
        <h1>Accessibility Agent</h1>
        <div className="sub">Session: <code>{sessionId}</code></div>
      </header>

      <MessageList messages={messages} />

      <div className="answerBlock">
        {answer && (
          <>
            <h3>Answer</h3>
            <div className="answer">{answer}</div>
          </>
        )}
        <SourceList sources={sources} />
        <FollowUps items={followUps} onPick={pickFollowUp} />
      </div>

      <div ref={bottomRef} />

<div className="inputDock">
  <div className="dockInner">
    <h4>Ask a question</h4>
    <p className="hint">The agent will cite sources with line ranges from your documents.</p>

    {/* 👇 This was missing */}
    <ChatInput onSend={send} disabled={busy} />
  </div>
</div>

    </div>
  );
}

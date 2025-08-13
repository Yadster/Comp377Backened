export function MessageList({ messages }) {
  return (
    <div className="messages">
      {messages.map((m, i) => (
        <div key={i} className={`msg ${m.role}`}>
          <div className="bubble">
            {m.text}
          </div>
        </div>
      ))}
    </div>
  );
}

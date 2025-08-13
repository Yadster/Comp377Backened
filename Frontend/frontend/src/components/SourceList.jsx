export function SourceList({ sources }) {
  if (!sources || !sources.length) return null;
  return (
    <div className="sources">
      <h4>Sources</h4>
      <ul>
        {sources.map((s, idx) => (
          <li key={idx}>
            <strong>{s.name}</strong>
            {Array.isArray(s.lines) ? ` (L${s.lines[0]}–${s.lines[1]})` : null}
          </li>
        ))}
      </ul>
    </div>
  );
}

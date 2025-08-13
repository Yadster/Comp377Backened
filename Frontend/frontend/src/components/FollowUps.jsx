export function FollowUps({ items, onPick }) {
  if (!items || !items.length) return null;
  return (
    <div className="followups">
      {items.map((q, idx) => (
        <button key={idx} className="chip" onClick={() => onPick(q)}>
          {q}
        </button>
      ))}
    </div>
  );
}

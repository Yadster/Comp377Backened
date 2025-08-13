import { API_BASE } from '../config';

export async function chat({ sessionId, message }) {
  const res = await fetch(`${API_BASE}/chat`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ sessionId, message })
  });
  if (!res.ok) {
    const txt = await res.text();
    throw new Error(`Chat error ${res.status}: ${txt}`);
  }
  return res.json();
}

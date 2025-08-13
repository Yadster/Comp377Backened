import { useState, useRef, useEffect } from 'react';

export function ChatInput({ onSend, disabled }) {
  const [value, setValue] = useState('');
  const taRef = useRef(null);

  useEffect(() => {
    if (taRef.current) {
      taRef.current.style.height = 'auto';
      taRef.current.style.height = taRef.current.scrollHeight + 'px';
    }
  }, [value]);

  function submit(e) {
    e.preventDefault();
    const msg = value.trim();
    if (!msg) return;
    onSend(msg);
    setValue('');
  }

  return (
    <form className="inputRow" onSubmit={submit}>
      <textarea
        ref={taRef}
        value={value}
        onChange={(e) => setValue(e.target.value)}
        placeholder="Ask about accessible education policy..."
        rows={1}
        disabled={disabled}
      />
      <button type="submit" disabled={disabled || !value.trim()}>Send</button>
    </form>
  );
}

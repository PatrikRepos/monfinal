import { useState, useEffect } from 'react'
import { classify, checkHealth } from './api.js'

const EXAMPLES = [
  'I made a transfer, but the recipient has not received it.',
  "My contactless payment isn't working.",
  'Why do you need to verify my identity?',
  'The ATM swallowed my card.',
  "What's the limit for topping up?",
  'How do I get a disposable virtual card?',
]

function pct(x) {
  return `${(x * 100).toFixed(1)}%`
}

export default function App() {
  const [text, setText] = useState('')
  const [loading, setLoading] = useState(false)
  const [result, setResult] = useState(null)
  const [error, setError] = useState('')
  const [usedMock, setUsedMock] = useState(false)
  const [apiUp, setApiUp] = useState(null)

  useEffect(() => {
    checkHealth().then(setApiUp)
  }, [])

  async function onSubmit(e) {
    e.preventDefault()
    const trimmed = text.trim()
    if (!trimmed) {
      setError('Please enter a customer request.')
      return
    }
    setError('')
    setLoading(true)
    setResult(null)
    try {
      const { data, usedMock } = await classify(trimmed)
      setResult(data)
      setUsedMock(usedMock)
    } catch (err) {
      setError(err.message || 'Something went wrong.')
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="app">
      <header className="topbar">
        <div className="brand">
          <img src="/logo.png" className="logo" alt="logo" />
          <div className="brand-text">
            <span className="brand-name">Banking Intent Classifier</span>
            <span className="brand-tag">BANKING77 · DistilBERT</span>
          </div>
        </div>
        <span className={`status ${apiUp ? 'up' : 'down'}`}>
          <span className="dot" />
          {apiUp === null ? 'checking API' : apiUp ? 'API connected' : 'API offline'}
        </span>
      </header>

      <main className="container">
        <h1>Classify a customer banking request</h1>
        <p className="subtitle">
          Enter a message to see the predicted intent, confidence, and similar
          examples from the dataset.
        </p>

        <form onSubmit={onSubmit} className="card form-card">
          <textarea
            value={text}
            onChange={(e) => setText(e.target.value)}
            placeholder={EXAMPLES[0]}
            rows={4}
          />
          <div className="examples">
            <span className="examples-label">Try an example:</span>
            {EXAMPLES.map((ex, i) => (
              <button
                type="button"
                key={i}
                className="chip"
                onClick={() => {
                  setText(ex)
                  setError('')
                }}
              >
                {ex}
              </button>
            ))}
          </div>
          <div className="actions">
            <button
              type="button"
              className="link"
              onClick={() => {
                setText('')
                setResult(null)
                setError('')
              }}
            >
              clear
            </button>
            <button type="submit" className="primary" disabled={loading}>
              {loading ? 'Analyzing…' : 'Analyze'}
            </button>
          </div>
        </form>

        {error && <div className="error">{error}</div>}

        {usedMock && result && (
          <div className="banner">
            API not connected — showing <strong>example</strong> data. Start the API for real predictions.
          </div>
        )}

        {result && (
          <section className="card result">
            <div className="prediction">
              <span className="label">Predicted intent</span>
              <span className="intent">{result.intent}</span>
              <div className="confbar">
                <div className="conffill" style={{ width: pct(result.confidence) }} />
              </div>
              <span className="conf">{pct(result.confidence)} confidence</span>
            </div>

            <div className="cols">
              <div>
                <h3>Top intents</h3>
                <ul className="tops">
                  {result.top_intents.map((t, i) => (
                    <li key={i}>
                      <span>{t.intent}</span>
                      <span className="muted">{pct(t.confidence)}</span>
                    </li>
                  ))}
                </ul>
              </div>

              <div>
                <h3>Similar examples</h3>
                <ul className="similar">
                  {result.similar_examples.map((s, i) => (
                    <li key={i}>
                      <span className="ex-text">“{s.text}”</span>
                      <span className="ex-meta">
                        {s.intent} · {s.score.toFixed(2)}
                      </span>
                    </li>
                  ))}
                </ul>
              </div>
            </div>
          </section>
        )}
      </main>

      <footer>Customer intent classification · BANKING77 (77 intents)</footer>
    </div>
  )
}

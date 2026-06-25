const BASE = import.meta.env.VITE_API_URL ?? '/api'

function mockPredict(text) {
  return {
    intent: 'transfer_not_received_by_recipient',
    confidence: 0.991,
    top_intents: [
      { intent: 'transfer_not_received_by_recipient', confidence: 0.991 },
      { intent: 'balance_not_updated_after_bank_transfer', confidence: 0.005 },
      { intent: 'pending_transfer', confidence: 0.002 },
    ],
    similar_examples: [
      { text: 'I sent money but the recipient says it hasn’t arrived', intent: 'transfer_not_received_by_recipient', score: 0.97 },
      { text: 'My recipient hasn’t received the money', intent: 'transfer_not_received_by_recipient', score: 0.96 },
      { text: 'Why isn’t the recipient seeing the transfer I made?', intent: 'transfer_not_received_by_recipient', score: 0.95 },
    ],
    _echo: text,
  }
}

export async function classify(text) {
  try {
    const res = await fetch(`${BASE}/predict`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text }),
    })
    if (!res.ok) {
      let detail = `HTTP ${res.status}`
      try {
        const body = await res.json()
        if (body?.error) detail = body.error
      } catch {
      }
      throw new Error(detail)
    }
    return { data: await res.json(), usedMock: false }
  } catch (err) {
    return { data: mockPredict(text), usedMock: true, mockReason: err.message }
  }
}

export async function checkHealth() {
  try {
    const res = await fetch(`${BASE}/health`)
    return res.ok
  } catch {
    return false
  }
}

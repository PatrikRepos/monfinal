// API that sits in front of the python model service
import Fastify from 'fastify'

const PORT = Number(process.env.PORT ?? 3000)
const HOST = process.env.HOST ?? '0.0.0.0'
const MODEL_URL = process.env.MODEL_URL ?? 'http://localhost:8000'

const app = Fastify({ logger: true })

app.get('/health', async () => {
  let model = 'down'
  try {
    const r = await fetch(`${MODEL_URL}/health`, { signal: AbortSignal.timeout(2000) })
    if (r.ok) model = 'ok'
  } catch {
  }
  return { status: 'ok', model }
})

const predictSchema = {
  body: {
    type: 'object',
    required: ['text'],
    additionalProperties: false,
    properties: {
      text: { type: 'string', minLength: 1, maxLength: 1000 },
    },
  },
}

app.post('/predict', { schema: predictSchema }, async (request, reply) => {
  const { text } = request.body
  try {
    const res = await fetch(`${MODEL_URL}/predict`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text }),
      signal: AbortSignal.timeout(20000),
    })
    if (!res.ok) {
      // model is up but returned an error
      const detail = await res.text().catch(() => '')
      request.log.error({ status: res.status, detail }, 'model service error')
      return reply.code(502).send({ error: 'model service returned an error' })
    }
    return await res.json()
  } catch (err) {
    // couldn't reach the model at all
    request.log.error(err, 'model service unavailable')
    return reply.code(503).send({ error: 'model service unavailable' })
  }
})

app.setErrorHandler((err, request, reply) => {
  if (err.validation) {
    return reply.code(400).send({ error: err.message })
  }
  request.log.error(err)
  return reply.code(err.statusCode ?? 500).send({ error: err.message ?? 'internal error' })
})

app.setNotFoundHandler((request, reply) => {
  reply.code(404).send({ error: 'not found' })
})

app
  .listen({ port: PORT, host: HOST })
  .then(() => app.log.info(`API listening on :${PORT}, model at ${MODEL_URL}`))
  .catch((err) => {
    app.log.error(err)
    process.exit(1)
  })

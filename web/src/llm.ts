// Optional language model for the chat. It picks the engine's tools. It never computes a number itself.
// The key lives in this variable only: it is not stored and goes nowhere except to the chosen provider.
import { engine } from './engine'
import type { Json, Reply } from './types'

export interface Provider { name: string; url: string; model: string; key: string }
export const PROVIDERS: Record<string, Omit<Provider, 'key'>> = {
  groq: { name: 'Groq (free tier)', url: 'https://api.groq.com/openai/v1', model: 'openai/gpt-oss-120b' },
  ollama: { name: 'Ollama on this computer', url: 'http://localhost:11434/v1', model: 'qwen3' },
  custom: { name: 'Another OpenAI-compatible service', url: '', model: '' },
}

export async function askModel(provider: Provider, text: string, history: { role: string; content: string }[], onEvent: (e: string, d: Json) => void): Promise<Reply> {
  const tools = await (await fetch(new URL('demos/tools.json', document.baseURI))).json()
  const { system } = await engine.call('briefing')
  const messages: Json[] = [{ role: 'system', content: system }, ...history.slice(-8), { role: 'user', content: text }]
  const reply: Reply = { text: '', blocks: [], trace: [], changed: [], by: provider.model }
  try {
    for (let step = 0; step < 5; step++) {
      const response = await fetch(`${provider.url.replace(/\/$/, '')}/chat/completions`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', ...(provider.key ? { Authorization: `Bearer ${provider.key}` } : {}) },
        body: JSON.stringify({ model: provider.model, messages, tools, temperature: 0.2 }),
      })
      if (!response.ok) throw new Error(response.status === 401 ? 'the key was refused' : response.status === 429 ? 'the free limit was reached' : `error ${response.status}`)
      const message = (await response.json()).choices[0].message
      if (!message.tool_calls?.length) return { ...reply, text: message.content ?? '' }
      messages.push({ role: 'assistant', content: message.content ?? '', tool_calls: message.tool_calls })
      for (const call of message.tool_calls) {
        let content: string
        try {
          const result: Reply = await engine.call('tool', { name: call.function.name, args: JSON.parse(call.function.arguments || '{}') }, { onEvent })
          reply.blocks.push(...result.blocks)
          reply.trace.push(...result.trace)
          reply.changed.push(...result.changed)
          content = JSON.stringify({ text: result.text, data: result.blocks }).slice(0, 6000)
        } catch (problem) {
          content = `Error: ${(problem as Error).message}`
        }
        messages.push({ role: 'tool', tool_call_id: call.id, content })
      }
    }
    return { ...reply, text: 'I ran out of steps. Try a narrower question.' }
  } catch (problem) {
    const fallback: Reply = await engine.call('ask', { text }, { onEvent })
    return { ...fallback, changed: [...reply.changed, ...fallback.changed], note: `${provider.name} did not answer (${(problem as Error).message}), so the built-in planner did.` }
  }
}

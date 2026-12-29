// Runs the Python engine off the main thread. The page never blocks, and the data never leaves this tab.
import type { Json } from './types'

declare const self: DedicatedWorkerGlobalScope

const BRIDGE = `
import io, json, zipfile
from automl_agent import Session
from automl_agent.agent import SYSTEM_PROMPT, answer, context, run_tool
from automl_agent.export import train_script
from automl_agent.util import AgentError, jsonable

session = Session()
_file = b""

def _zip():
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as bundle:
        for name, content in session.export().items():
            bundle.writestr(name, content)
    return buffer.getvalue()

METHODS = {
    "load": lambda a, e: session.load(_file, a["name"]),
    "overview": lambda a, e: session.overview(),
    "train": lambda a, e: session.train(a["budget"], e),
    "result": lambda a, e: session.result,
    "ask": lambda a, e: answer(session, a["text"], e),
    "tool": lambda a, e: run_tool(session, a["name"], a["args"], e),
    "briefing": lambda a, e: {"system": SYSTEM_PROMPT + "\\n\\n" + context(session)},
    "explain": lambda a, e: session.explain_row(a["row"]),
    "flip": lambda a, e: session.counterfactual(a["row"]),
    "rows": lambda a, e: session.interesting_rows(),
    "predict": lambda a, e: session.predict([a["record"]]),
    "predict_file": lambda a, e: session.predict_file(_file, a["name"]),
    "example": lambda a, e: session.example_file(),
    "fairness": lambda a, e: session.fairness(a["column"]),
    "drift": lambda a, e: session.drift(_file, a["name"]),
    "script": lambda a, e: train_script(session),
    "verify": lambda a, e: session.verify_export(),
}

def _call(method, args, post):
    def emit(event, **data):
        post(event, json.dumps(jsonable(data)))
    try:
        return json.dumps({"ok": jsonable(METHODS[method](json.loads(args), emit))}, allow_nan=False)
    except AgentError as problem:
        return json.dumps({"error": str(problem)})
    except MemoryError:
        return json.dumps({"error": "This table is too large for the memory of a browser tab. Use a smaller sample, or the server edition."})
`

let python: Json

async function boot(base: string) {
  const runtime = new URL('runtime/', base).href
  const manifest = await (await fetch(runtime + 'manifest.json')).json()
  const total = manifest.files.reduce((s: number, f: Json) => s + f.bytes, 0)
  const stored = new Map<string, ArrayBuffer>()
  let received = 0
  // Browser storage keeps the runtime between visits. It can be missing in private windows, so it is optional.
  const cache = await caches.open(`automl-runtime-${manifest.version}`).catch(() => null)
  const download = async (file: { name: string; bytes: number }) => {
    const url = runtime + file.name
    const kept = await cache?.match(url).catch(() => undefined)
    let data: ArrayBuffer
    if (kept) {
      data = await kept.arrayBuffer()
      received += file.bytes
    } else {
      const response = await fetch(url)
      if (!response.ok || !response.body) throw new Error(`Could not download ${file.name}`)
      const reader = response.body.getReader()
      const parts: Uint8Array[] = []
      for (let next = await reader.read(); !next.done; next = await reader.read()) {
        parts.push(next.value)
        received += next.value.length
        self.postMessage({ type: 'boot', received: Math.min(received, total), total })
      }
      data = await new Blob(parts as BlobPart[]).arrayBuffer()
      await cache?.put(url, new Response(data.slice(0))).catch(() => undefined)
    }
    stored.set(url, data)
    self.postMessage({ type: 'boot', received: Math.min(received, total), total })
  }
  const queue = [...manifest.files]
  await Promise.all([1, 2, 3, 4].map(async () => { while (queue.length) await download(queue.shift()!) }))
  self.postMessage({ type: 'boot', received: total, total, starting: true })

  // Pyodide asks for its files with fetch. Hand it the copies that are already here.
  const network = self.fetch.bind(self)
  self.fetch = (input: RequestInfo | URL, init?: RequestInit) => {
    const url = new URL(typeof input === 'string' || input instanceof URL ? input : input.url, runtime).href
    const data = stored.get(url)
    if (!data) return network(input, init)
    return Promise.resolve(new Response(data, { headers: { 'Content-Type': url.endsWith('.wasm') ? 'application/wasm' : 'application/octet-stream' } }))
  }
  const { loadPyodide } = await import(/* @vite-ignore */ runtime + 'pyodide.mjs')
  python = await loadPyodide({ indexURL: runtime, stdout: () => undefined, stderr: () => undefined })
  await python.loadPackage(manifest.packages, { messageCallback: () => undefined })
  python.unpackArchive(await (await network(runtime + 'engine.zip')).arrayBuffer(), 'zip')
  await python.runPythonAsync(BRIDGE)
  self.fetch = network
  stored.clear()
}

self.onmessage = async ({ data }: MessageEvent) => {
  const { id, method, args, file, base } = data
  try {
    if (method === 'boot') {
      await boot(base)
      self.postMessage({ id, ok: true })
    } else {
      if (file) {
        const bytes = python.toPy(new Uint8Array(file))
        python.globals.set('_view', bytes)
        python.runPython('_file = bytes(_view); del _view')
        bytes.destroy()
      }
      if (method === 'export') {
        const proxy = python.runPython('_zip()')
        const bytes = proxy.toJs()
        proxy.destroy()
        self.postMessage({ id, ok: bytes }, [bytes.buffer])
        return
      }
      const post = (event: string, json: string) => self.postMessage({ type: 'event', id, event, data: JSON.parse(json) })
      self.postMessage({ id, ...JSON.parse(python.globals.get('_call')(method, JSON.stringify(args ?? {}), post)) })
    }
  } catch (problem) {
    const text = String((problem as Error).message ?? problem).trim().split('\n').pop()
    self.postMessage({ id, error: `The engine stopped: ${text}`, crashed: true })
  }
}

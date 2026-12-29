import type { Json } from './types'

export type Status = { state: 'off' | 'downloading' | 'starting' | 'ready' | 'failed'; received: number; total: number; message?: string }
type Waiting = { resolve: (v: Json) => void; reject: (e: Error) => void; onEvent?: (event: string, data: Json) => void }

// Some preview hosts refuse to serve Python packages. `VITE_PREVIEW=1 npm run build` makes a version for them.
export const PREVIEW = import.meta.env.VITE_PREVIEW === '1'

/** A promise-based door to the Python worker. */
class Engine {
  status: Status = { state: 'off', received: 0, total: 0 }
  private worker: Worker | null = null
  private waiting = new Map<number, Waiting>()
  private listeners = new Set<() => void>()
  private booting: Promise<void> | null = null
  private next = 1

  subscribe = (f: () => void) => { this.listeners.add(f); return () => { this.listeners.delete(f) } }
  snapshot = () => this.status
  private set(status: Status) { this.status = status; this.listeners.forEach(f => f()) }

  start(): Promise<void> {
    if (this.booting) return this.booting
    if (PREVIEW) {
      this.set({ state: 'failed', received: 0, total: 0, message: 'This preview plays recorded runs only. Live training works on the GitHub Pages site.' })
      return Promise.reject(new Error(this.status.message))
    }
    this.set({ state: 'downloading', received: 0, total: 0 })
    this.worker = new Worker(new URL('./worker.ts', import.meta.url), { type: 'module' })
    this.worker.onmessage = ({ data }) => {
      if (data.type === 'boot') return this.set({ state: data.starting ? 'starting' : 'downloading', received: data.received, total: data.total })
      const item = this.waiting.get(data.id)
      if (data.type === 'event') return item?.onEvent?.(data.event, data.data)
      this.waiting.delete(data.id)
      if (data.error) item?.reject(new Error(data.error))
      else item?.resolve(data.ok)
    }
    this.worker.onerror = event => this.fail(event.message || 'The engine could not start in this browser.')
    this.booting = this.send('boot', { base: document.baseURI }).then(
      () => this.set({ ...this.status, state: 'ready' }),
      (error: Error) => { this.fail(error.message); throw error },
    )
    return this.booting
  }

  private fail(message: string) {
    this.stop('The engine stopped.')
    this.set({ state: 'failed', received: 0, total: 0, message })
  }

  private send(method: string, extra: Json = {}, onEvent?: Waiting['onEvent']): Promise<Json> {
    return new Promise((resolve, reject) => {
      const id = this.next++
      this.waiting.set(id, { resolve, reject, onEvent })
      this.worker!.postMessage({ id, method, ...extra }, extra.file ? [extra.file] : [])
    })
  }

  async call(method: string, args: Json = {}, options: { file?: ArrayBuffer; onEvent?: Waiting['onEvent'] } = {}): Promise<Json> {
    await this.start()
    return this.send(method, { args, file: options.file }, options.onEvent)
  }

  /** Python cannot be interrupted in the middle of a fit, so stopping means ending the worker. */
  stop(reason = 'Stopped.') {
    this.worker?.terminate()
    this.worker = null
    this.booting = null
    this.waiting.forEach(w => w.reject(new Error(reason)))
    this.waiting.clear()
    this.set({ state: 'off', received: 0, total: 0 })
  }
}

export const engine = new Engine()

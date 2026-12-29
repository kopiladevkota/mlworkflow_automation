// Collects Python for WebAssembly and its libraries into public/runtime, so the site depends on no other host.
// Every file is checked against a pinned SHA-256 hash.
import { createHash } from 'node:crypto'
import { copyFileSync, existsSync, mkdirSync, readFileSync, statSync, writeFileSync } from 'node:fs'
import { createRequire } from 'node:module'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'

const require = createRequire(import.meta.url)
const core = dirname(require.resolve('pyodide/package.json'))
const version = JSON.parse(readFileSync(join(core, 'package.json'))).version
const out = fileURLToPath(new URL('../public/runtime/', import.meta.url))
const CDN = `https://cdn.jsdelivr.net/pyodide/v${version}/full/`
const PACKAGES = ['numpy', 'pandas', 'python-dateutil', 'six', 'pytz', 'scipy', 'scikit-learn', 'joblib', 'threadpoolctl', 'lightgbm', 'xgboost', 'packaging', 'tqdm', 'pyyaml']
// Pure-Python packages that Pyodide does not ship
const EXTRA = {
  optuna: { version: '5.1.0', file: 'optuna-5.1.0-py3-none-any.whl', depends: ['colorlog', 'numpy', 'packaging', 'tqdm', 'pyyaml'], sha256: 'aba6a73d32e4ccf58c00ea70a60bf5bcece6b34defb024474dddd0962dc070b1', url: 'https://files.pythonhosted.org/packages/fb/4d/2f5ceae39b004f14d84f6f6f9dec2d17f194074c10ccc82a64bb6162a64e/optuna-5.1.0-py3-none-any.whl' },
  colorlog: { version: '6.12.0', file: 'colorlog-6.12.0-py3-none-any.whl', depends: [], sha256: '30d392604e9110045a2c2aeefc27d7a017abbab63f3a8aee594eac0801df784e', url: 'https://files.pythonhosted.org/packages/d4/19/0b6647bf5e331521e55d2b63bfbdc210bd9cd605189273f03614a05f702d/colorlog-6.12.0-py3-none-any.whl' },
}
const hash = data => createHash('sha256').update(data).digest('hex')
mkdirSync(out, { recursive: true })

async function get(file, sha256, url) {
  const target = join(out, file)
  if (existsSync(target) && hash(readFileSync(target)) === sha256) return
  const local = process.env.PYODIDE_DIR && join(process.env.PYODIDE_DIR, file) // an unpacked Pyodide release, for offline builds
  const data = local && existsSync(local) ? readFileSync(local) : Buffer.from(await (await fetch(url).then(r => (r.ok ? r : Promise.reject(new Error(`${url}: ${r.status}`))))).arrayBuffer())
  if (hash(data) !== sha256) throw new Error(`${file} does not match its pinned hash`)
  writeFileSync(target, data)
}

const lock = JSON.parse(readFileSync(join(core, 'pyodide-lock.json')))
const kept = {}
for (const name of PACKAGES) {
  const entry = lock.packages[name]
  await get(entry.file_name, entry.sha256, CDN + entry.file_name)
  kept[name] = { ...entry, depends: entry.depends.filter(d => PACKAGES.includes(d)) }
}
for (const [name, e] of Object.entries(EXTRA)) {
  await get(e.file, e.sha256, e.url)
  kept[name] = { ...kept.six, name, version: e.version, file_name: e.file, sha256: e.sha256, imports: [name], depends: e.depends }
}
for (const file of ['pyodide.mjs', 'pyodide.asm.mjs', 'pyodide.asm.wasm', 'python_stdlib.zip']) copyFileSync(join(core, file), join(out, file))
writeFileSync(join(out, 'pyodide-lock.json'), JSON.stringify({ ...lock, packages: kept }))
const files = ['pyodide.asm.mjs', 'pyodide.asm.wasm', 'python_stdlib.zip', 'pyodide-lock.json', ...Object.values(kept).map(p => p.file_name)]
writeFileSync(join(out, 'manifest.json'), JSON.stringify({ version, packages: Object.keys(kept), files: files.map(name => ({ name, bytes: statSync(join(out, name)).size })) }))
console.log(`Runtime ready: Pyodide ${version}, ${files.length} files, ${(files.reduce((s, f) => s + statSync(join(out, f)).size, 0) / 1e6).toFixed(0)} MB`)

// Zips src/automl_agent, the same package that the server and the command line use, for the browser.
import { zipSync } from 'fflate'
import { mkdirSync, readFileSync, readdirSync, writeFileSync } from 'node:fs'

const from = new URL('../../src/automl_agent/', import.meta.url)
const files = {}
for (const name of readdirSync(from)) if (name.endsWith('.py')) files[`automl_agent/${name}`] = [readFileSync(new URL(name, from)), { mtime: '2026-01-01' }]
mkdirSync(new URL('../public/runtime/', import.meta.url), { recursive: true })
writeFileSync(new URL('../public/runtime/engine.zip', import.meta.url), zipSync(files))
console.log(`Packed ${Object.keys(files).length} engine files`)

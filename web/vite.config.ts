import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

// Relative paths, so the same build works at username.github.io/any-repository-name/ and on a custom domain.
export default defineConfig({ base: './', plugins: [react()], worker: { format: 'es' }, build: { target: 'es2022', chunkSizeWarningLimit: 700 } })

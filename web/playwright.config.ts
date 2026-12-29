import { defineConfig } from '@playwright/test'

export default defineConfig({
  testDir: './tests',
  timeout: 240_000,
  retries: process.env.CI ? 1 : 0,
  use: { baseURL: 'http://localhost:4199', launchOptions: { executablePath: process.env.CHROME_PATH } },
  webServer: { command: 'npx vite preview --port 4199', port: 4199, reuseExistingServer: true },
})

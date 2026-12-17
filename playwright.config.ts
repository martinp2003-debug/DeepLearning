import { defineConfig } from '@playwright/test'

// Reuses a running dev server. Override with PW_PORT when 5173 is taken (e.g. another worktree).
const port = Number(process.env.PW_PORT ?? 5173)

export default defineConfig({
  testDir: './tests/e2e',
  use: { baseURL: `http://localhost:${port}` },
  webServer: { command: `pnpm vite --port ${port} --strictPort`, url: `http://localhost:${port}`, reuseExistingServer: true },
})

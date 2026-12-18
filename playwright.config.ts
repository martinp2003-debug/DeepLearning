import { defineConfig } from '@playwright/test'

// Override PW_PORT when 5173 is taken (e.g. another worktree).
const port = Number(process.env.PW_PORT ?? 5173)
const ci = !!process.env.CI
const url = `http://localhost:${port}`

export default defineConfig({
  testDir: './tests/e2e',
  forbidOnly: ci,
  retries: ci ? 2 : 0,
  workers: ci ? 1 : undefined,
  reporter: ci ? [['list'], ['html', { open: 'never' }]] : 'list',
  use: {
    baseURL: url,
    trace: 'retain-on-failure',
    // Specs start as a returning visitor on the Table tab; first-visit.spec.ts clears this to test a newcomer.
    storageState: {
      cookies: [],
      origins: [{ origin: url, localStorage: [{ name: 'nn-dims:gallery', value: '1' }, { name: 'nn-dims:tab', value: 'table' }] }],
    },
    launchOptions: {
      args: process.platform === 'linux'
        ? ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader']
        : [],
    },
  },
  webServer: { command: `pnpm vite --port ${port} --strictPort`, url, reuseExistingServer: !ci },
})

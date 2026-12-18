import { copyFileSync, mkdirSync } from 'node:fs'
import path from 'node:path'
import react from '@vitejs/plugin-react'
import tailwindcss from '@tailwindcss/vite'
import { defineConfig, type Plugin } from 'vite'

const extDir = import.meta.dirname
const rootDir = path.resolve(extDir, '..')
const distDir = path.resolve(extDir, 'dist')

function copyExtensionAssets(): Plugin {
  return {
    name: 'copy-extension-assets',
    closeBundle() {
      mkdirSync(path.resolve(distDir, 'icons'), { recursive: true })
      mkdirSync(path.resolve(distDir, 'fonts'), { recursive: true })
      copyFileSync(path.resolve(extDir, 'manifest.json'), path.resolve(distDir, 'manifest.json'))
      for (const size of [16, 32, 48, 128]) {
        copyFileSync(
          path.resolve(extDir, `icons/icon-${size}.png`),
          path.resolve(distDir, `icons/icon-${size}.png`),
        )
      }
      copyFileSync(
        path.resolve(rootDir, 'public/fonts/Excalifont-Regular.woff2'),
        path.resolve(distDir, 'fonts/Excalifont-Regular.woff2'),
      )
    },
  }
}

export default defineConfig({
  root: extDir,
  base: './',
  plugins: [react(), tailwindcss(), copyExtensionAssets()],
  resolve: {
    alias: {
      '@': path.resolve(rootDir, 'src'),
    },
  },
  build: {
    outDir: distDir,
    emptyOutDir: true,
    rollupOptions: {
      input: {
        sidepanel: path.resolve(extDir, 'sidepanel.html'),
        background: path.resolve(extDir, 'src/background.ts'),
      },
      output: {
        entryFileNames: (chunk) => (chunk.name === 'background' ? 'background.js' : 'assets/[name]-[hash].js'),
        chunkFileNames: 'assets/[name]-[hash].js',
        assetFileNames: 'assets/[name]-[hash].[ext]',
      },
    },
  },
})

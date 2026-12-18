import js from '@eslint/js'
import { defineConfig, globalIgnores } from 'eslint/config'
import reactHooks from 'eslint-plugin-react-hooks'
import reactRefresh from 'eslint-plugin-react-refresh'
import globals from 'globals'
import tseslint from 'typescript-eslint'

const unusedVariables = {
  args: 'all',
  argsIgnorePattern: '^_',
  caughtErrors: 'all',
  caughtErrorsIgnorePattern: '^_',
  varsIgnorePattern: '^_',
  ignoreRestSiblings: true,
}

const restrictImports = (message, paths, subpaths = paths) => ['error', {
  paths: paths.map((name) => ({ name, message })),
  patterns: [{ group: subpaths.map((name) => name + '/**'), message }],
}]

export default defineConfig(
  globalIgnores(['**/dist/**', '**/test-results/**', '**/playwright-report/**']),
  {
    files: ['**/*.{js,mjs,cjs,jsx,ts,mts,cts,tsx}'],
    extends: [js.configs.recommended],
    languageOptions: { globals: globals.nodeBuiltin },
    rules: { 'no-unused-vars': ['error', unusedVariables] },
  },
  {
    files: ['**/*.{ts,mts,cts,tsx}'],
    extends: [tseslint.configs.recommended],
    rules: { '@typescript-eslint/no-unused-vars': ['error', unusedVariables] },
  },
  {
    files: ['src/**/*.{js,jsx,ts,tsx}', 'extension/src/**/*.{js,jsx,ts,tsx}', 'tests/**/*.{js,ts}'],
    ignores: ['src/engine/**'],
    languageOptions: {
      globals: { ...globals.browser, ...globals.webextensions },
      parserOptions: { ecmaFeatures: { jsx: true } },
    },
    plugins: { 'react-hooks': reactHooks },
    rules: {
      'react-hooks/rules-of-hooks': 'error',
      'react-hooks/exhaustive-deps': 'warn',
    },
  },
  {
    files: ['src/**/*.{jsx,tsx}', 'extension/src/**/*.{jsx,tsx}'],
    extends: [reactRefresh.configs.vite],
  },
  {
    files: ['src/components/ui/{badge,button,tabs,toggle}.tsx'],
    rules: {
      'react-refresh/only-export-components': ['error', {
        allowConstantExport: true,
        allowExportNames: ['badgeVariants', 'buttonVariants', 'tabsListVariants', 'toggleVariants'],
      }],
    },
  },
  {
    files: ['src/ui/Shortcuts.tsx', 'src/ui/inside/inside-view/GraphDetails.tsx'],
    rules: {
      'react-refresh/only-export-components': ['error', {
        allowConstantExport: true,
        allowExportNames: ['isMac', 'MOD', 'nonTrainableLabel'],
      }],
    },
  },
  {
    // The preset cleanup owns this file and can remove its stray expression.
    files: ['src/presets/vision.ts'],
    rules: { '@typescript-eslint/no-unused-expressions': 'warn' },
  },
  {
    files: ['src/engine/**'],
    rules: {
      'no-restricted-imports': restrictImports('Keep the engine independent of the UI, presets and extension.', [
        'react', 'react-dom', 'three', '@/ui', '@/presets', 'extension',
      ]),
    },
  },
  {
    files: ['src/presets/**'],
    rules: {
      'no-restricted-imports': restrictImports('Keep presets independent of React, the UI and the extension.', [
        'react', 'react-dom', '@/ui', 'extension',
      ]),
    },
  },
  {
    files: ['src/ui/**', 'extension/src/**'],
    rules: {
      'no-restricted-imports': restrictImports('Import from the public @/engine entry point.', [], ['@/engine']),
    },
  },
)

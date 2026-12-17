# NN Dims — agent notes

Read `docs/ARCHITECTURE.md` first, then `docs/layer-catalog.md` (engine work) or `docs/ui.md` (UI work).

- pnpm only. Checks: `pnpm tsc -b && pnpm vitest run && pnpm vite build`. E2E: `pnpm playwright test`.
- `src/engine` is pure TS: never import React/DOM there. UI imports only from `@/engine`.
- User-facing text in French; code and comments in English.
- Conventional commits (`feat(engine): …`). Stay within the files your task owns.

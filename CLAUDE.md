# NN Dims — agent notes

Read `docs/ARCHITECTURE.md` first, then `docs/layer-catalog.md` (engine work) or `docs/ui.md` (UI work).

- Use pnpm. Run `pnpm check` for lint, types, architecture, unit tests and both builds. Run `pnpm lint` or `pnpm check:arch` separately.
- Run `pnpm test:e2e` for web E2E and `pnpm build:extension && pnpm test:extension` for extension E2E.
- `src/engine` is pure TS: never import React/DOM there. UI imports only from `@/engine`.
- Everything in English: code, comments, docs, UI text, error messages.
- Conventional commits (`feat(engine): …`). Stay within the files your task owns.

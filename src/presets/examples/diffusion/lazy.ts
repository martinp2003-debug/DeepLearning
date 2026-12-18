// ---- Diffusion demos. A cartoon cat latent is noised to step t; each layer's output is *approximated*
// (seeded noise + the known clean cat), with the real tensor sizes of the preset.
export function lazy<T>(f: () => T): () => T {
  let v: T | undefined
  return () => (v ??= f())
}

import { getLayerDef } from './registry'
import { parseParams } from './params'
import { product } from './tex'
import { DimensionError, type Architecture, type LayerResult, type RunResult } from './types'

/**
 * Propagate shapes through the architecture and compute parameters.
 * Pure: same architecture -> same result. Never throws; errors are reported per layer.
 * After the first failing layer, later layers have input/output = null.
 */
export function runArchitecture(arch: Architecture): RunResult {
  const ctx = { framework: arch.framework }
  const layers: LayerResult[] = []
  const errors: RunResult['errors'] = []
  let current: number[] | null = validateInput(arch.input) ? [...arch.input] : null
  if (!current) errors.push({ index: -1, id: 'input', message: 'The input shape is not valid. Enter whole numbers of at least 1, such as 16×3×128×128.' })

  let cumulative = 0
  let totals = { trainable: 0, nonTrainable: 0, weights: 0, biases: 0, act: 0 }

  arch.layers.forEach((layer, index) => {
    const base: LayerResult = {
      id: layer.id,
      type: layer.type,
      index,
      input: current,
      output: null,
      params: [],
      weights: 0,
      biases: 0,
      trainable: 0,
      nonTrainable: 0,
      cumulative,
      activationElements: 0,
      explain: [],
      warnings: [],
      error: null,
    }
    const def = getLayerDef(layer.type)
    if (!def) {
      base.error = `This app does not know the layer type ${layer.type}. Replace it with a layer from the list, or remove it.`
    } else if (current) {
      const { params, errors: perr } = parseParams(def, layer.params)
      const firstErr = Object.values(perr)[0]
      if (firstErr) {
        base.error = firstErr
      } else {
        try {
          for (const { argument, axis, sizes } of layer.inputConstraints ?? []) {
            const start = axis < 0 ? current.length + axis : axis
            const actual = start < 0 ? [] : current.slice(start, start + sizes.length)
            if (sizes.some((size, i) => size !== actual[i]))
              throw new DimensionError(`Declared ${argument} = ${sizes.join('×')} does not match the propagated input ${current.join('×')} (axes from ${axis}: ${actual.join('×') || 'missing'}).`)
          }
          const r = def.compute(current, params, ctx)
          if (r.output.some((d) => !Number.isInteger(d) || d < 1)) {
            throw new DimensionError(`This layer would produce an empty or invalid shape (${r.output.join('×')}). Reduce kernel_size or stride, or give it a larger input.`)
          }
          const trainable = r.params.filter((g) => g.trainable)
          base.output = r.output
          base.params = r.params
          base.weights = trainable.filter((g) => g.kind === 'weight').reduce((a, g) => a + g.count, 0)
          base.biases = trainable.filter((g) => g.kind === 'bias').reduce((a, g) => a + g.count, 0)
          base.trainable = base.weights + base.biases
          base.nonTrainable = r.params.filter((g) => !g.trainable).reduce((a, g) => a + g.count, 0)
          base.activationElements = product(r.output)
          base.explain = r.explain
          base.warnings = r.warnings ?? []
          if (r.internals) base.internals = r.internals
        } catch (e) {
          base.error = e instanceof Error ? e.message : String(e)
        }
      }
    }
    if (base.error) {
      errors.push({ index, id: layer.id, message: base.error })
      current = null
    } else if (base.output) {
      current = base.output
      cumulative += base.trainable
      base.cumulative = cumulative
      totals = {
        trainable: totals.trainable + base.trainable,
        nonTrainable: totals.nonTrainable + base.nonTrainable,
        weights: totals.weights + base.weights,
        biases: totals.biases + base.biases,
        act: totals.act + base.activationElements,
      }
    }
    layers.push(base)
  })

  return {
    ok: errors.length === 0,
    framework: arch.framework,
    input: arch.input,
    output: errors.length === 0 ? current : null,
    layers,
    totalTrainable: totals.trainable,
    totalNonTrainable: totals.nonTrainable,
    totalWeights: totals.weights,
    totalBiases: totals.biases,
    totalActivationElements: totals.act,
    inputElements: validateInput(arch.input) ? product(arch.input) : 0,
    errors,
  }
}

function validateInput(s: number[]): boolean {
  return Array.isArray(s) && s.length >= 1 && s.every((d) => Number.isInteger(d) && d >= 1)
}

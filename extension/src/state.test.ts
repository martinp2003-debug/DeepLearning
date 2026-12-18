import { describe, expect, it } from 'vitest'
import { lenet5, referenceCnn } from '@/presets'
import {
  buildArchitecture,
  createInitialState,
  deserializeState,
  draftFromArchitecture,
  draftKey,
  listErrors,
  reducer,
  serializeState,
} from './state'

describe('extension/state — draft to architecture & reducer', () => {
  it('initializes with Reference CNN computed accurately', () => {
    const state = createInitialState()
    expect(state.committed).not.toBeNull()
    expect(state.committed!.result.ok).toBe(true)
    expect(state.committed!.result.output).toEqual([16, 10])
    expect(state.committed!.result.totalTrainable).toBe(1_676_602)
    const flatten = state.committed!.result.layers.find((l) => l.type === 'Flatten')
    expect(flatten?.output).toEqual([16, 3136])
  })

  it('never recomputes while typing and marks draft dirty until Calculate', () => {
    const s0 = createInitialState()
    const committedBefore = s0.committed

    const s1 = reducer(s0, { type: 'setParam', id: 'l2', key: 'out_features', value: '' })
    expect(s1.committed).toBe(committedBefore)
    expect(draftKey(s1.draft)).not.toBe(s1.committed?.key)

    // Empty field causes validation error on Calculate and preserves last committed result
    const s2 = reducer(s1, { type: 'calculate' })
    expect(s2.committed).toBe(committedBefore)
    expect(listErrors(s2.draft, s2.errors).length).toBe(1)

    // Typing a valid value clears the field error but still waits for Calculate
    const s3 = reducer(s2, { type: 'setParam', id: 'l2', key: 'out_features', value: '20' })
    expect(listErrors(s3.draft, s3.errors).length).toBe(0)
    expect(s3.committed).toBe(committedBefore)

    const s4 = reducer(s3, { type: 'calculate' })
    expect(s4.committed?.result.output).toEqual([16, 20])
    expect(draftKey(s4.draft)).toBe(s4.committed?.key)
  })

  it('supports adding, reordering, changing type, and removing layers', () => {
    let s = createInitialState()
    s = reducer(s, { type: 'clearLayers' })
    expect(s.draft.layers).toHaveLength(0)

    s = reducer(s, { type: 'addLayer', layerType: 'Flatten', id: 'a' })
    s = reducer(s, { type: 'addLayer', layerType: 'Linear', id: 'b' })
    expect(s.draft.layers.map((l) => l.id)).toEqual(['a', 'b'])

    s = reducer(s, { type: 'moveLayer', id: 'b', dir: -1 })
    expect(s.draft.layers.map((l) => l.id)).toEqual(['b', 'a'])

    s = reducer(s, { type: 'changeType', id: 'b', layerType: 'ReLU' })
    expect(s.draft.layers[0].type).toBe('ReLU')
    expect(s.draft.layers[0].params).toEqual({})

    s = reducer(s, { type: 'removeLayer', id: 'b' })
    expect(s.draft.layers.map((l) => l.id)).toEqual(['a'])
  })

  it('reports invalid input dimensions in buildArchitecture', () => {
    const draft = draftFromArchitecture(referenceCnn)
    draft.input[0] = ''
    draft.input[2] = '-5'
    const { arch, errors } = buildArchitecture(draft)
    expect(arch).toBeNull()
    expect(errors.input[0]).toContain('empty')
    expect(errors.input[2]).toContain('not valid')
  })
})

describe('extension/state — saved models', () => {
  it('saves, updates, switches, and deletes named models', () => {
    let s = createInitialState()
    s = reducer(s, { type: 'setDtype', dtype: 'fp16' })
    s = reducer(s, { type: 'saveModel', name: 'Paper CNN', id: 'm1', now: 1000 })

    expect(s.savedModels).toHaveLength(1)
    expect(s.activeModelId).toBe('m1')
    expect(s.savedModels[0].dtype).toBe('fp16')

    // Load LeNet-5 and save as a second model
    s = reducer(s, { type: 'load', draft: draftFromArchitecture(lenet5), calculate: true })
    expect(s.activeModelId).toBeNull()
    s = reducer(s, { type: 'setDtype', dtype: 'bf16' })
    s = reducer(s, { type: 'saveModel', name: 'LeNet Study', id: 'm2', now: 2000 })
    expect(s.savedModels).toHaveLength(2)
    expect(s.activeModelId).toBe('m2')

    // Switch back to Paper CNN -> restores draft & fp16 & computes immediately
    s = reducer(s, { type: 'switchModel', id: 'm1' })
    expect(s.activeModelId).toBe('m1')
    expect(s.dtype).toBe('fp16')
    expect(s.committed?.result.totalTrainable).toBe(1_676_602)

    // Update active model in place
    s = reducer(s, { type: 'setParam', id: 'l2', key: 'out_features', value: '5' })
    s = reducer(s, { type: 'saveModel', name: 'Paper CNN v2', now: 3000 })
    expect(s.savedModels).toHaveLength(2)
    expect(s.savedModels.find((m) => m.id === 'm1')?.name).toBe('Paper CNN v2')

    // Save as new creates a third model
    s = reducer(s, { type: 'saveModel', name: 'Paper CNN copy', asNew: true, id: 'm3', now: 4000 })
    expect(s.savedModels).toHaveLength(3)
    expect(s.activeModelId).toBe('m3')

    // Deleting active model clears activeModelId without discarding current draft
    const draftBeforeDelete = s.draft
    s = reducer(s, { type: 'deleteModel', id: 'm3' })
    expect(s.savedModels).toHaveLength(2)
    expect(s.activeModelId).toBeNull()
    expect(s.draft).toEqual(draftBeforeDelete)
  })
})

describe('extension/state — storage serialization', () => {
  it('round-trips full state including saved models through JSON', () => {
    let s = createInitialState()
    s = reducer(s, { type: 'setParam', id: 'c1', key: 'out_channels', value: '32' })
    s = reducer(s, { type: 'setDtype', dtype: 'int8' })
    s = reducer(s, { type: 'saveModel', name: 'Compact CNN', id: 'm1', now: 12345 })

    const raw = JSON.parse(JSON.stringify(serializeState(s)))
    const restored = deserializeState(raw)
    expect(restored).not.toBeNull()
    expect(restored!.activeModelId).toBe('m1')
    expect(restored!.dtype).toBe('int8')
    expect(restored!.draft.layers[0].params.out_channels).toBe('32')
    expect(restored!.savedModels).toHaveLength(1)

    const hydrated = reducer(createInitialState(), { type: 'hydrate', persisted: restored })
    expect(hydrated.hydrated).toBe(true)
    expect(hydrated.activeModelId).toBe('m1')
    expect(hydrated.dtype).toBe('int8')
    expect(hydrated.committed?.result.layers[0].output).toEqual([16, 32, 128, 128])
  })

  it('rejects corrupted payloads and sanitizes partial fields safely', () => {
    expect(deserializeState(null)).toBeNull()
    expect(deserializeState({ v: 2, draft: {} })).toBeNull()
    expect(deserializeState({ v: 1, draft: { framework: 'invalid', input: ['1'], layers: [] } })).toBeNull()

    const partial = deserializeState({
      v: 1,
      activeModelId: 'missing-id',
      dtype: 'weird',
      draft: {
        framework: 'keras',
        input: [8, 10],
        layers: [{ id: 'x', type: 'Linear', params: { out_features: 4, bias: true } }],
      },
      savedModels: [
        { id: 'bad', name: '', draft: null },
        {
          id: 'good',
          name: '  Good Model  ',
          updatedAt: 50,
          dtype: 'fp16',
          draft: { framework: 'pytorch', input: ['4', '8'], layers: [] },
        },
        // duplicate id should be ignored
        {
          id: 'good',
          name: 'Duplicate',
          updatedAt: 60,
          dtype: 'fp32',
          draft: { framework: 'pytorch', input: ['4', '8'], layers: [] },
        },
      ],
    })

    expect(partial).not.toBeNull()
    expect(partial!.dtype).toBe('fp32')
    expect(partial!.activeModelId).toBeNull()
    expect(partial!.draft.input).toEqual(['8', '10'])
    expect(partial!.draft.layers[0].params.out_features).toBe('4')
    expect(partial!.savedModels).toHaveLength(1)
    expect(partial!.savedModels[0].name).toBe('Good Model')
  })
})

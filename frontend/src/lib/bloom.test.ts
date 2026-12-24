import { describe, expect, it } from 'vitest'
import { bestDesigns, bloom, petalPaths } from './bloom'

const genome = { num_classes: 4, layers: [
  { type: 'conv', out_channels: 16, kernel_size: 3 }, { type: 'batch_norm' }, { type: 'relu' },
  { type: 'max_pool', kernel_size: 2 }, { type: 'residual', out_channels: 128, kernel_size: 3 },
  { type: 'global_avg_pool' }, { type: 'flatten' }, { type: 'classifier', out_features: 4 }] }

describe('model flowers', () => {
  it('draws one ring per working layer, outermost first', () => {
    const { rings, classes } = bloom(genome)
    expect(rings.map(ring => ring.petal)).toEqual(['round', 'sepal', 'notch'])
    expect(rings.map(ring => ring.layer)).toEqual([0, 3, 4])
    expect(rings[0].dots).toBe(2)
    expect(rings[0].reach).toBeGreaterThan(rings[2].reach)
    expect(classes).toBe(4)
  })
  it('gives the same flower for the same layers and more petals for more channels', () => {
    expect(bloom(genome)).toEqual(bloom(structuredClone(genome)))
    const petals = (out_channels: number) => bloom({ layers: [{ type: 'conv', out_channels }] }).rings[0]
    expect(petals(64).count).toBeGreaterThan(petals(16).count)
    expect(petals(64).color).not.toBe(petals(16).color)
  })
  it('stays drawable for missing, unknown and very deep designs', () => {
    expect(bloom(undefined).rings).toEqual([])
    expect(bloom({ layers: [{ type: 'mystery' }] }).rings).toEqual([])
    const deep = bloom({ layers: Array.from({ length: 40 }, () => ({ type: 'conv', out_channels: 4096, kernel_size: 7 })) }).rings
    expect(deep.every(ring => ring.reach > 0)).toBe(true)
    expect(deep.flatMap(petalPaths).join('')).not.toMatch(/NaN|Infinity/)
  })
  it('picks the best measured design of each run', () => {
    const row = (experiment_id: string, id: string, validation_accuracy?: number) => ({ experiment_id, id, genome, metrics: { validation_accuracy } })
    const best = bestDesigns([row('a', '1', .4), row('a', '2', .9), row('a', '3'), row('b', '4')])
    expect(best.get('a')?.id).toBe('2')
    expect(best.has('b')).toBe(false)
  })
})

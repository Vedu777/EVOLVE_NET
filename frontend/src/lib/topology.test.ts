import { describe, expect, it } from 'vitest'
import { bestDesigns, planes } from './topology'

const genome = { num_classes: 4, layers: [
  { type: 'conv', out_channels: 16, kernel_size: 3 }, { type: 'batch_norm' }, { type: 'relu' },
  { type: 'max_pool', kernel_size: 2 }, { type: 'residual', out_channels: 128, kernel_size: 3 },
  { type: 'global_avg_pool' }, { type: 'flatten' }, { type: 'classifier', out_features: 4 }] }

describe('architecture planes', () => {
  it('preserves every layer in order, including normalization and activation', () => {
    expect(planes(genome).map(p=>p.type)).toEqual(genome.layers.map(l=>l.type))
    expect(planes(genome)[0].size).toBeLessThan(planes(genome)[4].size)
    expect(planes(genome)).toEqual(planes(structuredClone(genome)))
  })
  it('handles absent, unknown and very wide layers', () => {
    expect(planes()).toEqual([])
    for(const out_channels of [Infinity, -1, 4096]){
      const [layer]=planes({layers:[{type:'unknown',out_channels}]})
      expect(layer.color).toBeTruthy()
      expect(layer.size).toBeGreaterThan(0)
      expect(layer.size).toBeLessThanOrEqual(1.18)
    }
  })
  it('picks the best measured design of each run', () => {
    const row = (experiment_id: string, id: string, validation_accuracy?: number) => ({ experiment_id, id, genome, metrics: { validation_accuracy } })
    const best = bestDesigns([row('a', '1', .4), row('a', '2', .9), row('a', '3'), row('b', '4')])
    expect(best.get('a')?.id).toBe('2')
    expect(best.has('b')).toBe(false)
  })
})

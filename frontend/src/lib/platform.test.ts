import { describe, expect, it } from 'vitest'
import { diffConfig, metricDeltas } from './diff'
import { finishedRuns, statusMap } from './notify'

const run = (id: string, status: string) => ({ id, name: id, status })

describe('finished run detection', () => {
  it('reports only runs that were active before and are finished now', () => {
    const before = statusMap([run('a', 'running'), run('b', 'queued'), run('c', 'completed'), run('d', 'running')])
    const after = [run('a', 'completed'), run('b', 'cancelled'), run('c', 'completed'), run('d', 'running'), run('new', 'completed')]
    expect(finishedRuns(before, after).map(item => item.id)).toEqual(['a', 'b'])
  })
  it('stays quiet on the first load', () => {
    expect(finishedRuns(new Map(), [run('a', 'completed')])).toEqual([])
  })
})

describe('comparison', () => {
  it('puts differing settings first and ignores names', () => {
    const rows = diffConfig({ name: 'x', epochs: 1, seed: 1 }, { name: 'y', epochs: 5, seed: 1 })
    expect(rows.map(row => [row.key, row.differs])).toEqual([['epochs', true], ['seed', false]])
  })
  it('treats a setting missing on one side as different', () => {
    expect(diffConfig({ notes: 1 }, {})[0]).toMatchObject({ b: 'not set', differs: true })
  })
  it('gives B minus A and leaves unmeasured values blank', () => {
    const rows = metricDeltas({ final_test_metrics: { accuracy: .5 } }, { final_test_metrics: { accuracy: .75 } })
    expect(rows.find(row => row.label === 'Test accuracy')?.delta).toBeCloseTo(.25)
    expect(rows.find(row => row.label === 'Parameters')?.delta).toBeNull()
  })
})

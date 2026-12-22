import { useEffect, useState } from 'react'
import { apiBlob } from '../api'
import { percent } from '../lib/format'
import { ChartHint } from './Hint'

export type WrongPrediction = { test_index: number; filename: string | null; true: string; predicted: string; confidence: number; image: string; heatmap: string | null }

function ArtifactImage({ experimentId, name, alt, token }: { experimentId: string; name: string; alt: string; token?: string }) {
  const [url, setUrl] = useState<string>()
  const [failed, setFailed] = useState(false)
  useEffect(() => {
    let active = true, created: string | undefined
    setUrl(undefined); setFailed(false)
    apiBlob(`/api/v1/experiments/${experimentId}/artifacts/${encodeURIComponent(name)}`, token)
      .then(blob => { if (active) { created = URL.createObjectURL(blob); setUrl(created) } })
      .catch(() => { if (active) setFailed(true) })
    return () => { active = false; if (created) URL.revokeObjectURL(created) }
  }, [experimentId, name, token])
  if (failed) return <div className="review-placeholder">Image unavailable</div>
  return url ? <img src={url} alt={alt}/> : <div className="review-placeholder">Loading…</div>
}

export function WrongPredictions({ experimentId, items, total, token }: { experimentId: string; items: WrongPrediction[]; total: number; token?: string }) {
  const [filter, setFilter] = useState('')
  const [heat, setHeat] = useState(false)
  const classes = [...new Set(items.map(item => item.true))].sort()
  const hasHeat = items.some(item => item.heatmap)
  return <section className="panel report-panel">
    <div className="panel-heading"><div><div className="eyebrow">WHERE THE MODEL GOES WRONG</div><h2>Wrong predictions<ChartHint id="wrong"/></h2></div>
      {items.length > 0 && <div className="review-controls">
        <select aria-label="Filter by actual class" value={filter} onChange={event => setFilter(event.target.value)}><option value="">All classes</option>{classes.map(name => <option key={name} value={name}>Actual: {name}</option>)}</select>
        {hasHeat && <button type="button" className="button secondary" aria-pressed={heat} onClick={() => setHeat(value => !value)}>{heat ? 'Show images' : 'Show heat maps'}</button>}
      </div>}</div>
    {items.length === 0 ? <p className="muted">The model got every test image right.</p> : <>
      <p className="chart-caption">Showing {items.length} of {total} wrong test images.{heat && ' Highlights regions that influenced the prediction. Helpful hint, not proof.'}</p>
      <div className="review-grid">{items.filter(item => !filter || item.true === filter).map(item => {
        const caption = `Actual: ${item.true}, predicted: ${item.predicted} (${percent(item.confidence, 0)})`
        const name = heat && item.heatmap ? item.heatmap : item.image
        return <figure key={item.image}><ArtifactImage experimentId={experimentId} name={name} alt={caption} token={token}/><figcaption title={item.filename || undefined}>{caption}{heat && !item.heatmap && <em> No highlight for this image.</em>}</figcaption></figure>
      })}</div>
    </>}
  </section>
}

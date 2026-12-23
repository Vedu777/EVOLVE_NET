import { useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { api, type Dataset } from '../api'

export function SampleButton({ token, created, onDone }: { token?: string; created: () => void; onDone?: () => void }) {
  const navigate = useNavigate()
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  async function start() {
    setBusy(true); setError('')
    try {
      const dataset = await api<Dataset>('/api/v1/datasets/sample', { method: 'POST' }, token)
      created(); onDone?.(); navigate(`/new?sample=${dataset.id}`)
    } catch (e) { setError(e instanceof Error ? e.message : 'Could not create the sample data') } finally { setBusy(false) }
  }
  return <><button type="button" className="button secondary" onClick={start} disabled={busy}>{busy ? 'Preparing sample…' : 'Try with sample data'}</button>{error && <div className="alert error">{error}</div>}</>
}

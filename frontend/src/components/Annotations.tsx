import { useEffect, useState } from 'react'
import { api } from '../api'
import type { Experiment } from '../types'

export function Annotations({ experiment, token }: { experiment: Experiment; token: string | undefined }) {
  const [notes, setNotes] = useState('')
  const [tags, setTags] = useState('')
  const [saved, setSaved] = useState<string[]>([])
  const [message, setMessage] = useState('')
  // Reset only when another run is opened: polling must not overwrite what is being typed.
  useEffect(() => { setNotes(experiment.notes || ''); setTags((experiment.tags || []).join(', ')); setSaved(experiment.tags || []); setMessage('') }, [experiment.id])
  async function save() {
    try {
      const updated = await api<Experiment>(`/api/v1/experiments/${experiment.id}`, { method: 'PATCH', body: JSON.stringify({ notes, tags: tags.split(',').map(tag => tag.trim()).filter(Boolean) }) }, token)
      setSaved(updated.tags || []); setTags((updated.tags || []).join(', ')); setMessage('Saved')
    } catch (error) { setMessage(error instanceof Error ? error.message : 'Could not save') }
  }
  return <section className="panel dataset-form"><div className="eyebrow">YOUR NOTES</div><h2>Notes and tags</h2>
    <label>Notes<textarea rows={3} maxLength={4000} value={notes} onChange={event => { setNotes(event.target.value); setMessage('') }} placeholder="What were you testing?"/></label>
    <label>Tags, separated by commas (up to 10)<input value={tags} onChange={event => { setTags(event.target.value); setMessage('') }} placeholder="baseline, night run"/></label>
    {saved.length > 0 && <div className="field-tags">{saved.map(tag => <span key={tag}>{tag}</span>)}</div>}
    <div className="export-actions"><button className="button secondary" onClick={save}>Save notes</button>{message && <small className="muted" role="status">{message}</small>}</div>
  </section>
}

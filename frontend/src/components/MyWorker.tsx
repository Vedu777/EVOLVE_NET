import { useEffect, useState } from 'react'
import { api, apiBase } from '../api'
import { PageTitle } from './ui'

type Key = { id: string; name: string; created_at: string; last_used_at: string | null; token?: string }

export function MyWorker({ token, online }: { token: string | undefined; online?: boolean }) {
  const [keys, setKeys] = useState<Key[]>([])
  const [name, setName] = useState('My computer')
  const [created, setCreated] = useState<Key>()
  const [error, setError] = useState('')
  const load = () => api<{ items: Key[] }>('/api/v1/worker-tokens', {}, token).then(value => setKeys(value.items)).catch(e => setError(e.message))
  useEffect(() => { load() }, [token])
  const run = (action: Promise<unknown>) => action.then(() => { setError(''); load() }).catch(e => setError(e.message))
  const create = () => run(api<Key>('/api/v1/worker-tokens', { method: 'POST', body: JSON.stringify({ name: name.trim() || 'My computer' }) }, token).then(setCreated))
  const remove = (key: Key) => { if (window.confirm(`Remove the key "${key.name}"? A worker using it stops getting jobs.`)) { if (created?.id === key.id) setCreated(undefined); run(api(`/api/v1/worker-tokens/${key.id}`, { method: 'DELETE' }, token)) } }
  return <><PageTitle eyebrow="ACCOUNT / COMPUTE" title="My compute worker" description="Train on your own computer and GPU. Your worker only ever receives your experiments."/>
    <div className={`alert ${online ? 'success' : 'info'}`} role="status">{online ? 'A worker for your account is connected.' : 'No worker for your account is connected right now.'}</div>
    <section className="panel dataset-form"><div className="eyebrow">STEP 1</div><h2>Create a key for your computer</h2>
      <div className="form-row"><label>Name<input value={name} maxLength={80} onChange={e => setName(e.target.value)}/></label><button className="button primary" onClick={create}>Create key</button></div>
      {error && <div className="alert error">{error}</div>}
      {created?.token && <><div className="alert info"><b>Copy this key now. It is shown only once.</b> Keep it private: anyone who has it can receive your experiments and images.</div>
        <pre>{created.token}</pre><button className="button secondary" onClick={() => navigator.clipboard.writeText(created.token!)}>Copy key</button></>}
    </section>
    <section className="panel report-panel"><div className="eyebrow">STEP 2</div><h2>Start the worker on that computer</h2>
      <p className="muted">It needs Python 3.11 and the EVOLVE-NET project folder. Run these once to install. The second line adds NVIDIA GPU support; leave it out if the computer has no NVIDIA GPU. (PowerShell)</p>
      <pre>{`py -3.11 -m venv .venv
.\\.venv\\Scripts\\python.exe -m pip install --index-url https://download.pytorch.org/whl/cu134 torch
.\\.venv\\Scripts\\python.exe -m pip install -r requirements-api.txt`}</pre>
      <p className="muted">Then start the worker, and leave it running:</p>
      <pre>{`$env:EVOLVE_WORKER_TOKEN="${created?.token || 'paste-your-key-here'}"
.\\.venv\\Scripts\\python.exe -m backend.app.worker --api-url ${apiBase}`}</pre>
      {/127\.0\.0\.1|localhost/.test(apiBase) && <p className="muted">This address only works on the computer running the server. From another computer, use the address where the server is hosted.</p>}
    </section>
    <section className="panel report-panel"><div className="eyebrow">YOUR KEYS</div><h2>Computers</h2>
      <div className="table-wrap"><table><thead><tr><th>NAME</th><th>CREATED</th><th>LAST USED</th><th/></tr></thead><tbody>
        {keys.map(key => <tr key={key.id}><td>{key.name}</td><td>{new Date(key.created_at).toLocaleDateString()}</td><td>{key.last_used_at ? new Date(key.last_used_at).toLocaleDateString() : 'never'}</td><td><button className="button danger-ghost" onClick={() => remove(key)}>Remove</button></td></tr>)}
        {!keys.length && <tr><td colSpan={4} className="empty-cell">No keys yet.</td></tr>}
      </tbody></table></div></section>
  </>
}

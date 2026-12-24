import React, { useEffect, useState } from 'react'
import { useSearchParams } from 'react-router-dom'
import { ChevronRight, ShieldCheck, Wifi } from 'lucide-react'
import { api, type Dataset, type Experiment } from '../api'
import { estimateDuration, formWarnings, type Timing } from '../lib/estimate'
import { applyPreset, applySampleStart, matchPreset, presets, type PresetId } from '../lib/presets'
import { Hint } from './Hint'
import { SampleButton } from './SampleData'
import { PageTitle, SummaryRow } from './ui'

const algorithms = [['random_search', 'Random Search'], ['genetic_algorithm', 'Genetic Algorithm'], ['hill_climbing', 'Hill Climbing'], ['simulated_annealing', 'Simulated Annealing'], ['nsga2', 'NSGA-II']]

const initialForm = { name: 'Image classification search', dataset_id: '', algorithm: 'random_search', objectives: ['accuracy'], seed: 42, input_height: 64, input_width: 64, population_size: 2, generations: 2, evaluation_budget: 4, epochs: 1, batch_size: 16, max_batches: null, device: 'auto', validation_fraction: .15, test_fraction: .15, stratified_split: true, constraints: {}, max_depth: 8, max_channels: 32, max_width: 64, phase4_robustness: false, phase4_calibration: false, use_meta_controller: false, adaptive_search: false, n_seeds: 1, compare_baseline: false, final_retrain_epochs: 0, learning_rate: .001, optimizer: 'adam', weight_decay: 0, lr_scheduler: 'none', patience: 3, horizontal_flip: false, random_crop_padding: 0, color_jitter: 0, early_pruning: false, kernel_options: [3], depthwise_separable: false }

export function NewExperiment({ datasets, token, created }: { datasets: Dataset[]; token: string | undefined; created: () => void }) {
  const [step,go]=useState(0)
  const [form, setForm] = useState<any>(initialForm)
  const [busy, setBusy] = useState(false)
  const [message, setMessage] = useState('')
  const [err, setErr] = useState('')
  const [worker, setWorker] = useState<any>()
  const [timing, setTiming] = useState<Timing | null>(null)
  const [presetNote, setPresetNote] = useState('')

  const sample = useSearchParams()[0].get('sample')
  useEffect(() => {
    if (!sample) return
    setForm((f: any) => applySampleStart(f, sample))
  }, [sample])
  useEffect(() => { if (datasets.length && !form.dataset_id && !sample) setForm((f: any) => ({ ...f, dataset_id: datasets[0].id })) }, [datasets])
  useEffect(() => {
    let alive = true
    const refreshWorker = () => api<any>('/api/v1/config', {}, token).then(value => { if (alive) setWorker(value.compute_worker) }).catch(() => { if (alive) setWorker(undefined) })
    refreshWorker()
    const timer = window.setInterval(refreshWorker, 8000)
    return () => { alive = false; window.clearInterval(timer) }
  }, [token])
  useEffect(() => {
    setTiming(null)
    if (!form.dataset_id) return
    let alive = true
    api<Timing>(`/api/v1/analytics/timing?dataset_id=${form.dataset_id}&device=${form.device}`, {}, token).then(value => { if (alive) setTiming(value) }).catch(() => { })
    return () => { alive = false }
  }, [form.dataset_id, form.device, token])

  const update = (key: string, value: any) => { setPresetNote(''); setForm((f: any) => ({ ...f, [key]: value })) }
  function choosePreset(id: PresetId) {
    const { form: next, changed } = applyPreset(form, id)
    setForm(next)
    setPresetNote(changed ? `${presets[id].label} preset applied. Changed ${changed} setting${changed === 1 ? '' : 's'}.` : `Settings already match ${presets[id].label}.`)
  }

  async function submit(e: React.FormEvent) {
    e.preventDefault(); if(step<2){if(form.dataset_id)go(step+1);return}
    setBusy(true); setErr(''); setMessage('')
    try {
      const constraints: Record<string, number> = {}
      for (const [key, value] of Object.entries({ parameter_count: form.max_parameters, latency_median_seconds: form.max_latency_ms ? Number(form.max_latency_ms) / 1000 : '', model_size_bytes: form.max_model_size_mb ? Number(form.max_model_size_mb) * 1024 * 1024 : '', peak_cuda_memory_allocated_bytes: form.max_cuda_memory_mb ? Number(form.max_cuda_memory_mb) * 1024 * 1024 : '', flops: form.max_flops })) {
        if (value !== '' && value != null) constraints[key] = Number(value)
      }
      const payload = { ...form, constraints }
      delete payload.max_parameters; delete payload.max_latency_ms; delete payload.max_model_size_mb; delete payload.max_cuda_memory_mb; delete payload.max_flops
      const { n_seeds: count, ...config } = payload
      if (count > 1) {
        const seeds = Array.from({ length: count }, (_, i) => config.seed + i)
        const group = await api<{ id: string }>('/api/v1/experiment-groups', { method: 'POST', body: JSON.stringify({ config, seeds }) }, token)
        setMessage(`${count} runs queued as a seed group · ${group.id}`)
      } else {
        const res = await api<Experiment>('/api/v1/experiments', { method: 'POST', body: JSON.stringify(config) }, token)
        setMessage(`Experiment queued · ${res.id}`)
      }
      created()
    } catch (ex) { setErr(ex instanceof Error ? ex.message : 'Unable to queue experiment') } finally { setBusy(false) }
  }

  const workerOnline = !!worker?.online
  const dataset = datasets.find(d => d.id === form.dataset_id)
  const activePreset = matchPreset(form)
  const estimate = estimateDuration(form, dataset?.metadata, timing, !!worker?.hardware?.cuda_available)
  const warnings = formWarnings(form, dataset?.metadata)

  return <><PageTitle eyebrow="EXPERIMENT BUILDER" title="Configure a search" description="Set up image classification, data splits, search goals, and a compute budget." />
    <div className="wizard">{['Dataset & preset','Search goals','Compute & review'].map((label,i)=><button key={label} disabled={i>0&&!form.dataset_id} aria-current={step===i?'step':undefined} onClick={()=>go(i)}>{i+1} · {label}</button>)}</div><form className="builder-grid" onInvalidCapture={event=>{const n=(event.target as HTMLElement).closest<HTMLElement>('[data-step]');if(n)go(Number(n.dataset.step))}} onSubmit={submit}><section className="panel builder-main"><div data-step="0" hidden={step!==0}>
      <div className="eyebrow">START FROM A PRESET · {activePreset === 'custom' ? 'CUSTOM' : presets[activePreset].label.toUpperCase()}</div>
      <div className="preset-grid">{(Object.keys(presets) as PresetId[]).map(id => <button type="button" key={id} aria-pressed={activePreset === id} onClick={() => choosePreset(id)} className={`algorithm-card ${activePreset === id ? 'chosen' : ''}`}><div className="algo-radio" /><b>{presets[id].label}</b><small>{presets[id].note}</small></button>)}</div>
      {presetNote && <div className="alert info" role="status">{presetNote}</div>}
      {sample && <div className="alert success" role="status"><b>Sample data is ready. What happens next:</b> The settings are filled in: the Quick test, trained for 15 epochs so the first model is usable. 1. Press “Review and queue experiment” at the bottom. 2. Keep the compute worker running; watch progress under Experiments. 3. Open the finished run to read the summary, the confusion matrix and the code to use your model.</div>}
      {!datasets.length && !sample && <div className="alert info"><p>No datasets yet. Upload your own in Dataset laboratory, or practise on built-in shapes.</p><SampleButton token={token} created={created} /></div>}

      <div className="step-head"><span>01</span><div><h2>Dataset and task</h2><p>EVOLVE-NET currently supports image classification with labels from class-folder names.</p></div></div>
      <label htmlFor="f-name"><span className="field-title">Experiment name<Hint id="name" /></span><input id="f-name" aria-label="Experiment name" value={form.name} onChange={e => update('name', e.target.value)} required /></label>
      <label htmlFor="f-dataset"><span className="field-title">Dataset<Hint id="dataset" /></span><select id="f-dataset" aria-label="Dataset" value={form.dataset_id} onChange={e => update('dataset_id', e.target.value)} required><option value="">Select your validated dataset</option>{datasets.map(d => <option key={d.id} value={d.id}>{d.name} · {d.metadata.num_samples?.toLocaleString()} images · {d.metadata.num_classes} classes</option>)}</select></label>
      {dataset && <div className="alert info">{dataset.metadata.num_classes} detected classes: {(dataset.metadata.classes || []).join(', ')} · {dataset.metadata.partitioned ? 'Uses the supplied train/validation/test folders' : 'Choose percentages for a seeded automatic split.'}</div>}
      <div className="field-title"><small>Data split</small><Hint id="split" /></div>
      <div className="form-row"><label>Training (%)<input type="number" min={1} max={98} value={Math.round((1 - form.validation_fraction - form.test_fraction) * 100)} onChange={e => update('validation_fraction', Math.max(.01, (100 - Number(e.target.value) - Math.round(form.test_fraction * 100)) / 100))} /></label><label>Validation (%)<input type="number" min={1} max={98} value={Math.round(form.validation_fraction * 100)} onChange={e => update('validation_fraction', Math.max(.01, Number(e.target.value) / 100))} /></label><label>Test (%)<input type="number" min={1} max={98} value={Math.round(form.test_fraction * 100)} onChange={e => update('test_fraction', Math.max(.01, Number(e.target.value) / 100))} /></label></div>
      <small>Validation and test must each be at least 1%; search selection needs validation data and the final report needs held-out test data.</small>
      <div className="check-row"><label><input type="checkbox" checked={form.stratified_split} onChange={e => update('stratified_split', e.target.checked)} /> Preserve class proportions (stratified split)</label><Hint id="stratified" /></div>
      <small>Validation is used to select architectures. Test images remain held out until the search finishes.</small>

      </div><div data-step="1" hidden={step!==1}><div className="step-head"><span>02</span><div><h2>Search goals</h2><p>Choose what the search should improve. Multiple goals require NSGA-II.</p></div></div>
      <div className="field-title"><small>Search strategy</small><Hint id="algorithm" /></div>
      <div className="algorithm-grid">{algorithms.map(([id, label]) => <button type="button" key={id} onClick={() => { update('algorithm', id); if (id !== 'nsga2' && form.objectives.length > 1) update('objectives', [form.objectives[0]]) }} className={`algorithm-card ${form.algorithm === id ? 'chosen' : ''}`}><div className="algo-radio" /><b>{label}</b><small>{id === 'nsga2' ? 'Multi-objective' : 'Single objective'}</small></button>)}</div>
      <label htmlFor="f-objectives"><span className="field-title">Optimization objectives<Hint id="objectives" /></span><select id="f-objectives" aria-label="Optimization objectives" multiple={form.algorithm === 'nsga2'} value={form.algorithm === 'nsga2' ? form.objectives : form.objectives[0]} onChange={e => update('objectives', Array.from(e.target.selectedOptions).map(o => o.value))}><option value="accuracy">Validation accuracy · maximize</option><option value="loss">Validation loss · minimize</option><option value="latency">Inference latency · minimize</option><option value="model_size">Model size · minimize</option><option value="memory">CUDA memory · minimize (CUDA only)</option><option value="flops">FLOPs · minimize</option><option value="robustness">Corruption robustness · maximize</option></select></label>

      </div><div data-step="2" hidden={step!==2}><div className="step-head"><span>03</span><div><h2>Compute and limits</h2><p>These are hard upper limits: candidates that exceed them are rejected.</p></div></div>
      {worker?.hardware && <div className="alert info">{workerOnline ? 'Connected worker' : 'Last worker report'}: {worker.hardware.gpu_name || worker.hardware.cpu_name || 'unknown'} · CUDA {worker.hardware.cuda_available ? 'available' : 'unavailable'}{worker.hardware.gpu_memory_bytes ? ` · ${(worker.hardware.gpu_memory_bytes / 1024 / 1024 / 1024).toFixed(1)} GB GPU memory` : ''}. Measurements apply to this worker only.</div>}
      <div className="form-row">
        <label htmlFor="f-device"><span className="field-title">Worker execution device<Hint id="device" /></span><select id="f-device" aria-label="Worker execution device" value={form.device} onChange={e => update('device', e.target.value)}><option value="auto">Automatic</option><option value="cpu">CPU</option><option value="cuda">NVIDIA CUDA</option></select></label>
        <label htmlFor="f-epochs"><span className="field-title">Epochs per candidate<Hint id="epochs" /></span><input id="f-epochs" aria-label="Epochs per candidate" type="number" min={1} max={500} value={form.epochs} onChange={e => update('epochs', +e.target.value)} /></label>
        <label htmlFor="f-batch"><span className="field-title">Batch size<Hint id="batch_size" /></span><input id="f-batch" aria-label="Batch size" type="number" min={1} max={1024} value={form.batch_size} onChange={e => update('batch_size', +e.target.value)} /></label>
      </div>
      <div className="form-row">
        <label htmlFor="f-params"><span className="field-title">Max parameters (optional)<Hint id="max_parameters" /></span><input id="f-params" aria-label="Max parameters" type="number" min={1} value={form.max_parameters || ''} onChange={e => update('max_parameters', e.target.value)} /></label>
        <label htmlFor="f-latency"><span className="field-title">Max latency, ms (optional)<Hint id="max_latency_ms" /></span><input id="f-latency" aria-label="Max latency in milliseconds" type="number" min={.01} step="any" value={form.max_latency_ms || ''} onChange={e => update('max_latency_ms', e.target.value)} /></label>
        <label htmlFor="f-size"><span className="field-title">Max model size, MB<Hint id="max_model_size_mb" /></span><input id="f-size" aria-label="Max model size in MB" type="number" min={.01} step="any" value={form.max_model_size_mb || ''} onChange={e => update('max_model_size_mb', e.target.value)} /></label>
      </div>
      <div className="form-row">
        <label htmlFor="f-seeds"><span className="field-title">Run on several seeds<Hint id="n_seeds" /></span><select id="f-seeds" aria-label="Number of seeds" value={form.n_seeds} disabled={form.adaptive_search} onChange={e => update('n_seeds', +e.target.value)}><option value={1}>Off (one run)</option>{[2, 3, 5, 10].map(count => <option key={count} value={count}>{count} seeds</option>)}</select></label>
        <label htmlFor="f-retrain"><span className="field-title">Final retrain epochs<Hint id="final_retrain" /></span><input id="f-retrain" aria-label="Final retrain epochs" type="number" min={0} max={200} disabled={form.adaptive_search} value={form.final_retrain_epochs} onChange={e => update('final_retrain_epochs', +e.target.value)} /></label>
      </div>
      <div className="check-row"><label><input type="checkbox" checked={form.compare_baseline} disabled={form.adaptive_search} onChange={e => update('compare_baseline', e.target.checked)} /> Compare with simple baselines</label><Hint id="compare_baseline" /></div>
      <details><summary>Advanced settings</summary><div className="form-row">
        <label htmlFor="f-budget"><span className="field-title">Candidate evaluation budget<Hint id="evaluation_budget" /></span><input id="f-budget" aria-label="Candidate evaluation budget" type="number" min={form.adaptive_search ? 15 : 1} max={10000} value={form.evaluation_budget} onChange={e => update('evaluation_budget', +e.target.value)} /></label>
        <label htmlFor="f-seed"><span className="field-title">Random seed<Hint id="seed" /></span><input id="f-seed" aria-label="Random seed" type="number" value={form.seed} onChange={e => update('seed', +e.target.value)} /></label>
        <label htmlFor="f-population"><span className="field-title">Population size<Hint id="population_size" /></span><input id="f-population" aria-label="Population size" type="number" min={2} max={256} value={form.population_size} onChange={e => update('population_size', +e.target.value)} /></label>
        <label htmlFor="f-generations"><span className="field-title">Generations<Hint id="generations" /></span><input id="f-generations" aria-label="Generations" type="number" min={1} max={1000} value={form.generations} onChange={e => update('generations', +e.target.value)} /></label>
        <label htmlFor="f-cuda"><span className="field-title">Max CUDA memory, MB<Hint id="max_cuda_memory_mb" /></span><input id="f-cuda" aria-label="Max CUDA memory in MB" type="number" min={.01} value={form.max_cuda_memory_mb || ''} onChange={e => update('max_cuda_memory_mb', e.target.value)} /></label>
        <label htmlFor="f-flops"><span className="field-title">Max FLOPs<Hint id="max_flops" /></span><input id="f-flops" aria-label="Max FLOPs" type="number" min={1} value={form.max_flops || ''} onChange={e => update('max_flops', e.target.value)} /></label>
        <label htmlFor="f-height"><span className="field-title">Image height<Hint id="input_size" /></span><input id="f-height" aria-label="Image height" type="number" min={16} max={512} value={form.input_height} onChange={e => update('input_height', +e.target.value)} /></label>
        <label>Image width<input type="number" min={16} max={512} value={form.input_width} onChange={e => update('input_width', +e.target.value)} /></label>
        <label htmlFor="f-cap"><span className="field-title">Train/validation batch cap (blank = full dataset)<Hint id="max_batches" /></span><input id="f-cap" aria-label="Train and validation batch cap" type="number" min={1} value={form.max_batches ?? ''} placeholder="Unlimited" onChange={e => update('max_batches', e.target.value == '' ? null : +e.target.value)} /></label>
      </div>
        <div className="split-line" /><div className="eyebrow">TRAINING</div>
        <div className="form-row">
          <label htmlFor="f-lr"><span className="field-title">Learning rate<Hint id="learning_rate" /></span><input id="f-lr" aria-label="Learning rate" type="number" min={0.000001} max={1} step="any" value={form.learning_rate} onChange={e => update('learning_rate', +e.target.value)} /></label>
          <label htmlFor="f-optimizer"><span className="field-title">Optimizer<Hint id="optimizer" /></span><select id="f-optimizer" aria-label="Optimizer" value={form.optimizer} onChange={e => update('optimizer', e.target.value)}><option value="adam">Adam</option><option value="adamw">AdamW</option><option value="sgd">SGD with momentum</option></select></label>
          <label htmlFor="f-scheduler"><span className="field-title">Learning rate schedule<Hint id="lr_scheduler" /></span><select id="f-scheduler" aria-label="Learning rate schedule" value={form.lr_scheduler} onChange={e => update('lr_scheduler', e.target.value)}><option value="none">Constant</option><option value="cosine">Cosine</option><option value="step">Step</option></select></label>
          <label htmlFor="f-decay"><span className="field-title">Weight decay<Hint id="weight_decay" /></span><input id="f-decay" aria-label="Weight decay" type="number" min={0} max={1} step="any" value={form.weight_decay} onChange={e => update('weight_decay', +e.target.value)} /></label>
          <label htmlFor="f-patience"><span className="field-title">Early-stopping patience<Hint id="patience" /></span><input id="f-patience" aria-label="Early-stopping patience" type="number" min={0} max={500} value={form.patience} onChange={e => update('patience', +e.target.value)} /></label>
          <label htmlFor="f-crop"><span className="field-title">Random shift, pixels<Hint id="random_crop_padding" /></span><input id="f-crop" aria-label="Random shift in pixels" type="number" min={0} max={16} value={form.random_crop_padding} onChange={e => update('random_crop_padding', +e.target.value)} /></label>
          <label htmlFor="f-jitter"><span className="field-title">Brightness and contrast jitter<Hint id="color_jitter" /></span><input id="f-jitter" aria-label="Brightness and contrast jitter" type="number" min={0} max={0.5} step={0.05} value={form.color_jitter} onChange={e => update('color_jitter', +e.target.value)} /></label>
        </div>
        <div className="check-row">
          <label><input type="checkbox" checked={form.horizontal_flip} onChange={e => update('horizontal_flip', e.target.checked)} /> Random horizontal flip</label><Hint id="horizontal_flip" />
          <label><input type="checkbox" checked={form.early_pruning} onChange={e => update('early_pruning', e.target.checked)} /> Stop weak candidates early</label><Hint id="early_pruning" />
        </div>
        <div className="split-line" /><div className="eyebrow">SEARCH SPACE</div>
        <div className="form-row">
          <label htmlFor="f-kernels"><span className="field-title">Kernel sizes to try<Hint id="kernel_options" /></span><select id="f-kernels" aria-label="Kernel sizes to try" value={form.kernel_options.join(',')} onChange={e => update('kernel_options', e.target.value.split(',').map(Number))}><option value="3">3×3 only</option><option value="3,5">3×3 and 5×5</option><option value="3,5,7">3×3, 5×5 and 7×7</option></select></label>
        </div>
        <div className="check-row">
          <label><input type="checkbox" checked={form.depthwise_separable} onChange={e => update('depthwise_separable', e.target.checked)} /> Allow depthwise separable layers</label><Hint id="depthwise_separable" />
        </div>
        <div className="split-line" />
        <div className="check-row">
          <label><input type="checkbox" checked={form.phase4_robustness} onChange={e => update('phase4_robustness', e.target.checked)} /> Evaluate corruption robustness</label><Hint id="robustness" />
          <label><input type="checkbox" checked={form.phase4_calibration} onChange={e => update('phase4_calibration', e.target.checked)} /> Calibration analysis</label><Hint id="calibration" />
          <label><input type="checkbox" checked={form.adaptive_search} onChange={e => { update('adaptive_search', e.target.checked); if (e.target.checked) { update('n_seeds', 1); update('compare_baseline', false); update('final_retrain_epochs', 0); update('use_meta_controller', true); if (form.evaluation_budget < 15) update('evaluation_budget', 15) } }} /> Adaptive Meta-Search (requires configured controller and 15+ evaluations)</label><Hint id="adaptive" />
        </div></details>
      </div>{err && <div className="alert error">{err}</div>}{message && <div className="alert success">{message}</div>}
      <div className="section-actions">{step>0&&<button type="button" className="button" onClick={()=>go(step-1)}>Back</button>}{step<2?<button type="button" key="next" className="button primary" disabled={!form.dataset_id} onClick={()=>go(step+1)}>Continue →</button>:<button key="queue" className="button primary" disabled={busy || !form.dataset_id}>{busy ? 'Submitting…' : 'Review and queue experiment'}<ChevronRight size={16} /></button>}</div>
    </section>
      <aside className="panel builder-side"><div className="eyebrow">CONFIGURATION REVIEW</div><h3>{form.name || 'Untitled search'}</h3>
        <SummaryRow label="Dataset" value={dataset?.name || 'Choose a dataset'} /><SummaryRow label="Task" value="Image classification" /><SummaryRow label="Search" value={form.adaptive_search ? 'Adaptive Meta-Search' : form.algorithm.replaceAll('_', ' ')} /><SummaryRow label="Budget" value={`${form.evaluation_budget} candidates · ${form.epochs} epoch(s) each`} /><SummaryRow label="Execution" value={form.device} /><SummaryRow label="Objectives" value={form.objectives.join(', ')} />{form.n_seeds > 1 && <SummaryRow label="Repeats" value={`${form.n_seeds} seeds`} />}<SummaryRow label="Split" value={`${Math.round((1 - form.validation_fraction - form.test_fraction) * 100)}/${Math.round(form.validation_fraction * 100)}/${Math.round(form.test_fraction * 100)}%`} />
        {estimate && <SummaryRow label="Estimated time" value={estimate.text} />}
        {warnings.map(warning => <div className="helper-note" key={warning}><ShieldCheck size={15} /><span>{warning}</span></div>)}
        <div className="helper-note"><ShieldCheck size={15} /><span>The held-out test set is measured after architecture selection.</span></div><div className="helper-note"><Wifi size={15} /><span>Execution uses the connected worker. CUDA must be available there. The app does not emulate another target device.</span></div>
      </aside></form></>
}

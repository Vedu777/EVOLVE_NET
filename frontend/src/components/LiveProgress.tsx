import { Plot } from './Plot'
import { CartesianGrid, Line, LineChart, Tooltip, XAxis, YAxis } from 'recharts'
import type { Experiment } from '../types'
import { percent } from '../lib/format'
import { ChartHint } from './Hint'
import { SummaryRow } from './ui'

const gigabytes = (bytes: number) => `${(bytes / 1024 ** 3).toFixed(2)} GB`

export function LiveProgress({ experiment }: { experiment: Experiment }) {
  if (experiment.status !== 'running' && experiment.status !== 'cancel_requested') return null
  const progress = experiment.progress || {}
  const scores: number[] = progress.candidate_accuracies || []
  return <section className="panel chart-panel"><div className="eyebrow">LIVE</div><h2>Running now<ChartHint id="live"/></h2>
    <div className="meters">{progress.epochs_total>0&&progress.epoch!=null&&<label>Epoch progress<progress max={progress.epochs_total} value={progress.epoch}/></label>}{progress.gpu_memory_total_bytes>0&&progress.gpu_memory_used_bytes!=null&&<label>GPU memory<progress max={progress.gpu_memory_total_bytes} value={progress.gpu_memory_used_bytes}/></label>}</div>
    <div className="scoreStrip">{scores.map((score,i)=><span key={i}>#{i+1} · {percent(score)}</span>)}</div>
    <div className="architecture-metrics">
      <SummaryRow label="Current candidate" value={progress.current_candidate || 'Starting'}/>
      <SummaryRow label="Epoch" value={progress.epoch ? `${progress.epoch} of ${progress.epochs_total}` : 'Waiting for the first epoch'}/>
      <SummaryRow label="Validation accuracy this epoch" value={progress.epoch_val_accuracy != null ? percent(progress.epoch_val_accuracy) : 'n/a'}/>
      {progress.gpu_memory_used_bytes != null && <SummaryRow label="GPU memory in use" value={`${gigabytes(progress.gpu_memory_used_bytes)} of ${gigabytes(progress.gpu_memory_total_bytes)}`}/>}
      {progress.gpu_utilization != null && <SummaryRow label="GPU busy" value={`${progress.gpu_utilization}%`}/>}
    </div>
    {scores.length > 0 && <><p className="chart-caption">Validation accuracy of each finished candidate, in the order they finished.</p><Plot width="100%" height={200}><LineChart data={scores.map((accuracy, index) => ({ candidate: index + 1, accuracy }))}><CartesianGrid strokeDasharray="3 3"/><XAxis dataKey="candidate"/><YAxis domain={[0, 1]}/><Tooltip wrapperStyle={{outline:"none"}}/><Line isAnimationActive={false} strokeWidth={2.6} activeDot={{r:6}} type="monotone" dataKey="accuracy" stroke="var(--accent)" name="Validation accuracy" /></LineChart></Plot></>}
  </section>
}

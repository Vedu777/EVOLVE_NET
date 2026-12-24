import { CandidateBars } from './CandidateBars'
import type { Experiment } from '../types'
import { percent } from '../lib/format'
import { ChartHint } from './Hint'
import { SummaryRow } from './ui'

const gigabytes = (bytes: number) => `${(bytes / 1024 ** 3).toFixed(2)} GB`

export function LiveProgress({ experiment }: { experiment: Experiment }) {
  if (experiment.status !== 'running' && experiment.status !== 'cancel_requested') return null
  const progress = experiment.progress || {}
  const scores: number[] = progress.candidate_accuracies || []
  return <section className="panel chart-panel"><h2><span className="lamp live"/>Live evaluation<ChartHint id="live"/></h2>
    <div className="meters">{progress.epochs_total>0&&progress.epoch!=null&&<label>Epoch progress<progress max={progress.epochs_total} value={progress.epoch}/></label>}{progress.gpu_memory_total_bytes>0&&progress.gpu_memory_used_bytes!=null&&<label>GPU memory<progress max={progress.gpu_memory_total_bytes} value={progress.gpu_memory_used_bytes}/></label>}</div>
    <CandidateBars plants={scores.map((score, i) => ({ score, label: `Candidate ${String(i + 1).padStart(2, "0")}`, best: score === Math.max(...scores) }))} growing={String(scores.length + 1).padStart(2, "0")} waiting={Math.max(0, Number(progress.evaluation_budget || experiment.config?.evaluation_budget || 0) - scores.length - 1)}/>
    <div className="architecture-metrics">
      <SummaryRow label="Current candidate" value={progress.current_candidate || 'Starting'}/>
      <SummaryRow label="Epoch" value={progress.epoch ? `${progress.epoch} of ${progress.epochs_total}` : 'Waiting for the first epoch'}/>
      <SummaryRow label="Validation accuracy this epoch" value={progress.epoch_val_accuracy != null ? percent(progress.epoch_val_accuracy) : 'n/a'}/>
      {progress.gpu_memory_used_bytes != null && <SummaryRow label="GPU memory in use" value={`${gigabytes(progress.gpu_memory_used_bytes)} of ${gigabytes(progress.gpu_memory_total_bytes)}`}/>}
      {progress.gpu_utilization != null && <SummaryRow label="GPU busy" value={`${progress.gpu_utilization}%`}/>}
    </div>
  </section>
}

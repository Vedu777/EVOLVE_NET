import { isNumber, formatDuration } from './format'
import { MIN_BUDGET, MIN_TEST_IMAGES } from './quality'

export type Timing = { seconds_per_pixel_image_epoch: number | null; based_on_runs: number; scope: 'dataset' | 'account' | 'none' }

/** Rough throughput (images per second at 64x64) used only when there is no past run. */
const GUESS_IMAGES_PER_SECOND = { cuda: 1500, cpu: 200 }

export function splitCounts(form: Record<string, any>, metadata: Record<string, any> | undefined) {
  if (!metadata) return null
  const partitions = metadata.partition_counts
  if (metadata.partitioned && partitions) {
    const get = (...names: string[]) => Object.entries(partitions).filter(([key]) => names.includes(key.toLowerCase())).reduce((sum, [, n]) => sum + Number(n), 0)
    const train = get('train'), validation = get('validation', 'val'), test = get('test')
    if (train) return { train, validation, test }
  }
  const total = Number(metadata.num_samples)
  if (!total) return null
  const validation = Math.round(total * form.validation_fraction), test = Math.round(total * form.test_fraction)
  return { train: Math.max(0, total - validation - test), validation, test }
}

export function estimateDuration(form: Record<string, any>, metadata: Record<string, any> | undefined, timing: Timing | null, cudaAvailable: boolean) {
  const counts = splitCounts(form, metadata)
  if (!counts) return null
  const cap = form.max_batches ? form.max_batches * form.batch_size : Infinity
  const imagesPerEpoch = Math.min(counts.train, cap) + Math.min(counts.validation, cap)
  const pixels = form.input_height * form.input_width
  const known = timing && isNumber(timing.seconds_per_pixel_image_epoch) ? timing.seconds_per_pixel_image_epoch : null
  const device = form.device === 'cpu' || (form.device === 'auto' && !cudaAvailable) ? 'cpu' : 'cuda'
  const rate = known ?? 1 / (GUESS_IMAGES_PER_SECOND[device] * 64 * 64)
  const extras = 1 + (form.phase4_robustness ? 0.25 : 0) + (form.phase4_calibration ? 0.15 : 0)
  const perCandidateOverhead = 2
  const trainings = form.evaluation_budget + (form.compare_baseline ? 2 : 0)
  const retrain = (form.final_retrain_epochs || 0) * imagesPerEpoch * pixels * rate
  const seconds = (trainings * (form.epochs * imagesPerEpoch * pixels * rate + perCandidateOverhead) * extras + retrain) * (form.n_seeds || 1)
  const basis = known ? `based on ${timing!.based_on_runs} earlier run${timing!.based_on_runs === 1 ? '' : 's'}${timing!.scope === 'account' ? ' on other datasets' : ''}` : 'rough guess, no past runs'
  return { seconds, text: `${formatDuration(seconds)} (${basis})` }
}

export function formWarnings(form: Record<string, any>, metadata: Record<string, any> | undefined) {
  const warnings: string[] = []
  if (form.evaluation_budget < MIN_BUDGET) warnings.push(`A budget under ${MIN_BUDGET} is only a demo; do not compare strategies with it.`)
  if (form.epochs === 1) warnings.push('With 1 epoch the scores are noisy.')
  const counts = splitCounts(form, metadata)
  if (counts && counts.test > 0 && counts.test < MIN_TEST_IMAGES) warnings.push(`Only about ${counts.test} test images: the final accuracy will be uncertain.`)
  if (form.objectives?.includes('memory') && form.device !== 'cuda') warnings.push('The CUDA memory objective needs the NVIDIA CUDA device selected.')
  if (form.population_size > form.evaluation_budget) warnings.push('Population size cannot exceed the evaluation budget.')
  return warnings
}

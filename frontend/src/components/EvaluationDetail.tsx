import type { Experiment } from '../types'
import { ConfusionMatrix } from './ConfusionMatrix'
import { WrongPredictions } from './WrongPredictions'

export function EvaluationDetail({ experiment, token }: { experiment: Experiment; token?: string }) {
  if (experiment.status !== 'completed') return null
  const result = experiment.result as any
  const test = result?.final_test_metrics
  const matrix = test?.confusion_matrix
  const review = result?.review
  return <>
    {matrix ? <ConfusionMatrix data={matrix} perClass={test.per_class}/> : <div className="alert info">Confusion matrix and wrong-prediction view: not available for this run. Runs started from now on record them.</div>}
    {review?.generated ? <WrongPredictions experimentId={experiment.id} items={review.wrong_predictions} total={review.mistake_count} token={token}/> : matrix && <div className="alert info">Wrong-prediction images are not available for this run.</div>}
  </>
}

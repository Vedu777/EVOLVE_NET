import type { Experiment } from './api'

export type { Experiment, Dataset } from './api'

export type Summary = { counts: Record<string, number>; total: number; best_results: any[]; algorithm_comparison: Record<string, { count: number; mean_test_accuracy: number }> }

export type Architecture = { architecture_id: string; experiment_id: string; experiment_name: string; algorithm: string; genome: Record<string, any>; metrics: Record<string, any>; status: string; generation: number | null; lineage?: { parents?: string[]; operators?: string[]; [key: string]: any } }

export type ResultExperiment = Pick<Experiment, 'config' | 'result'>

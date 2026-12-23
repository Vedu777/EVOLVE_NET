const base = { objectives: ['accuracy'], phase4_robustness: false, phase4_calibration: false, adaptive_search: false, use_meta_controller: false, n_seeds: 1, compare_baseline: false, final_retrain_epochs: 0 }

export const presets = {
  quick: { label: 'Quick test', note: 'Checks the workflow in a few minutes', values: { ...base, algorithm: 'random_search', evaluation_budget: 4, population_size: 2, generations: 2, epochs: 2, max_batches: 20 as number | null } },
  balanced: { label: 'Balanced', note: 'A reasonable first real search', values: { ...base, algorithm: 'genetic_algorithm', evaluation_budget: 20, population_size: 6, generations: 4, epochs: 3, max_batches: null as number | null } },
  thorough: { label: 'Thorough', note: 'Long run with reliability checks', values: { ...base, n_seeds: 3, algorithm: 'genetic_algorithm', evaluation_budget: 50, population_size: 10, generations: 6, epochs: 8, max_batches: null as number | null, phase4_robustness: true, phase4_calibration: true } },
}

export type PresetId = keyof typeof presets

const same = (a: unknown, b: unknown) => JSON.stringify(a) === JSON.stringify(b)

export function applyPreset<T extends Record<string, any>>(form: T, id: PresetId): { form: T; changed: number } {
  const values: Record<string, unknown> = presets[id].values
  const changed = Object.keys(values).filter(key => !same(form[key], values[key])).length
  return { form: { ...form, ...values }, changed }
}

/** "Try with sample data": Quick, trained long enough on every image to give a sensible first result. */
export function applySampleStart<T extends Record<string, any>>(form: T, datasetId: string) {
  return { ...applyPreset(form, 'quick').form, epochs: 15, max_batches: null, input_height: 32, input_width: 32, dataset_id: datasetId, name: 'First search on sample shapes' }
}

export function matchPreset(form: Record<string, any>): PresetId | 'custom' {
  const found = (Object.keys(presets) as PresetId[]).find(id => Object.entries(presets[id].values).every(([key, value]) => same(form[key], value)))
  return found ?? 'custom'
}

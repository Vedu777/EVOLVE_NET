export type FieldHelp = { label: string; short: string; typical: string }

export const fieldHelp = {
  name: { label: 'Experiment name', short: 'A label so you can find this run later.', typical: 'Anything descriptive.' },
  dataset: { label: 'Dataset', short: 'The labeled images the models learn from. Each folder name is one class.', typical: 'A dataset from Dataset Laboratory.' },
  split: { label: 'Data split', short: 'Training images teach the model, validation images pick the best design, test images are saved for the final score.', typical: '70 / 15 / 15.' },
  stratified: { label: 'Stratified split', short: 'Keeps the same share of each class in every part of the data.', typical: 'On.' },
  algorithm: { label: 'Search strategy', short: 'How the next design to try is chosen.', typical: 'Random Search to start; Genetic Algorithm for longer runs.' },
  objectives: { label: 'Objectives', short: 'What the search tries to improve. More than one needs NSGA-II.', typical: 'Validation accuracy.' },
  device: { label: 'Execution device', short: 'Where training runs on the worker computer. CUDA means an NVIDIA GPU.', typical: 'Automatic.' },
  epochs: { label: 'Epochs per candidate', short: 'How many times each design sees the training images. More gives steadier scores but takes longer.', typical: '2 to 10.' },
  batch_size: { label: 'Batch size', short: 'How many images are processed at once. Lower it if the GPU runs out of memory.', typical: '16 to 64.' },
  max_parameters: { label: 'Max parameters', short: 'Rejects designs with more trainable numbers than this.', typical: 'Leave blank unless you need a small model.' },
  max_latency_ms: { label: 'Max latency', short: 'Rejects designs that take longer than this to classify one image.', typical: 'Leave blank unless speed matters.' },
  max_model_size_mb: { label: 'Max model size', short: 'Rejects designs whose saved weights are bigger than this.', typical: 'Leave blank, or a size your target device can hold.' },
  evaluation_budget: { label: 'Evaluation budget', short: 'How many different designs to try. More tries can find better models but take longer.', typical: '4 for a check, 20 or more for real results.' },
  seed: { label: 'Random seed', short: 'Fixes the randomness so a run can be repeated.', typical: 'Any number, for example 42.' },
  population_size: { label: 'Population size', short: 'How many designs are kept in play at once by evolutionary strategies. Cannot exceed the budget.', typical: '4 to 10.' },
  generations: { label: 'Generations', short: 'How many rounds of evolution the genetic strategies run.', typical: '2 to 10.' },
  max_cuda_memory_mb: { label: 'Max CUDA memory', short: 'Rejects designs that need more GPU memory than this. Needs CUDA execution.', typical: 'Leave blank.' },
  max_flops: { label: 'Max FLOPs', short: 'Rejects designs that need more arithmetic per image than this.', typical: 'Leave blank.' },
  input_size: { label: 'Image size', short: 'Images are resized to this height and width. Larger keeps more detail but is slower.', typical: '64 × 64.' },
  max_batches: { label: 'Batch cap', short: 'Uses only this many batches per epoch, to test the workflow quickly. Blank means all images.', typical: 'Blank.' },
  robustness: { label: 'Corruption robustness', short: 'Also measures accuracy on noisy or blurred copies of the images.', typical: 'On for a final run.' },
  calibration: { label: 'Calibration analysis', short: 'Checks whether the confidence percentages match how often the model is right.', typical: 'On for a final run.' },
  adaptive: { label: 'Adaptive Meta-Search', short: 'Lets a trained controller choose and switch strategies. It has not yet shown a benefit.', typical: 'Off.' },
  n_seeds: { label: 'Run on several seeds', short: 'Repeats the search with different random seeds on the same data split, then shows the average and spread. Takes that many times longer.', typical: '1 to explore, 3 or more before making claims.' },
  compare_baseline: { label: 'Compare with simple baselines', short: 'Also trains two fixed standard networks with the same settings, so you can see whether the search was worth it.', typical: 'On for a final run.' },
  final_retrain: { label: 'Final retrain epochs', short: 'Trains the chosen design again from scratch for longer. 0 turns it off.', typical: '0, or 20 to 50 for a model you will use.' },
} satisfies Record<string, FieldHelp>

export type FieldId = keyof typeof fieldHelp

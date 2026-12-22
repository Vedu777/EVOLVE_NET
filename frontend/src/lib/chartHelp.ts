export type ChartHelp = { label: string; shows: string; read: string; caution: string }

export const chartHelp = {
  architecture: {
    label: 'Architecture graph',
    shows: 'The layers of the selected model, in the order an image passes through them.',
    read: 'Read left to right. The numbers under each box are the output size: channels × height × width. Hover a box for its settings.',
    caution: 'More layers or channels usually means a bigger, slower model, not automatically a better one.',
  },
  tradeoffs: {
    label: 'Experiment trade-offs',
    shows: 'The designs from this run that no other design beat on every goal at once (the Pareto set).',
    read: 'Each dot is one design. Across is the time to classify one image; up is validation accuracy. Top left is best: accurate and fast.',
    caution: 'A single dot means one design won on every goal. Speed depends on the worker’s hardware.',
  },
  training: {
    label: 'Training and validation curves',
    shows: 'How the selected model improved while it was being trained.',
    read: 'Across is the epoch (one pass over the training images); up is accuracy from 0 to 1. One line is the training images, the other images it did not train on.',
    caution: 'If the training line keeps rising while validation stalls or falls, the model is memorizing. With 1 epoch there is only one point, so no trend can be seen.',
  },
  evolution: {
    label: 'Fitness by generation',
    shows: 'Whether the search kept finding better designs over time.',
    read: 'Across is the search round; up is the score (with accuracy as the goal, higher is better). Best fitness is the top design, average fitness is the typical one.',
    caution: 'A flat best line means no recent improvement. With very few candidates, the shape is mostly chance.',
  },
  pareto: {
    label: 'Pareto explorer chart',
    shows: 'The best trade-off designs from your completed experiments, plotted on any two measurements you choose.',
    read: 'Each dot is one design. Higher accuracy is better; lower latency, size, memory and FLOPs are better. Hover a dot for its values.',
    caution: 'Changing the axes only changes the view. Dots from different datasets or hardware are not directly comparable.',
  },
  strategies: {
    label: 'Final test results by strategy',
    shows: 'The final test score of every completed run, grouped by the search strategy it used.',
    read: 'Each dot is one run. For accuracy higher is better; for loss lower is better. The small sideways spread only stops dots from overlapping.',
    caution: 'Do not rank strategies unless the runs used the same dataset and budget and were repeated with several seeds.',
  },
  confusion: {
    label: 'Confusion matrix',
    shows: 'For each true class of the test images, what the model guessed.',
    read: 'Rows are the true class, columns are the guess. The diagonal is correct answers; any other cell is a mistake. Darker means a bigger share of that row.',
    caution: 'Counts depend on how many test images each class has. Use the % view to compare classes.',
  },
  perClass: {
    label: 'Scores for each class',
    shows: 'How well the model does on every class separately.',
    read: 'Precision: of the images it called this class, how many really were. Recall: of the real images of this class, how many it found. F1 combines the two. Higher is better.',
    caution: 'With only a few test images in a class these numbers can swing a lot. "n/a" means there was nothing to measure.',
  },
  wrong: {
    label: 'Wrong predictions',
    shows: 'Test images the model got wrong: its most confident mistakes first, then a random selection.',
    read: 'Each caption gives the true class, the guess and how sure the model was. Heat maps colour the regions that pushed it towards its guess (red is strongest).',
    caution: 'Images are shown at the small size the model sees. Heat maps are a hint, not proof of why it decided.',
  },
} satisfies Record<string, ChartHelp>

export type ChartId = keyof typeof chartHelp

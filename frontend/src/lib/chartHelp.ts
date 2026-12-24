export type ChartHelp = { label: string; shows: string; read: string; caution: string }

export const chartHelp = {
 recent:{label:'Run results',shows:'Test accuracy of the model chosen during each search.',read:'Higher means more correct classifications. Best model uses completed runs on the selected dataset in this workspace list.',caution:'Compare runs with matching splits and training budgets.'},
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
  regret: {
    label: 'Controller scores',
    shows: 'How often the controller chose the best strategy, and how much score was lost when it did not.',
    read: 'Regret is the best strategy’s score minus the chosen one’s. Zero means nothing was lost. Compare the controller with the simple rules below it: it is only useful if its regret is lower.',
    caution: 'Held-out is the original single test. Leave-one-out refits a copy once per problem, which gives more results but still very few.',
  },
  strategyMatrix: {
    label: 'Strategy matrix',
    shows: 'Which strategy was actually best against which one the controller picked.',
    read: 'Rows are the best strategy, columns are the pick. The diagonal is correct.',
    caution: 'With this few problems a single case changes the whole picture.',
  },
  predicted: {
    label: 'Predicted against actual',
    shows: 'The surrogate’s guess for designs it was not trained on, next to what was really measured.',
    read: 'Each dot is one evaluation. Across is the measured value, up is the guess. The closer to the dashed line, the better.',
    caution: 'A tight cloud can come from easy differences between datasets. Check "rank agreement" to see whether it orders designs well within one task.',
  },
  errorBySize: {
    label: 'Error by size',
    shows: 'The surrogate’s typical error for shallow to deep and narrow to wide networks.',
    read: 'Held-out designs are split into three groups. A longer bar means larger error. The number in brackets is how many designs are in the group.',
    caution: 'Small groups give unreliable averages.',
  },
  pilot: {
    label: 'Strategy pilot',
    shows: 'Test accuracy of five search strategies in a deliberately tiny run.',
    read: 'Mean over seeds, with the spread between seeds.',
    caution: 'The spread is as large as the differences, so no strategy can be called better.',
  },
  seeds: {
    label: 'Results by seed',
    shows: 'The test accuracy of each repeat of the same experiment.',
    read: 'Each dot is one run. Dots close together mean the result is stable; a wide spread means luck played a large part.',
    caution: 'Every run uses the same data split, so this does not show how a different split would change the result.',
  },
  spread: {
    label: 'Mean and spread',
    shows: 'The average over finished runs and how much they differ.',
    read: '“±” is the standard deviation. A smaller number means the runs agree more.',
    caution: 'With fewer than 5 runs the spread itself is very uncertain.',
  },
  baseline: {
    label: 'Baseline comparison',
    shows: 'The found model next to standard small networks trained on the same images with the same settings.',
    read: 'Higher accuracy is better; fewer parameters, smaller size and less time are better. The search is only worth it if it wins on something that matters to you.',
    caution: 'Baselines are not tuned, and one training run each can differ by chance.',
  },
  retrain: {
    label: 'Final retrain',
    shows: 'The chosen design as the search trained it, and again after longer training from scratch.',
    read: 'Validation accuracy decides which version is exported. Test accuracy is there to report, not to choose.',
    caution: 'Retraining does not always help, especially with few images.',
  },
  live: {
    label: 'Running now',
    shows: 'What the compute worker is doing at this moment, and the scores of the candidates it has finished.',
    read: 'The rows update every few seconds. In the line, each point is one finished candidate; higher is better.',
    caution: 'The line is not a training curve: neighbouring points are different designs, so it can go up and down.',
  },
  compare: {
    label: 'Comparing two runs',
    shows: 'The measured results of run A and run B, and how far B is from A.',
    read: 'For accuracy a positive difference means B is better. For time, size and parameters a negative difference means B is smaller or faster.',
    caution: 'One run each cannot separate a real difference from luck. Check that the settings below differ only where you meant them to.',
  },
  evidence: {
    label: 'Strategies compared',
    shows: 'The test accuracy of each search strategy over several seeds, using only runs with matching settings.',
    read: 'Mean is the average. The interval is the range the true average is likely to be in (95%). It needs at least three seeds.',
    caution: 'Few seeds give very wide intervals. Results apply to this dataset and these settings only.',
  },
  intervals: {
    label: 'Means with intervals',
    shows: 'The same averages as the table, drawn so that overlap is easy to see.',
    read: 'Dots higher up are more accurate on average. If two lines overlap, the data does not show a real difference between them.',
    caution: 'With very few seeds an interval can reach below 0% or above 100%. The table shows it in full; the chart stops at the edges.',
  },
  pairs: {
    label: 'Head to head',
    shows: 'Two strategies compared on the same seeds, one seed at a time.',
    read: 'A positive difference favours the first strategy. A winner is named only with five or more shared seeds and intervals that do not overlap.',
    caution: '"No clear difference" does not prove the strategies are equal, only that this data cannot separate them.',
  },
} satisfies Record<string, ChartHelp>

export type ChartId = keyof typeof chartHelp

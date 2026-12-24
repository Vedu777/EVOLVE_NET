export const ACTIVE_STATUSES = ['queued', 'running', 'cancel_requested']
const FINISHED = ['completed', 'failed', 'cancelled']

type Run = { id: string; name: string; status: string }

/** Runs that were still going the last time we looked and have finished since. */
export function finishedRuns(previous: Map<string, string>, items: Run[]): Run[] {
  return items.filter(item => ACTIVE_STATUSES.includes(previous.get(item.id) ?? '') && FINISHED.includes(item.status))
}

export const statusMap = (items: Run[]) => new Map(items.map(item => [item.id, item.status]))

export function notificationText(run: Run) {
  return { title: `Experiment ${run.status}`, body: run.name }
}

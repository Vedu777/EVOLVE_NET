# EVOLVE-NET user guide

## First run
1. Open **Dataset laboratory** and upload a ZIP with one folder per class, or press **Try with sample data**.
2. Open **New experiment**, pick the dataset and a preset (Quick, Balanced, Thorough), then queue it.
3. Keep the compute worker running and watch the run under **Experiments**.
4. Read the summary at the top of the finished run, then the confusion matrix and wrong predictions.

Every result graph has a **?** button that explains what it shows and what to be careful about.

## Is a worker connected?
If no worker is running, a banner says so and queued runs wait.

![Worker offline banner](images/worker-offline.jpg)

## Using your own GPU
Open the account menu, then **My compute worker**. Create a key and follow the two commands shown there on your own computer. Your worker only receives your experiments.

## While a run is going
The **Running now** card shows the current candidate and epoch.

![Live progress](images/live-progress.jpg)

A run that failed or was cancelled can be retried. **Retry and keep finished** reuses the candidates already trained; **Start over** does not.

## Comparing two runs
Press **Compare** on a run, or **Compare runs** on the Experiments page.

![Compare two runs](images/compare.jpg)

## Does adaptive search help?
Under **Research analytics**. Only runs with matching settings are compared, and a winner is named only when there is enough evidence.

![Strategy comparison](images/evidence.jpg)

# Synthetic tabular data studio

## Live Application

https://synthetic-tabular-data-studio.streamlit.app/

**The app defaults to a sample size of 500 rows and 20 CTGAN epochs to reduce the risk of exceeding Streamlit Community Cloud’s available resources. Larger settings can be selected, but they may cause the hosted app to stop during training. For larger experiments, run the app locally.**

## What is this application about?

This application learns patterns from a tabular dataset and generates new, artificial rows that resemble it statistically. Synthetic data may be useful for experimentation and development, but this application does not guarantee that records cannot be memorized or that the generated data is safe to share. By default, it uses the UCI Adult dataset but you can also upload your own CSV file.

The application compares two methods: **Gaussian Copula** and **CTGAN**. It shows how useful the generated data is for a machine learning task (TSTR) and how close synthetic records are to real training records (DCR). These metrics help compare the methods, but they do not provide a privacy guarantee on their own.

To view the results, choose a data source and target column, configure the experiment parameters, and click **Run Synthesis & Evaluation**. Use the tabs to compare the metrics and data distributions. You can also download the synthetic datasets as CSV files.

## Dataset

The built-in dataset is the [Adult (Census Income) dataset](https://archive.ics.uci.edu/dataset/2/adult) from the UCI Machine Learning Repository. It contains demographic and employment attributes, with an income category as its target. The app uses the local `adult_dataset_clean.csv` file when available. Otherwise, it fetches dataset 2 through `ucimlrepo` and saves a local CSV copy. Rows with missing values are dropped, and trailing periods and whitespace are removed from the `income` labels.

For a custom CSV, the app drops rows with missing values. It suggests target columns that have between 2 and 25 distinct values. Choose a categorical column that represents the outcome you want to predict.

## How the benchmark works

1. The app samples up to the selected number of rows from the cleaned dataset.
2. It splits that sample into 70% real training data and 30% held-out real test data.
3. It fits SDV's Gaussian Copula and CTGAN synthesizers on the real training data. Each synthesizer generates as many rows as there are real training rows.
4. It trains a Random Forest classifier on the real training data (TRTR baseline) and separately on each synthetic dataset (TSTR). It evaluates all classifiers against the same held-out real test set.
5. It compares each generated row with its closest row in the real training data (DCR), and shows additional feature-distribution and numerical-correlation diagnostics.

### Experiment parameters

* **Sample Size:** number of cleaned dataset rows selected for an experiment. The app uses 70% for training and 30% for testing.
* **CTGAN Training Epochs:** number of CTGAN training passes. The UI allows 20–200 epochs and defaults to 50.
* **Target Column:** the label predicted by the Random Forest. For the built-in dataset this is `income`.

## Metrics and interpretation

* **TRTR (Train on Real, Test on Real):** Accuracy and weighted F1 of a Random Forest trained on the real training split and evaluated on the held-out real test split. This is a reference score.
* **TSTR (Train on Synthetic, Test on Real):** the same classifier is trained on generated data and evaluated on the same held-out real test split. Scores closer to TRTR suggest that the synthetic data preserves patterns useful for this particular prediction task. They do not establish usefulness for every other task.
* **Accuracy:** fraction of test rows whose target label was predicted correctly. It can hide poor performance on rare classes.
* **Weighted F1:** combines precision and recall by class, weighting each class by its number of true examples. It complements Accuracy when class frequencies differ.
* **DCR (Distance to Closest Record):** for each synthetic row, the app finds the nearest real training row using Euclidean distance. Numeric columns are standardized using the real training data, categorical columns are one-hot encoded. The app reports the mean, median, and 5th percentile (P05), and visualizes the distances. Very small distances can flag close matches worth inspecting.
* **Correlation drift:** mean absolute difference between the Pearson correlation matrices of numeric columns in the real training and synthetic data. 

## Run locally

The app is built with Streamlit. Python 3.10 or newer is recommended.

1. Clone the repository and move into the project directory:

   ```bash
   git clone https://github.com/beatrixbukkosi/synthetic_tabular_data_studio.git
   cd synthetic_tabular_data_studio
   ```

2. Create and activate a virtual environment.

   Windows PowerShell:

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

   macOS or Linux:

   ```bash
   python -m venv .venv
   source .venv/bin/activate
   ```

3. Install the dependencies and start the Streamlit app:

   ```bash
   python -m pip install -r requirements.txt
   streamlit run app.py
   ```

4. Open the local URL shown in the terminal (usually <http://localhost:8501>).
   In the sidebar, select the built-in UCI Adult dataset or upload a CSV, configure
   the parameters, and click **Run Synthesis & Evaluation**.


## Project structure

* app.py: is the Streamlit entry point. It configures the page, runs the benchmark and connects the UI components.
* ui/layout.py: contains the page styling and title.
* ui/sidebar.py: renders the dataset selection and experiment controls.
* ui/tab_*.py: contains the content for each results tab.
* ml_core.py: handles data loading, synthesis, and metric calculations.
* visuals.py: contains the charts used by the results tabs.
* data_prep.py: is a helper script for downloading and saving the Adult dataset.


## AI Tools used 
- Gemini: used to understand the assignment and search for relevant information and sources.
- OpenAI Codex and GitHub Copilot: used to help implement the applications frontend and backend.
 
## Some Prompt Examples Used During Development:
### Prompt example 1 — Frontend
**Main Page:** Create a streamlit app waht generates synthetic tabular data. User should be able to use the UCI adult dataset or upload his own CSV file. Let users choose the target column (but it should stay the income as the target for the builtin Adult dataset)and set the sample size and CTGAN epochs. Add also a button to start the experiment. And the app  use two models: Gaussian Copula and CTGAN.  Show the results for both models, including their TSTR scores and DCR values, so users can see a  comparison with the real data TRTR baseline. Add also two charts, one comparing the models utility scores and mean DCR and another showing the distribution of synthetic records distances to their closest real training records.
**Metric explanation tab:** Add a tab what explains the evaluation metric in a simple understandable language. Add also an explanation what TRTR and TSTR mean and also include their current scores so users can compare them. Also explain DCR and what very small or larger distances may indicate.  Add also a example that shows a synthetic row next to it closest real training row, so users can see what the distance compares.  Keep the text clear for users who are new to this topic. show simple bar chart of how much each feature adds to the DCR distance. Add short, easy-to-understand explanations of how the distances are calculated. Let users choose the model and a synthetic record. Show the selected synthetic record and its closest real record in  tabs. Select the synthetic record with the smallest DCR by default.

### Prompt example 2 — Backend
**Data loading:** Load the UCI Adult dataset. Combine feature and target tables into one dataset and remove rows with missing values and clean the income labels. If the dataset is already saved locally load it from the CSV file.  
**Backend and evaluation:** Build the data generation and evaluation pipeline using SDV’s Gaussian Copula and CTGAN. Split the data into 70% training data and 30% test data. Fit both synthesizers on the training data and generate synthetic rows. Train a random forest on each synthetic dataset and test it on the real test data (TSTR). And aslo calculate a baseline by training the random forest on real training data and testing it on the real test data (TRTR). Report Accuracy, weighted F1 and DCR the distance from each synthetic row to the closest real training row. and do not use the test data to train the synthesizers.

## Issues fixed for example:

* The app originally started model training as soon as it opened. I changed it so training starts only after the user clicks the button.
* The DCR calculation gave categorical features a weight of 0.5. I could not justify this value, so I removed the extra weight.
* The TRTR card called the real-data score an "Upper Bound" . I changed the label to "Baseline" because as i understand this is a comparison score not an upper bound.
* The first version used Metadata.detect_from_dataframe(), but the installed SDV version required Metadata.detect_from_dataframes(). I corrected the method name by adding the missing s.
* Some chart labels were difficult to read, so I asked the AI to improve their layout.

## Lessons learned:
I learned that synthetic data generators create artificial rows by learning patterns from real data. I also learned how to interpret TRTR and TSTR as measures of usefulness for a prediction task and DCR as a measure of how close generated rows are to real training rows. And that thesee metrics answer different questions, so they should be considered together. 
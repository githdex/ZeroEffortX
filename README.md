# 🚁 PROJECT AGAMOTTO
## UAV Flight Anomaly Detection Using Isolation Forest

**Project ID:** ML-E1  
**Project Type:** Machine Learning / Anomaly Detection  
**Algorithm:** Isolation Forest  
**Interface:** Streamlit Dashboard  
**Language:** Python

---

## 1. Project Overview

Project Agamotto is a machine learning-based UAV (Unmanned Aerial Vehicle) Flight Anomaly Detection System. Its main purpose is to analyse flight sensor data and identify unusual flight behaviour that may indicate a potential anomaly.

A UAV generates sensor readings during flight, such as airspeed, altitude, roll, pitch, yaw, engine RPM, throttle, and battery voltage. These readings normally follow certain patterns. When sensor values behave unusually, the system identifies the corresponding flight observations as potential anomalies.

This project uses the **Isolation Forest algorithm** to learn normal flight behaviour and detect unusual observations.

A Streamlit-based interactive dashboard allows users to upload flight CSV files, analyse sensor readings, view anomaly scores, inspect detected events, and download prediction results.

## 2. Objectives

The main objectives of this project are:

- To develop a machine learning system for UAV flight anomaly detection.
- To train an Isolation Forest model using normal flight observations.
- To identify unusual sensor behaviour from flight log data.
- To preprocess sensor data before passing it to the trained model.
- To calculate anomaly scores for individual flight observations.
- To apply smoothing and persistence techniques to reduce unstable detections.
- To visualise flight sensor readings and detected anomalies.
- To evaluate predictions using actual anomaly labels when available.
- To generate downloadable CSV files containing prediction results.

## 3. Technologies and Libraries Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Pandas | Reading and processing CSV datasets |
| NumPy | Numerical calculations |
| Scikit-learn | Machine learning model and preprocessing |
| Isolation Forest | Anomaly detection algorithm |
| SimpleImputer | Handling missing sensor values |
| Joblib | Saving and loading the trained model |
| Streamlit | Creating the interactive dashboard |
| Plotly | Interactive graphs and visualisations |

## 4. Machine Learning Algorithm

### Isolation Forest

Isolation Forest is an unsupervised anomaly detection algorithm. It identifies unusual observations by isolating data points through randomly selected features and split values.

The basic idea is that unusual observations are generally easier to isolate than normal observations.

The algorithm creates multiple isolation trees and calculates an anomaly score based on how easily an observation can be isolated.

In this project:

- Normal flight observations are used to train the model.
- Unusual observations are expected to receive more anomalous scores.
- The trained model is used to predict anomalies in new flight data.

### Model Configuration

| Parameter | Value |
|---|---|
| Algorithm | Isolation Forest |
| Number of estimators | 200 |
| Contamination | 0.06 |
| Random state | 42 |
| Number of input features | 11 |
| Imputation strategy | Median |
| Parallel processing | Enabled (`n_jobs=-1`) |

### Model Pipeline

The project uses a Scikit-learn Pipeline containing two steps:

1. **SimpleImputer:** Replaces missing numerical values with the median value of the corresponding feature.
2. **IsolationForest:** Detects unusual observations using the trained isolation trees.

The pipeline ensures that missing sensor values are handled consistently during prediction.

## 5. Dataset Description

The training script combines multiple flight CSV files whose filenames follow this pattern:

`flight_train_*.csv`

Each file represents flight data from a particular flight.

The dataset contains sensor readings, timestamps, and actual anomaly labels.

### Input Features

The trained model uses the following 11 sensor features:

| No. | Feature | Description |
|---|---|---|
| 1 | airspeed | Speed of the UAV through the air |
| 2 | altitude | Height of the UAV |
| 3 | roll | Rotation around the longitudinal axis |
| 4 | pitch | Rotation around the lateral axis |
| 5 | yaw | Rotation around the vertical axis |
| 6 | roll_rate | Rate of change of roll |
| 7 | pitch_rate | Rate of change of pitch |
| 8 | yaw_rate | Rate of change of yaw |
| 9 | throttle | Engine or motor throttle input |
| 10 | engine_rpm | Engine rotational speed |
| 11 | battery_voltage | Battery voltage reading |

### Important Dataset Columns

- `timestamp`: Time associated with each sensor observation.
- `is_anomaly`: Actual anomaly label used for training-data selection and evaluation.
- Sensor columns: Numerical measurements used as model inputs.

### Target Label

The actual anomaly label uses the following values:

| Value | Meaning |
|---|---|
| 0 | Normal flight observation |
| 1 | Anomalous flight observation |

The `is_anomaly` column is not passed as an input feature to the Isolation Forest model.

## 6. Data Preprocessing

Preprocessing is performed before training and prediction.

### Training Data Preprocessing

The training script performs the following operations:

1. Reads all CSV files matching `flight_train_*.csv`.
2. Combines the individual flight datasets into one DataFrame.
3. Adds a `flight_id` column to identify the source flight.
4. Removes rows with missing anomaly labels.
5. Keeps only rows whose anomaly labels are 0 or 1.
6. Removes `timestamp`, `is_anomaly`, and `flight_id` from the input features.
7. Selects numerical sensor columns.
8. Divides the dataset into training and testing groups using `GroupShuffleSplit`.
9. Selects only normal observations from the training set.
10. Uses the Pipeline's median imputer to handle missing feature values during model fitting.

### Group-Based Data Splitting

The project uses `GroupShuffleSplit` to divide the dataset into training and testing sets.

The split is performed using `flight_id` as the grouping variable.

This prevents observations from the same flight file from being placed in both training and testing sets.

The configured test size is 25%, with random state 23.

### Prediction-Time Preprocessing

When a user uploads a flight CSV, the dashboard:

1. Reads the CSV file.
2. Removes extra spaces from column names.
3. Converts timestamps into numerical values.
4. Removes rows with invalid timestamps.
5. Sorts observations by timestamp.
6. Removes duplicate timestamps.
7. Selects the exact 11 features expected by the trained model.
8. Converts sensor values into numerical format.
9. Converts invalid numerical values and infinite values into missing values.
10. Passes the processed data to the trained Pipeline.

The saved SimpleImputer automatically fills missing sensor values using the medians learned during training.

## 7. Model Training Process

The model is trained using the `isolation_model.py` script located inside the `train` folder.

### Training Workflow

1. Load all available training CSV files.
2. Combine the datasets.
3. Clean the actual anomaly labels.
4. Separate input features and target labels.
5. Group the observations by flight ID.
6. Split the data into training and testing groups.
7. Select normal observations from the training set.
8. Create the SimpleImputer and IsolationForest Pipeline.
9. Train the Pipeline using normal flight observations.
10. Generate predictions on the testing data.
11. Compare predictions with actual labels.
12. Calculate the confusion matrix and classification report.
13. Save the trained model using Joblib.

### Training Command

Run this command from the main project folder:

```bash
python train/isolation_model.py
```

After successful training, the following model file is generated inside the `train` folder:

`flight_isolation_forest.pkl`

## 8. Understanding Isolation Forest Predictions

Isolation Forest produces two prediction values:

| Original Output | Meaning |
|---|---|
| 1 | Normal observation |
| -1 | Anomalous observation |

For this project, the predictions are converted into a simpler format:

| Converted Output | Meaning |
|---|---|
| 0 | Normal |
| 1 | Anomaly |

The dashboard uses this conversion to display the final anomaly flags.

## 9. Anomaly Score Calculation

The model uses the `decision_function()` method to calculate decision scores.

For Isolation Forest:

- Higher decision scores generally indicate more normal observations.
- Lower decision scores generally indicate more anomalous observations.

The application reverses the score direction and applies a sigmoid transformation to obtain a dashboard-friendly score between 0 and 1.

**Formula:**

S = 1 / (1 + e^(-10 × A))

Where:

- A = Negative Isolation Forest decision score.
- S = Scaled anomaly score.

A higher scaled score indicates more unusual behaviour.

**Important:** This score is not a calibrated probability. It is a transformed anomaly score used for dashboard visualisation and threshold-based detection.

## 10. Detection Modes

The dashboard provides two detection modes.

### A. Raw Model Output

In Raw mode:

- Every observation is evaluated independently.
- The original Isolation Forest prediction is used.
- An observation is marked as anomalous when the model predicts `-1`.
- No persistence or latch mechanism is applied.

This mode shows the direct output of the trained model.

### B. Smart Detection (Smooth + Latch)

Smart mode applies additional processing to the anomaly scores.

It uses three main settings:

**1. Smoothing**

A moving average is applied to anomaly scores over a selected time window.

This reduces sudden score fluctuations.

**2. Persistence**

The anomaly score must remain above the selected threshold for a specified duration before the system confirms an anomaly.

**3. Latch**

Once a persistent anomaly is confirmed, the anomaly flag remains ON for the remaining observations in that flight sequence.

### Default Smart Mode Settings

| Setting | Default Value |
|---|---|
| Score threshold | 0.50 |
| Smoothing window | 3 seconds |
| Persistence duration | 5 seconds |

These settings can be adjusted through the dashboard sidebar.

## 11. Severity Classification

The application classifies detected observations into four severity levels.

| Severity | Condition |
|---|---|
| Normal | No final anomaly flag |
| Low | Anomaly flag is active and score is below 0.65 |
| Medium | Anomaly flag is active and score is at least 0.65 |
| Critical | Anomaly flag is active and score is at least 0.85 |

The application uses the maximum score over a recent five-second window when determining severity.

## 12. Dashboard Features

The Streamlit application contains seven main dashboard tabs.

### 1. Overview

Displays a general summary of the selected flight and its anomaly detection results.

### 2. Sensors

Displays sensor readings over time and allows inspection of sensor behaviour at selected timestamps.

### 3. Score & Severity

Displays anomaly scores, smoothed scores, threshold information, and severity classifications.

### 4. Accuracy

Compares predictions with actual anomaly labels when valid `is_anomaly` values are available.

It can display evaluation metrics such as:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion matrix
- Raw and current-mode comparisons

If actual labels are unavailable, ground-truth evaluation metrics cannot be calculated.

### 5. Data & EDA

Provides exploratory data analysis of the selected flight dataset.

It helps inspect sensor distributions, data characteristics, and possible unusual sensor behaviour.

### 6. Model

Displays information about the trained machine learning model, its features, and its configuration.

Feature importance is not provided because the Isolation Forest model used here does not expose the standard feature-importance values used by some other algorithms.

### 7. Predictions

Provides downloadable prediction results.

The official prediction CSV contains exactly three columns:

- `timestamp`
- `anomaly`
- `score`

A second download option provides the full dataset with additional prediction and severity columns.

## 13. Project Folder Structure

The project is organised into two main parts: the Streamlit application and the training folder containing the datasets and trained model.

```text
Project-Agamotto/
│
├── app.py
│
├── train/
│   ├── isolation_model.py
│   ├── flight_isolation_forest.pkl
│   │
│   ├── flight_train_01.csv
│   ├── flight_train_02.csv
│   ├── flight_train_03.csv
│   ├── flight_train_04.csv
│   ├── flight_train_05.csv
│   ├── flight_train_06.csv
│   ├── flight_train_07.csv
│   └── flight_train_08.csv
│
└── README.md
```

**Folder description:**

- `app_isolation_forest_verified.py`: Main Streamlit dashboard application.
- `train/`: Contains the training script, training datasets, and saved machine learning model.
- `isolation_model.py`: Script used to train the Isolation Forest model.
- `flight_isolation_forest.pkl`: Saved trained model Pipeline.
- `flight_train_*.csv`: Flight datasets used for model training.
- `README.md`: Project documentation.

## 14. Installation and Setup

### Prerequisites

- Windows 10 or Windows 11
- Python installed
- Visual Studio Code or another Python editor
- Internet connection for installing Python packages

### Step 1: Open the Project Folder

Open the main `Project-Agamotto` folder in Visual Studio Code.

### Step 2: Create a Virtual Environment

```bash
python -m venv venv
```

Activate it on Windows Command Prompt:

```bash
venv\Scripts\activate
```

For PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### Step 3: Install Required Libraries

Run the following command:

```bash
pip install numpy pandas scikit-learn==1.9.1 joblib streamlit plotly
```

**Version compatibility:** The supplied trained model was saved with Scikit-learn 1.9.1. Using the same version is recommended to avoid model-loading compatibility warnings.

### Step 4: Verify Installation

```bash
python -c "import numpy, pandas, sklearn, joblib, streamlit, plotly; print('All libraries installed successfully')"
```

## 15. Running the Project

### Option A: Use the Existing Trained Model

Make sure the following files exist:

- `app.py` in the main project folder.
- `flight_isolation_forest.pkl` inside the `train` folder.

Run the dashboard from the main project folder:

```bash
streamlit run app.py
```

Streamlit will start a local server and provide a URL, usually:

```text
http://localhost:8501
```

Open the URL in your browser.

### Option B: Train the Model Again

Make sure the training CSV files and `isolation_model.py` are inside the `train` folder.

Run this command from the main project folder:

```bash
python train/isolation_model.py
```

After training finishes, the script generates:

```text
train/flight_isolation_forest.pkl
```

Then start the dashboard:

```bash
streamlit run app.py
```

## 16. How to Use the Dashboard

1. Start the Streamlit application.
2. Open the dashboard in your browser.
3. Select **Upload a flight CSV** from the sidebar.
4. Upload a flight log containing the required sensor columns.
5. Select Raw Model Output or Smart Detection.
6. Adjust the Smart Detection settings if required.
7. Explore the Overview tab.
8. Inspect sensor readings in the Sensors tab.
9. Study anomaly scores and severity levels.
10. Open the Accuracy tab if actual labels are available.
11. Explore the dataset in the Data & EDA tab.
12. Check the trained model information.
13. Open the Predictions tab.
14. Download the prediction CSV or full CSV.

## 17. Required Format for Uploaded CSV Files

The uploaded CSV must contain the 11 sensor features expected by the trained model.

A timestamp column is also required. If the column is missing, the dashboard treats the first CSV column as the timestamp.

Example structure:

```csv
timestamp,airspeed,altitude,roll,pitch,yaw,roll_rate,pitch_rate,yaw_rate,throttle,engine_rpm,battery_voltage,is_anomaly
0,25.4,120,2.1,1.5,0.8,0.2,0.1,0.1,65,4200,22.4,0
1,25.8,121,2.2,1.6,0.9,0.3,0.2,0.1,66,4250,22.3,0
2,26.1,119,5.8,3.2,1.4,1.2,0.8,0.4,70,4500,22.1,1
```

The values above are illustrative only, not actual flight measurements.

The `is_anomaly` column is optional for dashboard prediction. If included, it is used for evaluation and is never supplied to the model as an input feature.

The CSV should contain at least five valid timestamped rows.

## 18. Output Files

The dashboard provides two downloadable CSV formats.

### A. Official Predictions CSV

Filename example:

`flight_predictions.csv`

Columns:

| Column | Description |
|---|---|
| timestamp | Original flight timestamp |
| anomaly | Final anomaly prediction (0 or 1) |
| score | Smoothed anomaly score |

### B. Full Predictions CSV

Filename example:

`flight_full.csv`

This file contains the original dataset columns along with:

- `anomaly`: Final anomaly prediction.
- `score`: Smoothed anomaly score.
- `severity`: Normal, Low, Medium, or Critical.

## 19. Advantages

- Uses an Isolation Forest model for anomaly detection.
- Learns normal flight behaviour from training observations.
- Does not require actual anomaly labels as model inputs during prediction.
- Uses median imputation to handle missing sensor values.
- Supports multiple sensor features simultaneously.
- Provides Raw and Smart detection modes.
- Uses smoothing and persistence to reduce unstable detections.
- Provides interactive visualisations.
- Supports CSV upload and demo flight selection.
- Allows users to download prediction results.
- Uses flight-based grouping during training and testing to reduce data leakage between flight files.

## 20. Limitations

- Detection quality depends on the quality and representativeness of the training dataset.
- The model expects the same 11 sensor features used during training.
- Sensor column names must match the trained model's feature names.
- The anomaly score is not a calibrated probability.
- Smart mode settings can affect detection behaviour and delay.
- Accuracy metrics require valid actual anomaly labels.
- Demo flights may overlap with the model's training data, so they do not necessarily represent independent testing.
- The system analyses the supplied flight log and does not directly control a UAV.
- The model should not be treated as a certified flight-safety or emergency system.

## 21. Future Scope

Possible future improvements include:

- Adding real-time flight data monitoring.
- Supporting additional UAV sensor types.
- Improving anomaly detection using larger and more diverse datasets.
- Adding flight-wise comparison and reporting.
- Developing more advanced visualisation features.
- Adding automated anomaly event summaries.
- Testing the system on independent real-world flight datasets.
- Exploring additional anomaly detection algorithms for comparison.

## 22. Conclusion

Project Agamotto demonstrates how machine learning can be used to identify unusual behaviour in UAV flight sensor data.

The Isolation Forest algorithm learns patterns from normal flight observations and identifies unusual readings during prediction. The preprocessing Pipeline handles missing sensor values, while the Smart Detection system applies smoothing, persistence, and latch mechanisms to improve the stability of anomaly flags.

The Streamlit dashboard makes the system easier to use by providing sensor visualisations, anomaly scores, severity levels, evaluation metrics, and downloadable prediction reports.

Overall, the project provides an interactive machine learning approach to UAV flight anomaly analysis.

---

**Project:** Agamotto – UAV Flight Anomaly Detection  
**Algorithm:** Isolation Forest  
**Framework:** Streamlit  
**Model File:** `train/flight_isolation_forest.pkl`  
**Training Script:** `train/isolation_model.py`  
**Application File:** `app.py`
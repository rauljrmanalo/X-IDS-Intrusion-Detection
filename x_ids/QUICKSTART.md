# X-IDS Quick Start Guide

## Prerequisites

- Python 3.8 or higher
- CIC-IDS-2017 dataset CSV file (`network_traffic.csv`)

## Step-by-Step Instructions

### 1. Install Dependencies

Open PowerShell or Command Prompt in the `x_ids` directory and run:

```powershell
pip install -r requirements.txt
```

**Note:** This may take several minutes as it installs TensorFlow and other large packages.

### 2. Prepare Your Data

1. Download the CIC-IDS-2017 dataset
2. Place the CSV file named `network_traffic.csv` in the `x_ids/data/` folder
3. Ensure the CSV has a column named `Label` with values "BENIGN" and "DDoS"

**Directory structure should look like:**
```
x_ids/
├── data/
│   └── network_traffic.csv  ← Your data file goes here
├── src/
├── main.py
└── requirements.txt
```

### 3. Run the System

From the `x_ids` directory, run:

```powershell
python main.py
```

### 4. What Happens Next

The system will:

1. **Load Data** (Step 1)
   - Loads 50,000 rows from `network_traffic.csv`
   - Cleans headers, handles infinity values
   - Encodes labels (BENIGN=0, DDoS=1)
   - Creates sequences for LSTM

2. **Train Model** (Step 2)
   - Builds hybrid CNN-LSTM model
   - Trains for 50 epochs (with early stopping)
   - Saves model to `models/x_ids_model.h5`

3. **Live Detection** (Step 3)
   - Tests 10 random samples
   - Prints alerts for detected attacks
   - Generates SHAP explanations for attacks

### 5. View Results

- **Model**: `models/x_ids_model.h5`
- **Explanations**: `results/explanation_flow_*.html` (open in browser)

## Troubleshooting

### Error: "File not found: data/network_traffic.csv"
- Make sure the CSV file is in `x_ids/data/` folder
- Check the filename is exactly `network_traffic.csv`

### Error: "Module not found"
- Run `pip install -r requirements.txt` again
- Make sure you're in the `x_ids` directory

### Out of Memory Errors
- Reduce `nrows` in `main.py` (e.g., change `nrows=50000` to `nrows=10000`)
- Reduce `batch_size` (e.g., change `batch_size=32` to `batch_size=16`)

### Training Takes Too Long
- Reduce `epochs` in `main.py` (e.g., change `epochs=50` to `epochs=20`)
- The model uses early stopping, so it may stop before reaching max epochs

## Customization

Edit `main()` function in `main.py` to change:

```python
config = {
    'nrows': 50000,           # Reduce for faster prototyping
    'time_steps': 10,          # Sequence length
    'epochs': 50,              # Training epochs
    'batch_size': 32,          # Batch size
    'n_detection_samples': 10, # Number of test samples
}
```

## Expected Runtime

- **Data Loading**: 1-2 minutes
- **Model Training**: 5-15 minutes (depending on hardware)
- **Live Detection**: 1-2 minutes

**Total**: Approximately 10-20 minutes for first run


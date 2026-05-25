# X-IDS: Explainable Hybrid Deep Learning Network Intrusion Detection System

A research-grade Network Intrusion Detection System using Hybrid CNN-LSTM architecture for spatial and temporal analysis of network traffic.

## Project Structure

```
x_ids/
├── README.md
├── requirements.txt
├── data/
│   └── network_traffic.csv
├── src/
│   ├── __init__.py
│   ├── data_preprocessing.py
│   ├── model.py
│   ├── training.py
│   ├── evaluation.py
│   ├── explainability.py
│   └── utils.py
├── models/
│   └── .gitkeep
├── results/
│   └── .gitkeep
└── notebooks/
    └── .gitkeep
```

## Features

- **Hybrid CNN-LSTM Architecture**: Combines spatial (CNN) and temporal (LSTM) analysis
- **Real-world Data Handling**: Robust preprocessing for messy PCAP CSV data
  - Handles infinity values
  - Manages spaces in headers
  - Addresses class imbalance
- **Explainability**: SHAP integration for model interpretability
- **Research-grade**: Comprehensive evaluation metrics and reporting

## Dataset

CIC-IDS-2017 dataset (network_traffic.csv)

## Dependencies

See `requirements.txt` for full list of dependencies.

## Installation

1. **Navigate to the project directory:**
   ```bash
   cd x_ids
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Prepare your data:**
   - Place your `network_traffic.csv` file in the `data/` directory
   - Ensure the CSV has a 'Label' column with values "BENIGN" and "DDoS"

## Usage

### Quick Start

Run the complete system:
```bash
python main.py
```

This will:
1. Load and preprocess the data
2. Train the hybrid CNN-LSTM model
3. Simulate live detection on test samples
4. Generate SHAP explanations for detected attacks

### Configuration

You can modify settings in `main.py`:
- `nrows`: Number of rows to load (default: 50000)
- `time_steps`: Sequence length for LSTM (default: 10)
- `epochs`: Training epochs (default: 50)
- `n_detection_samples`: Number of samples for live detection (default: 10)

### Output

- **Model**: Saved to `models/x_ids_model.h5`
- **Explanations**: SHAP HTML reports saved to `results/explanation_flow_*.html`

## License

(To be specified)


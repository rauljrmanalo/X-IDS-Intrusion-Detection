"""
Data Processor Module for X-IDS

Handles complete data preprocessing pipeline for CIC-IDS-2017 dataset:
- Data loading with prototyping limits
- Header cleaning (whitespace removal)
- Value cleaning (infinity handling, NaN removal)
- Label encoding
- Feature selection
- Class balancing with SMOTE
- Feature scaling
- Sequence creation for LSTM/CNN hybrid model
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from imblearn.over_sampling import SMOTE
import warnings
warnings.filterwarnings('ignore')


def load_data(file_path='data/network_traffic.csv', nrows=50000):
    """
    Load network traffic CSV data.
    
    Parameters:
    -----------
    file_path : str
        Path to the network_traffic.csv file
    nrows : int
        Number of rows to load (default: 50000 for prototyping)
    
    Returns:
    --------
    pd.DataFrame
        Loaded dataframe
    """
    print(f"Loading data from {file_path} (nrows={nrows})...")
    try:
        df = pd.read_csv(file_path, nrows=nrows)
        print(f"Successfully loaded {len(df)} rows, {len(df.columns)} columns")
        return df
    except FileNotFoundError:
        print(f"Error: File {file_path} not found. Please ensure the file exists.")
        raise
    except Exception as e:
        print(f"Error loading data: {e}")
        raise


def clean_headers(df):
    """
    Clean column names by stripping all whitespace.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe
    
    Returns:
    --------
    pd.DataFrame
        Dataframe with cleaned column names
    """
    print("Cleaning column headers...")
    df.columns = df.columns.str.strip()
    print(f"Cleaned {len(df.columns)} column names")
    return df


def clean_values(df):
    """
    Clean data values:
    - Replace infinity values with column maximum
    - Drop rows with NaN values
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe
    
    Returns:
    --------
    pd.DataFrame
        Cleaned dataframe
    """
    print("Cleaning data values...")
    initial_rows = len(df)
    
    # Replace infinity values with column maximum
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        if df[col].dtype in [np.float64, np.float32]:
            # Replace positive infinity with max (excluding inf)
            max_val = df[col].replace([np.inf, -np.inf], np.nan).max()
            if pd.notna(max_val):
                df[col] = df[col].replace([np.inf], max_val)
                df[col] = df[col].replace([-np.inf], -max_val if max_val > 0 else max_val)
            else:
                # If all values are inf, replace with 0
                df[col] = df[col].replace([np.inf, -np.inf], 0)
    
    # Drop rows with NaN
    df = df.dropna()
    final_rows = len(df)
    dropped = initial_rows - final_rows
    
    print(f"Cleaned values: {dropped} rows dropped ({initial_rows} -> {final_rows})")
    return df


def encode_labels(df, label_column='Label'):
    """
    Encode labels: BENIGN=0, DDoS=1.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe
    label_column : str
        Name of the label column
    
    Returns:
    --------
    pd.DataFrame, np.ndarray
        Dataframe with encoded labels, and label array
    """
    print(f"Encoding labels in column '{label_column}'...")
    
    if label_column not in df.columns:
        raise ValueError(f"Label column '{label_column}' not found in dataframe")
    
    # Create a copy to avoid modifying original
    df = df.copy()
    
    # Map labels: BENIGN=0, DDoS=1
    label_mapping = {'BENIGN': 0, 'DDoS': 1}
    
    # Check unique labels
    unique_labels = df[label_column].unique()
    print(f"Found labels: {unique_labels}")
    
    # Map labels
    df[label_column] = df[label_column].map(label_mapping)
    
    # Check for unmapped labels
    if df[label_column].isna().any():
        unmapped = df[df[label_column].isna()][label_column].unique()
        print(f"Warning: Unmapped labels found: {unmapped}")
        # Drop rows with unmapped labels
        df = df.dropna(subset=[label_column])
    
    labels = df[label_column].values.astype(int)
    df = df.drop(columns=[label_column])
    
    # Print label distribution
    unique, counts = np.unique(labels, return_counts=True)
    print(f"Label distribution: {dict(zip(unique, counts))}")
    
    return df, labels


def select_features(df):
    """
    Drop irrelevant columns (Flow ID, Source IP, Dest IP, Timestamp).
    Keep only numerical flow metrics.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe
    
    Returns:
    --------
    pd.DataFrame
        Dataframe with only relevant numerical features
    """
    print("Selecting features...")
    initial_cols = len(df.columns)
    
    # Columns to drop (case-insensitive matching)
    columns_to_drop = []
    for col in df.columns:
        col_lower = col.lower()
        if any(keyword in col_lower for keyword in ['flow id', 'source ip', 'dest ip', 'destination ip', 
                                                     'src ip', 'dst ip', 'timestamp', 'time']):
            columns_to_drop.append(col)
    
    # Drop the columns
    if columns_to_drop:
        df = df.drop(columns=columns_to_drop)
        print(f"Dropped columns: {columns_to_drop}")
    
    # Keep only numerical columns
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    df = df[numeric_cols]
    
    final_cols = len(df.columns)
    print(f"Feature selection: {initial_cols} -> {final_cols} columns")
    print(f"Selected {final_cols} numerical features")
    
    return df


def balance_data(X, y, random_state=42):
    """
    Balance classes using SMOTE.
    
    Parameters:
    -----------
    X : np.ndarray or pd.DataFrame
        Feature matrix
    y : np.ndarray
        Label array
    random_state : int
        Random state for reproducibility
    
    Returns:
    --------
    np.ndarray, np.ndarray
        Balanced feature matrix and labels
    """
    print("Balancing data with SMOTE...")
    
    # Print original distribution
    unique, counts = np.unique(y, return_counts=True)
    print(f"Original distribution: {dict(zip(unique, counts))}")
    
    # Apply SMOTE
    smote = SMOTE(random_state=random_state)
    X_balanced, y_balanced = smote.fit_resample(X, y)
    
    # Print balanced distribution
    unique, counts = np.unique(y_balanced, return_counts=True)
    print(f"Balanced distribution: {dict(zip(unique, counts))}")
    print(f"Data shape: {X_balanced.shape}")
    
    return X_balanced, y_balanced


def scale_features(X_train, X_test=None, scaler=None):
    """
    Apply MinMaxScaler to features.
    
    Parameters:
    -----------
    X_train : np.ndarray or pd.DataFrame
        Training feature matrix
    X_test : np.ndarray or pd.DataFrame, optional
        Test feature matrix
    scaler : MinMaxScaler, optional
        Pre-fitted scaler (if None, will fit on X_train)
    
    Returns:
    --------
    np.ndarray, np.ndarray, MinMaxScaler
        Scaled training data, scaled test data (if provided), and scaler
    """
    print("Scaling features with MinMaxScaler...")
    
    if scaler is None:
        scaler = MinMaxScaler()
        X_train_scaled = scaler.fit_transform(X_train)
    else:
        X_train_scaled = scaler.transform(X_train)
    
    if X_test is not None:
        X_test_scaled = scaler.transform(X_test)
        print(f"Scaled training: {X_train_scaled.shape}, test: {X_test_scaled.shape}")
        return X_train_scaled, X_test_scaled, scaler
    else:
        print(f"Scaled training: {X_train_scaled.shape}")
        return X_train_scaled, scaler


def create_sequences(data, labels, time_steps=10):
    """
    Create sequences for LSTM/CNN hybrid model.
    Converts 2D data into 3D arrays (samples, time_steps, features).
    
    Parameters:
    -----------
    data : np.ndarray
        2D array of shape (n_samples, n_features)
    labels : np.ndarray
        1D array of labels
    time_steps : int
        Number of time steps for each sequence
    
    Returns:
    --------
    np.ndarray, np.ndarray
        3D sequences array (n_samples, time_steps, n_features) and corresponding labels
    """
    print(f"Creating sequences with time_steps={time_steps}...")
    
    if len(data) < time_steps:
        raise ValueError(f"Data length ({len(data)}) must be >= time_steps ({time_steps})")
    
    X_sequences = []
    y_sequences = []
    
    for i in range(len(data) - time_steps + 1):
        X_sequences.append(data[i:i + time_steps])
        y_sequences.append(labels[i + time_steps - 1])  # Use label of the last time step
    
    X_sequences = np.array(X_sequences)
    y_sequences = np.array(y_sequences)
    
    print(f"Created sequences: {X_sequences.shape} (samples, time_steps, features)")
    print(f"Labels shape: {y_sequences.shape}")
    
    return X_sequences, y_sequences


def process_pipeline(file_path='data/network_traffic.csv', nrows=50000, 
                     time_steps=10, balance=True, test_size=0.2, random_state=42):
    """
    Complete data processing pipeline.
    
    Parameters:
    -----------
    file_path : str
        Path to CSV file
    nrows : int
        Number of rows to load
    time_steps : int
        Number of time steps for sequences
    balance : bool
        Whether to apply SMOTE balancing
    test_size : float
        Proportion of data for testing
    random_state : int
        Random state for reproducibility
    
    Returns:
    --------
    dict
        Dictionary containing processed data and scaler
    """
    from sklearn.model_selection import train_test_split
    
    print("=" * 60)
    print("X-IDS Data Processing Pipeline")
    print("=" * 60)
    
    # Step 1: Load data
    df = load_data(file_path, nrows)
    
    # Step 2: Clean headers
    df = clean_headers(df)
    
    # Step 3: Clean values
    df = clean_values(df)
    
    # Step 4: Encode labels
    df, labels = encode_labels(df)
    
    # Step 5: Feature selection
    df = select_features(df)
    
    # Convert to numpy array
    X = df.values
    
    # Step 6: Split data before balancing (to avoid data leakage)
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, labels, test_size=test_size, random_state=random_state, stratify=labels
    )
    
    # Step 7: Balance training data
    if balance:
        X_train, y_train = balance_data(X_temp, y_temp, random_state)
    else:
        X_train, y_train = X_temp, y_temp
    
    # Step 8: Scale features
    X_train_scaled, X_test_scaled, scaler = scale_features(X_train, X_test)
    
    # Step 9: Create sequences
    X_train_seq, y_train_seq = create_sequences(X_train_scaled, y_train, time_steps)
    X_test_seq, y_test_seq = create_sequences(X_test_scaled, y_test, time_steps)
    
    print("=" * 60)
    print("Pipeline completed successfully!")
    print("=" * 60)
    
    return {
        'X_train': X_train_seq,
        'y_train': y_train_seq,
        'X_test': X_test_seq,
        'y_test': y_test_seq,
        'scaler': scaler,
        'n_features': X_train_scaled.shape[1],
        'time_steps': time_steps
    }


if __name__ == "__main__":
    # Example usage
    processed_data = process_pipeline(
        file_path='data/network_traffic.csv',
        nrows=50000,
        time_steps=10,
        balance=True
    )
    
    print("\nFinal data shapes:")
    print(f"X_train: {processed_data['X_train'].shape}")
    print(f"y_train: {processed_data['y_train'].shape}")
    print(f"X_test: {processed_data['X_test'].shape}")
    print(f"y_test: {processed_data['y_test'].shape}")


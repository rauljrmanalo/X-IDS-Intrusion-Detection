"""
Model Builder Module for X-IDS

Builds and trains the Hybrid CNN-LSTM model for network intrusion detection:
- Spatial feature extraction with Conv1D
- Temporal sequence analysis with LSTM
- Binary classification output
- Training with callbacks and early stopping
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
import numpy as np
import os


def build_model(input_shape, filters=64, kernel_size=3, lstm_units=64, dropout_rate=0.5):
    """
    Build Hybrid CNN-LSTM model for network intrusion detection.
    
    Architecture:
    - Layer 1 (Spatial): Conv1D + MaxPooling1D for spatial feature extraction
    - Layer 2 (Temporal): LSTM + Dropout for temporal sequence analysis
    - Layer 3 (Output): Dense layer for binary classification
    
    Parameters:
    -----------
    input_shape : tuple
        Shape of input data (time_steps, n_features)
    filters : int
        Number of filters in Conv1D layer (default: 64)
    kernel_size : int
        Kernel size for Conv1D (default: 3)
    lstm_units : int
        Number of units in LSTM layer (default: 64)
    dropout_rate : float
        Dropout rate after LSTM (default: 0.5)
    
    Returns:
    --------
    keras.Model
        Compiled model ready for training
    """
    print("=" * 60)
    print("Building Hybrid CNN-LSTM Model")
    print("=" * 60)
    print(f"Input shape: {input_shape}")
    
    # Initialize model
    model = models.Sequential(name='X-IDS_Hybrid_CNN_LSTM')
    
    # Layer 1: Spatial Feature Extraction (CNN)
    # Conv1D for spatial pattern recognition
    model.add(layers.Conv1D(
        filters=filters,
        kernel_size=kernel_size,
        activation='relu',
        input_shape=input_shape,
        name='conv1d_spatial'
    ))
    print(f"Added Conv1D: filters={filters}, kernel_size={kernel_size}")
    
    # MaxPooling1D to reduce spatial dimensions
    model.add(layers.MaxPooling1D(pool_size=2, name='maxpool1d'))
    print("Added MaxPooling1D: pool_size=2")
    
    # Layer 2: Temporal Sequence Analysis (LSTM)
    # LSTM for temporal pattern recognition
    model.add(layers.LSTM(
        units=lstm_units,
        return_sequences=False,  # Return only final output
        name='lstm_temporal'
    ))
    print(f"Added LSTM: units={lstm_units}, return_sequences=False")
    
    # Dropout for regularization
    model.add(layers.Dropout(rate=dropout_rate, name='dropout'))
    print(f"Added Dropout: rate={dropout_rate}")
    
    # Layer 3: Output Layer (Binary Classification)
    # Dense layer with sigmoid activation for binary classification
    model.add(layers.Dense(
        units=1,
        activation='sigmoid',
        name='output_classifier'
    ))
    print("Added Dense: units=1, activation='sigmoid'")
    
    # Compile model
    model.compile(
        optimizer='adam',
        loss='binary_crossentropy',
        metrics=['accuracy', 'precision', 'recall']
    )
    print("\nModel compiled with:")
    print("  - Optimizer: adam")
    print("  - Loss: binary_crossentropy")
    print("  - Metrics: accuracy, precision, recall")
    
    # Print model summary
    print("\n" + "=" * 60)
    print("Model Summary:")
    print("=" * 60)
    model.summary()
    
    return model


def get_callbacks(model_dir='models', patience=10, monitor='val_loss', 
                  save_best_only=True, verbose=1):
    """
    Create training callbacks for model training.
    
    Parameters:
    -----------
    model_dir : str
        Directory to save model checkpoints
    patience : int
        Number of epochs to wait before early stopping (default: 10)
    monitor : str
        Metric to monitor for early stopping (default: 'val_loss')
    save_best_only : bool
        Save only the best model (default: True)
    verbose : int
        Verbosity level (default: 1)
    
    Returns:
    --------
    list
        List of callback objects
    """
    # Create models directory if it doesn't exist
    os.makedirs(model_dir, exist_ok=True)
    
    callbacks = [
        # Early stopping to prevent overfitting
        EarlyStopping(
            monitor=monitor,
            patience=patience,
            restore_best_weights=True,
            verbose=verbose,
            mode='min' if 'loss' in monitor else 'max'
        ),
        
        # Model checkpointing
        ModelCheckpoint(
            filepath=os.path.join(model_dir, 'x_ids_best_model.h5'),
            monitor=monitor,
            save_best_only=save_best_only,
            verbose=verbose,
            mode='min' if 'loss' in monitor else 'max'
        ),
        
        # Reduce learning rate on plateau
        ReduceLROnPlateau(
            monitor=monitor,
            factor=0.5,
            patience=patience // 2,
            min_lr=1e-7,
            verbose=verbose,
            mode='min' if 'loss' in monitor else 'max'
        )
    ]
    
    print(f"\nCallbacks configured:")
    print(f"  - EarlyStopping: patience={patience}, monitor={monitor}")
    print(f"  - ModelCheckpoint: {os.path.join(model_dir, 'x_ids_best_model.h5')}")
    print(f"  - ReduceLROnPlateau: factor=0.5, patience={patience // 2}")
    
    return callbacks


def train_model(model, X_train, y_train, X_val=None, y_val=None,
                epochs=100, batch_size=32, validation_split=0.2,
                callbacks=None, verbose=1):
    """
    Train the hybrid CNN-LSTM model.
    
    Parameters:
    -----------
    model : keras.Model
        Compiled model to train
    X_train : np.ndarray
        Training sequences (samples, time_steps, features)
    y_train : np.ndarray
        Training labels
    X_val : np.ndarray, optional
        Validation sequences (if None, uses validation_split)
    y_val : np.ndarray, optional
        Validation labels (if None, uses validation_split)
    epochs : int
        Maximum number of epochs (default: 100)
    batch_size : int
        Batch size for training (default: 32)
    validation_split : float
        Proportion of training data for validation (default: 0.2)
    callbacks : list, optional
        List of callbacks (if None, creates default callbacks)
    verbose : int
        Verbosity level (default: 1)
    
    Returns:
    --------
    keras.callbacks.History
        Training history object
    """
    print("=" * 60)
    print("Training Model")
    print("=" * 60)
    print(f"Training data shape: {X_train.shape}")
    print(f"Training labels shape: {y_train.shape}")
    print(f"Epochs: {epochs}")
    print(f"Batch size: {batch_size}")
    
    # Set up validation data
    if X_val is not None and y_val is not None:
        validation_data = (X_val, y_val)
        print(f"Using provided validation data: {X_val.shape}")
    else:
        validation_data = None
        print(f"Using validation_split: {validation_split}")
    
    # Get callbacks if not provided
    if callbacks is None:
        callbacks = get_callbacks()
    
    # Train model
    print("\nStarting training...")
    history = model.fit(
        X_train, y_train,
        validation_data=validation_data,
        validation_split=validation_split if validation_data is None else None,
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=verbose
    )
    
    print("\n" + "=" * 60)
    print("Training Completed!")
    print("=" * 60)
    
    return history


def load_model(model_path):
    """
    Load a saved model.
    
    Parameters:
    -----------
    model_path : str
        Path to saved model file
    
    Returns:
    --------
    keras.Model
        Loaded model
    """
    print(f"Loading model from {model_path}...")
    model = keras.models.load_model(model_path)
    print("Model loaded successfully!")
    return model


def save_model(model, model_path):
    """
    Save a trained model.
    
    Parameters:
    -----------
    model : keras.Model
        Model to save
    model_path : str
        Path to save the model
    """
    print(f"Saving model to {model_path}...")
    model.save(model_path)
    print("Model saved successfully!")


if __name__ == "__main__":
    # Example usage
    print("Example: Building and training X-IDS model")
    
    # Example input shape (time_steps=10, n_features=50)
    input_shape = (10, 50)
    
    # Build model
    model = build_model(input_shape)
    
    # Example data (would come from data_processor)
    # X_train, y_train, X_test, y_test = ...
    # 
    # # Train model
    # history = train_model(
    #     model=model,
    #     X_train=X_train,
    #     y_train=y_train,
    #     X_val=X_test,
    #     y_val=y_test,
    #     epochs=50,
    #     batch_size=32
    # )


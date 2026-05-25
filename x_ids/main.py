"""
X-IDS Main Execution Script

Complete workflow for Network Intrusion Detection System:
1. Data loading and preprocessing
2. Model training
3. Live detection simulation
4. Explainable AI for detected attacks
"""

import numpy as np
import os
import random
import time
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
from src.data_processor import process_pipeline
from src.model_builder import build_model, train_model, save_model, load_model
from src.xai_engine import explain_prediction
import warnings
warnings.filterwarnings('ignore')


def setup_and_preprocess(nrows=50000, time_steps=10, balance=True):
    """
    Initialize DataProcessor and preprocess the data.
    
    Parameters:
    -----------
    nrows : int
        Number of rows to load (default: 50000)
    time_steps : int
        Number of time steps for sequences (default: 10)
    balance : bool
        Whether to balance classes with SMOTE (default: True)
    
    Returns:
    --------
    dict
        Dictionary containing processed data
    """
    print("=" * 80)
    print("X-IDS: Explainable Hybrid Deep Learning Network Intrusion Detection System")
    print("=" * 80)
    print("\n[STEP 1] Data Loading and Preprocessing")
    print("-" * 80)
    
    # Process data pipeline
    processed_data = process_pipeline(
        file_path='data/network_traffic.csv',
        nrows=nrows,
        time_steps=time_steps,
        balance=balance,
        test_size=0.2,
        random_state=42
    )
    
    print("\n✓ Data preprocessing completed successfully!")
    print(f"  - Training samples: {processed_data['X_train'].shape[0]}")
    print(f"  - Test samples: {processed_data['X_test'].shape[0]}")
    print(f"  - Features: {processed_data['n_features']}")
    print(f"  - Time steps: {processed_data['time_steps']}")
    
    return processed_data


def train_model_pipeline(processed_data, epochs=50, batch_size=32, 
                         model_save_path='models/x_ids_model.h5'):
    """
    Build and train the model.
    
    Parameters:
    -----------
    processed_data : dict
        Dictionary containing processed data
    epochs : int
        Number of training epochs (default: 50)
    batch_size : int
        Batch size for training (default: 32)
    model_save_path : str
        Path to save the trained model
    
    Returns:
    --------
    keras.Model
        Trained model
    """
    print("\n" + "=" * 80)
    print("[STEP 2] Model Building and Training")
    print("-" * 80)
    
    # Build model
    input_shape = (processed_data['time_steps'], processed_data['n_features'])
    model = build_model(input_shape)
    
    # Train model
    print("\nStarting model training...")
    history = train_model(
        model=model,
        X_train=processed_data['X_train'],
        y_train=processed_data['y_train'],
        X_val=processed_data['X_test'],
        y_val=processed_data['y_test'],
        epochs=epochs,
        batch_size=batch_size
    )
    
    # Save model
    os.makedirs(os.path.dirname(model_save_path) if os.path.dirname(model_save_path) else '.', exist_ok=True)
    save_model(model, model_save_path)
    
    # Print training summary
    final_train_acc = history.history['accuracy'][-1]
    final_val_acc = history.history['val_accuracy'][-1]
    print(f"\n✓ Model training completed!")
    print(f"  - Final training accuracy: {final_train_acc:.4f}")
    print(f"  - Final validation accuracy: {final_val_acc:.4f}")
    print(f"  - Model saved to: {model_save_path}")
    
    return model, history


def simulate_live_detection(model, X_test, y_test, n_samples=10, 
                           background_data=None, results_dir='results'):
    """
    Simulate live network traffic detection.
    
    Parameters:
    -----------
    model : keras.Model
        Trained model
    X_test : np.ndarray
        Test sequences
    y_test : np.ndarray
        Test labels
    n_samples : int
        Number of random samples to test (default: 10)
    background_data : np.ndarray, optional
        Background data for SHAP (if None, uses subset of X_test)
    results_dir : str
        Directory to save explanation reports
    """
    print("\n" + "=" * 80)
    print("[STEP 3] Live Detection Simulation")
    print("-" * 80)
    print(f"Simulating detection on {n_samples} random network flows...\n")
    
    # Ensure results directory exists
    os.makedirs(results_dir, exist_ok=True)
    
    # Prepare background data for SHAP (if not provided)
    if background_data is None:
        # Use a subset of training data or test data as background
        n_background = min(100, len(X_test))
        background_data = X_test[:n_background]
    
    # Get random samples from test set
    random_indices = random.sample(range(len(X_test)), min(n_samples, len(X_test)))
    
    # Statistics
    alerts_triggered = 0
    false_positives = 0
    false_negatives = 0
    true_positives = 0
    true_negatives = 0
    
    for i, idx in enumerate(random_indices, 1):
        instance = X_test[idx:idx+1]  # Keep 3D shape (1, time_steps, features)
        true_label = y_test[idx]
        
        # Get prediction
        prediction = model.predict(instance, verbose=0)[0][0]
        predicted_class = 1 if prediction > 0.5 else 0
        
        # Print incoming flow information
        print(f"\n{'='*80}")
        print(f"Flow #{i} | Sample Index: {idx}")
        print(f"{'='*80}")
        print(f"Incoming Flow...")
        print(f"  - Sequence Shape: {instance.shape}")
        print(f"  - Flow Statistics:")
        print(f"    * Mean: {np.mean(instance):.4f}")
        print(f"    * Std: {np.std(instance):.4f}")
        print(f"    * Min: {np.min(instance):.4f}")
        print(f"    * Max: {np.max(instance):.4f}")
        
        # Run prediction
        print(f"\n  - Model Prediction: {prediction:.4f}")
        print(f"  - True Label: {'DDoS Attack' if true_label == 1 else 'Benign Traffic'}")
        
        # Detection logic
        if prediction > 0.5:  # Attack detected
            print(f"\n  ** ALERT: DDoS Detected **")
            print(f"  Confidence: {prediction*100:.2f}%")
            
            # Update statistics
            if true_label == 1:
                true_positives += 1
            else:
                false_positives += 1
            
            alerts_triggered += 1
            
            # Trigger XAI explanation
            print(f"\n  Generating explainability report...")
            try:
                explanation_path = os.path.join(results_dir, f'explanation_flow_{i}_index_{idx}.html')
                explain_prediction(
                    model=model,
                    background_data=background_data,
                    instance_to_explain=instance,
                    output_path=explanation_path,
                    max_evals=100
                )
                print(f"  ✓ Explanation saved to: {explanation_path}")
            except Exception as e:
                print(f"  ⚠ Warning: Could not generate explanation: {e}")
        
        else:  # Normal traffic
            print(f"\n  Traffic Normal.")
            print(f"  Confidence: {(1-prediction)*100:.2f}%")
            
            # Update statistics
            if true_label == 0:
                true_negatives += 1
            else:
                false_negatives += 1
    
    # Print summary statistics
    print("\n" + "=" * 80)
    print("Detection Summary")
    print("=" * 80)
    print(f"Total flows analyzed: {len(random_indices)}")
    print(f"Alerts triggered: {alerts_triggered}")
    print(f"\nConfusion Matrix:")
    print(f"  True Positives (TP):  {true_positives}")
    print(f"  True Negatives (TN): {true_negatives}")
    print(f"  False Positives (FP): {false_positives}")
    print(f"  False Negatives (FN): {false_negatives}")
    
    if (true_positives + false_positives) > 0:
        precision = true_positives / (true_positives + false_positives)
        print(f"\n  Precision: {precision:.4f}")
    
    if (true_positives + false_negatives) > 0:
        recall = true_positives / (true_positives + false_negatives)
        print(f"  Recall: {recall:.4f}")
    
    if (true_positives + true_negatives + false_positives + false_negatives) > 0:
        accuracy = (true_positives + true_negatives) / (true_positives + true_negatives + false_positives + false_negatives)
        print(f"  Accuracy: {accuracy:.4f}")
    
    print("\n" + "=" * 80)


def evaluate_model_performance(model, X_test, y_test, results_dir='results', max_samples=2000):
    """
    Evaluate model performance with inference time and confusion matrix.
    
    Parameters:
    -----------
    model : keras.Model
        Trained model
    X_test : np.ndarray
        Test sequences
    y_test : np.ndarray
        Test labels
    results_dir : str
        Directory to save visualization results
    max_samples : int
        Maximum number of samples to use for evaluation (default: 2000)
    """
    print("\n" + "=" * 80)
    print("[STEP 4] Model Performance Evaluation")
    print("-" * 80)
    
    # Ensure results directory exists
    os.makedirs(results_dir, exist_ok=True)
    
    # Limit evaluation to a subset of samples
    total_samples = len(X_test)
    n_samples = min(max_samples, total_samples)
    
    if n_samples < total_samples:
        print(f"\n  Note: Limiting evaluation to {n_samples} samples (out of {total_samples} total)")
        # Randomly sample indices for representative subset
        random_indices = random.sample(range(total_samples), n_samples)
        random_indices.sort()  # Sort for better cache performance
        X_eval = X_test[random_indices]
        y_eval = y_test[random_indices]
    else:
        X_eval = X_test
        y_eval = y_test
    
    # 1. Measure Inference Time (Latency)
    print("\n1. Computing Inference Time (Latency)...")
    print("-" * 80)
    
    inference_times = []
    
    # Measure inference time for each sample
    for i in range(n_samples):
        instance = X_eval[i:i+1]  # Keep 3D shape (1, time_steps, features)
        start_time = time.time()
        _ = model.predict(instance, verbose=0)
        end_time = time.time()
        inference_times.append((end_time - start_time) * 1000)  # Convert to milliseconds
    
    # Calculate statistics
    avg_inference_time = np.mean(inference_times)
    min_inference_time = np.min(inference_times)
    max_inference_time = np.max(inference_times)
    std_inference_time = np.std(inference_times)
    
    print(f"  ✓ Inference time measurement completed!")
    print(f"  - Number of samples tested: {n_samples}")
    print(f"  - Average inference time per flow: {avg_inference_time:.4f} ms")
    print(f"  - Minimum inference time: {min_inference_time:.4f} ms")
    print(f"  - Maximum inference time: {max_inference_time:.4f} ms")
    print(f"  - Standard deviation: {std_inference_time:.4f} ms")
    
    # 2. Generate Confusion Matrix
    print("\n2. Generating Confusion Matrix...")
    print("-" * 80)
    
    # Get predictions for evaluation subset
    print(f"  Running predictions on {n_samples} samples...")
    y_pred_proba = model.predict(X_eval, verbose=0)
    y_pred = (y_pred_proba > 0.5).astype(int).flatten()
    
    # Calculate confusion matrix
    cm = confusion_matrix(y_eval, y_pred)
    
    print(f"  ✓ Confusion matrix calculated!")
    print(f"  - True Negatives (TN):  {cm[0][0]}")
    print(f"  - False Positives (FP): {cm[0][1]}")
    print(f"  - False Negatives (FN): {cm[1][0]}")
    print(f"  - True Positives (TP):  {cm[1][1]}")
    
    # Visualize confusion matrix
    print("  Creating confusion matrix visualization...")
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Benign', 'Attack'],
                yticklabels=['Benign', 'Attack'],
                cbar_kws={'label': 'Count'})
    plt.title('Confusion Matrix', fontsize=16, fontweight='bold', pad=20)
    plt.xlabel('Predicted Label', fontsize=12, fontweight='bold')
    plt.ylabel('True Label', fontsize=12, fontweight='bold')
    plt.tight_layout()
    
    # Save the plot
    confusion_matrix_path = os.path.join(results_dir, 'confusion_matrix.png')
    plt.savefig(confusion_matrix_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"  ✓ Confusion matrix saved to: {confusion_matrix_path}")
    
    # Print summary
    print("\n" + "=" * 80)
    print("Performance Evaluation Summary")
    print("=" * 80)
    print(f"Inference Performance:")
    print(f"  - Average latency: {avg_inference_time:.4f} ms per flow")
    print(f"\nClassification Performance:")
    print(f"  - Accuracy: {(cm[0][0] + cm[1][1]) / cm.sum():.4f}")
    if (cm[1][1] + cm[0][1]) > 0:
        precision = cm[1][1] / (cm[1][1] + cm[0][1])
        print(f"  - Precision: {precision:.4f}")
    if (cm[1][1] + cm[1][0]) > 0:
        recall = cm[1][1] / (cm[1][1] + cm[1][0])
        print(f"  - Recall: {recall:.4f}")
    print("=" * 80)


def main():
    """
    Main execution function.
    """
    # Set random seeds for reproducibility
    np.random.seed(42)
    random.seed(42)
    
    # Configuration
    config = {
        'nrows': 50000,           # Number of rows to load (for prototyping)
        'time_steps': 10,         # Sequence length for LSTM
        'balance': True,           # Use SMOTE for class balancing
        'epochs': 50,             # Training epochs
        'batch_size': 32,         # Batch size
        'n_detection_samples': 10, # Number of samples for live detection
        'max_eval_samples': 2000, # Maximum samples for performance evaluation
        'model_path': 'models/x_ids_model.h5',
        'results_dir': 'results'
    }
    
    try:
        # Step 1: Setup and preprocess data
        processed_data = setup_and_preprocess(
            nrows=config['nrows'],
            time_steps=config['time_steps'],
            balance=config['balance']
        )
        
        # Step 2: Train model
        model, history = train_model_pipeline(
            processed_data=processed_data,
            epochs=config['epochs'],
            batch_size=config['batch_size'],
            model_save_path=config['model_path']
        )
        
        # Step 3: Simulate live detection
        simulate_live_detection(
            model=model,
            X_test=processed_data['X_test'],
            y_test=processed_data['y_test'],
            n_samples=config['n_detection_samples'],
            background_data=processed_data['X_train'][:100],  # Use 100 training samples as background
            results_dir=config['results_dir']
        )
        
        # Step 4: Evaluate model performance
        evaluate_model_performance(
            model=model,
            X_test=processed_data['X_test'],
            y_test=processed_data['y_test'],
            results_dir=config['results_dir'],
            max_samples=config['max_eval_samples']
        )
        
        print("\n" + "=" * 80)
        print("X-IDS Execution Completed Successfully!")
        print("=" * 80)
        print(f"\nModel saved at: {config['model_path']}")
        print(f"Explanation reports saved in: {config['results_dir']}/")
        print(f"Confusion matrix saved in: {config['results_dir']}/")
        print("=" * 80)
        
    except FileNotFoundError as e:
        print(f"\n❌ Error: Data file not found. Please ensure 'data/network_traffic.csv' exists.")
        print(f"   Details: {e}")
    except Exception as e:
        print(f"\n❌ Error during execution: {e}")
        import traceback
        traceback.print_exc()
        raise


if __name__ == "__main__":
    main()


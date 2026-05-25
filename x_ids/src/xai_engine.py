"""
XAI (Explainable AI) Engine Module for X-IDS

Provides model interpretability using SHAP (SHapley Additive exPlanations):
- GradientExplainer for Keras/TensorFlow models
- Instance-level explanations
- Feature importance visualization
- HTML report generation
"""

import shap
import numpy as np
import tensorflow as tf
from tensorflow import keras
import matplotlib.pyplot as plt
import os
import warnings
warnings.filterwarnings('ignore')

# Initialize JS visualization (required for force_plot)
shap.initjs()


def _ensure_model_built(model, sample_data):
    """
    Ensure the model is built by calling it with sample data.
    This fixes the issue where SHAP can't access model.input.
    
    Parameters:
    -----------
    model : keras.Model
        Keras model
    sample_data : np.ndarray
        Sample data to initialize the model
    """
    try:
        # Try to access model.input - if it fails, the model needs to be built
        _ = model.input
    except AttributeError:
        # Model hasn't been built yet, call it with sample data
        print("Building model with sample data...")
        _ = model(sample_data)
        print("Model built successfully.")


def explain_prediction(model, background_data, instance_to_explain, 
                      output_path='results/explanation_report.html',
                      max_evals=100):
    """
    Explain a single prediction using SHAP GradientExplainer.
    
    Parameters:
    -----------
    model : keras.Model
        Trained Keras model
    background_data : np.ndarray
        Background dataset for SHAP (3D: samples, time_steps, features)
        Should be a subset of training data (typically 50-100 samples)
    instance_to_explain : np.ndarray
        Single instance to explain (3D: 1, time_steps, features)
    output_path : str
        Path to save the HTML explanation report
    max_evals : int
        Maximum number of evaluations for SHAP (default: 100)
    
    Returns:
    --------
    shap.Explanation
        SHAP explanation object
    """
    print("=" * 60)
    print("X-IDS Explainability Engine")
    print("=" * 60)
    
    # Validate inputs
    if len(background_data.shape) != 3:
        raise ValueError(f"background_data must be 3D (samples, time_steps, features), got shape {background_data.shape}")
    
    if len(instance_to_explain.shape) != 3:
        raise ValueError(f"instance_to_explain must be 3D (1, time_steps, features), got shape {instance_to_explain.shape}")
    
    if instance_to_explain.shape[0] != 1:
        raise ValueError(f"instance_to_explain must have batch size 1, got {instance_to_explain.shape[0]}")
    
    print(f"Background data shape: {background_data.shape}")
    print(f"Instance to explain shape: {instance_to_explain.shape}")
    
    # CRITICAL FIX: Ensure model is built before using with SHAP
    print("\nEnsuring model is properly initialized...")
    _ensure_model_built(model, background_data[:1])  # Use first sample to build model
    
    # Get model input tensor (now it should be accessible)
    try:
        model_input = model.input
        print(f"Model input shape: {model_input.shape}")
    except AttributeError:
        # Fallback: use the model directly
        print("Using model directly (input tensor not accessible)")
        model_input = model
    
    # Create GradientExplainer
    print("\nInitializing SHAP GradientExplainer...")
    try:
        explainer = shap.GradientExplainer(
            model=model,
            data=background_data,
            batch_size=min(32, len(background_data))  # Use smaller batch size for stability
        )
    except Exception as e:
        print(f"Error creating GradientExplainer: {e}")
        print("Attempting alternative approach...")
        # Alternative: use DeepExplainer if GradientExplainer fails
        explainer = shap.DeepExplainer(
            model=model,
            data=background_data[:50]  # Use smaller subset for DeepExplainer
        )
    
    # Compute SHAP values
    print(f"Computing SHAP values (max_evals={max_evals})...")
    try:
        shap_values = explainer.shap_values(
            instance_to_explain,
            nsamples=max_evals
        )
    except Exception as e:
        print(f"Error computing SHAP values: {e}")
        print("Trying with reduced background data...")
        # Retry with smaller background
        explainer = shap.GradientExplainer(
            model=model,
            data=background_data[:20],  # Smaller background
            batch_size=10
        )
        shap_values = explainer.shap_values(
            instance_to_explain,
            nsamples=50  # Reduced samples
        )
    
    # Handle output format (binary classification returns list with one element)
    if isinstance(shap_values, list):
        shap_values = shap_values[0]
    
    print(f"SHAP values computed. Shape: {shap_values.shape}")
    
    # Get model prediction for the instance
    prediction = model.predict(instance_to_explain, verbose=0)[0][0]
    print(f"Model prediction: {prediction:.4f} (Class: {'DDoS' if prediction > 0.5 else 'BENIGN'})")
    
    # For visualization, we need to handle 3D to 2D conversion
    # Flatten the time_steps and features for visualization
    time_steps = instance_to_explain.shape[1]
    n_features = instance_to_explain.shape[2]
    
    # Reshape for visualization: (time_steps * features,)
    instance_flat = instance_to_explain.reshape(-1)
    shap_values_flat = shap_values.reshape(-1)
    
    # Create feature names for better visualization
    feature_names = [f"t{t}_f{f}" for t in range(time_steps) for f in range(n_features)]
    
    # Get base value (mean prediction on background)
    base_value = np.mean(model.predict(background_data, verbose=0))
    
    # Create SHAP Explanation object
    explanation = shap.Explanation(
        values=shap_values_flat,
        base_values=base_value,
        data=instance_flat,
        feature_names=feature_names
    )
    
    # Generate force plot
    print("\nGenerating SHAP force plot...")
    try:
        force_plot = shap.force_plot(
            base_value=base_value,
            shap_values=shap_values_flat,
            features=instance_flat,
            feature_names=feature_names,
            show=False,
            matplotlib=False
        )
        
        # Save to HTML file
        output_dir = os.path.dirname(output_path) if os.path.dirname(output_path) else '.'
        os.makedirs(output_dir, exist_ok=True)
        
        print(f"Saving explanation report to {output_path}...")
        # Save HTML - shap.save_html works with the force_plot object
        try:
            shap.save_html(output_path, force_plot)
        except Exception as e:
            # Fallback: use the HTML representation directly
            print(f"Warning: Could not save using shap.save_html: {e}")
            print("Attempting alternative save method...")
            html_content = force_plot._repr_html_() if hasattr(force_plot, '_repr_html_') else str(force_plot)
            with open(output_path, 'w', encoding='utf-8') as f:
                f.write(html_content)
        
        print(f"Explanation report saved successfully!")
        
    except Exception as e:
        print(f"Warning: Could not generate force plot: {e}")
        print("Saving simplified explanation...")
        # Save a text-based summary instead
        output_dir = os.path.dirname(output_path) if os.path.dirname(output_path) else '.'
        os.makedirs(output_dir, exist_ok=True)
        txt_path = output_path.replace('.html', '_summary.txt')
        with open(txt_path, 'w') as f:
            f.write(f"X-IDS Explanation Report\n")
            f.write(f"{'='*60}\n")
            f.write(f"Prediction: {prediction:.4f}\n")
            f.write(f"Predicted Class: {'DDoS Attack' if prediction > 0.5 else 'Benign Traffic'}\n")
            f.write(f"\nTop Contributing Features:\n")
            abs_shap = np.abs(shap_values_flat)
            top_indices = np.argsort(abs_shap)[-10:][::-1]
            for idx in top_indices:
                f.write(f"  {feature_names[idx]}: SHAP={shap_values_flat[idx]:.4f}, Value={instance_flat[idx]:.4f}\n")
        print(f"Summary saved to {txt_path}")
    
    print("\n" + "=" * 60)
    print("Explanation Summary:")
    print("=" * 60)
    print(f"Prediction: {prediction:.4f}")
    print(f"Predicted Class: {'DDoS Attack' if prediction > 0.5 else 'Benign Traffic'}")
    print(f"Top contributing features (by absolute SHAP value):")
    
    # Get top contributing features
    abs_shap = np.abs(shap_values_flat)
    top_indices = np.argsort(abs_shap)[-10:][::-1]  # Top 10
    for idx in top_indices:
        print(f"  {feature_names[idx]}: SHAP={shap_values_flat[idx]:.4f}, Value={instance_flat[idx]:.4f}")
    
    return explanation


def explain_batch(model, background_data, instances_to_explain, 
                  output_path='results/batch_explanation_report.html',
                  max_evals=100):
    """
    Explain multiple predictions using SHAP GradientExplainer.
    
    Parameters:
    -----------
    model : keras.Model
        Trained Keras model
    background_data : np.ndarray
        Background dataset for SHAP (3D: samples, time_steps, features)
    instances_to_explain : np.ndarray
        Instances to explain (3D: n_samples, time_steps, features)
    output_path : str
        Path to save the HTML explanation report
    max_evals : int
        Maximum number of evaluations for SHAP (default: 100)
    
    Returns:
    --------
    shap.Explanation
        SHAP explanation object
    """
    print("=" * 60)
    print("X-IDS Batch Explainability")
    print("=" * 60)
    
    # Validate inputs
    if len(background_data.shape) != 3:
        raise ValueError(f"background_data must be 3D, got shape {background_data.shape}")
    
    if len(instances_to_explain.shape) != 3:
        raise ValueError(f"instances_to_explain must be 3D, got shape {instances_to_explain.shape}")
    
    print(f"Background data shape: {background_data.shape}")
    print(f"Instances to explain shape: {instances_to_explain.shape}")
    
    # Ensure model is built
    print("\nEnsuring model is properly initialized...")
    _ensure_model_built(model, background_data[:1])
    
    # Create GradientExplainer
    print("\nInitializing SHAP GradientExplainer...")
    explainer = shap.GradientExplainer(
        model=model,
        data=background_data,
        batch_size=min(32, len(background_data))
    )
    
    # Compute SHAP values
    print(f"Computing SHAP values for {instances_to_explain.shape[0]} instances...")
    shap_values = explainer.shap_values(
        instances_to_explain,
        nsamples=max_evals
    )
    
    # Handle output format
    if isinstance(shap_values, list):
        shap_values = shap_values[0]
    
    print(f"SHAP values computed. Shape: {shap_values.shape}")
    
    # Get model predictions
    predictions = model.predict(instances_to_explain, verbose=0)
    print(f"Predictions computed. Shape: {predictions.shape}")
    
    # Create summary plot (works better with 3D data)
    print("\nGenerating SHAP summary plot...")
    
    # For summary plot, we can use the 3D data directly
    # Reshape to 2D for visualization: (samples * time_steps, features)
    n_samples, time_steps, n_features = instances_to_explain.shape
    
    # Reshape data and SHAP values
    instances_2d = instances_to_explain.reshape(n_samples * time_steps, n_features)
    shap_values_2d = shap_values.reshape(n_samples * time_steps, n_features)
    
    # Create feature names
    feature_names = [f"Feature_{i}" for i in range(n_features)]
    
    # Create SHAP Explanation object
    explanation = shap.Explanation(
        values=shap_values_2d,
        base_values=np.mean(model.predict(background_data, verbose=0)),
        data=instances_2d,
        feature_names=feature_names
    )
    
    # Generate summary plot
    print("Generating SHAP summary plot...")
    shap.summary_plot(
        shap_values_2d,
        instances_2d,
        feature_names=feature_names,
        show=False
    )
    
    # Save summary plot
    plot_path = output_path.replace('.html', '_summary.png')
    output_dir = os.path.dirname(plot_path) if os.path.dirname(plot_path) else '.'
    os.makedirs(output_dir, exist_ok=True)
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Summary plot saved to {plot_path}")
    
    # Generate waterfall plot for first instance
    print("Generating waterfall plot for first instance...")
    waterfall_plot = shap.waterfall_plot(
        explanation[0],
        show=False
    )
    
    # Save waterfall plot
    waterfall_path = output_path.replace('.html', '_waterfall.png')
    plt.savefig(waterfall_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Waterfall plot saved to {waterfall_path}")
    
    return explanation


def get_feature_importance(model, background_data, instances, top_k=20):
    """
    Get global feature importance from SHAP values.
    
    Parameters:
    -----------
    model : keras.Model
        Trained Keras model
    background_data : np.ndarray
        Background dataset for SHAP
    instances : np.ndarray
        Instances to compute importance for
    top_k : int
        Number of top features to return
    
    Returns:
    --------
    dict
        Dictionary with feature names and importance scores
    """
    print("Computing global feature importance...")
    
    # Ensure model is built
    _ensure_model_built(model, background_data[:1])
    
    explainer = shap.GradientExplainer(
        model=model,
        data=background_data,
        batch_size=min(32, len(background_data))
    )
    
    shap_values = explainer.shap_values(instances, nsamples=100)
    
    if isinstance(shap_values, list):
        shap_values = shap_values[0]
    
    # Compute mean absolute SHAP values
    mean_abs_shap = np.mean(np.abs(shap_values), axis=0)  # Average over samples
    
    # Reshape to (time_steps, features)
    time_steps, n_features = mean_abs_shap.shape
    
    # Get top features across all time steps
    feature_importance = {}
    for t in range(time_steps):
        for f in range(n_features):
            feature_name = f"t{t}_f{f}"
            feature_importance[feature_name] = mean_abs_shap[t, f]
    
    # Sort by importance
    sorted_features = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)
    
    print(f"\nTop {top_k} Most Important Features:")
    print("-" * 60)
    for i, (feature, importance) in enumerate(sorted_features[:top_k], 1):
        print(f"{i:2d}. {feature}: {importance:.6f}")
    
    return dict(sorted_features[:top_k])


if __name__ == "__main__":
    # Example usage
    print("X-IDS XAI Engine - Example Usage")
    print("\nThis module provides SHAP-based explainability for the X-IDS model.")
    print("\nExample:")
    print("  from src.xai_engine import explain_prediction")
    print("  from src.model_builder import load_model")
    print("  from src.data_processor import process_pipeline")
    print("")
    print("  # Load model and data")
    print("  model = load_model('models/x_ids_best_model.h5')")
    print("  data = process_pipeline(nrows=50000, time_steps=10)")
    print("")
    print("  # Explain a prediction")
    print("  background = data['X_train'][:100]  # Use 100 samples as background")
    print("  instance = data['X_test'][0:1]  # Explain first test instance")
    print("  explanation = explain_prediction(model, background, instance)")


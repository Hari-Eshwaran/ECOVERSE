#!/usr/bin/env python3
"""
Audio Waste Classifier using CNN with Mel-Spectrograms
======================================================
A CNN model to classify waste sounds (plastic, metal, glass, wood, organic)
using Mel-spectrogram representations of audio signals.

Features:
- Custom CNN architecture optimized for spectrogram classification
- Data augmentation (SpecAugment-style: time/frequency masking)
- Transfer learning option with pre-trained models
- Comprehensive evaluation metrics
- Model checkpointing and early stopping
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model, regularizers
from tensorflow.keras.callbacks import (
    EarlyStopping, 
    ModelCheckpoint, 
    ReduceLROnPlateau,
    TensorBoard
)
from keras.saving import register_keras_serializable
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report, 
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score
)
import matplotlib.pyplot as plt
from datetime import datetime
import json

# Import our audio pipeline
from audio_pipeline import AudioPipeline, AudioConfig, AudioDataGenerator


class AudioClassifierConfig:
    """Configuration for the audio classifier."""
    
    def __init__(self):
        # Input shape (from audio pipeline)
        self.input_shape = (128, 128, 1)  # (mel_bands, time_frames, channels)
        
        # Classes (data2 dataset)
        self.classes = ['GLASS', 'HDPE', 'METAL', 'PET']
        self.num_classes = len(self.classes)
        
        # Training parameters
        self.batch_size = 32
        self.epochs = 10
        self.initial_learning_rate = 0.001
        self.min_learning_rate = 1e-6
        
        # Regularization
        self.dropout_rate = 0.5
        self.l2_reg = 0.001
        
        # Data augmentation
        self.use_augmentation = True
        self.freq_mask_param = 15  # Max frequency bands to mask
        self.time_mask_param = 20  # Max time frames to mask
        self.num_freq_masks = 2
        self.num_time_masks = 2
        
        # Paths
        self.model_dir = 'models/audio_classifier'
        self.log_dir = 'logs/audio_classifier'
        self.data_dir = 'Audio_data'  # Uses Audio_data dataset with GLASS, HDPE, METAL, PET folders
        
    def to_dict(self):
        return {k: v for k, v in self.__dict__.items() if not k.startswith('_')}


@register_keras_serializable(package='AudioClassifier')
class SpecAugment(layers.Layer):
    """
    SpecAugment data augmentation layer.
    Applies frequency and time masking to spectrograms.
    Reference: https://arxiv.org/abs/1904.08779
    """
    
    def __init__(self, freq_mask_param=15, time_mask_param=20, 
                 num_freq_masks=2, num_time_masks=2, **kwargs):
        super().__init__(**kwargs)
        self.freq_mask_param = freq_mask_param
        self.time_mask_param = time_mask_param
        self.num_freq_masks = num_freq_masks
        self.num_time_masks = num_time_masks
        
    def call(self, inputs, training=None):
        if not training:
            return inputs
            
        # Get input shape
        batch_size = tf.shape(inputs)[0]
        freq_bins = tf.shape(inputs)[1]
        time_steps = tf.shape(inputs)[2]
        
        augmented = inputs
        
        # Apply frequency masking
        for _ in range(self.num_freq_masks):
            f = tf.random.uniform([], 0, self.freq_mask_param, dtype=tf.int32)
            f0 = tf.random.uniform([], 0, freq_bins - f, dtype=tf.int32)
            
            # Create mask
            mask = tf.concat([
                tf.ones([batch_size, f0, time_steps, 1]),
                tf.zeros([batch_size, f, time_steps, 1]),
                tf.ones([batch_size, freq_bins - f0 - f, time_steps, 1])
            ], axis=1)
            
            augmented = augmented * mask
            
        # Apply time masking
        for _ in range(self.num_time_masks):
            t = tf.random.uniform([], 0, self.time_mask_param, dtype=tf.int32)
            t0 = tf.random.uniform([], 0, time_steps - t, dtype=tf.int32)
            
            # Create mask
            mask = tf.concat([
                tf.ones([batch_size, freq_bins, t0, 1]),
                tf.zeros([batch_size, freq_bins, t, 1]),
                tf.ones([batch_size, freq_bins, time_steps - t0 - t, 1])
            ], axis=2)
            
            augmented = augmented * mask
            
        return augmented
    
    def get_config(self):
        config = super().get_config()
        config.update({
            'freq_mask_param': self.freq_mask_param,
            'time_mask_param': self.time_mask_param,
            'num_freq_masks': self.num_freq_masks,
            'num_time_masks': self.num_time_masks
        })
        return config


def build_cnn_model(config: AudioClassifierConfig) -> Model:
    """
    Build a CNN model for audio classification.
    
    Architecture:
    - SpecAugment layer for data augmentation
    - 4 convolutional blocks with batch normalization
    - Global average pooling
    - Dense layers with dropout
    - Softmax output
    
    Args:
        config: AudioClassifierConfig object
        
    Returns:
        Compiled Keras model
    """
    inputs = layers.Input(shape=config.input_shape, name='spectrogram_input')
    
    # Data augmentation (only during training)
    if config.use_augmentation:
        x = SpecAugment(
            freq_mask_param=config.freq_mask_param,
            time_mask_param=config.time_mask_param,
            num_freq_masks=config.num_freq_masks,
            num_time_masks=config.num_time_masks,
            name='spec_augment'
        )(inputs)
    else:
        x = inputs
    
    # Convolutional Block 1
    x = layers.Conv2D(
        32, (3, 3), padding='same',
        kernel_regularizer=regularizers.l2(config.l2_reg),
        name='conv1_1'
    )(x)
    x = layers.BatchNormalization(name='bn1_1')(x)
    x = layers.ReLU(name='relu1_1')(x)
    x = layers.Conv2D(
        32, (3, 3), padding='same',
        kernel_regularizer=regularizers.l2(config.l2_reg),
        name='conv1_2'
    )(x)
    x = layers.BatchNormalization(name='bn1_2')(x)
    x = layers.ReLU(name='relu1_2')(x)
    x = layers.MaxPooling2D((2, 2), name='pool1')(x)
    x = layers.Dropout(0.25, name='dropout1')(x)
    
    # Convolutional Block 2
    x = layers.Conv2D(
        64, (3, 3), padding='same',
        kernel_regularizer=regularizers.l2(config.l2_reg),
        name='conv2_1'
    )(x)
    x = layers.BatchNormalization(name='bn2_1')(x)
    x = layers.ReLU(name='relu2_1')(x)
    x = layers.Conv2D(
        64, (3, 3), padding='same',
        kernel_regularizer=regularizers.l2(config.l2_reg),
        name='conv2_2'
    )(x)
    x = layers.BatchNormalization(name='bn2_2')(x)
    x = layers.ReLU(name='relu2_2')(x)
    x = layers.MaxPooling2D((2, 2), name='pool2')(x)
    x = layers.Dropout(0.25, name='dropout2')(x)
    
    # Convolutional Block 3
    x = layers.Conv2D(
        128, (3, 3), padding='same',
        kernel_regularizer=regularizers.l2(config.l2_reg),
        name='conv3_1'
    )(x)
    x = layers.BatchNormalization(name='bn3_1')(x)
    x = layers.ReLU(name='relu3_1')(x)
    x = layers.Conv2D(
        128, (3, 3), padding='same',
        kernel_regularizer=regularizers.l2(config.l2_reg),
        name='conv3_2'
    )(x)
    x = layers.BatchNormalization(name='bn3_2')(x)
    x = layers.ReLU(name='relu3_2')(x)
    x = layers.MaxPooling2D((2, 2), name='pool3')(x)
    x = layers.Dropout(0.25, name='dropout3')(x)
    
    # Convolutional Block 4
    x = layers.Conv2D(
        256, (3, 3), padding='same',
        kernel_regularizer=regularizers.l2(config.l2_reg),
        name='conv4_1'
    )(x)
    x = layers.BatchNormalization(name='bn4_1')(x)
    x = layers.ReLU(name='relu4_1')(x)
    x = layers.Conv2D(
        256, (3, 3), padding='same',
        kernel_regularizer=regularizers.l2(config.l2_reg),
        name='conv4_2'
    )(x)
    x = layers.BatchNormalization(name='bn4_2')(x)
    x = layers.ReLU(name='relu4_2')(x)
    x = layers.MaxPooling2D((2, 2), name='pool4')(x)
    x = layers.Dropout(0.25, name='dropout4')(x)
    
    # Global Average Pooling
    x = layers.GlobalAveragePooling2D(name='global_avg_pool')(x)
    
    # Dense layers
    x = layers.Dense(
        256,
        kernel_regularizer=regularizers.l2(config.l2_reg),
        name='dense1'
    )(x)
    x = layers.BatchNormalization(name='bn_dense1')(x)
    x = layers.ReLU(name='relu_dense1')(x)
    x = layers.Dropout(config.dropout_rate, name='dropout_dense1')(x)
    
    x = layers.Dense(
        128,
        kernel_regularizer=regularizers.l2(config.l2_reg),
        name='dense2'
    )(x)
    x = layers.BatchNormalization(name='bn_dense2')(x)
    x = layers.ReLU(name='relu_dense2')(x)
    x = layers.Dropout(config.dropout_rate, name='dropout_dense2')(x)
    
    # Output layer
    outputs = layers.Dense(
        config.num_classes,
        activation='softmax',
        name='predictions'
    )(x)
    
    model = Model(inputs=inputs, outputs=outputs, name='AudioWasteClassifier')
    
    return model


def build_lightweight_model(config: AudioClassifierConfig) -> Model:
    """
    Build a lightweight CNN model for faster training/inference.
    Good for edge deployment on IoT devices.
    
    Args:
        config: AudioClassifierConfig object
        
    Returns:
        Compiled Keras model
    """
    inputs = layers.Input(shape=config.input_shape, name='spectrogram_input')
    
    # Data augmentation
    if config.use_augmentation:
        x = SpecAugment(
            freq_mask_param=config.freq_mask_param,
            time_mask_param=config.time_mask_param,
            num_freq_masks=config.num_freq_masks,
            num_time_masks=config.num_time_masks,
            name='spec_augment'
        )(inputs)
    else:
        x = inputs
    
    # Depthwise separable convolutions (efficient)
    # Block 1
    x = layers.SeparableConv2D(32, (3, 3), padding='same', name='sep_conv1')(x)
    x = layers.BatchNormalization(name='bn1')(x)
    x = layers.ReLU(name='relu1')(x)
    x = layers.MaxPooling2D((2, 2), name='pool1')(x)
    
    # Block 2
    x = layers.SeparableConv2D(64, (3, 3), padding='same', name='sep_conv2')(x)
    x = layers.BatchNormalization(name='bn2')(x)
    x = layers.ReLU(name='relu2')(x)
    x = layers.MaxPooling2D((2, 2), name='pool2')(x)
    
    # Block 3
    x = layers.SeparableConv2D(128, (3, 3), padding='same', name='sep_conv3')(x)
    x = layers.BatchNormalization(name='bn3')(x)
    x = layers.ReLU(name='relu3')(x)
    x = layers.MaxPooling2D((2, 2), name='pool3')(x)
    
    # Block 4
    x = layers.SeparableConv2D(256, (3, 3), padding='same', name='sep_conv4')(x)
    x = layers.BatchNormalization(name='bn4')(x)
    x = layers.ReLU(name='relu4')(x)
    x = layers.GlobalAveragePooling2D(name='global_avg_pool')(x)
    
    # Dense
    x = layers.Dense(128, name='dense1')(x)
    x = layers.BatchNormalization(name='bn_dense')(x)
    x = layers.ReLU(name='relu_dense')(x)
    x = layers.Dropout(config.dropout_rate, name='dropout')(x)
    
    outputs = layers.Dense(config.num_classes, activation='softmax', name='predictions')(x)
    
    model = Model(inputs=inputs, outputs=outputs, name='LightweightAudioClassifier')
    
    return model


def compile_model(model: Model, config: AudioClassifierConfig) -> Model:
    """
    Compile the model with optimizer, loss, and metrics.
    
    Args:
        model: Keras model to compile
        config: AudioClassifierConfig object
        
    Returns:
        Compiled model
    """
    optimizer = keras.optimizers.Adam(learning_rate=config.initial_learning_rate)
    
    model.compile(
        optimizer=optimizer,
        loss='categorical_crossentropy',
        metrics=[
            'accuracy',
            keras.metrics.Precision(name='precision'),
            keras.metrics.Recall(name='recall'),
            keras.metrics.AUC(name='auc', multi_label=False),
            keras.metrics.TopKCategoricalAccuracy(k=2, name='top_2_accuracy')
        ]
    )
    
    return model


def get_callbacks(config: AudioClassifierConfig):
    """
    Get training callbacks.
    
    Args:
        config: AudioClassifierConfig object
        
    Returns:
        List of callbacks
    """
    os.makedirs(config.model_dir, exist_ok=True)
    os.makedirs(config.log_dir, exist_ok=True)
    
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    
    callbacks = [
        # Early stopping
        EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True,
            verbose=1
        ),
        
        # Model checkpoint
        ModelCheckpoint(
            filepath=os.path.join(config.model_dir, f'best_model_{timestamp}.keras'),
            monitor='val_accuracy',
            save_best_only=True,
            verbose=1
        ),
        
        # Learning rate reduction
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=config.min_learning_rate,
            verbose=1
        ),
        
        # TensorBoard logging
        TensorBoard(
            log_dir=os.path.join(config.log_dir, timestamp),
            histogram_freq=1,
            write_graph=True
        )
    ]
    
    return callbacks


def load_data(config: AudioClassifierConfig):
    """
    Load and preprocess audio data using the audio pipeline.
    
    Args:
        config: AudioClassifierConfig object
        
    Returns:
        X_train, X_val, X_test, y_train, y_val, y_test, class_names
    """
    print("\n" + "="*60)
    print("LOADING AUDIO DATA")
    print("="*60)
    
    # Initialize audio pipeline
    audio_config = AudioConfig()
    pipeline = AudioPipeline(audio_config)
    
    # Process all audio files with labels
    X, y, file_paths = pipeline.process_with_labels(
        config.data_dir,
        class_names=config.classes
    )
    
    # Use config.classes as the actual class names
    class_names = config.classes
    
    print(f"\nLoaded {len(X)} samples")
    print(f"Classes: {class_names}")
    print(f"Shape: {X.shape}")
    
    # Labels are already one-hot encoded from process_with_labels
    y_categorical = y
    
    # Get integer labels for stratified split
    y_int = np.argmax(y, axis=1)
    
    # Split data: 70% train, 15% validation, 15% test
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y_categorical, test_size=0.3, random_state=42, stratify=y_int
    )
    
    y_temp_int = np.argmax(y_temp, axis=1)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp_int
    )
    
    print(f"\nData split:")
    print(f"  Training: {len(X_train)} samples")
    print(f"  Validation: {len(X_val)} samples")
    print(f"  Test: {len(X_test)} samples")
    
    return X_train, X_val, X_test, y_train, y_val, y_test, class_names


def train_model(model: Model, X_train, y_train, X_val, y_val, config: AudioClassifierConfig):
    """
    Train the model.
    
    Args:
        model: Compiled Keras model
        X_train, y_train: Training data
        X_val, y_val: Validation data
        config: AudioClassifierConfig object
        
    Returns:
        Training history
    """
    print("\n" + "="*60)
    print("TRAINING MODEL")
    print("="*60)
    
    callbacks = get_callbacks(config)
    
    history = model.fit(
        X_train, y_train,
        batch_size=config.batch_size,
        epochs=config.epochs,
        validation_data=(X_val, y_val),
        callbacks=callbacks,
        verbose=1
    )
    
    return history


def evaluate_model(model: Model, X_test, y_test, config: AudioClassifierConfig):
    """
    Comprehensive model evaluation with multiple metrics.
    
    Args:
        model: Trained Keras model
        X_test, y_test: Test data
        config: AudioClassifierConfig object
        
    Returns:
        Dictionary of evaluation metrics
    """
    print("\n" + "="*60)
    print("EVALUATING MODEL")
    print("="*60)
    
    # Basic evaluation
    results = model.evaluate(X_test, y_test, verbose=0)
    metrics_names = model.metrics_names
    
    print("\nTest Results:")
    for name, value in zip(metrics_names, results):
        print(f"  {name}: {value:.4f}")
    
    # Predictions
    y_pred_prob = model.predict(X_test, verbose=0)
    y_pred = np.argmax(y_pred_prob, axis=1)
    y_true = np.argmax(y_test, axis=1)
    
    # Classification report
    print("\nClassification Report:")
    print("-" * 60)
    report = classification_report(
        y_true, y_pred,
        target_names=config.classes,
        digits=4
    )
    print(report)
    
    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    print("\nConfusion Matrix:")
    print("-" * 60)
    print(f"{'':>10}", end='')
    for cls in config.classes:
        print(f"{cls[:8]:>10}", end='')
    print()
    for i, row in enumerate(cm):
        print(f"{config.classes[i][:10]:>10}", end='')
        for val in row:
            print(f"{val:>10}", end='')
        print()
    
    # Per-class metrics
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, average=None
    )
    
    print("\nPer-Class Metrics:")
    print("-" * 60)
    print(f"{'Class':<12} {'Precision':>10} {'Recall':>10} {'F1-Score':>10} {'Support':>10}")
    for i, cls in enumerate(config.classes):
        print(f"{cls:<12} {precision[i]:>10.4f} {recall[i]:>10.4f} {f1[i]:>10.4f} {support[i]:>10}")
    
    # ROC-AUC (one-vs-rest)
    try:
        roc_auc = roc_auc_score(y_test, y_pred_prob, multi_class='ovr', average='weighted')
        print(f"\nWeighted ROC-AUC: {roc_auc:.4f}")
    except Exception as e:
        print(f"\nROC-AUC computation skipped: {e}")
        roc_auc = None
    
    # Compile evaluation results
    evaluation = {
        'test_loss': results[0],
        'test_accuracy': results[1],
        'test_precision': results[2] if len(results) > 2 else None,
        'test_recall': results[3] if len(results) > 3 else None,
        'test_auc': results[4] if len(results) > 4 else None,
        'roc_auc_weighted': roc_auc,
        'confusion_matrix': cm.tolist(),
        'classification_report': classification_report(
            y_true, y_pred, target_names=config.classes, output_dict=True
        )
    }
    
    return evaluation


def plot_training_history(history, save_path='data/training_history.png'):
    """
    Plot training history.
    
    Args:
        history: Training history object
        save_path: Path to save the plot
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Accuracy
    axes[0, 0].plot(history.history['accuracy'], label='Train', linewidth=2)
    axes[0, 0].plot(history.history['val_accuracy'], label='Validation', linewidth=2)
    axes[0, 0].set_title('Model Accuracy', fontsize=12, fontweight='bold')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Accuracy')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Loss
    axes[0, 1].plot(history.history['loss'], label='Train', linewidth=2)
    axes[0, 1].plot(history.history['val_loss'], label='Validation', linewidth=2)
    axes[0, 1].set_title('Model Loss', fontsize=12, fontweight='bold')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Loss')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # Precision
    if 'precision' in history.history:
        axes[1, 0].plot(history.history['precision'], label='Train', linewidth=2)
        axes[1, 0].plot(history.history['val_precision'], label='Validation', linewidth=2)
        axes[1, 0].set_title('Model Precision', fontsize=12, fontweight='bold')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Precision')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
    
    # Recall
    if 'recall' in history.history:
        axes[1, 1].plot(history.history['recall'], label='Train', linewidth=2)
        axes[1, 1].plot(history.history['val_recall'], label='Validation', linewidth=2)
        axes[1, 1].set_title('Model Recall', fontsize=12, fontweight='bold')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('Recall')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\nTraining history plot saved to: {save_path}")
    plt.close()


def plot_confusion_matrix(cm, class_names, save_path='data/confusion_matrix.png'):
    """
    Plot confusion matrix as heatmap.
    
    Args:
        cm: Confusion matrix array
        class_names: List of class names
        save_path: Path to save the plot
    """
    fig, ax = plt.subplots(figsize=(10, 8))
    
    im = ax.imshow(cm, interpolation='nearest', cmap='Blues')
    ax.figure.colorbar(im, ax=ax)
    
    ax.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        title='Confusion Matrix - Audio Waste Classification',
        ylabel='True Label',
        xlabel='Predicted Label'
    )
    
    plt.setp(ax.get_xticklabels(), rotation=45, ha='right', rotation_mode='anchor')
    
    # Add text annotations
    thresh = cm.max() / 2.
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            ax.text(j, i, format(cm[i, j], 'd'),
                   ha='center', va='center',
                   color='white' if cm[i, j] > thresh else 'black',
                   fontsize=12)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Confusion matrix plot saved to: {save_path}")
    plt.close()


def save_model_and_config(model, config, evaluation, save_dir='models/audio_classifier'):
    """
    Save the trained model and configuration.
    
    Args:
        model: Trained Keras model
        config: AudioClassifierConfig object
        evaluation: Evaluation results dictionary
        save_dir: Directory to save files
    """
    os.makedirs(save_dir, exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    
    # Save model
    model_path = os.path.join(save_dir, f'audio_classifier_{timestamp}.keras')
    model.save(model_path)
    print(f"\nModel saved to: {model_path}")
    
    # Save config
    config_path = os.path.join(save_dir, f'config_{timestamp}.json')
    with open(config_path, 'w') as f:
        json.dump(config.to_dict(), f, indent=2)
    print(f"Config saved to: {config_path}")
    
    # Save evaluation results
    eval_path = os.path.join(save_dir, f'evaluation_{timestamp}.json')
    
    # Convert numpy arrays to lists for JSON serialization
    eval_json = {}
    for k, v in evaluation.items():
        if isinstance(v, np.ndarray):
            eval_json[k] = v.tolist()
        elif isinstance(v, (np.float32, np.float64)):
            eval_json[k] = float(v)
        else:
            eval_json[k] = v
            
    with open(eval_path, 'w') as f:
        json.dump(eval_json, f, indent=2)
    print(f"Evaluation saved to: {eval_path}")
    
    return model_path


def predict_audio(model, audio_path, config: AudioClassifierConfig):
    """
    Predict waste type from a single audio file.
    
    Args:
        model: Trained Keras model
        audio_path: Path to audio file
        config: AudioClassifierConfig object
        
    Returns:
        Predicted class and probabilities
    """
    from audio_pipeline import AudioPipeline, AudioConfig
    
    audio_config = AudioConfig()
    pipeline = AudioPipeline(audio_config)
    
    # Process single audio file
    spectrogram = pipeline.process_file(audio_path)
    spectrogram = spectrogram.reshape(1, *spectrogram.shape)
    
    # Predict
    probabilities = model.predict(spectrogram, verbose=0)[0]
    predicted_class = config.classes[np.argmax(probabilities)]
    confidence = np.max(probabilities)
    
    print(f"\nPrediction for: {audio_path}")
    print(f"  Predicted: {predicted_class} ({confidence*100:.1f}%)")
    print(f"  Probabilities:")
    for cls, prob in zip(config.classes, probabilities):
        bar = '█' * int(prob * 20)
        print(f"    {cls:<10}: {prob:.4f} {bar}")
    
    return predicted_class, probabilities


def main():
    """Main training pipeline."""
    print("="*60)
    print("AUDIO WASTE CLASSIFIER - CNN with Mel-Spectrograms")
    print("="*60)
    
    # Print TensorFlow info
    print(f"\nTensorFlow version: {tf.__version__}")
    print(f"GPU Available: {tf.config.list_physical_devices('GPU')}")
    
    # Initialize configuration
    config = AudioClassifierConfig()
    config.epochs = 10  # Using fewer epochs for faster training
    
    print("\nConfiguration:")
    for key, value in config.to_dict().items():
        print(f"  {key}: {value}")
    
    # Check if data exists, create sample data if not
    if not os.path.exists(config.data_dir):
        print(f"\nNo audio data found at {config.data_dir}")
        print("Creating sample audio data...")
        from audio_pipeline import create_sample_audio_files
        create_sample_audio_files(output_dir=config.data_dir)
    
    # Load data
    X_train, X_val, X_test, y_train, y_val, y_test, class_names = load_data(config)
    
    # Build model
    print("\n" + "="*60)
    print("BUILDING CNN MODEL")
    print("="*60)
    
    model = build_cnn_model(config)
    model = compile_model(model, config)
    
    # Print model summary
    print("\nModel Summary:")
    model.summary()
    
    # Count parameters
    total_params = model.count_params()
    trainable_params = sum([tf.reduce_prod(w.shape).numpy() for w in model.trainable_weights])
    print(f"\nTotal parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # Train model
    history = train_model(model, X_train, y_train, X_val, y_val, config)
    
    # Plot training history
    plot_training_history(history)
    
    # Evaluate model
    evaluation = evaluate_model(model, X_test, y_test, config)
    
    # Plot confusion matrix
    cm = np.array(evaluation['confusion_matrix'])
    plot_confusion_matrix(cm, config.classes)
    
    # Save model and results
    model_path = save_model_and_config(model, config, evaluation)
    
    # Demo prediction
    print("\n" + "="*60)
    print("DEMO PREDICTION")
    print("="*60)
    
    # Find a sample file to predict
    sample_files = []
    for cls in config.classes:
        cls_dir = os.path.join(config.data_dir, cls)
        if os.path.exists(cls_dir):
            files = [f for f in os.listdir(cls_dir) if f.endswith('.wav')]
            if files:
                sample_files.append(os.path.join(cls_dir, files[0]))
    
    if sample_files:
        predict_audio(model, sample_files[0], config)
    
    print("\n" + "="*60)
    print("TRAINING COMPLETE")
    print("="*60)
    print(f"\nFinal Test Accuracy: {evaluation['test_accuracy']:.4f}")
    print(f"Model saved to: {model_path}")
    
    return model, config, evaluation


if __name__ == '__main__':
    model, config, evaluation = main()

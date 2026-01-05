#!/usr/bin/env python3
"""
Multimodal Fusion Model for Waste Classification
=================================================
Combines image embeddings (from MobileNetV2) and audio embeddings 
(from CNN with Mel-spectrograms) using late fusion strategy.

Architecture:
- Image Branch: MobileNetV2 -> Global Average Pooling -> Dense -> Embedding
- Audio Branch: CNN -> Global Average Pooling -> Dense -> Embedding
- Fusion: Concatenate embeddings -> FC layers -> Classification

Features:
- Late fusion of visual and acoustic features
- Attention-based fusion option
- Flexible embedding dimensions
- Support for missing modalities
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model, regularizers
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ModelCheckpoint,
    ReduceLROnPlateau
)
from keras.saving import register_keras_serializable
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
from datetime import datetime
import json


class MultimodalConfig:
    """Configuration for multimodal fusion model."""
    
    def __init__(self):
        # Input shapes
        self.image_shape = (224, 224, 3)
        self.audio_shape = (128, 128, 1)  # Mel-spectrogram
        
        # Embedding dimensions
        self.image_embedding_dim = 256
        self.audio_embedding_dim = 256
        self.fused_embedding_dim = 256
        
        # Classes (data2 dataset)
        self.classes = ['GLASS', 'HDPE', 'METAL', 'PET']
        self.num_classes = len(self.classes)
        
        # Training parameters
        self.batch_size = 16
        self.epochs = 50
        self.learning_rate = 0.001
        
        # Regularization
        self.dropout_rate = 0.5
        self.l2_reg = 0.001
        
        # Fusion strategy: 'concatenate', 'attention', 'gated'
        self.fusion_strategy = 'concatenate'
        
        # Paths
        self.model_dir = 'models/multimodal'
        self.data_dir = 'data'
        
    def to_dict(self):
        return {k: v for k, v in self.__dict__.items() if not k.startswith('_')}


def build_image_encoder(config: MultimodalConfig, trainable: bool = False) -> Model:
    """
    Build image encoder using MobileNetV2.
    
    Args:
        config: MultimodalConfig object
        trainable: Whether to allow fine-tuning of base model
        
    Returns:
        Keras Model that outputs image embeddings
    """
    # Load pre-trained MobileNetV2
    base_model = MobileNetV2(
        weights='imagenet',
        include_top=False,
        input_shape=config.image_shape
    )
    base_model.trainable = trainable
    
    # Build encoder
    inputs = layers.Input(shape=config.image_shape, name='image_input')
    
    # MobileNetV2 preprocessing
    x = keras.applications.mobilenet_v2.preprocess_input(inputs)
    
    # Base model features
    x = base_model(x)
    
    # Global pooling
    x = layers.GlobalAveragePooling2D(name='image_gap')(x)
    
    # Projection to embedding space
    x = layers.Dense(
        512,
        kernel_regularizer=regularizers.l2(config.l2_reg),
        name='image_fc1'
    )(x)
    x = layers.BatchNormalization(name='image_bn1')(x)
    x = layers.ReLU(name='image_relu1')(x)
    x = layers.Dropout(config.dropout_rate, name='image_dropout1')(x)
    
    # Final embedding
    embeddings = layers.Dense(
        config.image_embedding_dim,
        kernel_regularizer=regularizers.l2(config.l2_reg),
        name='image_embedding'
    )(x)
    embeddings = layers.BatchNormalization(name='image_bn2')(embeddings)
    
    model = Model(inputs=inputs, outputs=embeddings, name='ImageEncoder')
    return model


def build_audio_encoder(config: MultimodalConfig) -> Model:
    """
    Build audio encoder using CNN on Mel-spectrograms.
    
    Args:
        config: MultimodalConfig object
        
    Returns:
        Keras Model that outputs audio embeddings
    """
    inputs = layers.Input(shape=config.audio_shape, name='audio_input')
    
    # Convolutional blocks
    x = inputs
    
    # Block 1
    x = layers.Conv2D(32, (3, 3), padding='same', name='audio_conv1')(x)
    x = layers.BatchNormalization(name='audio_bn1')(x)
    x = layers.ReLU(name='audio_relu1')(x)
    x = layers.MaxPooling2D((2, 2), name='audio_pool1')(x)
    
    # Block 2
    x = layers.Conv2D(64, (3, 3), padding='same', name='audio_conv2')(x)
    x = layers.BatchNormalization(name='audio_bn2')(x)
    x = layers.ReLU(name='audio_relu2')(x)
    x = layers.MaxPooling2D((2, 2), name='audio_pool2')(x)
    
    # Block 3
    x = layers.Conv2D(128, (3, 3), padding='same', name='audio_conv3')(x)
    x = layers.BatchNormalization(name='audio_bn3')(x)
    x = layers.ReLU(name='audio_relu3')(x)
    x = layers.MaxPooling2D((2, 2), name='audio_pool3')(x)
    
    # Block 4
    x = layers.Conv2D(256, (3, 3), padding='same', name='audio_conv4')(x)
    x = layers.BatchNormalization(name='audio_bn4')(x)
    x = layers.ReLU(name='audio_relu4')(x)
    x = layers.GlobalAveragePooling2D(name='audio_gap')(x)
    
    # Projection to embedding space
    x = layers.Dense(
        256,
        kernel_regularizer=regularizers.l2(config.l2_reg),
        name='audio_fc1'
    )(x)
    x = layers.BatchNormalization(name='audio_bn5')(x)
    x = layers.ReLU(name='audio_relu5')(x)
    x = layers.Dropout(config.dropout_rate, name='audio_dropout1')(x)
    
    # Final embedding
    embeddings = layers.Dense(
        config.audio_embedding_dim,
        kernel_regularizer=regularizers.l2(config.l2_reg),
        name='audio_embedding'
    )(x)
    embeddings = layers.BatchNormalization(name='audio_bn6')(embeddings)
    
    model = Model(inputs=inputs, outputs=embeddings, name='AudioEncoder')
    return model


@register_keras_serializable(package='MultimodalFusion')
class AttentionFusion(layers.Layer):
    """
    Attention-based fusion layer for combining modality embeddings.
    Learns to weight the importance of each modality.
    """
    
    def __init__(self, units: int = 128, **kwargs):
        super().__init__(**kwargs)
        self.units = units
        
    def build(self, input_shape):
        # Attention weights for each modality
        self.W_image = self.add_weight(
            name='W_image',
            shape=(input_shape[0][-1], self.units),
            initializer='glorot_uniform',
            trainable=True
        )
        self.W_audio = self.add_weight(
            name='W_audio',
            shape=(input_shape[1][-1], self.units),
            initializer='glorot_uniform',
            trainable=True
        )
        self.v = self.add_weight(
            name='attention_v',
            shape=(self.units, 1),
            initializer='glorot_uniform',
            trainable=True
        )
        super().build(input_shape)
        
    def call(self, inputs):
        image_emb, audio_emb = inputs
        
        # Compute attention scores
        image_score = tf.nn.tanh(tf.matmul(image_emb, self.W_image))
        audio_score = tf.nn.tanh(tf.matmul(audio_emb, self.W_audio))
        
        image_attention = tf.matmul(image_score, self.v)
        audio_attention = tf.matmul(audio_score, self.v)
        
        # Stack and softmax
        attention_scores = tf.concat([image_attention, audio_attention], axis=-1)
        attention_weights = tf.nn.softmax(attention_scores, axis=-1)
        
        # Weighted combination
        image_weight = attention_weights[:, 0:1]
        audio_weight = attention_weights[:, 1:2]
        
        fused = image_weight * image_emb + audio_weight * audio_emb
        
        return fused
    
    def get_config(self):
        config = super().get_config()
        config.update({'units': self.units})
        return config


@register_keras_serializable(package='MultimodalFusion')
class GatedFusion(layers.Layer):
    """
    Gated fusion layer that learns to selectively combine modalities.
    """
    
    def __init__(self, units: int = 256, **kwargs):
        super().__init__(**kwargs)
        self.units = units
        
    def build(self, input_shape):
        total_dim = input_shape[0][-1] + input_shape[1][-1]
        
        self.gate_dense = layers.Dense(self.units, activation='sigmoid', name='gate')
        self.transform_dense = layers.Dense(self.units, activation='tanh', name='transform')
        
        super().build(input_shape)
        
    def call(self, inputs):
        image_emb, audio_emb = inputs
        
        # Concatenate for gate computation
        combined = tf.concat([image_emb, audio_emb], axis=-1)
        
        # Compute gate and transform
        gate = self.gate_dense(combined)
        transform = self.transform_dense(combined)
        
        # Gated output
        fused = gate * transform
        
        return fused
    
    def get_config(self):
        config = super().get_config()
        config.update({'units': self.units})
        return config


def build_multimodal_fusion_model(config: MultimodalConfig) -> Model:
    """
    Build the complete multimodal fusion model.
    
    Args:
        config: MultimodalConfig object
        
    Returns:
        Complete multimodal Keras Model
    """
    # Build encoders
    image_encoder = build_image_encoder(config)
    audio_encoder = build_audio_encoder(config)
    
    # Inputs
    image_input = layers.Input(shape=config.image_shape, name='image_input')
    audio_input = layers.Input(shape=config.audio_shape, name='audio_input')
    
    # Get embeddings
    image_embedding = image_encoder(image_input)
    audio_embedding = audio_encoder(audio_input)
    
    # Fusion based on strategy
    if config.fusion_strategy == 'concatenate':
        # Simple concatenation
        fused = layers.Concatenate(name='fusion_concat')([image_embedding, audio_embedding])
        
    elif config.fusion_strategy == 'attention':
        # Attention-based fusion
        fused = AttentionFusion(units=128, name='attention_fusion')(
            [image_embedding, audio_embedding]
        )
        
    elif config.fusion_strategy == 'gated':
        # Gated fusion
        fused = GatedFusion(units=config.fused_embedding_dim, name='gated_fusion')(
            [image_embedding, audio_embedding]
        )
    else:
        raise ValueError(f"Unknown fusion strategy: {config.fusion_strategy}")
    
    # Classifier head
    x = layers.Dense(
        config.fused_embedding_dim,
        kernel_regularizer=regularizers.l2(config.l2_reg),
        name='classifier_fc1'
    )(fused)
    x = layers.BatchNormalization(name='classifier_bn1')(x)
    x = layers.ReLU(name='classifier_relu1')(x)
    x = layers.Dropout(config.dropout_rate, name='classifier_dropout1')(x)
    
    x = layers.Dense(
        128,
        kernel_regularizer=regularizers.l2(config.l2_reg),
        name='classifier_fc2'
    )(x)
    x = layers.BatchNormalization(name='classifier_bn2')(x)
    x = layers.ReLU(name='classifier_relu2')(x)
    x = layers.Dropout(config.dropout_rate, name='classifier_dropout2')(x)
    
    # Output
    outputs = layers.Dense(
        config.num_classes,
        activation='softmax',
        name='predictions'
    )(x)
    
    model = Model(
        inputs=[image_input, audio_input],
        outputs=outputs,
        name='MultimodalWasteClassifier'
    )
    
    return model


def build_embedding_extractor(config: MultimodalConfig) -> tuple:
    """
    Build separate embedding extractors for inference.
    
    Returns:
        Tuple of (image_encoder, audio_encoder)
    """
    image_encoder = build_image_encoder(config)
    audio_encoder = build_audio_encoder(config)
    
    return image_encoder, audio_encoder


def compile_model(model: Model, config: MultimodalConfig) -> Model:
    """Compile the model with optimizer and metrics."""
    optimizer = keras.optimizers.Adam(learning_rate=config.learning_rate)
    
    model.compile(
        optimizer=optimizer,
        loss='categorical_crossentropy',
        metrics=[
            'accuracy',
            keras.metrics.Precision(name='precision'),
            keras.metrics.Recall(name='recall'),
            keras.metrics.AUC(name='auc')
        ]
    )
    
    return model


def get_callbacks(config: MultimodalConfig):
    """Get training callbacks."""
    os.makedirs(config.model_dir, exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    
    callbacks = [
        EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True,
            verbose=1
        ),
        ModelCheckpoint(
            filepath=os.path.join(config.model_dir, f'best_multimodal_{timestamp}.keras'),
            monitor='val_accuracy',
            save_best_only=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-6,
            verbose=1
        )
    ]
    
    return callbacks


def generate_synthetic_multimodal_data(config: MultimodalConfig, num_samples: int = 200):
    """
    Generate synthetic multimodal data for testing.
    
    Args:
        config: MultimodalConfig object
        num_samples: Number of samples to generate
        
    Returns:
        Tuple of (images, spectrograms, labels)
    """
    print("\nGenerating synthetic multimodal data...")
    
    np.random.seed(42)
    
    # Generate random images and spectrograms
    images = np.random.rand(num_samples, *config.image_shape).astype(np.float32)
    spectrograms = np.random.rand(num_samples, *config.audio_shape).astype(np.float32)
    
    # Generate random labels
    labels = np.random.randint(0, config.num_classes, num_samples)
    labels_onehot = keras.utils.to_categorical(labels, config.num_classes)
    
    print(f"Generated {num_samples} samples")
    print(f"  Images shape: {images.shape}")
    print(f"  Spectrograms shape: {spectrograms.shape}")
    print(f"  Labels shape: {labels_onehot.shape}")
    
    return images, spectrograms, labels_onehot


def load_real_multimodal_data(config: MultimodalConfig):
    """
    Load real multimodal data from image and audio directories.
    
    Expected structure:
    data/
        waste_images/
            plastic/, metal/, glass/, wood/, organic/
        audio_samples/
            plastic/, metal/, glass/, wood/, organic/
    """
    from tensorflow.keras.preprocessing.image import load_img, img_to_array
    from audio_pipeline import AudioPipeline, AudioConfig
    
    print("\nLoading real multimodal data...")
    
    image_dir = os.path.join(config.data_dir, 'waste_images')
    audio_dir = os.path.join(config.data_dir, 'audio_samples')
    
    images = []
    spectrograms = []
    labels = []
    
    # Initialize audio pipeline
    audio_config = AudioConfig()
    audio_pipeline = AudioPipeline(audio_config)
    
    for class_idx, class_name in enumerate(config.classes):
        image_class_dir = os.path.join(image_dir, class_name)
        audio_class_dir = os.path.join(audio_dir, class_name)
        
        if not os.path.exists(image_class_dir) or not os.path.exists(audio_class_dir):
            print(f"  Skipping {class_name}: missing data directory")
            continue
        
        # Get matching files
        image_files = sorted([f for f in os.listdir(image_class_dir) 
                             if f.endswith(('.jpg', '.jpeg', '.png'))])
        audio_files = sorted([f for f in os.listdir(audio_class_dir) 
                             if f.endswith(('.wav', '.mp3'))])
        
        # Use minimum of both for pairing
        num_pairs = min(len(image_files), len(audio_files))
        
        print(f"  {class_name}: {num_pairs} pairs")
        
        for i in range(num_pairs):
            # Load image
            img_path = os.path.join(image_class_dir, image_files[i % len(image_files)])
            img = load_img(img_path, target_size=config.image_shape[:2])
            img_array = img_to_array(img) / 255.0
            images.append(img_array)
            
            # Load audio spectrogram
            audio_path = os.path.join(audio_class_dir, audio_files[i % len(audio_files)])
            spec = audio_pipeline.process_file(audio_path)
            spectrograms.append(spec)
            
            labels.append(class_idx)
    
    # Convert to arrays
    images = np.array(images, dtype=np.float32)
    spectrograms = np.array(spectrograms, dtype=np.float32)
    labels_onehot = keras.utils.to_categorical(labels, config.num_classes)
    
    print(f"\nLoaded {len(images)} multimodal samples")
    
    return images, spectrograms, labels_onehot


def train_multimodal_model(
    model: Model,
    train_data: tuple,
    val_data: tuple,
    config: MultimodalConfig
):
    """
    Train the multimodal model.
    
    Args:
        model: Compiled Keras model
        train_data: Tuple of ([images, spectrograms], labels)
        val_data: Tuple of ([images, spectrograms], labels)
        config: MultimodalConfig object
        
    Returns:
        Training history
    """
    print("\n" + "="*60)
    print("TRAINING MULTIMODAL MODEL")
    print("="*60)
    
    callbacks = get_callbacks(config)
    
    X_train_img, X_train_audio, y_train = train_data
    X_val_img, X_val_audio, y_val = val_data
    
    history = model.fit(
        [X_train_img, X_train_audio],
        y_train,
        batch_size=config.batch_size,
        epochs=config.epochs,
        validation_data=([X_val_img, X_val_audio], y_val),
        callbacks=callbacks,
        verbose=1
    )
    
    return history


def evaluate_multimodal_model(
    model: Model,
    test_data: tuple,
    config: MultimodalConfig
):
    """
    Evaluate the multimodal model.
    
    Args:
        model: Trained Keras model
        test_data: Tuple of ([images, spectrograms], labels)
        config: MultimodalConfig object
        
    Returns:
        Evaluation results dictionary
    """
    print("\n" + "="*60)
    print("EVALUATING MULTIMODAL MODEL")
    print("="*60)
    
    X_test_img, X_test_audio, y_test = test_data
    
    # Basic evaluation
    results = model.evaluate([X_test_img, X_test_audio], y_test, verbose=0)
    
    print("\nTest Results:")
    for name, value in zip(model.metrics_names, results):
        print(f"  {name}: {value:.4f}")
    
    # Predictions
    y_pred_prob = model.predict([X_test_img, X_test_audio], verbose=0)
    y_pred = np.argmax(y_pred_prob, axis=1)
    y_true = np.argmax(y_test, axis=1)
    
    # Classification report
    print("\nClassification Report:")
    print("-" * 60)
    print(classification_report(y_true, y_pred, target_names=config.classes, digits=4))
    
    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    
    evaluation = {
        'test_loss': results[0],
        'test_accuracy': results[1],
        'confusion_matrix': cm.tolist(),
        'classification_report': classification_report(
            y_true, y_pred, target_names=config.classes, output_dict=True
        )
    }
    
    return evaluation


def predict_multimodal(
    model: Model,
    image: np.ndarray,
    spectrogram: np.ndarray,
    config: MultimodalConfig
):
    """
    Make prediction using both modalities.
    
    Args:
        model: Trained model
        image: Image array (224, 224, 3)
        spectrogram: Spectrogram array (128, 128, 1)
        config: MultimodalConfig object
        
    Returns:
        Predicted class and probabilities
    """
    # Ensure correct shape
    if len(image.shape) == 3:
        image = np.expand_dims(image, 0)
    if len(spectrogram.shape) == 3:
        spectrogram = np.expand_dims(spectrogram, 0)
    
    # Predict
    probabilities = model.predict([image, spectrogram], verbose=0)[0]
    predicted_class = config.classes[np.argmax(probabilities)]
    confidence = np.max(probabilities)
    
    print(f"\nMultimodal Prediction:")
    print(f"  Predicted: {predicted_class} ({confidence*100:.1f}%)")
    print(f"  Probabilities:")
    for cls, prob in zip(config.classes, probabilities):
        bar = '█' * int(prob * 20)
        print(f"    {cls:<10}: {prob:.4f} {bar}")
    
    return predicted_class, probabilities


def plot_training_history(history, save_path='data/multimodal_training.png'):
    """Plot and save training history."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # Accuracy
    axes[0, 0].plot(history.history['accuracy'], label='Train', linewidth=2)
    axes[0, 0].plot(history.history['val_accuracy'], label='Val', linewidth=2)
    axes[0, 0].set_title('Multimodal Model Accuracy', fontweight='bold')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Accuracy')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Loss
    axes[0, 1].plot(history.history['loss'], label='Train', linewidth=2)
    axes[0, 1].plot(history.history['val_loss'], label='Val', linewidth=2)
    axes[0, 1].set_title('Multimodal Model Loss', fontweight='bold')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Loss')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # Precision
    if 'precision' in history.history:
        axes[1, 0].plot(history.history['precision'], label='Train', linewidth=2)
        axes[1, 0].plot(history.history['val_precision'], label='Val', linewidth=2)
        axes[1, 0].set_title('Precision', fontweight='bold')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
    
    # Recall
    if 'recall' in history.history:
        axes[1, 1].plot(history.history['recall'], label='Train', linewidth=2)
        axes[1, 1].plot(history.history['val_recall'], label='Val', linewidth=2)
        axes[1, 1].set_title('Recall', fontweight='bold')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\nTraining plot saved to: {save_path}")
    plt.close()


def save_model_and_results(model, config, evaluation, save_dir='models/multimodal'):
    """Save model and training results."""
    os.makedirs(save_dir, exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    
    # Save model
    model_path = os.path.join(save_dir, f'multimodal_fusion_{timestamp}.keras')
    model.save(model_path)
    print(f"\nModel saved to: {model_path}")
    
    # Save config
    config_path = os.path.join(save_dir, f'config_{timestamp}.json')
    with open(config_path, 'w') as f:
        json.dump(config.to_dict(), f, indent=2)
    
    # Save evaluation
    eval_path = os.path.join(save_dir, f'evaluation_{timestamp}.json')
    with open(eval_path, 'w') as f:
        json.dump(evaluation, f, indent=2, default=str)
    
    return model_path


def main():
    """Main training pipeline for multimodal fusion model."""
    print("="*60)
    print("MULTIMODAL FUSION MODEL - Image + Audio")
    print("="*60)
    
    print(f"\nTensorFlow version: {tf.__version__}")
    print(f"GPU Available: {tf.config.list_physical_devices('GPU')}")
    
    # Initialize configuration
    config = MultimodalConfig()
    config.epochs = 20  # Reduced for demo
    config.fusion_strategy = 'concatenate'  # Options: concatenate, attention, gated
    
    print("\nConfiguration:")
    for key, value in config.to_dict().items():
        print(f"  {key}: {value}")
    
    # Generate or load data
    try:
        images, spectrograms, labels = load_real_multimodal_data(config)
    except Exception as e:
        print(f"\nCould not load real data: {e}")
        print("Using synthetic data for demonstration...")
        images, spectrograms, labels = generate_synthetic_multimodal_data(config, num_samples=100)
    
    # Split data
    indices = np.arange(len(images))
    train_idx, temp_idx = train_test_split(indices, test_size=0.3, random_state=42)
    val_idx, test_idx = train_test_split(temp_idx, test_size=0.5, random_state=42)
    
    X_train_img, X_train_audio = images[train_idx], spectrograms[train_idx]
    X_val_img, X_val_audio = images[val_idx], spectrograms[val_idx]
    X_test_img, X_test_audio = images[test_idx], spectrograms[test_idx]
    y_train, y_val, y_test = labels[train_idx], labels[val_idx], labels[test_idx]
    
    print(f"\nData Split:")
    print(f"  Training: {len(train_idx)} samples")
    print(f"  Validation: {len(val_idx)} samples")
    print(f"  Test: {len(test_idx)} samples")
    
    # Build model
    print("\n" + "="*60)
    print("BUILDING MULTIMODAL FUSION MODEL")
    print("="*60)
    
    model = build_multimodal_fusion_model(config)
    model = compile_model(model, config)
    
    print("\nModel Summary:")
    model.summary()
    
    # Count parameters
    total_params = model.count_params()
    print(f"\nTotal parameters: {total_params:,}")
    
    # Train model
    train_data = (X_train_img, X_train_audio, y_train)
    val_data = (X_val_img, X_val_audio, y_val)
    
    history = train_multimodal_model(model, train_data, val_data, config)
    
    # Plot training history
    plot_training_history(history)
    
    # Evaluate model
    test_data = (X_test_img, X_test_audio, y_test)
    evaluation = evaluate_multimodal_model(model, test_data, config)
    
    # Save model
    model_path = save_model_and_results(model, config, evaluation)
    
    # Demo prediction
    print("\n" + "="*60)
    print("DEMO PREDICTION")
    print("="*60)
    
    predict_multimodal(model, X_test_img[0], X_test_audio[0], config)
    
    print("\n" + "="*60)
    print("TRAINING COMPLETE")
    print("="*60)
    print(f"\nFinal Test Accuracy: {evaluation['test_accuracy']:.4f}")
    print(f"Model saved to: {model_path}")
    
    return model, config, evaluation


if __name__ == '__main__':
    model, config, evaluation = main()

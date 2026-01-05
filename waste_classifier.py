#!/usr/bin/env python3
"""
Waste Classification Model using MobileNetV2

A CNN-based waste classification model using transfer learning with MobileNetV2.
Classifies waste images into: plastic, metal, glass, wood, organic
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime

import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.layers import (
    Dense, GlobalAveragePooling2D, Dropout, BatchNormalization
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import (
    EarlyStopping, ModelCheckpoint, ReduceLROnPlateau, TensorBoard
)
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# Suppress TensorFlow warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'


# =============================================================================
# Configuration
# =============================================================================

class Config:
    """Model and training configuration."""
    
    # Image settings
    IMG_HEIGHT = 224
    IMG_WIDTH = 224
    IMG_SIZE = (IMG_HEIGHT, IMG_WIDTH)
    INPUT_SHAPE = (IMG_HEIGHT, IMG_WIDTH, 3)
    
    # Classes
    CLASSES = ['GLASS', 'HDPE', 'METAL', 'PET']
    NUM_CLASSES = len(CLASSES)
    
    # Training settings
    BATCH_SIZE = 32
    EPOCHS = 10
    INITIAL_LEARNING_RATE = 0.001
    FINE_TUNE_LEARNING_RATE = 0.0001
    
    # Data split
    VALIDATION_SPLIT = 0.2
    
    # Paths
    DATA_DIR = 'data2'
    MODEL_DIR = 'models'
    LOG_DIR = 'logs'
    
    # Model checkpoints
    CHECKPOINT_PATH = os.path.join(MODEL_DIR, 'waste_classifier_best.keras')
    FINAL_MODEL_PATH = os.path.join(MODEL_DIR, 'waste_classifier_final.keras')


# =============================================================================
# Data Preparation
# =============================================================================

def create_data_generators(data_dir: str, config: Config):
    """
    Create training and validation data generators with augmentation.
    
    Expected directory structure:
    data_dir/
        plastic/
            img1.jpg
            img2.jpg
        metal/
            ...
        glass/
            ...
        wood/
            ...
        organic/
            ...
    """
    
    # Training data augmentation
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=30,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        vertical_flip=True,
        brightness_range=[0.8, 1.2],
        fill_mode='nearest',
        validation_split=config.VALIDATION_SPLIT
    )
    
    # Validation data - only rescaling, no augmentation
    val_datagen = ImageDataGenerator(
        rescale=1./255,
        validation_split=config.VALIDATION_SPLIT
    )
    
    # Training generator
    train_generator = train_datagen.flow_from_directory(
        data_dir,
        target_size=config.IMG_SIZE,
        batch_size=config.BATCH_SIZE,
        class_mode='categorical',
        classes=config.CLASSES,
        subset='training',
        shuffle=True
    )
    
    # Validation generator
    val_generator = val_datagen.flow_from_directory(
        data_dir,
        target_size=config.IMG_SIZE,
        batch_size=config.BATCH_SIZE,
        class_mode='categorical',
        classes=config.CLASSES,
        subset='validation',
        shuffle=False
    )
    
    return train_generator, val_generator


def create_synthetic_data(config: Config):
    """
    Create synthetic data for demonstration when real data is not available.
    Returns numpy arrays instead of generators.
    """
    print("\n" + "="*60)
    print("CREATING SYNTHETIC DATA FOR DEMONSTRATION")
    print("="*60)
    print("Note: Replace with real waste images for production use.")
    
    np.random.seed(42)
    
    # Number of samples per class
    samples_per_class = 100
    total_samples = samples_per_class * config.NUM_CLASSES
    
    # Generate synthetic images (random noise with class-specific patterns)
    X = np.zeros((total_samples, config.IMG_HEIGHT, config.IMG_WIDTH, 3))
    y = np.zeros((total_samples, config.NUM_CLASSES))
    
    # Color hints for each class (for visualization distinction)
    class_colors = {
        'plastic': [0.8, 0.8, 0.9],   # Blueish
        'metal': [0.7, 0.7, 0.7],      # Grayish
        'glass': [0.6, 0.9, 0.8],      # Greenish
        'wood': [0.6, 0.4, 0.2],       # Brownish
        'organic': [0.3, 0.6, 0.3],    # Green
    }
    
    idx = 0
    for class_idx, class_name in enumerate(config.CLASSES):
        color = class_colors[class_name]
        for _ in range(samples_per_class):
            # Create base noise image
            img = np.random.rand(config.IMG_HEIGHT, config.IMG_WIDTH, 3) * 0.3
            
            # Add class-specific color tint
            for c in range(3):
                img[:, :, c] += color[c] * 0.5
            
            # Add random shapes/textures
            num_shapes = np.random.randint(5, 15)
            for _ in range(num_shapes):
                x1, y1 = np.random.randint(0, config.IMG_WIDTH-20), np.random.randint(0, config.IMG_HEIGHT-20)
                x2, y2 = x1 + np.random.randint(10, 40), y1 + np.random.randint(10, 40)
                x2, y2 = min(x2, config.IMG_WIDTH), min(y2, config.IMG_HEIGHT)
                shape_color = np.array(color) + np.random.randn(3) * 0.1
                img[y1:y2, x1:x2] = np.clip(shape_color, 0, 1)
            
            # Normalize
            img = np.clip(img, 0, 1)
            
            X[idx] = img
            y[idx, class_idx] = 1
            idx += 1
    
    # Shuffle data
    indices = np.random.permutation(total_samples)
    X, y = X[indices], y[indices]
    
    # Split into train and validation
    split_idx = int(total_samples * (1 - config.VALIDATION_SPLIT))
    X_train, X_val = X[:split_idx], X[split_idx:]
    y_train, y_val = y[:split_idx], y[split_idx:]
    
    print(f"\nSynthetic data created:")
    print(f"  Training samples: {len(X_train)}")
    print(f"  Validation samples: {len(X_val)}")
    print(f"  Image shape: {X_train[0].shape}")
    print(f"  Classes: {config.CLASSES}")
    
    return (X_train, y_train), (X_val, y_val)


# =============================================================================
# Model Architecture
# =============================================================================

def build_model(config: Config, fine_tune_layers: int = 0) -> Model:
    """
    Build waste classification model using MobileNetV2 transfer learning.
    
    Args:
        config: Configuration object
        fine_tune_layers: Number of layers to unfreeze for fine-tuning (0 = freeze all)
    
    Returns:
        Compiled Keras model
    """
    print("\n" + "="*60)
    print("BUILDING MOBILENETV2 MODEL")
    print("="*60)
    
    # Load MobileNetV2 pre-trained on ImageNet (without top classification layer)
    base_model = MobileNetV2(
        weights='imagenet',
        include_top=False,
        input_shape=config.INPUT_SHAPE
    )
    
    print(f"Base model: MobileNetV2")
    print(f"Total layers in base model: {len(base_model.layers)}")
    
    # Freeze base model layers
    base_model.trainable = False
    
    # Build custom classification head
    x = base_model.output
    x = GlobalAveragePooling2D(name='global_avg_pool')(x)
    x = BatchNormalization(name='bn_1')(x)
    x = Dense(256, activation='relu', name='dense_1')(x)
    x = Dropout(0.5, name='dropout_1')(x)
    x = BatchNormalization(name='bn_2')(x)
    x = Dense(128, activation='relu', name='dense_2')(x)
    x = Dropout(0.3, name='dropout_2')(x)
    
    # Output layer
    predictions = Dense(
        config.NUM_CLASSES,
        activation='softmax',
        name='predictions'
    )(x)
    
    # Create the model
    model = Model(inputs=base_model.input, outputs=predictions, name='WasteClassifier')
    
    # Optionally unfreeze some layers for fine-tuning
    if fine_tune_layers > 0:
        base_model.trainable = True
        # Freeze all layers except the last `fine_tune_layers`
        for layer in base_model.layers[:-fine_tune_layers]:
            layer.trainable = False
        print(f"Fine-tuning last {fine_tune_layers} layers of base model")
    
    # Print model summary
    trainable_count = sum([tf.keras.backend.count_params(w) for w in model.trainable_weights])
    non_trainable_count = sum([tf.keras.backend.count_params(w) for w in model.non_trainable_weights])
    
    print(f"\nModel Summary:")
    print(f"  Total parameters: {trainable_count + non_trainable_count:,}")
    print(f"  Trainable parameters: {trainable_count:,}")
    print(f"  Non-trainable parameters: {non_trainable_count:,}")
    
    return model


def compile_model(model: Model, learning_rate: float) -> Model:
    """Compile model with optimizer and loss function."""
    
    optimizer = Adam(learning_rate=learning_rate)
    
    model.compile(
        optimizer=optimizer,
        loss='categorical_crossentropy',
        metrics=['accuracy', 'top_k_categorical_accuracy']
    )
    
    print(f"\nModel compiled with:")
    print(f"  Optimizer: Adam (lr={learning_rate})")
    print(f"  Loss: Categorical Crossentropy")
    print(f"  Metrics: Accuracy, Top-K Accuracy")
    
    return model


# =============================================================================
# Training
# =============================================================================

def get_callbacks(config: Config) -> list:
    """Create training callbacks."""
    
    # Create directories
    os.makedirs(config.MODEL_DIR, exist_ok=True)
    os.makedirs(config.LOG_DIR, exist_ok=True)
    
    callbacks = [
        # Save best model
        ModelCheckpoint(
            config.CHECKPOINT_PATH,
            monitor='val_accuracy',
            save_best_only=True,
            mode='max',
            verbose=1
        ),
        
        # Early stopping
        EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True,
            verbose=1
        ),
        
        # Reduce learning rate on plateau
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.2,
            patience=5,
            min_lr=1e-7,
            verbose=1
        ),
        
        # TensorBoard logging
        TensorBoard(
            log_dir=os.path.join(config.LOG_DIR, datetime.now().strftime("%Y%m%d-%H%M%S")),
            histogram_freq=1
        )
    ]
    
    return callbacks


def train_model(model: Model, train_data, val_data, config: Config, use_generator: bool = True):
    """
    Train the model.
    
    Args:
        model: Compiled Keras model
        train_data: Training data (generator or tuple of arrays)
        val_data: Validation data (generator or tuple of arrays)
        config: Configuration object
        use_generator: Whether data is from generators or numpy arrays
    """
    print("\n" + "="*60)
    print("TRAINING MODEL")
    print("="*60)
    
    callbacks = get_callbacks(config)
    
    if use_generator:
        history = model.fit(
            train_data,
            validation_data=val_data,
            epochs=config.EPOCHS,
            callbacks=callbacks,
            verbose=1
        )
    else:
        X_train, y_train = train_data
        X_val, y_val = val_data
        
        # Data augmentation for numpy arrays
        datagen = ImageDataGenerator(
            rotation_range=30,
            width_shift_range=0.2,
            height_shift_range=0.2,
            shear_range=0.2,
            zoom_range=0.2,
            horizontal_flip=True,
            vertical_flip=True,
            brightness_range=[0.8, 1.2],
            fill_mode='nearest'
        )
        
        history = model.fit(
            datagen.flow(X_train, y_train, batch_size=config.BATCH_SIZE),
            validation_data=(X_val, y_val),
            epochs=config.EPOCHS,
            steps_per_epoch=len(X_train) // config.BATCH_SIZE,
            callbacks=callbacks,
            verbose=1
        )
    
    return history


def fine_tune_model(model: Model, train_data, val_data, config: Config, 
                    fine_tune_layers: int = 30, use_generator: bool = True):
    """
    Fine-tune the model by unfreezing some base model layers.
    """
    print("\n" + "="*60)
    print("FINE-TUNING MODEL")
    print("="*60)
    
    # Get all layers and unfreeze the last fine_tune_layers
    # Skip the custom classification head layers
    custom_layers = ['global_avg_pool', 'bn_1', 'dense_1', 'dropout_1', 'bn_2', 'dense_2', 'dropout_2', 'predictions']
    base_layers = [layer for layer in model.layers if layer.name not in custom_layers]
    
    # Unfreeze the last fine_tune_layers of the base model
    for layer in base_layers[:-fine_tune_layers]:
        layer.trainable = False
    for layer in base_layers[-fine_tune_layers:]:
        layer.trainable = True
    
    trainable_count = sum([tf.keras.backend.count_params(w) for w in model.trainable_weights])
    print(f"Unfroze last {fine_tune_layers} layers of base model")
    print(f"Trainable parameters: {trainable_count:,}")
    
    # Recompile with lower learning rate
    model = compile_model(model, config.FINE_TUNE_LEARNING_RATE)
    
    # Continue training
    history = train_model(model, train_data, val_data, config, use_generator)
    
    return model, history


# =============================================================================
# Evaluation
# =============================================================================

def evaluate_model(model: Model, val_data, config: Config, use_generator: bool = True):
    """Evaluate model on validation data."""
    
    print("\n" + "="*60)
    print("MODEL EVALUATION")
    print("="*60)
    
    if use_generator:
        results = model.evaluate(val_data, verbose=1)
        y_pred = model.predict(val_data, verbose=0)
        y_true = val_data.classes
    else:
        X_val, y_val = val_data
        results = model.evaluate(X_val, y_val, verbose=1)
        y_pred = model.predict(X_val, verbose=0)
        y_true = np.argmax(y_val, axis=1)
    
    y_pred_classes = np.argmax(y_pred, axis=1)
    
    # Print metrics
    print(f"\nEvaluation Results:")
    print(f"  Loss: {results[0]:.4f}")
    print(f"  Accuracy: {results[1]*100:.2f}%")
    print(f"  Top-K Accuracy: {results[2]*100:.2f}%")
    
    # Per-class metrics
    print(f"\nPer-Class Accuracy:")
    for i, class_name in enumerate(config.CLASSES):
        class_mask = (y_true == i)
        if np.sum(class_mask) > 0:
            class_acc = np.mean(y_pred_classes[class_mask] == i)
            print(f"  {class_name:10}: {class_acc*100:.2f}%")
    
    # Confusion matrix
    print(f"\nConfusion Matrix:")
    confusion = np.zeros((config.NUM_CLASSES, config.NUM_CLASSES), dtype=int)
    for true, pred in zip(y_true, y_pred_classes):
        confusion[true, pred] += 1
    
    # Print header
    header = "Actual\\Pred"
    for class_name in config.CLASSES:
        header += f" {class_name[:6]:>7}"
    print(header)
    
    for i, class_name in enumerate(config.CLASSES):
        row = f"{class_name[:10]:10}"
        for j in range(config.NUM_CLASSES):
            row += f" {confusion[i, j]:>7}"
        print(row)
    
    return results, y_pred


def plot_training_history(history, save_path: str = None):
    """Plot training history."""
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Accuracy plot
    axes[0].plot(history.history['accuracy'], label='Training Accuracy', linewidth=2)
    axes[0].plot(history.history['val_accuracy'], label='Validation Accuracy', linewidth=2)
    axes[0].set_title('Model Accuracy', fontsize=14)
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Accuracy')
    axes[0].legend(loc='lower right')
    axes[0].grid(True, alpha=0.3)
    
    # Loss plot
    axes[1].plot(history.history['loss'], label='Training Loss', linewidth=2)
    axes[1].plot(history.history['val_loss'], label='Validation Loss', linewidth=2)
    axes[1].set_title('Model Loss', fontsize=14)
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Loss')
    axes[1].legend(loc='upper right')
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"\nTraining history plot saved to: {save_path}")
    
    plt.show()


# =============================================================================
# Inference
# =============================================================================

def predict_single_image(model: Model, image_path: str, config: Config):
    """
    Predict waste type for a single image.
    
    Args:
        model: Trained model
        image_path: Path to image file
        config: Configuration object
    
    Returns:
        Tuple of (predicted_class, confidence, all_probabilities)
    """
    from tensorflow.keras.preprocessing import image
    
    # Load and preprocess image
    img = image.load_img(image_path, target_size=config.IMG_SIZE)
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = img_array / 255.0
    
    # Predict
    predictions = model.predict(img_array, verbose=0)[0]
    predicted_idx = np.argmax(predictions)
    predicted_class = config.CLASSES[predicted_idx]
    confidence = predictions[predicted_idx]
    
    return predicted_class, confidence, predictions


def predict_batch(model: Model, images: np.ndarray, config: Config):
    """
    Predict waste types for a batch of images.
    
    Args:
        model: Trained model
        images: Numpy array of images (N, H, W, 3), normalized to [0, 1]
        config: Configuration object
    
    Returns:
        Tuple of (predicted_classes, confidences, all_probabilities)
    """
    predictions = model.predict(images, verbose=0)
    predicted_indices = np.argmax(predictions, axis=1)
    predicted_classes = [config.CLASSES[i] for i in predicted_indices]
    confidences = np.max(predictions, axis=1)
    
    return predicted_classes, confidences, predictions


# =============================================================================
# Main
# =============================================================================

def main():
    """Main training pipeline."""
    
    print("="*60)
    print("WASTE CLASSIFICATION MODEL - MobileNetV2 Transfer Learning")
    print("="*60)
    print(f"\nTensorFlow version: {tf.__version__}")
    print(f"GPU Available: {tf.config.list_physical_devices('GPU')}")
    
    # Initialize configuration
    config = Config()
    
    print(f"\nConfiguration:")
    print(f"  Image size: {config.IMG_SIZE}")
    print(f"  Classes: {config.CLASSES}")
    print(f"  Batch size: {config.BATCH_SIZE}")
    print(f"  Epochs: {config.EPOCHS}")
    
    # Check if real data exists
    use_real_data = os.path.exists(config.DATA_DIR)
    
    if use_real_data:
        print(f"\nLoading data from: {config.DATA_DIR}")
        train_data, val_data = create_data_generators(config.DATA_DIR, config)
        use_generator = True
    else:
        print(f"\nData directory not found: {config.DATA_DIR}")
        (X_train, y_train), (X_val, y_val) = create_synthetic_data(config)
        train_data = (X_train, y_train)
        val_data = (X_val, y_val)
        use_generator = False
    
    # Build model
    model = build_model(config)
    model = compile_model(model, config.INITIAL_LEARNING_RATE)
    
    # Print model architecture
    print("\nModel Architecture:")
    model.summary()
    
    # Phase 1: Train with frozen base model
    print("\n" + "="*60)
    print("PHASE 1: Training with frozen base model")
    print("="*60)
    
    history1 = train_model(model, train_data, val_data, config, use_generator)
    
    # Phase 2: Fine-tune by unfreezing some base layers
    print("\n" + "="*60)
    print("PHASE 2: Fine-tuning with unfrozen layers")
    print("="*60)
    
    model, history2 = fine_tune_model(
        model, train_data, val_data, config,
        fine_tune_layers=30, use_generator=use_generator
    )
    
    # Evaluate final model
    evaluate_model(model, val_data, config, use_generator)
    
    # Save final model
    os.makedirs(config.MODEL_DIR, exist_ok=True)
    model.save(config.FINAL_MODEL_PATH)
    print(f"\nFinal model saved to: {config.FINAL_MODEL_PATH}")
    
    # Plot training history
    try:
        plot_training_history(history2, save_path=os.path.join(config.MODEL_DIR, 'training_history.png'))
    except Exception as e:
        print(f"Could not plot training history: {e}")
    
    # Demo prediction with synthetic image
    print("\n" + "="*60)
    print("DEMO PREDICTION")
    print("="*60)
    
    if not use_generator:
        X_val, y_val = val_data
        sample_idx = np.random.randint(0, len(X_val))
        sample_image = X_val[sample_idx:sample_idx+1]
        true_class = config.CLASSES[np.argmax(y_val[sample_idx])]
        
        pred_classes, confidences, probs = predict_batch(model, sample_image, config)
        
        print(f"\nSample Prediction:")
        print(f"  True class: {true_class}")
        print(f"  Predicted class: {pred_classes[0]}")
        print(f"  Confidence: {confidences[0]*100:.2f}%")
        print(f"\n  All probabilities:")
        for i, class_name in enumerate(config.CLASSES):
            print(f"    {class_name}: {probs[0][i]*100:.2f}%")
    
    print("\n" + "="*60)
    print("TRAINING COMPLETE")
    print("="*60)
    
    return model, config


if __name__ == "__main__":
    model, config = main()

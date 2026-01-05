#!/usr/bin/env python3
"""
Fill-Level Prediction Model for Smart Waste Bins
=================================================
Predicts when a bin will overflow using LSTM and historical waste data.

Features:
- LSTM-based time series forecasting
- Multi-step ahead prediction
- Waste type composition analysis
- Deposit frequency patterns
- Overflow time estimation

Input features:
- Historical fill levels
- Waste deposit timestamps
- Waste type distribution
- Time-based features (hour, day, weekday)
"""

import os
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
import json
import warnings
warnings.filterwarnings('ignore')


class FillLevelConfig:
    """Configuration for fill-level prediction model."""
    
    def __init__(self):
        # Sequence parameters
        self.sequence_length = 24  # Hours of history to use
        self.prediction_horizon = 12  # Hours ahead to predict
        
        # Model architecture
        self.lstm_units = [64, 32]
        self.dense_units = [32, 16]
        self.dropout_rate = 0.2
        
        # Training parameters
        self.batch_size = 32
        self.epochs = 100
        self.learning_rate = 0.001
        
        # Data parameters
        self.fill_threshold = 80  # Overflow threshold percentage
        self.waste_types = ['GLASS', 'HDPE', 'METAL', 'PET']
        
        # Paths
        self.model_dir = 'models/fill_prediction'
        self.data_path = 'smart_bin_events.csv'
        
    def to_dict(self):
        return {k: v for k, v in self.__dict__.items() if not k.startswith('_')}


class DataPreprocessor:
    """Preprocess IoT event data for time series prediction."""
    
    def __init__(self, config: FillLevelConfig):
        self.config = config
        self.fill_scaler = MinMaxScaler()
        self.feature_scaler = MinMaxScaler()
        self.waste_encoder = LabelEncoder()
        
    def load_data(self, file_path: str) -> pd.DataFrame:
        """Load and parse the IoT events CSV."""
        print(f"Loading data from: {file_path}")
        
        df = pd.read_csv(file_path)
        
        # Parse timestamp
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        
        # Sort by bin and time
        df = df.sort_values(['bin_id', 'timestamp'])
        
        print(f"Loaded {len(df)} events from {df['bin_id'].nunique()} bins")
        print(f"Date range: {df['timestamp'].min()} to {df['timestamp'].max()}")
        
        return df
    
    def extract_time_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extract time-based features from timestamp."""
        df = df.copy()
        
        df['hour'] = df['timestamp'].dt.hour
        df['day_of_week'] = df['timestamp'].dt.dayofweek
        df['day_of_month'] = df['timestamp'].dt.day
        df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
        
        # Cyclical encoding for hour
        df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
        df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
        
        # Cyclical encoding for day of week
        df['dow_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
        df['dow_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)
        
        return df
    
    def compute_waste_composition(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute rolling waste type composition for each bin."""
        df = df.copy()
        
        # Standardize waste types
        waste_type_mapping = {
            'paper': 'organic',
            'cardboard': 'wood',
            'trash': 'plastic'
        }
        df['waste_type'] = df['waste_type'].replace(waste_type_mapping)
        
        # One-hot encode waste type
        waste_dummies = pd.get_dummies(df['waste_type'], prefix='waste')
        
        # Ensure all waste types are present
        for wt in self.config.waste_types:
            col_name = f'waste_{wt}'
            if col_name not in waste_dummies.columns:
                waste_dummies[col_name] = 0
        
        df = pd.concat([df, waste_dummies], axis=1)
        
        # Compute rolling composition per bin (last 24 events)
        waste_cols = [f'waste_{wt}' for wt in self.config.waste_types]
        
        for col in waste_cols:
            if col in df.columns:
                df[f'{col}_rolling'] = df.groupby('bin_id')[col].transform(
                    lambda x: x.astype(float).rolling(24, min_periods=1).mean()
                )
        
        return df
    
    def compute_deposit_frequency(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute deposit frequency features."""
        df = df.copy()
        
        # Time since last deposit
        df['time_since_last'] = df.groupby('bin_id')['timestamp'].diff().dt.total_seconds() / 3600
        df['time_since_last'] = df['time_since_last'].fillna(1)
        
        # Rolling deposit count (last 24 hours)
        df['deposits_24h'] = df.groupby('bin_id').cumcount()
        
        # Fill level change rate
        df['fill_change'] = df.groupby('bin_id')['fill_level'].diff().fillna(0)
        df['fill_rate'] = df['fill_change'] / df['time_since_last'].replace(0, 1)
        
        return df
    
    def create_sequences(self, df: pd.DataFrame, bin_id: str) -> tuple:
        """Create sequences for a single bin."""
        bin_data = df[df['bin_id'] == bin_id].copy()
        
        if len(bin_data) < self.config.sequence_length + self.config.prediction_horizon:
            return None, None
        
        # Feature columns
        feature_cols = [
            'fill_level', 'hour_sin', 'hour_cos', 'dow_sin', 'dow_cos',
            'is_weekend', 'time_since_last', 'fill_rate'
        ]
        
        # Add waste composition columns
        waste_rolling_cols = [c for c in bin_data.columns if c.endswith('_rolling')]
        feature_cols.extend(waste_rolling_cols)
        
        # Get available features
        available_cols = [c for c in feature_cols if c in bin_data.columns]
        
        # Prepare feature matrix
        features = bin_data[available_cols].values
        fill_levels = bin_data['fill_level'].values
        
        X, y = [], []
        
        for i in range(len(features) - self.config.sequence_length - self.config.prediction_horizon + 1):
            # Input sequence
            X.append(features[i:i + self.config.sequence_length])
            # Target: fill levels for prediction horizon
            y.append(fill_levels[i + self.config.sequence_length:
                                i + self.config.sequence_length + self.config.prediction_horizon])
        
        return np.array(X), np.array(y)
    
    def prepare_data(self, df: pd.DataFrame) -> tuple:
        """Prepare all data for training."""
        print("\nPreparing sequences...")
        
        # Extract features
        df = self.extract_time_features(df)
        df = self.compute_waste_composition(df)
        df = self.compute_deposit_frequency(df)
        
        # Handle infinite values
        df = df.replace([np.inf, -np.inf], np.nan)
        df = df.fillna(method='ffill').fillna(0)
        
        # Create sequences for each bin
        all_X, all_y = [], []
        
        for bin_id in df['bin_id'].unique():
            X, y = self.create_sequences(df, bin_id)
            if X is not None:
                all_X.append(X)
                all_y.append(y)
        
        X = np.concatenate(all_X, axis=0)
        y = np.concatenate(all_y, axis=0)
        
        print(f"Created {len(X)} sequences")
        print(f"X shape: {X.shape}")
        print(f"y shape: {y.shape}")
        
        # Scale features
        n_samples, seq_len, n_features = X.shape
        X_reshaped = X.reshape(-1, n_features)
        X_scaled = self.feature_scaler.fit_transform(X_reshaped)
        X = X_scaled.reshape(n_samples, seq_len, n_features)
        
        # Scale targets
        y_reshaped = y.reshape(-1, 1)
        y_scaled = self.fill_scaler.fit_transform(y_reshaped)
        y = y_scaled.reshape(n_samples, -1)
        
        return X, y, df


class FillLevelPredictor:
    """LSTM-based fill level prediction model."""
    
    def __init__(self, config: FillLevelConfig):
        self.config = config
        self.model = None
        self.history = None
        
    def build_model(self, input_shape: tuple) -> Model:
        """Build LSTM model for fill level prediction."""
        inputs = layers.Input(shape=input_shape, name='sequence_input')
        
        x = inputs
        
        # LSTM layers
        for i, units in enumerate(self.config.lstm_units):
            return_sequences = i < len(self.config.lstm_units) - 1
            x = layers.LSTM(
                units,
                return_sequences=return_sequences,
                name=f'lstm_{i+1}'
            )(x)
            x = layers.Dropout(self.config.dropout_rate, name=f'dropout_lstm_{i+1}')(x)
        
        # Dense layers
        for i, units in enumerate(self.config.dense_units):
            x = layers.Dense(units, activation='relu', name=f'dense_{i+1}')(x)
            x = layers.Dropout(self.config.dropout_rate, name=f'dropout_dense_{i+1}')(x)
        
        # Output layer - predict fill levels for prediction horizon
        outputs = layers.Dense(
            self.config.prediction_horizon,
            activation='sigmoid',  # Fill level is 0-100%
            name='predictions'
        )(x)
        
        model = Model(inputs=inputs, outputs=outputs, name='FillLevelPredictor')
        
        return model
    
    def build_attention_model(self, input_shape: tuple) -> Model:
        """Build LSTM model with attention mechanism."""
        inputs = layers.Input(shape=input_shape, name='sequence_input')
        
        # Encoder LSTM
        encoder_output, state_h, state_c = layers.LSTM(
            64, return_sequences=True, return_state=True, name='encoder_lstm'
        )(inputs)
        
        # Attention mechanism
        attention = layers.MultiHeadAttention(
            num_heads=4, key_dim=16, name='attention'
        )(encoder_output, encoder_output)
        attention = layers.LayerNormalization(name='attention_norm')(attention + encoder_output)
        
        # Global pooling
        x = layers.GlobalAveragePooling1D(name='global_pool')(attention)
        
        # Dense layers
        x = layers.Dense(64, activation='relu', name='dense_1')(x)
        x = layers.Dropout(self.config.dropout_rate, name='dropout_1')(x)
        x = layers.Dense(32, activation='relu', name='dense_2')(x)
        
        # Output
        outputs = layers.Dense(
            self.config.prediction_horizon,
            activation='sigmoid',
            name='predictions'
        )(x)
        
        model = Model(inputs=inputs, outputs=outputs, name='AttentionFillPredictor')
        
        return model
    
    def compile_model(self, model: Model) -> Model:
        """Compile the model."""
        optimizer = keras.optimizers.Adam(learning_rate=self.config.learning_rate)
        
        model.compile(
            optimizer=optimizer,
            loss='mse',
            metrics=['mae', keras.metrics.RootMeanSquaredError(name='rmse')]
        )
        
        return model
    
    def get_callbacks(self) -> list:
        """Get training callbacks."""
        os.makedirs(self.config.model_dir, exist_ok=True)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        
        callbacks = [
            EarlyStopping(
                monitor='val_loss',
                patience=15,
                restore_best_weights=True,
                verbose=1
            ),
            ModelCheckpoint(
                filepath=os.path.join(self.config.model_dir, f'best_model_{timestamp}.keras'),
                monitor='val_loss',
                save_best_only=True,
                verbose=1
            ),
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=7,
                min_lr=1e-6,
                verbose=1
            )
        ]
        
        return callbacks
    
    def train(self, X_train, y_train, X_val, y_val, use_attention: bool = False):
        """Train the model."""
        print("\n" + "="*60)
        print("TRAINING FILL-LEVEL PREDICTION MODEL")
        print("="*60)
        
        input_shape = (X_train.shape[1], X_train.shape[2])
        
        if use_attention:
            self.model = self.build_attention_model(input_shape)
        else:
            self.model = self.build_model(input_shape)
        
        self.model = self.compile_model(self.model)
        
        print("\nModel Summary:")
        self.model.summary()
        
        callbacks = self.get_callbacks()
        
        self.history = self.model.fit(
            X_train, y_train,
            batch_size=self.config.batch_size,
            epochs=self.config.epochs,
            validation_data=(X_val, y_val),
            callbacks=callbacks,
            verbose=1
        )
        
        return self.history
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions."""
        return self.model.predict(X, verbose=0)
    
    def predict_overflow_time(self, current_sequence: np.ndarray, 
                              fill_scaler: MinMaxScaler,
                              current_fill: float) -> dict:
        """
        Predict when the bin will overflow.
        
        Args:
            current_sequence: Current sequence of features
            fill_scaler: Scaler for fill level
            current_fill: Current fill level (0-100)
            
        Returns:
            Dictionary with overflow prediction results
        """
        # Predict future fill levels
        if len(current_sequence.shape) == 2:
            current_sequence = np.expand_dims(current_sequence, 0)
        
        predicted_scaled = self.predict(current_sequence)[0]
        
        # Inverse transform to get actual fill levels
        predicted_fill = fill_scaler.inverse_transform(
            predicted_scaled.reshape(-1, 1)
        ).flatten()
        
        # Find when fill level exceeds threshold
        threshold = self.config.fill_threshold
        overflow_idx = np.where(predicted_fill >= threshold)[0]
        
        result = {
            'current_fill': current_fill,
            'predicted_fill_levels': predicted_fill.tolist(),
            'threshold': threshold,
            'hours_predicted': self.config.prediction_horizon
        }
        
        if len(overflow_idx) > 0:
            hours_to_overflow = overflow_idx[0] + 1
            result['will_overflow'] = True
            result['hours_to_overflow'] = int(hours_to_overflow)
            result['overflow_fill_level'] = float(predicted_fill[overflow_idx[0]])
        else:
            result['will_overflow'] = False
            result['hours_to_overflow'] = None
            result['max_predicted_fill'] = float(predicted_fill.max())
        
        return result


def evaluate_model(model: FillLevelPredictor, X_test, y_test, 
                  fill_scaler: MinMaxScaler, config: FillLevelConfig) -> dict:
    """Evaluate the prediction model."""
    print("\n" + "="*60)
    print("EVALUATING MODEL")
    print("="*60)
    
    # Predictions
    y_pred = model.predict(X_test)
    
    # Inverse transform
    y_test_original = fill_scaler.inverse_transform(y_test.reshape(-1, 1)).flatten()
    y_pred_original = fill_scaler.inverse_transform(y_pred.reshape(-1, 1)).flatten()
    
    # Metrics
    mse = mean_squared_error(y_test_original, y_pred_original)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test_original, y_pred_original)
    r2 = r2_score(y_test_original, y_pred_original)
    
    print(f"\nTest Metrics:")
    print(f"  MSE:  {mse:.4f}")
    print(f"  RMSE: {rmse:.4f}")
    print(f"  MAE:  {mae:.4f}")
    print(f"  R²:   {r2:.4f}")
    
    # Per-horizon metrics
    print(f"\nPer-Horizon RMSE:")
    for h in range(config.prediction_horizon):
        h_rmse = np.sqrt(mean_squared_error(
            fill_scaler.inverse_transform(y_test[:, h:h+1]),
            fill_scaler.inverse_transform(y_pred[:, h:h+1])
        ))
        print(f"  Hour {h+1}: {h_rmse:.4f}")
    
    # Overflow detection accuracy
    threshold_scaled = fill_scaler.transform([[config.fill_threshold]])[0, 0]
    actual_overflow = (y_test >= threshold_scaled).any(axis=1)
    predicted_overflow = (y_pred >= threshold_scaled).any(axis=1)
    
    overflow_accuracy = (actual_overflow == predicted_overflow).mean()
    print(f"\nOverflow Detection Accuracy: {overflow_accuracy:.4f}")
    
    evaluation = {
        'mse': float(mse),
        'rmse': float(rmse),
        'mae': float(mae),
        'r2': float(r2),
        'overflow_detection_accuracy': float(overflow_accuracy)
    }
    
    return evaluation


def plot_predictions(model: FillLevelPredictor, X_test, y_test,
                    fill_scaler: MinMaxScaler, config: FillLevelConfig,
                    save_path: str = 'data/fill_predictions.png'):
    """Plot prediction results."""
    # Get predictions
    y_pred = model.predict(X_test)
    
    # Inverse transform
    y_test_orig = fill_scaler.inverse_transform(y_test.reshape(-1, 1)).reshape(y_test.shape)
    y_pred_orig = fill_scaler.inverse_transform(y_pred.reshape(-1, 1)).reshape(y_pred.shape)
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Plot 1: Sample prediction sequence
    sample_idx = 0
    hours = np.arange(1, config.prediction_horizon + 1)
    
    axes[0, 0].plot(hours, y_test_orig[sample_idx], 'b-o', label='Actual', linewidth=2)
    axes[0, 0].plot(hours, y_pred_orig[sample_idx], 'r--s', label='Predicted', linewidth=2)
    axes[0, 0].axhline(y=config.fill_threshold, color='orange', linestyle=':', 
                       label=f'Overflow Threshold ({config.fill_threshold}%)')
    axes[0, 0].set_xlabel('Hours Ahead')
    axes[0, 0].set_ylabel('Fill Level (%)')
    axes[0, 0].set_title('Sample Prediction Sequence', fontweight='bold')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].set_ylim(0, 105)
    
    # Plot 2: Actual vs Predicted scatter
    axes[0, 1].scatter(y_test_orig.flatten(), y_pred_orig.flatten(), alpha=0.3, s=10)
    axes[0, 1].plot([0, 100], [0, 100], 'r--', linewidth=2, label='Perfect Prediction')
    axes[0, 1].set_xlabel('Actual Fill Level (%)')
    axes[0, 1].set_ylabel('Predicted Fill Level (%)')
    axes[0, 1].set_title('Actual vs Predicted', fontweight='bold')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # Plot 3: Training history
    if model.history:
        axes[1, 0].plot(model.history.history['loss'], label='Train Loss', linewidth=2)
        axes[1, 0].plot(model.history.history['val_loss'], label='Val Loss', linewidth=2)
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Loss (MSE)')
        axes[1, 0].set_title('Training History', fontweight='bold')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
    
    # Plot 4: Prediction error distribution
    errors = (y_pred_orig - y_test_orig).flatten()
    axes[1, 1].hist(errors, bins=50, edgecolor='black', alpha=0.7)
    axes[1, 1].axvline(x=0, color='r', linestyle='--', linewidth=2)
    axes[1, 1].set_xlabel('Prediction Error (%)')
    axes[1, 1].set_ylabel('Frequency')
    axes[1, 1].set_title(f'Error Distribution (Mean: {errors.mean():.2f})', fontweight='bold')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\nPrediction plot saved to: {save_path}")
    plt.close()


def generate_synthetic_bin_data(num_bins: int = 5, days: int = 30) -> pd.DataFrame:
    """Generate synthetic bin data for testing."""
    print("\nGenerating synthetic bin data...")
    
    np.random.seed(42)
    
    records = []
    waste_types = ['plastic', 'metal', 'glass', 'wood', 'organic']
    
    start_date = datetime(2026, 1, 1)
    
    for bin_num in range(num_bins):
        bin_id = f"BIN_{bin_num+1:03d}"
        
        # Random location
        lat = 13.0 + np.random.uniform(-0.1, 0.1)
        lon = 80.2 + np.random.uniform(-0.1, 0.1)
        
        # Initialize fill level
        fill_level = np.random.uniform(10, 30)
        
        # Generate hourly data
        for day in range(days):
            for hour in range(24):
                timestamp = start_date + timedelta(days=day, hours=hour)
                
                # Deposit probability varies by hour (more during day)
                if 8 <= hour <= 20:
                    deposit_prob = 0.7
                else:
                    deposit_prob = 0.3
                
                # Weekend has different pattern
                if timestamp.weekday() >= 5:
                    deposit_prob *= 0.6
                
                if np.random.random() < deposit_prob:
                    # Add waste
                    waste_type = np.random.choice(waste_types, p=[0.3, 0.1, 0.15, 0.1, 0.35])
                    
                    # Fill increase depends on waste type
                    fill_increase = {
                        'plastic': np.random.uniform(1, 4),
                        'metal': np.random.uniform(2, 5),
                        'glass': np.random.uniform(2, 6),
                        'wood': np.random.uniform(1, 3),
                        'organic': np.random.uniform(2, 5)
                    }
                    
                    fill_level += fill_increase[waste_type]
                    fill_level = min(fill_level, 100)
                    
                    records.append({
                        'bin_id': bin_id,
                        'latitude': lat,
                        'longitude': lon,
                        'timestamp': timestamp.strftime('%Y-%m-%d %H:%M:%S'),
                        'fill_level': round(fill_level, 1),
                        'waste_type': waste_type,
                        'image_path': f'images/{bin_id}_{timestamp.strftime("%Y%m%d_%H%M%S")}.jpg',
                        'audio_path': f'audio/{bin_id}_{timestamp.strftime("%Y%m%d_%H%M%S")}.wav'
                    })
                
                # Natural decay/collection
                if fill_level >= 80 and np.random.random() < 0.3:
                    fill_level = np.random.uniform(5, 15)  # Bin emptied
                elif np.random.random() < 0.05:
                    fill_level = max(0, fill_level - np.random.uniform(0, 2))
    
    df = pd.DataFrame(records)
    print(f"Generated {len(df)} events for {num_bins} bins over {days} days")
    
    return df


def save_model_and_results(model: FillLevelPredictor, preprocessor: DataPreprocessor,
                          config: FillLevelConfig, evaluation: dict,
                          save_dir: str = 'models/fill_prediction'):
    """Save model and results."""
    os.makedirs(save_dir, exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    
    # Save model
    model_path = os.path.join(save_dir, f'fill_predictor_{timestamp}.keras')
    model.model.save(model_path)
    print(f"\nModel saved to: {model_path}")
    
    # Save scalers
    import pickle
    scaler_path = os.path.join(save_dir, f'scalers_{timestamp}.pkl')
    with open(scaler_path, 'wb') as f:
        pickle.dump({
            'fill_scaler': preprocessor.fill_scaler,
            'feature_scaler': preprocessor.feature_scaler
        }, f)
    print(f"Scalers saved to: {scaler_path}")
    
    # Save config
    config_path = os.path.join(save_dir, f'config_{timestamp}.json')
    with open(config_path, 'w') as f:
        json.dump(config.to_dict(), f, indent=2)
    
    # Save evaluation
    eval_path = os.path.join(save_dir, f'evaluation_{timestamp}.json')
    with open(eval_path, 'w') as f:
        json.dump(evaluation, f, indent=2)
    
    return model_path


def demo_overflow_prediction(model: FillLevelPredictor, X_test, 
                            preprocessor: DataPreprocessor,
                            config: FillLevelConfig):
    """Demonstrate overflow prediction."""
    print("\n" + "="*60)
    print("OVERFLOW PREDICTION DEMO")
    print("="*60)
    
    # Take a sample sequence
    sample_idx = 0
    sample_sequence = X_test[sample_idx]
    
    # Get current fill level from the last timestep
    current_fill = preprocessor.fill_scaler.inverse_transform(
        [[sample_sequence[-1, 0]]]
    )[0, 0]
    
    # Predict overflow
    result = model.predict_overflow_time(
        sample_sequence,
        preprocessor.fill_scaler,
        current_fill
    )
    
    print(f"\nCurrent Fill Level: {result['current_fill']:.1f}%")
    print(f"Overflow Threshold: {result['threshold']}%")
    print(f"\nPredicted Fill Levels (next {result['hours_predicted']} hours):")
    
    for h, fill in enumerate(result['predicted_fill_levels'], 1):
        bar = '█' * int(fill / 5)
        status = '⚠️' if fill >= result['threshold'] else ''
        print(f"  Hour {h:2d}: {fill:5.1f}% {bar} {status}")
    
    if result['will_overflow']:
        print(f"\n⚠️  WARNING: Bin will overflow in approximately {result['hours_to_overflow']} hours!")
        print(f"   Expected fill level at overflow: {result['overflow_fill_level']:.1f}%")
    else:
        print(f"\n✓ Bin is not expected to overflow in the next {result['hours_predicted']} hours")
        print(f"  Maximum predicted fill: {result['max_predicted_fill']:.1f}%")
    
    return result


def main():
    """Main training pipeline."""
    print("="*60)
    print("FILL-LEVEL PREDICTION MODEL")
    print("="*60)
    
    print(f"\nTensorFlow version: {tf.__version__}")
    
    # Initialize config
    config = FillLevelConfig()
    config.epochs = 50  # Reduced for demo
    
    print("\nConfiguration:")
    for key, value in config.to_dict().items():
        print(f"  {key}: {value}")
    
    # Load or generate data
    if os.path.exists(config.data_path):
        preprocessor = DataPreprocessor(config)
        df = preprocessor.load_data(config.data_path)
    else:
        print(f"\nData file not found: {config.data_path}")
        print("Generating synthetic data...")
        df = generate_synthetic_bin_data(num_bins=10, days=30)
        df.to_csv(config.data_path, index=False)
        preprocessor = DataPreprocessor(config)
        df = preprocessor.load_data(config.data_path)
    
    # Prepare data
    X, y, processed_df = preprocessor.prepare_data(df)
    
    # Split data
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.3, random_state=42
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=42
    )
    
    print(f"\nData Split:")
    print(f"  Training: {len(X_train)} sequences")
    print(f"  Validation: {len(X_val)} sequences")
    print(f"  Test: {len(X_test)} sequences")
    
    # Build and train model
    predictor = FillLevelPredictor(config)
    history = predictor.train(X_train, y_train, X_val, y_val, use_attention=False)
    
    # Evaluate
    evaluation = evaluate_model(predictor, X_test, y_test, 
                               preprocessor.fill_scaler, config)
    
    # Plot results
    plot_predictions(predictor, X_test, y_test, 
                    preprocessor.fill_scaler, config)
    
    # Save model
    model_path = save_model_and_results(predictor, preprocessor, config, evaluation)
    
    # Demo overflow prediction
    demo_overflow_prediction(predictor, X_test, preprocessor, config)
    
    print("\n" + "="*60)
    print("TRAINING COMPLETE")
    print("="*60)
    print(f"\nFinal Test RMSE: {evaluation['rmse']:.4f}")
    print(f"Model saved to: {model_path}")
    
    return predictor, preprocessor, config, evaluation


if __name__ == '__main__':
    predictor, preprocessor, config, evaluation = main()

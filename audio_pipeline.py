#!/usr/bin/env python3
"""
Audio Processing Pipeline for Smart Bin

Loads audio files and converts them into Mel-spectrograms using librosa.
Normalizes spectrograms and prepares them as input for a CNN model.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Tuple, List, Optional, Dict
from dataclasses import dataclass

import librosa
import librosa.display


# =============================================================================
# Configuration
# =============================================================================

@dataclass
class AudioConfig:
    """Audio processing configuration."""
    
    # Audio settings
    SAMPLE_RATE: int = 22050          # Standard sample rate
    DURATION: float = 3.0              # Duration in seconds
    N_SAMPLES: int = None              # Calculated from sample_rate * duration
    
    # Mel-spectrogram settings
    N_FFT: int = 2048                  # FFT window size
    HOP_LENGTH: int = 512              # Hop length for STFT
    N_MELS: int = 128                  # Number of Mel bands
    F_MIN: int = 20                    # Minimum frequency
    F_MAX: int = 8000                  # Maximum frequency
    
    # Spectrogram image settings
    IMG_HEIGHT: int = 128              # Height of spectrogram image
    IMG_WIDTH: int = 128               # Width of spectrogram image
    N_CHANNELS: int = 1                # 1 for grayscale, 3 for RGB
    
    # Normalization
    NORMALIZE: bool = True
    DB_SCALE: bool = True              # Convert to decibels
    
    # Data paths
    AUDIO_DIR: str = "data/audio"
    OUTPUT_DIR: str = "data/spectrograms"
    
    def __post_init__(self):
        self.N_SAMPLES = int(self.SAMPLE_RATE * self.DURATION)


# =============================================================================
# Audio Loading
# =============================================================================

class AudioLoader:
    """Load and preprocess audio files."""
    
    def __init__(self, config: AudioConfig):
        self.config = config
    
    def load_audio(self, file_path: str) -> Tuple[np.ndarray, int]:
        """
        Load an audio file.
        
        Args:
            file_path: Path to audio file
            
        Returns:
            Tuple of (audio_signal, sample_rate)
        """
        # Load audio file
        signal, sr = librosa.load(
            file_path,
            sr=self.config.SAMPLE_RATE,
            mono=True
        )
        
        return signal, sr
    
    def pad_or_truncate(self, signal: np.ndarray) -> np.ndarray:
        """
        Pad or truncate audio signal to fixed length.
        
        Args:
            signal: Audio signal array
            
        Returns:
            Signal padded/truncated to N_SAMPLES length
        """
        target_length = self.config.N_SAMPLES
        
        if len(signal) < target_length:
            # Pad with zeros
            padding = target_length - len(signal)
            signal = np.pad(signal, (0, padding), mode='constant')
        elif len(signal) > target_length:
            # Truncate
            signal = signal[:target_length]
        
        return signal
    
    def normalize_audio(self, signal: np.ndarray) -> np.ndarray:
        """
        Normalize audio signal to [-1, 1] range.
        
        Args:
            signal: Audio signal array
            
        Returns:
            Normalized signal
        """
        max_val = np.max(np.abs(signal))
        if max_val > 0:
            signal = signal / max_val
        return signal
    
    def load_and_preprocess(self, file_path: str) -> np.ndarray:
        """
        Load and preprocess an audio file.
        
        Args:
            file_path: Path to audio file
            
        Returns:
            Preprocessed audio signal
        """
        # Load audio
        signal, sr = self.load_audio(file_path)
        
        # Normalize amplitude
        signal = self.normalize_audio(signal)
        
        # Pad or truncate to fixed length
        signal = self.pad_or_truncate(signal)
        
        return signal


# =============================================================================
# Mel-Spectrogram Extraction
# =============================================================================

class MelSpectrogramExtractor:
    """Extract Mel-spectrograms from audio signals."""
    
    def __init__(self, config: AudioConfig):
        self.config = config
    
    def extract_mel_spectrogram(self, signal: np.ndarray) -> np.ndarray:
        """
        Extract Mel-spectrogram from audio signal.
        
        Args:
            signal: Audio signal array
            
        Returns:
            Mel-spectrogram (n_mels, time_frames)
        """
        # Compute Mel-spectrogram
        mel_spec = librosa.feature.melspectrogram(
            y=signal,
            sr=self.config.SAMPLE_RATE,
            n_fft=self.config.N_FFT,
            hop_length=self.config.HOP_LENGTH,
            n_mels=self.config.N_MELS,
            fmin=self.config.F_MIN,
            fmax=self.config.F_MAX
        )
        
        # Convert to decibels if specified
        if self.config.DB_SCALE:
            mel_spec = librosa.power_to_db(mel_spec, ref=np.max)
        
        return mel_spec
    
    def normalize_spectrogram(self, mel_spec: np.ndarray) -> np.ndarray:
        """
        Normalize spectrogram to [0, 1] range.
        
        Args:
            mel_spec: Mel-spectrogram array
            
        Returns:
            Normalized spectrogram
        """
        if self.config.NORMALIZE:
            # Min-max normalization
            min_val = mel_spec.min()
            max_val = mel_spec.max()
            
            if max_val - min_val > 0:
                mel_spec = (mel_spec - min_val) / (max_val - min_val)
            else:
                mel_spec = np.zeros_like(mel_spec)
        
        return mel_spec
    
    def resize_spectrogram(self, mel_spec: np.ndarray) -> np.ndarray:
        """
        Resize spectrogram to fixed dimensions for CNN input.
        
        Args:
            mel_spec: Mel-spectrogram array (n_mels, time_frames)
            
        Returns:
            Resized spectrogram (IMG_HEIGHT, IMG_WIDTH)
        """
        from scipy.ndimage import zoom
        
        # Calculate zoom factors
        height_factor = self.config.IMG_HEIGHT / mel_spec.shape[0]
        width_factor = self.config.IMG_WIDTH / mel_spec.shape[1]
        
        # Resize using bilinear interpolation
        resized = zoom(mel_spec, (height_factor, width_factor), order=1)
        
        return resized
    
    def prepare_for_cnn(self, mel_spec: np.ndarray) -> np.ndarray:
        """
        Prepare spectrogram for CNN input.
        
        Args:
            mel_spec: Normalized Mel-spectrogram
            
        Returns:
            CNN-ready array (height, width, channels)
        """
        # Resize to fixed dimensions
        mel_spec = self.resize_spectrogram(mel_spec)
        
        # Add channel dimension
        if self.config.N_CHANNELS == 1:
            # Grayscale: (H, W) -> (H, W, 1)
            mel_spec = np.expand_dims(mel_spec, axis=-1)
        elif self.config.N_CHANNELS == 3:
            # RGB: stack 3 copies
            mel_spec = np.stack([mel_spec] * 3, axis=-1)
        
        return mel_spec.astype(np.float32)


# =============================================================================
# Audio Pipeline
# =============================================================================

class AudioPipeline:
    """Complete audio processing pipeline."""
    
    def __init__(self, config: AudioConfig = None):
        self.config = config or AudioConfig()
        self.loader = AudioLoader(self.config)
        self.extractor = MelSpectrogramExtractor(self.config)
    
    def process_file(self, file_path: str) -> np.ndarray:
        """
        Process a single audio file.
        
        Args:
            file_path: Path to audio file
            
        Returns:
            CNN-ready Mel-spectrogram (H, W, C)
        """
        # Load and preprocess audio
        signal = self.loader.load_and_preprocess(file_path)
        
        # Extract Mel-spectrogram
        mel_spec = self.extractor.extract_mel_spectrogram(signal)
        
        # Normalize
        mel_spec = self.extractor.normalize_spectrogram(mel_spec)
        
        # Prepare for CNN
        cnn_input = self.extractor.prepare_for_cnn(mel_spec)
        
        return cnn_input
    
    def process_directory(self, 
                          audio_dir: str, 
                          extensions: List[str] = ['.wav', '.mp3', '.flac', '.ogg']
                         ) -> Tuple[np.ndarray, List[str]]:
        """
        Process all audio files in a directory.
        
        Args:
            audio_dir: Directory containing audio files
            extensions: List of valid audio file extensions
            
        Returns:
            Tuple of (spectrograms_array, file_paths_list)
        """
        audio_dir = Path(audio_dir)
        spectrograms = []
        file_paths = []
        
        # Find all audio files
        audio_files = []
        for ext in extensions:
            audio_files.extend(audio_dir.glob(f"**/*{ext}"))
        
        print(f"Found {len(audio_files)} audio files")
        
        for i, file_path in enumerate(audio_files):
            try:
                spec = self.process_file(str(file_path))
                spectrograms.append(spec)
                file_paths.append(str(file_path))
                
                if (i + 1) % 100 == 0:
                    print(f"Processed {i + 1}/{len(audio_files)} files")
                    
            except Exception as e:
                print(f"Error processing {file_path}: {e}")
        
        return np.array(spectrograms), file_paths
    
    def process_with_labels(self, 
                            audio_dir: str,
                            class_names: List[str]
                           ) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        """
        Process audio files organized in class subdirectories.
        
        Expected structure:
        audio_dir/
            class1/
                audio1.wav
                audio2.wav
            class2/
                audio3.wav
                ...
        
        Args:
            audio_dir: Root directory with class subdirectories
            class_names: List of class names (subdirectory names)
            
        Returns:
            Tuple of (spectrograms, labels, file_paths)
        """
        audio_dir = Path(audio_dir)
        spectrograms = []
        labels = []
        file_paths = []
        
        for class_idx, class_name in enumerate(class_names):
            class_dir = audio_dir / class_name
            
            if not class_dir.exists():
                print(f"Warning: Class directory not found: {class_dir}")
                continue
            
            print(f"\nProcessing class: {class_name}")
            
            # Process all audio files in class directory
            specs, paths = self.process_directory(str(class_dir))
            
            spectrograms.extend(specs)
            labels.extend([class_idx] * len(specs))
            file_paths.extend(paths)
        
        # Convert to numpy arrays
        X = np.array(spectrograms)
        y = np.array(labels)
        
        # One-hot encode labels
        num_classes = len(class_names)
        y_onehot = np.eye(num_classes)[y]
        
        print(f"\nTotal samples: {len(X)}")
        print(f"Shape: {X.shape}")
        
        return X, y_onehot, file_paths
    
    def visualize_spectrogram(self, 
                               file_path: str = None,
                               signal: np.ndarray = None,
                               save_path: str = None):
        """
        Visualize the Mel-spectrogram for an audio file.
        
        Args:
            file_path: Path to audio file
            signal: Pre-loaded audio signal (optional)
            save_path: Path to save the visualization
        """
        if signal is None:
            signal = self.loader.load_and_preprocess(file_path)
        
        # Extract raw Mel-spectrogram (without normalization for visualization)
        mel_spec = librosa.feature.melspectrogram(
            y=signal,
            sr=self.config.SAMPLE_RATE,
            n_fft=self.config.N_FFT,
            hop_length=self.config.HOP_LENGTH,
            n_mels=self.config.N_MELS,
            fmin=self.config.F_MIN,
            fmax=self.config.F_MAX
        )
        mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
        
        # Create figure
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # 1. Waveform
        axes[0, 0].plot(signal, color='steelblue', linewidth=0.5)
        axes[0, 0].set_title('Waveform', fontsize=12)
        axes[0, 0].set_xlabel('Sample')
        axes[0, 0].set_ylabel('Amplitude')
        axes[0, 0].set_xlim([0, len(signal)])
        
        # 2. Mel-spectrogram
        img = librosa.display.specshow(
            mel_spec_db,
            sr=self.config.SAMPLE_RATE,
            hop_length=self.config.HOP_LENGTH,
            x_axis='time',
            y_axis='mel',
            ax=axes[0, 1],
            cmap='magma'
        )
        axes[0, 1].set_title('Mel-Spectrogram (dB)', fontsize=12)
        fig.colorbar(img, ax=axes[0, 1], format='%+2.0f dB')
        
        # 3. Normalized spectrogram (CNN input)
        mel_spec_norm = self.extractor.normalize_spectrogram(mel_spec_db)
        mel_spec_resized = self.extractor.resize_spectrogram(mel_spec_norm)
        
        axes[1, 0].imshow(mel_spec_resized, aspect='auto', origin='lower', cmap='magma')
        axes[1, 0].set_title(f'Normalized & Resized ({self.config.IMG_HEIGHT}x{self.config.IMG_WIDTH})', fontsize=12)
        axes[1, 0].set_xlabel('Time Frames')
        axes[1, 0].set_ylabel('Mel Bands')
        
        # 4. CNN Input visualization
        cnn_input = self.extractor.prepare_for_cnn(mel_spec_norm)
        if self.config.N_CHANNELS == 1:
            axes[1, 1].imshow(cnn_input[:, :, 0], aspect='auto', origin='lower', cmap='magma')
        else:
            axes[1, 1].imshow(cnn_input, aspect='auto', origin='lower')
        axes[1, 1].set_title(f'CNN Input (Shape: {cnn_input.shape})', fontsize=12)
        axes[1, 1].set_xlabel('Width')
        axes[1, 1].set_ylabel('Height')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Visualization saved to: {save_path}")
        
        plt.show()


# =============================================================================
# Data Generator for Training
# =============================================================================

class AudioDataGenerator:
    """
    Data generator for training CNN on audio spectrograms.
    Supports batching and on-the-fly augmentation.
    """
    
    def __init__(self, 
                 X: np.ndarray, 
                 y: np.ndarray, 
                 batch_size: int = 32,
                 shuffle: bool = True,
                 augment: bool = False):
        self.X = X
        self.y = y
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.augment = augment
        self.indices = np.arange(len(X))
        
        if self.shuffle:
            np.random.shuffle(self.indices)
    
    def __len__(self):
        return int(np.ceil(len(self.X) / self.batch_size))
    
    def __getitem__(self, idx):
        batch_indices = self.indices[idx * self.batch_size:(idx + 1) * self.batch_size]
        batch_X = self.X[batch_indices]
        batch_y = self.y[batch_indices]
        
        if self.augment:
            batch_X = self._augment_batch(batch_X)
        
        return batch_X, batch_y
    
    def _augment_batch(self, batch: np.ndarray) -> np.ndarray:
        """Apply data augmentation to a batch of spectrograms."""
        augmented = []
        
        for spec in batch:
            # Random time shift
            if np.random.random() > 0.5:
                shift = np.random.randint(-10, 10)
                spec = np.roll(spec, shift, axis=1)
            
            # Random frequency masking
            if np.random.random() > 0.5:
                f_start = np.random.randint(0, spec.shape[0] - 20)
                spec[f_start:f_start + np.random.randint(5, 20), :, :] = 0
            
            # Random time masking
            if np.random.random() > 0.5:
                t_start = np.random.randint(0, spec.shape[1] - 20)
                spec[:, t_start:t_start + np.random.randint(5, 20), :] = 0
            
            # Random noise
            if np.random.random() > 0.7:
                noise = np.random.normal(0, 0.01, spec.shape)
                spec = np.clip(spec + noise, 0, 1)
            
            augmented.append(spec)
        
        return np.array(augmented)
    
    def on_epoch_end(self):
        """Called at the end of each epoch."""
        if self.shuffle:
            np.random.shuffle(self.indices)
    
    def get_all_data(self) -> Tuple[np.ndarray, np.ndarray]:
        """Return all data (for validation)."""
        return self.X, self.y


# =============================================================================
# Demo Functions
# =============================================================================

def create_sample_audio_files(output_dir: str = "data/audio_samples"):
    """
    Create sample audio files for testing the pipeline.
    Generates simple synthetic sounds for each waste type.
    """
    import scipy.io.wavfile as wav
    
    output_dir = Path(output_dir)
    
    # Sound characteristics for different waste types
    sound_configs = {
        'plastic': {'freq': 800, 'noise': 0.3, 'decay': 0.5},   # Rustling sound
        'metal': {'freq': 2000, 'noise': 0.1, 'decay': 0.8},    # Clanging sound
        'glass': {'freq': 3000, 'noise': 0.05, 'decay': 0.9},   # Clinking sound
        'wood': {'freq': 400, 'noise': 0.4, 'decay': 0.3},      # Thudding sound
        'organic': {'freq': 200, 'noise': 0.5, 'decay': 0.2},   # Soft impact
    }
    
    sample_rate = 22050
    duration = 3.0
    samples_per_class = 10
    
    print("Creating sample audio files...")
    
    for class_name, config in sound_configs.items():
        class_dir = output_dir / class_name
        class_dir.mkdir(parents=True, exist_ok=True)
        
        for i in range(samples_per_class):
            # Generate synthetic sound
            t = np.linspace(0, duration, int(sample_rate * duration))
            
            # Base frequency with harmonics
            signal = np.sin(2 * np.pi * config['freq'] * t)
            signal += 0.5 * np.sin(2 * np.pi * config['freq'] * 2 * t)
            signal += 0.25 * np.sin(2 * np.pi * config['freq'] * 3 * t)
            
            # Add noise
            noise = np.random.randn(len(t)) * config['noise']
            signal += noise
            
            # Apply decay envelope
            decay = np.exp(-t / config['decay'])
            signal *= decay
            
            # Add random impacts
            num_impacts = np.random.randint(1, 5)
            for _ in range(num_impacts):
                impact_time = np.random.uniform(0.1, duration - 0.5)
                impact_idx = int(impact_time * sample_rate)
                impact_length = int(0.2 * sample_rate)
                
                if impact_idx + impact_length < len(signal):
                    impact = np.exp(-np.linspace(0, 5, impact_length))
                    signal[impact_idx:impact_idx + impact_length] += impact * np.random.uniform(0.5, 1.0)
            
            # Normalize
            signal = signal / np.max(np.abs(signal))
            signal = (signal * 32767).astype(np.int16)
            
            # Save
            file_path = class_dir / f"sample_{i:03d}.wav"
            wav.write(str(file_path), sample_rate, signal)
        
        print(f"  Created {samples_per_class} {class_name} audio files")
    
    print(f"\n✓ Sample audio files created at: {output_dir}")
    return str(output_dir)


def demo_pipeline():
    """Demonstrate the audio processing pipeline."""
    
    print("=" * 60)
    print("AUDIO PROCESSING PIPELINE DEMO")
    print("=" * 60)
    
    # Create configuration
    config = AudioConfig()
    
    print(f"\nConfiguration:")
    print(f"  Sample rate: {config.SAMPLE_RATE} Hz")
    print(f"  Duration: {config.DURATION} seconds")
    print(f"  N_FFT: {config.N_FFT}")
    print(f"  Hop length: {config.HOP_LENGTH}")
    print(f"  Mel bands: {config.N_MELS}")
    print(f"  Output shape: ({config.IMG_HEIGHT}, {config.IMG_WIDTH}, {config.N_CHANNELS})")
    
    # Create sample audio files
    audio_dir = create_sample_audio_files()
    
    # Initialize pipeline
    pipeline = AudioPipeline(config)
    
    # Process with labels
    class_names = ['plastic', 'metal', 'glass', 'wood', 'organic']
    X, y, file_paths = pipeline.process_with_labels(audio_dir, class_names)
    
    print(f"\nProcessed data:")
    print(f"  X shape: {X.shape}")
    print(f"  y shape: {y.shape}")
    print(f"  Data type: {X.dtype}")
    print(f"  Value range: [{X.min():.3f}, {X.max():.3f}]")
    
    # Visualize a sample
    print("\nVisualizing sample spectrogram...")
    sample_file = file_paths[0]
    pipeline.visualize_spectrogram(
        file_path=sample_file,
        save_path="data/spectrogram_visualization.png"
    )
    
    # Create data generator
    print("\nCreating data generator...")
    generator = AudioDataGenerator(X, y, batch_size=16, shuffle=True, augment=True)
    
    print(f"  Number of batches: {len(generator)}")
    print(f"  Batch size: {generator.batch_size}")
    
    # Get a batch
    batch_X, batch_y = generator[0]
    print(f"  Batch X shape: {batch_X.shape}")
    print(f"  Batch y shape: {batch_y.shape}")
    
    print("\n" + "=" * 60)
    print("PIPELINE DEMO COMPLETE")
    print("=" * 60)
    
    return X, y, config


# =============================================================================
# Main
# =============================================================================

if __name__ == "__main__":
    # Check if librosa is installed
    try:
        import librosa
        print(f"librosa version: {librosa.__version__}")
    except ImportError:
        print("Installing librosa...")
        import subprocess
        subprocess.run(["pip", "install", "librosa", "scipy"])
        import librosa
    
    # Run demo
    X, y, config = demo_pipeline()

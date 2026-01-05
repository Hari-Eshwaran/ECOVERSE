#!/usr/bin/env python3
"""
Download sample waste images for training the classifier.
Uses publicly available waste classification datasets.
"""

import os
import urllib.request
import zipfile
import shutil
from pathlib import Path


def download_trashnet_dataset():
    """
    Download the TrashNet dataset - a popular waste classification dataset.
    Contains images of: glass, paper, cardboard, plastic, metal, trash
    
    Source: https://github.com/garythung/trashnet
    """
    
    data_dir = Path("data/waste_images")
    
    # Create directories
    categories = ['plastic', 'metal', 'glass', 'wood', 'organic']
    for category in categories:
        (data_dir / category).mkdir(parents=True, exist_ok=True)
    
    print("=" * 60)
    print("WASTE IMAGE DATASET DOWNLOADER")
    print("=" * 60)
    
    # TrashNet dataset URL (hosted on GitHub releases)
    dataset_url = "https://github.com/garythung/trashnet/raw/master/data/dataset-resized.zip"
    zip_path = "data/trashnet.zip"
    extract_path = "data/trashnet_raw"
    
    print(f"\nDownloading TrashNet dataset...")
    print(f"URL: {dataset_url}")
    
    try:
        # Download the zip file
        os.makedirs("data", exist_ok=True)
        
        # Custom opener with headers to avoid 403 errors
        opener = urllib.request.build_opener()
        opener.addheaders = [('User-Agent', 'Mozilla/5.0')]
        urllib.request.install_opener(opener)
        
        urllib.request.urlretrieve(dataset_url, zip_path)
        print(f"Downloaded to: {zip_path}")
        
        # Extract
        print(f"\nExtracting dataset...")
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(extract_path)
        print(f"Extracted to: {extract_path}")
        
        # Map TrashNet categories to our categories
        category_mapping = {
            'plastic': 'plastic',
            'metal': 'metal', 
            'glass': 'glass',
            'paper': 'organic',      # Map paper to organic (or could be separate)
            'cardboard': 'wood',     # Map cardboard to wood (similar texture)
            'trash': 'plastic',      # Map general trash to plastic
        }
        
        # Move images to appropriate folders
        print(f"\nOrganizing images...")
        raw_data_path = Path(extract_path) / "dataset-resized"
        
        for src_category, dest_category in category_mapping.items():
            src_dir = raw_data_path / src_category
            dest_dir = data_dir / dest_category
            
            if src_dir.exists():
                count = 0
                for img_file in src_dir.glob("*.jpg"):
                    # Rename to avoid conflicts
                    new_name = f"{src_category}_{img_file.name}"
                    shutil.copy(img_file, dest_dir / new_name)
                    count += 1
                print(f"  {src_category} -> {dest_category}: {count} images")
        
        # Clean up
        os.remove(zip_path)
        shutil.rmtree(extract_path)
        
        print(f"\n✓ Dataset ready at: {data_dir}")
        
        # Count final images
        print(f"\nFinal image counts:")
        total = 0
        for category in categories:
            count = len(list((data_dir / category).glob("*.jpg")))
            total += count
            print(f"  {category}: {count} images")
        print(f"  Total: {total} images")
        
        return True
        
    except Exception as e:
        print(f"\n✗ Error downloading dataset: {e}")
        print("\nTrying alternative: Creating sample images...")
        return False


def create_sample_images_with_pillow():
    """
    Create sample colored images as placeholder training data.
    """
    try:
        from PIL import Image, ImageDraw, ImageFilter
        import random
        
        data_dir = Path("data/waste_images")
        
        # Sample characteristics for each waste type
        waste_configs = {
            'plastic': {
                'colors': [(200, 200, 230), (180, 220, 255), (255, 255, 255), (150, 200, 255)],
                'shapes': ['rectangle', 'circle'],
                'count': 50
            },
            'metal': {
                'colors': [(150, 150, 150), (180, 180, 180), (120, 120, 130), (200, 200, 210)],
                'shapes': ['rectangle', 'circle'],
                'count': 50
            },
            'glass': {
                'colors': [(200, 255, 220), (180, 230, 200), (150, 200, 180), (220, 255, 240)],
                'shapes': ['circle', 'rectangle'],
                'count': 50
            },
            'wood': {
                'colors': [(139, 90, 43), (160, 110, 60), (180, 130, 80), (120, 80, 40)],
                'shapes': ['rectangle'],
                'count': 50
            },
            'organic': {
                'colors': [(50, 120, 50), (80, 150, 80), (100, 180, 100), (60, 100, 40)],
                'shapes': ['circle', 'irregular'],
                'count': 50
            }
        }
        
        print("\nCreating sample training images with PIL...")
        
        for category, config in waste_configs.items():
            category_dir = data_dir / category
            category_dir.mkdir(parents=True, exist_ok=True)
            
            for i in range(config['count']):
                # Create base image with noise
                img = Image.new('RGB', (224, 224), (240, 240, 240))
                draw = ImageDraw.Draw(img)
                
                # Add background texture
                for _ in range(500):
                    x, y = random.randint(0, 223), random.randint(0, 223)
                    gray = random.randint(200, 255)
                    draw.point((x, y), fill=(gray, gray, gray))
                
                # Draw main object
                color = random.choice(config['colors'])
                shape = random.choice(config['shapes'])
                
                # Random position and size
                x1 = random.randint(20, 80)
                y1 = random.randint(20, 80)
                x2 = random.randint(140, 200)
                y2 = random.randint(140, 200)
                
                if shape == 'rectangle':
                    draw.rectangle([x1, y1, x2, y2], fill=color, outline=(0, 0, 0))
                    # Add texture lines for wood
                    if category == 'wood':
                        for line_y in range(y1, y2, 5):
                            line_color = tuple(max(0, c - 20) for c in color)
                            draw.line([(x1, line_y), (x2, line_y)], fill=line_color)
                elif shape == 'circle':
                    draw.ellipse([x1, y1, x2, y2], fill=color, outline=(0, 0, 0))
                else:  # irregular for organic
                    points = []
                    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                    for angle in range(0, 360, 30):
                        r = random.randint(30, 60)
                        import math
                        px = cx + int(r * math.cos(math.radians(angle)))
                        py = cy + int(r * math.sin(math.radians(angle)))
                        points.append((px, py))
                    draw.polygon(points, fill=color, outline=(0, 0, 0))
                
                # Add some variation
                if random.random() > 0.5:
                    img = img.filter(ImageFilter.BLUR)
                
                # Save image
                img_path = category_dir / f"sample_{i:04d}.jpg"
                img.save(img_path, 'JPEG', quality=90)
            
            print(f"  Created {config['count']} {category} images")
        
        print(f"\n✓ Sample images created at: {data_dir}")
        return True
        
    except ImportError:
        print("PIL not installed. Installing...")
        return False


def create_sample_images_with_numpy():
    """
    Create sample images using only numpy (no PIL required).
    Saves as raw format that TensorFlow can read.
    """
    import numpy as np
    
    data_dir = Path("data/waste_images")
    
    print("\nCreating sample training images with NumPy...")
    
    # Color schemes for each category (RGB normalized 0-1)
    color_schemes = {
        'plastic': [(0.8, 0.8, 0.95), (0.7, 0.85, 1.0)],
        'metal': [(0.6, 0.6, 0.65), (0.7, 0.7, 0.75)],
        'glass': [(0.6, 0.9, 0.75), (0.7, 1.0, 0.85)],
        'wood': [(0.55, 0.35, 0.17), (0.65, 0.45, 0.25)],
        'organic': [(0.2, 0.5, 0.2), (0.35, 0.6, 0.35)]
    }
    
    samples_per_class = 50
    img_size = 224
    
    for category, colors in color_schemes.items():
        category_dir = data_dir / category
        category_dir.mkdir(parents=True, exist_ok=True)
        
        for i in range(samples_per_class):
            # Create base image
            img = np.ones((img_size, img_size, 3)) * 0.9
            
            # Add noise
            noise = np.random.rand(img_size, img_size, 3) * 0.1
            img = img + noise
            
            # Add colored region (simulating waste object)
            color = colors[i % len(colors)]
            x1, y1 = np.random.randint(20, 60, 2)
            x2, y2 = np.random.randint(150, 200, 2)
            
            for c in range(3):
                img[y1:y2, x1:x2, c] = color[c] + np.random.rand(y2-y1, x2-x1) * 0.1
            
            # Clip values
            img = np.clip(img, 0, 1)
            
            # Convert to uint8
            img_uint8 = (img * 255).astype(np.uint8)
            
            # Save as numpy file (TensorFlow can load these)
            np.save(category_dir / f"sample_{i:04d}.npy", img_uint8)
        
        print(f"  Created {samples_per_class} {category} images")
    
    print(f"\n✓ Sample images created at: {data_dir}")
    print("Note: Images saved as .npy files. Run waste_classifier.py to train.")
    return True


def main():
    """Main function to download or create sample images."""
    
    print("Attempting to download TrashNet dataset...")
    
    # Try to download real dataset first
    success = download_trashnet_dataset()
    
    if not success:
        print("\n" + "-" * 60)
        print("Falling back to creating synthetic sample images...")
        print("-" * 60)
        
        # Try PIL first
        try:
            import PIL
            success = create_sample_images_with_pillow()
        except ImportError:
            # Install Pillow and try again
            import subprocess
            print("Installing Pillow...")
            subprocess.run(["pip", "install", "Pillow", "-q"])
            try:
                success = create_sample_images_with_pillow()
            except:
                # Fall back to numpy only
                success = create_sample_images_with_numpy()
    
    if success:
        print("\n" + "=" * 60)
        print("DONE! You can now run:")
        print("  python waste_classifier.py")
        print("=" * 60)


if __name__ == "__main__":
    main()

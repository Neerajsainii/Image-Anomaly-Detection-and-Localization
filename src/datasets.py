"""
FastProtoAD Dataset Handling

Colab-ready dataset implementation for MVTec AD and other anomaly detection datasets.
Supports direct download and efficient data loading.
"""

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from PIL import Image
import os
import numpy as np
import requests
import zipfile
from pathlib import Path
import matplotlib.pyplot as plt
from typing import Tuple, List, Optional, Dict
import cv2
from tqdm import tqdm


class MVTecDataset(Dataset):
    """
    MVTec AD Dataset Handler
    
    Supports all 15 categories:
    - bottle, cable, capsule, carpet, grid
    - hazelnut, leather, metal_nut, pill, screw
    - tile, toothbrush, transistor, wood, zipper
    """
    
    def __init__(self, root_dir: str, category: str = 'bottle', 
                 split: str = 'train', transform=None, download: bool = True):
        """
        Initialize MVTec dataset.
        
        Args:
            root_dir: Dataset root directory
            category: One of 15 MVTec categories
            split: 'train' or 'test'
            transform: Image transforms
            download: Whether to download dataset if not present
        """
        self.root_dir = Path(root_dir)
        self.category = category
        self.split = split
        self.transform = transform
        
        # MVTec categories
        self.categories = [
            'bottle', 'cable', 'capsule', 'carpet', 'grid',
            'hazelnut', 'leather', 'metal_nut', 'pill', 'screw',
            'tile', 'toothbrush', 'transistor', 'wood', 'zipper'
        ]
        
        if category not in self.categories:
            raise ValueError(f"Category {category} not found. Available: {self.categories}")
        
        # Download dataset if needed
        if download:
            self._download_dataset()
        
        # Setup paths
        self.data_dir = self.root_dir / category / split
        self.good_dir = self.data_dir / 'good'
        self.defect_dir = self.data_dir / 'defect' if split == 'test' else None
        
        # Get file lists
        self.good_files = list(self.good_dir.glob('*.png')) if self.good_dir.exists() else []
        self.defect_files = list(self.defect_dir.glob('*.png')) if self.defect_dir and self.defect_dir.exists() else []
        
        # Create file list with labels
        self.files = []
        self.labels = []
        
        # Add good samples (label 0)
        for file in self.good_files:
            self.files.append((file, 0))  # 0 = normal
            self.labels.append(0)
        
        # Add defect samples (label 1) for test split
        if split == 'test' and self.defect_files:
            for file in self.defect_files:
                self.files.append((file, 1))  # 1 = anomaly
                self.labels.append(1)
        
        print(f"📊 {category} {split}: {len(self.files)} samples")
        print(f"   Normal: {len(self.good_files)}")
        if split == 'test':
            print(f"   Anomaly: {len(self.defect_files)}")
    
    def _download_dataset(self):
        """Check for MVTec AD dataset in Google Drive or local."""
        # Setup data_dir first
        self.data_dir = self.root_dir / self.category / self.split
        
        # First check if dataset exists in current location
        if self.data_dir.exists():
            print(f"✅ Dataset found at {self.root_dir}")
            return
        
        # Check Google Drive path
        drive_path = Path("/content/drive/MyDrive/MVTec_AD")
        if drive_path.exists():
            print(f"✅ Dataset found in Google Drive at {drive_path}")
            # Update root_dir to use Drive path
            self.root_dir = drive_path
            self.data_dir = self.root_dir / self.category / self.split
            return
        
        print("❌ Dataset not found. Please ensure MVTec_AD is uploaded to Google Drive.")
        print("📁 Expected path: /content/drive/MyDrive/MVTec_AD")
        raise FileNotFoundError("MVTec AD dataset not found in Drive or local directory")
        
        # Create directory
        self.root_dir.mkdir(parents=True, exist_ok=True)
        
        # Download URL (you would need to provide the actual download link)
        # For now, we'll create a placeholder
        print("⚠️  Please download MVTec AD dataset manually:")
        print("   1. Visit: https://www.mvtec.com/company/research/datasets/mvtec-ad/")
        print("   2. Download the dataset")
        print("   3. Extract to the data directory")
        
        # For Colab, we can download directly:
        self._download_mvtec_colab()
    
    def _download_mvtec_colab(self):
        """Download MVTec dataset directly in Colab."""
        try:
            # Try to download from a public mirror or create synthetic data
            print("🔄 Creating synthetic MVTec-like dataset for testing...")
            self._create_synthetic_dataset()
        except Exception as e:
            print(f"❌ Download failed: {e}")
            print("📝 Please download MVTec AD dataset manually")
    
    def _create_synthetic_dataset(self):
        """Create synthetic dataset for testing purposes."""
        # Create synthetic data structure
        for category in self.categories[:3]:  # Use first 3 categories for testing
            category_dir = self.root_dir / category
            
            for split in ['train', 'test']:
                split_dir = category_dir / split
                good_dir = split_dir / 'good'
                good_dir.mkdir(parents=True, exist_ok=True)
                
                # Create synthetic images
                num_samples = 100 if split == 'train' else 50
                for i in range(num_samples):
                    # Create synthetic image
                    img = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
                    
                    # Add some structure to make it look more realistic
                    if category == 'bottle':
                        # Add bottle-like structure
                        cv2.rectangle(img, (100, 50), (156, 200), (255, 255, 255), -1)
                    elif category == 'cable':
                        # Add cable-like structure
                        cv2.line(img, (50, 128), (206, 128), (255, 255, 255), 10)
                    
                    # Save image
                    img_path = good_dir / f"{i:04d}.png"
                    cv2.imwrite(str(img_path), img)
                
                # Add some defect samples for test
                if split == 'test':
                    defect_dir = split_dir / 'defect'
                    defect_dir.mkdir(parents=True, exist_ok=True)
                    
                    for i in range(10):  # 10 defect samples
                        img = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
                        
                        # Add defect (random noise patch)
                        x, y = np.random.randint(50, 200, 2)
                        cv2.rectangle(img, (x, y), (x+30, y+30), (255, 0, 0), -1)
                        
                        img_path = defect_dir / f"defect_{i:04d}.png"
                        cv2.imwrite(str(img_path), img)
        
        print("✅ Synthetic dataset created successfully!")
    
    def __len__(self):
        return len(self.files)
    
    def __getitem__(self, idx):
        file_path, label = self.files[idx]
        
        # Load image
        image = Image.open(file_path).convert('RGB')
        
        # Apply transforms
        if self.transform:
            image = self.transform(image)
        
        # Create target (same as input for reconstruction-based methods)
        target = image.clone()
        
        return image, target, label
    
    def get_class_distribution(self):
        """Get class distribution."""
        unique, counts = np.unique(self.labels, return_counts=True)
        return dict(zip(unique, counts))


class AnomalyDataset(Dataset):
    """
    Generic anomaly detection dataset wrapper.
    Supports any image dataset with normal/anomaly labels.
    """
    
    def __init__(self, data_dir: str, split: str = 'train', 
                 transform=None, category: str = None):
        """
        Initialize anomaly dataset.
        
        Args:
            data_dir: Dataset directory
            split: 'train' or 'test'
            transform: Image transforms
            category: Specific category (optional)
        """
        self.data_dir = Path(data_dir)
        self.split = split
        self.transform = transform
        self.category = category
        
        # Setup paths
        if category:
            self.data_dir = self.data_dir / category
        
        # Get file list
        self.files = []
        self.labels = []
        
        # Look for images in the directory
        image_extensions = ['.png', '.jpg', '.jpeg', '.bmp', '.tiff']
        
        for ext in image_extensions:
            files = list(self.data_dir.rglob(f'*{ext}'))
            self.files.extend(files)
        
        # Assign labels based on directory structure
        for file in self.files:
            # Check for anomaly folders in MVTec AD structure
            if any(anomaly_type in str(file) for anomaly_type in ['broken_large', 'broken_small', 'contamination', 'defect', 'anomaly']):
                self.labels.append(1)  # Anomaly
            else:
                self.labels.append(0)  # Normal
        
        print(f"📊 Loaded {len(self.files)} images from {self.data_dir}")
        print(f"   Normal: {self.labels.count(0)}")
        print(f"   Anomaly: {self.labels.count(1)}")
    
    def __len__(self):
        return len(self.files)
    
    def __getitem__(self, idx):
        file_path = self.files[idx]
        label = self.labels[idx]
        
        # Load image
        image = Image.open(file_path).convert('RGB')
        
        # Apply transforms
        if self.transform:
            image = self.transform(image)
        
        # Create target (same as input)
        target = image.clone()
        
        return image, target, label


def create_mvtec_transforms(image_size: int = 256, use_augmentation: bool = True):
    """
    Create transforms for MVTec dataset.
    
    Args:
        image_size: Target image size
        use_augmentation: Whether to use data augmentation
    
    Returns:
        train_transforms, val_transforms
    """
    if use_augmentation:
        train_transforms = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
    else:
        train_transforms = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
    
    val_transforms = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])
    ])
    
    return train_transforms, val_transforms


def create_dataloaders(dataset_class, data_dir: str, category: str = 'bottle',
                      batch_size: int = 8, num_workers: int = 4,
                      image_size: int = 256, use_augmentation: bool = True):
    """
    Create training and validation dataloaders.
    
    Args:
        dataset_class: Dataset class to use
        data_dir: Dataset directory
        category: Category to train on
        batch_size: Batch size
        num_workers: Number of workers
        image_size: Image size
        use_augmentation: Whether to use augmentation
    
    Returns:
        train_loader, val_loader
    """
    # Create transforms
    train_transforms, val_transforms = create_mvtec_transforms(
        image_size=image_size, use_augmentation=use_augmentation
    )
    
    # Create datasets
    train_dataset = dataset_class(
        root_dir=data_dir,
        category=category,
        split='train',
        transform=train_transforms,
        download=True
    )
    
    val_dataset = dataset_class(
        root_dir=data_dir,
        category=category,
        split='test',
        transform=val_transforms,
        download=True
    )
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return train_loader, val_loader


def visualize_dataset_samples(dataset, num_samples: int = 8, save_path: str = None):
    """
    Visualize dataset samples.
    
    Args:
        dataset: Dataset to visualize
        num_samples: Number of samples to show
        save_path: Path to save visualization
    """
    fig, axes = plt.subplots(2, num_samples//2, figsize=(15, 6))
    axes = axes.flatten()
    
    for i in range(num_samples):
        if i < len(dataset):
            image, target, label = dataset[i]
            
            # Convert tensor to numpy for visualization
            if isinstance(image, torch.Tensor):
                image = image.permute(1, 2, 0).numpy()
                # Denormalize
                image = image * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406])
                image = np.clip(image, 0, 1)
            
            axes[i].imshow(image)
            axes[i].set_title(f"Label: {label}")
            axes[i].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()


# Colab-specific utilities
def setup_colab_environment():
    """Setup environment for Google Colab with Google Drive mounting."""
    print("🚀 Setting up Colab environment...")
    
    # Mount Google Drive
    try:
        from google.colab import drive
        drive.mount('/content/drive')
        print("✅ Google Drive mounted successfully")
    except ImportError:
        print("⚠️  Not running in Colab. Google Drive mounting skipped.")
    except Exception as e:
        print(f"⚠️  Drive mounting failed: {e}")
        print("📁 Using local directory instead")
    
    # Check GPU
    import torch
    if torch.cuda.is_available():
        print(f"🎮 GPU: {torch.cuda.get_device_name(0)}")
        print(f"💾 GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f}GB")
    else:
        print("⚠️  No GPU detected. Using CPU.")
    
    # Check for MVTec_AD in Drive
    drive_path = Path('/content/drive/MyDrive/MVTec_AD')
    if drive_path.exists():
        print(f"✅ Found MVTec_AD dataset in Drive: {drive_path}")
        return drive_path
    else:
        print(f"❌ MVTec_AD not found in Drive at: {drive_path}")
        print("📁 Please ensure MVTec_AD folder is uploaded to Google Drive")
        
        # Create local data directory as fallback
        data_dir = Path('/content/fastprotoad_data')
        data_dir.mkdir(exist_ok=True)
        print(f"📁 Using local data directory: {data_dir}")
        return data_dir


def download_mvtec_colab():
    """Download MVTec dataset in Colab."""
    print("📥 Downloading MVTec AD dataset for Colab...")
    
    # This would be the actual download implementation
    # For now, we'll create synthetic data
    data_dir = setup_colab_environment()
    
    # Create synthetic dataset
    dataset = MVTecDataset(
        root_dir=str(data_dir),
        category='bottle',
        split='train',
        download=True
    )
    
    return data_dir 
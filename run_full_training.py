#!/usr/bin/env python3
"""
Run Full 15 Epochs Training

This script runs the improved anomaly detection for full 15 epochs.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import numpy as np
from tqdm import tqdm
import os
import sys
from sklearn.metrics import roc_auc_score
import matplotlib.pyplot as plt
from PIL import Image
import glob
from efficientnet_pytorch import EfficientNet

sys.path.append('.')
from src.datasets import create_mvtec_transforms

class ImprovedAnomalyDataset(Dataset):
    def __init__(self, data_dir, split='train', transform=None, category='bottle'):
        self.data_dir = data_dir
        self.split = split
        self.transform = transform
        self.category = category
        
        # Collect normal and anomaly files
        self.normal_files = []
        self.anomaly_files = []
        self.mask_files = []
        self.labels = []
        
        # Normal images
        normal_dir = os.path.join(data_dir, category, split, 'good')
        if os.path.exists(normal_dir):
            normal_files = glob.glob(os.path.join(normal_dir, '*.png'))
            self.normal_files.extend(normal_files)
            self.labels.extend([0] * len(normal_files))
            self.mask_files.extend([None] * len(normal_files))
        
        # Anomaly images (only for test split)
        if split == 'test':
            anomaly_dir = os.path.join(data_dir, category, split)
            anomaly_categories = [d for d in os.listdir(anomaly_dir) if d != 'good']
            
            for anomaly_cat in anomaly_categories:
                anomaly_files = glob.glob(os.path.join(anomaly_dir, anomaly_cat, '*.png'))
                self.anomaly_files.extend(anomaly_files)
                self.labels.extend([1] * len(anomaly_files))
                
                # Find corresponding mask files
                for anomaly_file in anomaly_files:
                    mask_file = anomaly_file.replace('test', 'ground_truth')
                    mask_file = mask_file.replace('.png', '_mask.png')
                    self.mask_files.append(mask_file)
        
        # Combine all files
        self.all_files = self.normal_files + self.anomaly_files
        
        print(f"📊 {category} {split}: {len(self.normal_files)} normal, {len(self.anomaly_files)} anomaly")
    
    def __len__(self):
        return len(self.all_files)
    
    def __getitem__(self, idx):
        image_file = self.all_files[idx]
        label = self.labels[idx]
        mask_file = self.mask_files[idx]
        
        # Load image
        image = Image.open(image_file).convert('RGB')
        if self.transform:
            image = self.transform(image)
        
        # Create proper target: binary mask based on label
        if label == 0:  # Normal
            target = torch.zeros(1, image.shape[1], image.shape[2])
        else:  # Anomaly
            if mask_file and os.path.exists(mask_file):
                mask = Image.open(mask_file).convert('L')
                mask = mask.resize((image.shape[2], image.shape[1]), Image.NEAREST)
                target = torch.from_numpy(np.array(mask)).float() / 255.0
                target = target.unsqueeze(0)
            else:
                target = torch.ones(1, image.shape[1], image.shape[2])
        
        return image, target, label

class ImprovedAnomalyModel(nn.Module):
    def __init__(self, backbone='efficientnet-b0'):
        super().__init__()
        self.backbone = EfficientNet.from_pretrained(backbone)
        self.backbone._fc = nn.Identity()
        
        # Feature extractor
        self.feature_extractor = nn.Sequential(
            nn.Conv2d(1280, 512, 1),
            nn.BatchNorm2d(512),
            nn.ReLU(),
            nn.Conv2d(512, 256, 1),
            nn.BatchNorm2d(256),
            nn.ReLU()
        )
        
        # Attention mechanism
        self.attention = nn.Sequential(
            nn.Conv2d(256, 128, 1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.Conv2d(128, 256, 1),
            nn.Sigmoid()
        )
        
        # Anomaly head (deeper)
        self.anomaly_head = nn.Sequential(
            nn.Conv2d(256, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.Conv2d(128, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 1, 1),
            nn.Sigmoid()
        )
        
        # Global classifier (deeper)
        self.global_classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        features = self.backbone.extract_features(x)
        processed_features = self.feature_extractor(features)
        
        # Attention mechanism
        attention_weights = self.attention(processed_features)
        attended_features = processed_features * attention_weights
        
        # Anomaly map
        anomaly_map = self.anomaly_head(attended_features)
        anomaly_map = F.interpolate(anomaly_map, size=x.shape[2:], mode='bilinear', align_corners=False)
        
        # Global score
        global_score = self.global_classifier(processed_features)
        
        return anomaly_map, global_score

def focal_loss(pred, target, alpha=0.25, gamma=2.0):
    """Focal loss for better handling of class imbalance."""
    ce_loss = F.binary_cross_entropy(pred, target, reduction='none')
    pt = torch.exp(-ce_loss)
    focal_loss = alpha * (1 - pt) ** gamma * ce_loss
    return focal_loss.mean()

def improved_loss(pixel_output, global_output, pixel_targets, global_targets):
    pixel_loss = focal_loss(pixel_output, pixel_targets)
    global_loss = focal_loss(global_output, global_targets)
    total_loss = pixel_loss + 0.2 * global_loss
    return total_loss, pixel_loss, global_loss

def full_training():
    # Setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🚀 Using device: {device}")
    
    # Data
    data_dir = '/content/drive/MyDrive/MVTec_AD'
    category = 'bottle'
    train_transforms, val_transforms = create_mvtec_transforms()
    
    train_dataset = ImprovedAnomalyDataset(data_dir, 'train', train_transforms, category)
    val_dataset = ImprovedAnomalyDataset(data_dir, 'test', val_transforms, category)
    
    train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False, num_workers=2)
    
    # Model
    model = ImprovedAnomalyModel().to(device)
    
    # Optimizer and scheduler
    optimizer = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=50, eta_min=1e-6)
    
    # Training
    num_epochs = 50
    print(f"\n🎯 Training for FULL {num_epochs} epochs (no early stopping)...")
    
    best_global_auc = 0
    best_val_loss = float('inf')
    training_history = {
        'train_loss': [], 'val_loss': [], 'pixel_auc': [], 'global_auc': [], 'lr': []
    }
    
    for epoch in range(num_epochs):
        # Training
        model.train()
        train_losses = []
        
        pbar = tqdm(train_loader, desc=f"📚 Epoch {epoch+1}/{num_epochs} Training")
        for batch_idx, (images, targets, labels) in enumerate(pbar):
            images = images.to(device)
            targets = targets.to(device)
            labels = labels.float().to(device)
            
            optimizer.zero_grad()
            
            pixel_output, global_output = model(images)
            total_loss, pixel_loss, global_loss = improved_loss(pixel_output, global_output, targets, labels.unsqueeze(1))
            
            total_loss.backward()
            optimizer.step()
            
            train_losses.append(total_loss.item())
            pbar.set_postfix({'Loss': f'{total_loss.item():.4f}'})
        
        # Validation
        model.eval()
        val_losses = []
        all_pixel_preds = []
        all_pixel_targets = []
        all_global_preds = []
        all_global_targets = []
        
        with torch.no_grad():
            pbar = tqdm(val_loader, desc=f"📚 Epoch {epoch+1}/{num_epochs} Validation")
            for images, targets, labels in pbar:
                images = images.to(device)
                targets = targets.to(device)
                labels = labels.float().to(device)
                
                pixel_output, global_output = model(images)
                total_loss, pixel_loss, global_loss = improved_loss(pixel_output, global_output, targets, labels.unsqueeze(1))
                
                val_losses.append(total_loss.item())
                
                # Collect predictions for AUROC
                all_pixel_preds.extend(pixel_output.cpu().numpy().flatten())
                all_pixel_targets.extend(targets.cpu().numpy().flatten())
                all_global_preds.extend(global_output.cpu().numpy().flatten())
                all_global_targets.extend(labels.cpu().numpy())
                
                pbar.set_postfix({'Loss': f'{total_loss.item():.4f}'})
        
        # Calculate metrics
        train_loss = np.mean(train_losses)
        val_loss = np.mean(val_losses)
        
        pixel_auc = roc_auc_score(all_pixel_targets, all_pixel_preds)
        global_auc = roc_auc_score(all_global_targets, all_global_preds)
        
        # Save best model
        if global_auc > best_global_auc:
            best_global_auc = global_auc
            torch.save(model.state_dict(), f'best_model_{category}.pth')
            print(f"💾 Saved best model (higher AUROC)")
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), f'best_model_loss_{category}.pth')
            print(f"💾 Saved best model (lower loss)")
        
        # Update learning rate
        scheduler.step()
        current_lr = scheduler.get_last_lr()[0]
        
        # Print results
        print(f"📊 Train Loss: {train_loss:.4f}")
        print(f"📊 Val Loss: {val_loss:.4f}")
        print(f"🎯 Pixel AUROC: {pixel_auc:.4f}")
        print(f"🎯 Global AUROC: {global_auc:.4f}")
        print(f"📊 Learning Rate: {current_lr:.6f}")
        
        if global_auc > 0.95:
            print(f"🎉 OUTSTANDING performance!")
        elif global_auc > 0.8:
            print(f"🎉 Excellent performance achieved!")
        elif global_auc > 0.7:
            print(f"🎉 Good performance achieved!")
        
        # Store history
        training_history['train_loss'].append(train_loss)
        training_history['val_loss'].append(val_loss)
        training_history['pixel_auc'].append(pixel_auc)
        training_history['global_auc'].append(global_auc)
        training_history['lr'].append(current_lr)
    
    print(f"✅ Improved training completed!")
    
    # Plot results
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    fig.suptitle(f'FastProtoAD Training Results - {category.upper()}', fontsize=16)
    
    # Loss curves
    axes[0, 0].plot(training_history['train_loss'], label='Train Loss')
    axes[0, 0].plot(training_history['val_loss'], label='Val Loss')
    axes[0, 0].set_title('Loss Curves')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True)
    
    # AUROC curves
    axes[0, 1].plot(training_history['pixel_auc'], label='Pixel AUROC', color='blue')
    axes[0, 1].plot(training_history['global_auc'], label='Global AUROC', color='red')
    axes[0, 1].set_title('AUROC Curves')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('AUROC')
    axes[0, 1].legend()
    axes[0, 1].grid(True)
    
    # Learning rate
    axes[0, 2].plot(training_history['lr'], label='Learning Rate', color='green')
    axes[0, 2].set_title('Learning Rate Schedule')
    axes[0, 2].set_xlabel('Epoch')
    axes[0, 2].set_ylabel('Learning Rate')
    axes[0, 2].legend()
    axes[0, 2].grid(True)
    
    # Final metrics
    axes[1, 0].bar(['Pixel AUROC', 'Global AUROC'], 
                   [training_history['pixel_auc'][-1], training_history['global_auc'][-1]],
                   color=['blue', 'red'])
    axes[1, 0].set_title('Final AUROC Scores')
    axes[1, 0].set_ylabel('AUROC')
    axes[1, 0].grid(True)
    
    # Loss comparison
    axes[1, 1].bar(['Train Loss', 'Val Loss'], 
                   [training_history['train_loss'][-1], training_history['val_loss'][-1]],
                   color=['orange', 'purple'])
    axes[1, 1].set_title('Final Loss Values')
    axes[1, 1].set_ylabel('Loss')
    axes[1, 1].grid(True)
    
    # Performance summary
    summary_text = f"""
    Final Results:
    - Best Global AUROC: {max(training_history['global_auc']):.4f}
    - Best Pixel AUROC: {max(training_history['pixel_auc']):.4f}
    - Best Val Loss: {min(training_history['val_loss']):.4f}
    - Final Global AUROC: {training_history['global_auc'][-1]:.4f}
    - Final Pixel AUROC: {training_history['pixel_auc'][-1]:.4f}
    """
    axes[1, 2].text(0.1, 0.5, summary_text, transform=axes[1, 2].transAxes, 
                    fontsize=10, verticalalignment='center', fontfamily='monospace')
    axes[1, 2].set_title('Performance Summary')
    axes[1, 2].axis('off')
    
    plt.tight_layout()
    plt.savefig(f'full_training_results_{category}.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    return training_history

def main():
    full_training()

if __name__ == "__main__":
    main() 
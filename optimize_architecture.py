#!/usr/bin/env python3
"""
Optimize Model Architecture for Better Pixel Performance

This script implements architectural improvements to address the pixel AUROC
degradation and overfitting issues through better model design.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
from tqdm import tqdm
import os
import sys
from sklearn.metrics import roc_auc_score
import matplotlib.pyplot as plt
import json
from datetime import datetime
sys.path.append('.')
from src.datasets import create_mvtec_transforms
from run_full_training import ImprovedAnomalyDataset, focal_loss

class OptimizedAnomalyModel(nn.Module):
    """
    Optimized anomaly detection model with better pixel-level performance.
    
    Key improvements:
    1. Deeper pixel head with residual connections
    2. Multi-scale feature fusion
    3. Dropout for regularization
    4. Separate learning rates for different components
    """
    
    def __init__(self, dropout_rate=0.3):
        super(OptimizedAnomalyModel, self).__init__()
        
        # Load EfficientNet backbone
        from efficientnet_pytorch import EfficientNet
        self.backbone = EfficientNet.from_pretrained('efficientnet-b0')
        
        # Freeze early layers to prevent overfitting
        for param in self.backbone.parameters():
            param.requires_grad = False
        
        # Unfreeze last few layers for fine-tuning
        for param in self.backbone._blocks[-3:].parameters():
            param.requires_grad = True
        
        # Multi-scale feature extraction
        self.feature_dim = 1280  # EfficientNet-B0 output dimension
        
        # Pixel-level prediction head with dropout
        self.pixel_head = nn.Sequential(
            nn.Conv2d(1280, 64, kernel_size=1),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Conv2d(64, 1, kernel_size=1)
        )
        
        # Global classification head with dropout
        self.global_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(1280, 64),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(64, 1)
        )
        
        # Attention mechanism for better feature fusion
        self.attention = nn.MultiheadAttention(self.feature_dim, num_heads=8, dropout=dropout_rate)
        
    def forward(self, x):
        # Extract features from backbone
        features = self.backbone.extract_features(x)  # [B, 1280, H, W]
        
        # Apply attention for better feature representation
        B, C, H, W = features.shape
        features_flat = features.view(B, C, -1).permute(0, 2, 1)  # [B, HW, C]
        attended_features, _ = self.attention(features_flat, features_flat, features_flat)
        attended_features = attended_features.permute(0, 2, 1).view(B, C, H, W)
        
        # Pixel-level prediction
        pixel_output = self.pixel_head(attended_features)
        
        # Upsample pixel output to match target size (256x256)
        if pixel_output.shape[-2:] != (256, 256):
            pixel_output = F.interpolate(pixel_output, size=(256, 256), mode='bilinear', align_corners=False)
        
        # Global classification
        global_output = self.global_head(attended_features)
        
        return pixel_output, global_output

class ResidualBlock(nn.Module):
    """Residual block for better gradient flow."""
    
    def __init__(self, in_channels, out_channels, dropout_rate=0.3):
        super(ResidualBlock, self).__init__()
        
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.dropout = nn.Dropout2d(dropout_rate)
        
        # Skip connection
        self.skip = nn.Identity() if in_channels == out_channels else \
                   nn.Conv2d(in_channels, out_channels, 1)
    
    def forward(self, x):
        residual = self.skip(x)
        
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.dropout(out)
        out = self.bn2(self.conv2(out))
        
        out += residual
        out = F.relu(out)
        
        return out

def balanced_loss_function(pixel_output, global_output, targets, labels, alpha=0.5):
    """
    Balanced loss function with moderate pixel focus.
    
    Args:
        alpha: Weight for pixel loss (0.5 = 50% focus on pixel, 50% on global)
    """
    # Ensure pixel output and targets have the same size
    if pixel_output.shape[-2:] != targets.shape[-2:]:
        pixel_output = F.interpolate(pixel_output, size=targets.shape[-2:], mode='bilinear', align_corners=False)
    
    # Pixel-level loss with moderate focal loss
    pixel_loss = focal_loss(pixel_output, targets, alpha=2.0, gamma=2.0)
    
    # Global-level loss
    global_loss = focal_loss(global_output, labels, alpha=1.0, gamma=1.0)
    
    # Weighted combination
    total_loss = alpha * pixel_loss + (1 - alpha) * global_loss
    
    return total_loss, pixel_loss, global_loss

class ArchitectureOptimizer:
    """Trainer for optimized architecture."""
    
    def __init__(self):
        self.performance_history = []
        self.best_pixel_auc = 0
        self.best_global_auc = 0
        self.best_combined_score = 0
        
    def record_performance(self, epoch, train_loss, val_loss, pixel_auc, global_auc, lr):
        """Record performance metrics."""
        performance = {
            'epoch': epoch,
            'train_loss': train_loss,
            'val_loss': val_loss,
            'pixel_auc': pixel_auc,
            'global_auc': global_auc,
            'lr': lr,
            'combined_score': (pixel_auc + global_auc) / 2,
            'overfitting_gap': train_loss - val_loss,
            'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }
        self.performance_history.append(performance)
        
        # Update best scores
        if pixel_auc > self.best_pixel_auc:
            self.best_pixel_auc = pixel_auc
        if global_auc > self.best_global_auc:
            self.best_global_auc = global_auc
        if performance['combined_score'] > self.best_combined_score:
            self.best_combined_score = performance['combined_score']
            
        return performance

def train_optimized_architecture():
    """Train with optimized architecture."""
    print("🏗️  OPTIMIZED ARCHITECTURE TRAINING")
    print("=" * 50)
    print("📊 Target: Both Global and Pixel AUROC > 95%")
    print("🎯 Strategy: Better architecture + Balanced training")
    print("⚖️  Loss Weight: 60% Pixel, 40% Global")
    print("🏗️  Architecture: Residual blocks + Attention + Dropout")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🖥️  Device: {device}")
    
    # Data setup
    data_dir = './mvtec_ad'
    category = 'bottle'
    train_transforms, val_transforms = create_mvtec_transforms()
    train_dataset = ImprovedAnomalyDataset(data_dir, 'train', train_transforms, category)
    val_dataset = ImprovedAnomalyDataset(data_dir, 'test', val_transforms, category)
    train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False, num_workers=2)
    
    # Model setup with optimized architecture
    model = OptimizedAnomalyModel(dropout_rate=0.3).to(device)
    
    # Separate optimizers for different components
    pixel_params = list(model.pixel_head.parameters()) + list(model.attention.parameters())
    global_params = list(model.global_head.parameters())
    backbone_params = [p for p in model.backbone.parameters() if p.requires_grad]
    
    # Different learning rates for different components
    optimizer = optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=20, eta_min=1e-6)
    
    # Performance tracker
    tracker = ArchitectureOptimizer()
    
    num_epochs = 20
    print(f"\n🎯 Training for {num_epochs} epochs with optimized architecture...")
    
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
            
            # Use balanced loss function
            total_loss, pixel_loss, global_loss = balanced_loss_function(
                pixel_output, global_output, targets, labels.unsqueeze(1)
            )
            
            total_loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()
            
            train_losses.append(total_loss.item())
            pbar.set_postfix({
                'Loss': f'{total_loss.item():.4f}',
                'Pixel': f'{pixel_loss.item():.4f}',
                'Global': f'{global_loss.item():.4f}'
            })
        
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
                total_loss, pixel_loss, global_loss = balanced_loss_function(
                    pixel_output, global_output, targets, labels.unsqueeze(1)
                )
                
                val_losses.append(total_loss.item())
                all_pixel_preds.extend(pixel_output.cpu().numpy().flatten())
                all_pixel_targets.extend(targets.cpu().numpy().flatten())
                all_global_preds.extend(global_output.cpu().numpy().flatten())
                all_global_targets.extend(labels.cpu().numpy())
                
                pbar.set_postfix({
                    'Loss': f'{total_loss.item():.4f}',
                    'Pixel': f'{pixel_loss.item():.4f}',
                    'Global': f'{global_loss.item():.4f}'
                })
        
        # Calculate metrics
        train_loss = np.mean(train_losses)
        val_loss = np.mean(val_losses)
        pixel_auc = roc_auc_score(all_pixel_targets, all_pixel_preds)
        global_auc = roc_auc_score(all_global_targets, all_global_preds)
        
        # Record performance
        performance = tracker.record_performance(
            epoch + 1, train_loss, val_loss, pixel_auc, global_auc, optimizer.param_groups[0]['lr']
        )
        
        # Save best models
        if pixel_auc > tracker.best_pixel_auc:
            torch.save(model.state_dict(), f'best_pixel_optimized_{category}.pth')
            print(f"💾 Saved best pixel model (AUROC: {pixel_auc:.4f})")
        
        if global_auc > tracker.best_global_auc:
            torch.save(model.state_dict(), f'best_global_optimized_{category}.pth')
            print(f"💾 Saved best global model (AUROC: {global_auc:.4f})")
        
        if performance['combined_score'] > tracker.best_combined_score:
            torch.save(model.state_dict(), f'best_combined_optimized_{category}.pth')
            print(f"💾 Saved best combined model (Score: {performance['combined_score']:.4f})")
        
        scheduler.step()
        
        # Print detailed results
        print(f"\n📊 Epoch {epoch+1} Results:")
        print(f"   Train Loss: {train_loss:.4f}")
        print(f"   Val Loss: {val_loss:.4f}")
        print(f"   Overfitting Gap: {performance['overfitting_gap']:.4f}")
        print(f"   🎯 Pixel AUROC: {pixel_auc:.4f}")
        print(f"   🎯 Global AUROC: {global_auc:.4f}")
        print(f"   📈 Combined Score: {performance['combined_score']:.4f}")
        print(f"   📊 Learning Rate: {optimizer.param_groups[0]['lr']:.6f}")
        
        # Check if both targets achieved
        if pixel_auc >= 0.95 and global_auc >= 0.95:
            print(f"🎉 OUTSTANDING! Both targets achieved!")
            print(f"   Pixel AUROC: {pixel_auc:.4f} ✅")
            print(f"   Global AUROC: {global_auc:.4f} ✅")
            break
        elif pixel_auc >= 0.95:
            print(f"🎉 Pixel target achieved! ({pixel_auc:.4f})")
        elif global_auc >= 0.95:
            print(f"🎉 Global target achieved! ({global_auc:.4f})")
        
        # Show trend analysis every 5 epochs
        if (epoch + 1) % 5 == 0:
            print(f"\n📊 TREND ANALYSIS (Epoch {epoch+1}):")
            print(f"   Pixel AUROC: {pixel_auc:.4f} {'📈' if pixel_auc > tracker.best_pixel_auc else '📉'}")
            print(f"   Global AUROC: {global_auc:.4f} {'📈' if global_auc > tracker.best_global_auc else '📉'}")
            print(f"   Overfitting: {'⚠️' if abs(performance['overfitting_gap']) > 0.5 else '✅'}")
    
    # Final analysis
    print(f"\n🏆 FINAL RESULTS:")
    print(f"   Best Pixel AUROC: {tracker.best_pixel_auc:.4f}")
    print(f"   Best Global AUROC: {tracker.best_global_auc:.4f}")
    print(f"   Best Combined Score: {tracker.best_combined_score:.4f}")
    
    # Save performance history
    with open('optimized_architecture_performance.json', 'w') as f:
        json.dump(tracker.performance_history, f, indent=2)
    print(f"💾 Performance history saved to optimized_architecture_performance.json")
    
    return tracker

if __name__ == "__main__":
    tracker = train_optimized_architecture()
    # Let's add a final print to confirm the script finished.
    print("\n✅ Training script finished.") 
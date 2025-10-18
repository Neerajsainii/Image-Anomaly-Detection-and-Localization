#!/usr/bin/env python3
"""
Performance Tracking and Improvement Script

This script tracks both Global and Pixel AUROC performance
and implements strategies to improve pixel-level detection.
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
from run_full_training import ImprovedAnomalyDataset, ImprovedAnomalyModel, focal_loss, improved_loss

class PerformanceTracker:
    """Track and analyze performance improvements."""
    
    def __init__(self):
        self.performance_history = []
        self.best_global_auc = 0
        self.best_pixel_auc = 0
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
            'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }
        self.performance_history.append(performance)
        
        # Update best scores
        if global_auc > self.best_global_auc:
            self.best_global_auc = global_auc
        if pixel_auc > self.best_pixel_auc:
            self.best_pixel_auc = pixel_auc
        if performance['combined_score'] > self.best_combined_score:
            self.best_combined_score = performance['combined_score']
            
        return performance
    
    def analyze_trends(self):
        """Analyze performance trends."""
        if len(self.performance_history) < 2:
            return "Insufficient data for trend analysis"
            
        recent = self.performance_history[-5:]  # Last 5 epochs
        
        pixel_trend = "📈" if recent[-1]['pixel_auc'] > recent[0]['pixel_auc'] else "📉"
        global_trend = "📈" if recent[-1]['global_auc'] > recent[0]['global_auc'] else "📉"
        
        analysis = f"""
📊 PERFORMANCE TREND ANALYSIS:
{'='*50}
🎯 Pixel AUROC: {recent[-1]['pixel_auc']:.4f} {pixel_trend}
🎯 Global AUROC: {recent[-1]['global_auc']:.4f} {global_trend}
📈 Combined Score: {recent[-1]['combined_score']:.4f}

🏆 BEST ACHIEVED:
   Pixel AUROC: {self.best_pixel_auc:.4f}
   Global AUROC: {self.best_global_auc:.4f}
   Combined Score: {self.best_combined_score:.4f}

🎯 TARGET: Both > 95%
   Current Gap: Pixel {95 - recent[-1]['pixel_auc']*100:.1f}%, Global {95 - recent[-1]['global_auc']*100:.1f}%
"""
        return analysis
    
    def save_history(self, filename='performance_history.json'):
        """Save performance history to file."""
        with open(filename, 'w') as f:
            json.dump(self.performance_history, f, indent=2)
        print(f"💾 Performance history saved to {filename}")
    
    def plot_performance(self, save_path='performance_tracking.png'):
        """Plot performance over time."""
        if len(self.performance_history) < 2:
            print("❌ Need more data points to plot")
            return
            
        epochs = [p['epoch'] for p in self.performance_history]
        pixel_aucs = [p['pixel_auc'] for p in self.performance_history]
        global_aucs = [p['global_auc'] for p in self.performance_history]
        combined_scores = [p['combined_score'] for p in self.performance_history]
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('Performance Tracking - Both Global and Pixel AUROC', fontsize=16)
        
        # AUROC Progress
        axes[0, 0].plot(epochs, pixel_aucs, 'b-o', label='Pixel AUROC', linewidth=2)
        axes[0, 0].plot(epochs, global_aucs, 'r-s', label='Global AUROC', linewidth=2)
        axes[0, 0].axhline(y=0.95, color='g', linestyle='--', label='95% Target')
        axes[0, 0].set_title('AUROC Progress')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('AUROC')
        axes[0, 0].legend()
        axes[0, 0].grid(True)
        
        # Combined Score
        axes[0, 1].plot(epochs, combined_scores, 'g-^', linewidth=2)
        axes[0, 1].axhline(y=0.95, color='g', linestyle='--', label='95% Target')
        axes[0, 1].set_title('Combined Score (Pixel + Global) / 2')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Combined Score')
        axes[0, 1].legend()
        axes[0, 1].grid(True)
        
        # Loss Curves
        train_losses = [p['train_loss'] for p in self.performance_history]
        val_losses = [p['val_loss'] for p in self.performance_history]
        axes[1, 0].plot(epochs, train_losses, 'b-', label='Train Loss')
        axes[1, 0].plot(epochs, val_losses, 'r-', label='Val Loss')
        axes[1, 0].set_title('Loss Curves')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Loss')
        axes[1, 0].legend()
        axes[1, 0].grid(True)
        
        # Learning Rate
        lrs = [p['lr'] for p in self.performance_history]
        axes[1, 1].plot(epochs, lrs, 'purple', linewidth=2)
        axes[1, 1].set_title('Learning Rate Schedule')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('Learning Rate')
        axes[1, 1].grid(True)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        print(f"📊 Performance plot saved to {save_path}")

def improved_loss_with_pixel_focus(pixel_output, global_output, targets, labels, alpha=0.7):
    """
    Improved loss function with focus on pixel-level detection.
    
    Args:
        alpha: Weight for pixel loss (0.7 = 70% focus on pixel, 30% on global)
    """
    # Pixel-level loss (Focal Loss for better pixel detection)
    pixel_loss = focal_loss(pixel_output, targets, alpha=2.0, gamma=2.0)
    
    # Global-level loss
    global_loss = focal_loss(global_output, labels, alpha=1.0, gamma=1.0)
    
    # Weighted combination with focus on pixel
    total_loss = alpha * pixel_loss + (1 - alpha) * global_loss
    
    return total_loss, pixel_loss, global_loss

def train_with_pixel_focus():
    """Train with focus on improving pixel AUROC."""
    print("🎯 TRAINING WITH PIXEL FOCUS")
    print("=" * 50)
    print("📊 Target: Both Global and Pixel AUROC > 95%")
    print("🎯 Strategy: Enhanced pixel-level loss function")
    print("⚖️  Loss Weight: 70% Pixel, 30% Global")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🖥️  Device: {device}")
    
    # Data setup
    data_dir = '/content/drive/MyDrive/MVTec_AD'
    category = 'bottle'
    train_transforms, val_transforms = create_mvtec_transforms()
    train_dataset = ImprovedAnomalyDataset(data_dir, 'train', train_transforms, category)
    val_dataset = ImprovedAnomalyDataset(data_dir, 'test', val_transforms, category)
    train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False, num_workers=2)
    
    # Model setup
    model = ImprovedAnomalyModel().to(device)
    
    # Load best model if available
    best_model_file = 'best_model_bottle.pth'
    if os.path.exists(best_model_file):
        print(f"📂 Loading best model: {best_model_file}")
        model.load_state_dict(torch.load(best_model_file, map_location=device))
    
    # Optimizer with higher learning rate for pixel focus
    optimizer = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=20, eta_min=1e-6)
    
    # Performance tracker
    tracker = PerformanceTracker()
    
    num_epochs = 20
    print(f"\n🎯 Training for {num_epochs} epochs with pixel focus...")
    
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
            
            # Use pixel-focused loss
            total_loss, pixel_loss, global_loss = improved_loss_with_pixel_focus(
                pixel_output, global_output, targets, labels.unsqueeze(1)
            )
            
            total_loss.backward()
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
                total_loss, pixel_loss, global_loss = improved_loss_with_pixel_focus(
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
            epoch + 1, train_loss, val_loss, pixel_auc, global_auc, scheduler.get_last_lr()[0]
        )
        
        # Save best models
        if global_auc > tracker.best_global_auc:
            torch.save(model.state_dict(), f'best_global_model_{category}.pth')
            print(f"💾 Saved best global model (AUROC: {global_auc:.4f})")
        
        if pixel_auc > tracker.best_pixel_auc:
            torch.save(model.state_dict(), f'best_pixel_model_{category}.pth')
            print(f"💾 Saved best pixel model (AUROC: {pixel_auc:.4f})")
        
        if performance['combined_score'] > tracker.best_combined_score:
            torch.save(model.state_dict(), f'best_combined_model_{category}.pth')
            print(f"💾 Saved best combined model (Score: {performance['combined_score']:.4f})")
        
        scheduler.step()
        
        # Print detailed results
        print(f"\n📊 Epoch {epoch+1} Results:")
        print(f"   Train Loss: {train_loss:.4f}")
        print(f"   Val Loss: {val_loss:.4f}")
        print(f"   🎯 Pixel AUROC: {pixel_auc:.4f}")
        print(f"   🎯 Global AUROC: {global_auc:.4f}")
        print(f"   📈 Combined Score: {performance['combined_score']:.4f}")
        print(f"   📊 Learning Rate: {scheduler.get_last_lr()[0]:.6f}")
        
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
            print(tracker.analyze_trends())
    
    # Final analysis
    print(f"\n🏆 FINAL RESULTS:")
    print(f"   Best Pixel AUROC: {tracker.best_pixel_auc:.4f}")
    print(f"   Best Global AUROC: {tracker.best_global_auc:.4f}")
    print(f"   Best Combined Score: {tracker.best_combined_score:.4f}")
    
    # Save performance history
    tracker.save_history()
    tracker.plot_performance()
    
    return tracker

if __name__ == "__main__":
    tracker = train_with_pixel_focus() 
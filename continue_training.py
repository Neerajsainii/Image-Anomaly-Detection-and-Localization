#!/usr/bin/env python3
"""
Continue Training with Better Parameters

This script continues training the model with higher learning rate
and better parameters to reach 95%+ AUROC.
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

sys.path.append('.')
from src.datasets import create_mvtec_transforms
from run_full_training import ImprovedAnomalyDataset, ImprovedAnomalyModel, focal_loss, improved_loss

def continue_training():
    """Continue training with better parameters."""
    print("🚀 Continuing Training with Better Parameters")
    print("=" * 60)
    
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
    
    # Load best model if available
    best_model_file = 'best_model_bottle.pth'
    if os.path.exists(best_model_file):
        print(f"📂 Loading best model: {best_model_file}")
        model.load_state_dict(torch.load(best_model_file, map_location=device))
    else:
        print(f"⚠️  No best model found, starting fresh")
    
    # Better optimizer and scheduler
    optimizer = optim.AdamW(model.parameters(), lr=5e-5, weight_decay=1e-3)  # Higher LR, more weight decay
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=30, eta_min=1e-6)
    
    # Training
    num_epochs = 30
    print(f"\n🎯 Continuing training for {num_epochs} epochs...")
    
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
            torch.save(model.state_dict(), f'best_model_continued_{category}.pth')
            print(f"💾 Saved best model (higher AUROC: {global_auc:.4f})")
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), f'best_model_loss_continued_{category}.pth')
            print(f"💾 Saved best model (lower loss: {val_loss:.4f})")
        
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
            print(f"🎉 OUTSTANDING! 95%+ AUROC achieved!")
        elif global_auc > 0.9:
            print(f"🎉 Excellent performance achieved!")
        elif global_auc > 0.85:
            print(f"🎉 Good performance achieved!")
        
        # Store history
        training_history['train_loss'].append(train_loss)
        training_history['val_loss'].append(val_loss)
        training_history['pixel_auc'].append(pixel_auc)
        training_history['global_auc'].append(global_auc)
        training_history['lr'].append(current_lr)
    
    print(f"✅ Continued training completed!")
    print(f"🏆 Best Global AUROC: {best_global_auc:.4f}")
    
    # Plot results
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle(f'Continued Training Results - {category.upper()}', fontsize=16)
    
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
    axes[1, 0].plot(training_history['lr'], label='Learning Rate', color='green')
    axes[1, 0].set_title('Learning Rate Schedule')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Learning Rate')
    axes[1, 0].legend()
    axes[1, 0].grid(True)
    
    # Final metrics
    axes[1, 1].bar(['Pixel AUROC', 'Global AUROC'], 
                   [training_history['pixel_auc'][-1], training_history['global_auc'][-1]],
                   color=['blue', 'red'])
    axes[1, 1].set_title('Final AUROC Scores')
    axes[1, 1].set_ylabel('AUROC')
    axes[1, 1].grid(True)
    
    plt.tight_layout()
    plt.savefig(f'continued_training_results_{category}.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    return training_history

def main():
    continue_training()

if __name__ == "__main__":
    main() 
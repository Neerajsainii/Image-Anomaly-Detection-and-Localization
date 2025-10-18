#!/usr/bin/env python3
"""
Single Category Training Script

This script allows you to train FastProtoAD on a single MVTec AD category
with configurable parameters.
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
import argparse

sys.path.append('.')
from src.datasets import create_mvtec_transforms
from run_full_training import ImprovedAnomalyDataset, ImprovedAnomalyModel, focal_loss, improved_loss

def train_single_category(category='bottle', num_epochs=15, data_dir='/content/drive/MyDrive/MVTec_AD'):
    """Train model for a single category."""
    print(f"\n{'='*60}")
    print(f"🎯 TRAINING CATEGORY: {category.upper()}")
    print(f"🎯 EPOCHS: {num_epochs}")
    print(f"📁 DATA DIR: {data_dir}")
    print(f"{'='*60}")
    
    # Setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🚀 Using device: {device}")
    
    # Data
    train_transforms, val_transforms = create_mvtec_transforms()
    train_dataset = ImprovedAnomalyDataset(data_dir, 'train', train_transforms, category)
    val_dataset = ImprovedAnomalyDataset(data_dir, 'test', val_transforms, category)
    
    if len(train_dataset) == 0 or len(val_dataset) == 0:
        print(f"❌ No data found for category: {category}")
        return None
    
    train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False, num_workers=2)
    
    print(f"📊 Training samples: {len(train_dataset)}")
    print(f"📊 Validation samples: {len(val_dataset)}")
    
    # Model
    model = ImprovedAnomalyModel().to(device)
    
    # Optimizer and scheduler
    optimizer = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)
    
    # Training
    best_global_auc = 0
    best_val_loss = float('inf')
    training_history = {
        'train_loss': [], 'val_loss': [], 'pixel_auc': [], 'global_auc': [], 'lr': []
    }
    
    print(f"\n🎯 Training for {num_epochs} epochs...")
    
    for epoch in range(num_epochs):
        # Training
        model.train()
        train_losses = []
        
        pbar = tqdm(train_loader, desc=f"📚 {category} Epoch {epoch+1}/{num_epochs} Training")
        for images, targets, labels in pbar:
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
            pbar = tqdm(val_loader, desc=f"📚 {category} Epoch {epoch+1}/{num_epochs} Validation")
            for images, targets, labels in pbar:
                images = images.to(device)
                targets = targets.to(device)
                labels = labels.float().to(device)
                
                pixel_output, global_output = model(images)
                total_loss, pixel_loss, global_loss = improved_loss(pixel_output, global_output, targets, labels.unsqueeze(1))
                
                val_losses.append(total_loss.item())
                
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
            print(f"💾 Saved best model for {category} (AUROC: {global_auc:.4f})")
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), f'best_model_loss_{category}.pth')
        
        # Update learning rate
        scheduler.step()
        current_lr = scheduler.get_last_lr()[0]
        
        # Store history
        training_history['train_loss'].append(train_loss)
        training_history['val_loss'].append(val_loss)
        training_history['pixel_auc'].append(pixel_auc)
        training_history['global_auc'].append(global_auc)
        training_history['lr'].append(current_lr)
        
        # Print results
        print(f"📊 {category} Epoch {epoch+1}: Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
        print(f"🎯 {category} Epoch {epoch+1}: Pixel AUROC: {pixel_auc:.4f}, Global AUROC: {global_auc:.4f}")
        print(f"📊 Learning Rate: {current_lr:.6f}")
        
        if global_auc > 0.95:
            print(f"🎉 {category}: OUTSTANDING performance!")
        elif global_auc > 0.8:
            print(f"🎉 {category}: Excellent performance!")
        elif global_auc > 0.7:
            print(f"🎉 {category}: Good performance!")
    
    print(f"✅ {category} training completed!")
    print(f"🎯 Best Global AUROC: {best_global_auc:.4f}")
    print(f"🎯 Best Pixel AUROC: {max(training_history['pixel_auc']):.4f}")
    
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
    plt.savefig(f'training_results_{category}.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    return training_history

def main():
    """Main function with command line arguments."""
    parser = argparse.ArgumentParser(description='Train FastProtoAD on a single category')
    parser.add_argument('--category', type=str, default='bottle', 
                       help='Category to train on (default: bottle)')
    parser.add_argument('--epochs', type=int, default=15, 
                       help='Number of epochs (default: 15)')
    parser.add_argument('--data_dir', type=str, default='/content/drive/MyDrive/MVTec_AD',
                       help='Data directory path (default: /content/drive/MyDrive/MVTec_AD)')
    
    args = parser.parse_args()
    
    print("🚀 FastProtoAD Single Category Training")
    print("=" * 60)
    
    # Available categories
    available_categories = [
        'bottle', 'cable', 'capsule', 'carpet', 'grid',
        'leather', 'metal_nut', 'pill', 'screw', 'tile',
        'toothbrush', 'transistor', 'wood', 'zipper'
    ]
    
    if args.category not in available_categories:
        print(f"❌ Invalid category: {args.category}")
        print(f"📊 Available categories: {available_categories}")
        return
    
    # Train the specified category
    results = train_single_category(args.category, args.epochs, args.data_dir)
    
    if results:
        print(f"\n✅ Training completed for {args.category}!")
        print(f"🎯 Best Global AUROC: {max(results['global_auc']):.4f}")
        print(f"🎯 Best Pixel AUROC: {max(results['pixel_auc']):.4f}")

if __name__ == "__main__":
    main() 
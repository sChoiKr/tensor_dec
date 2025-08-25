#!/usr/bin/env python3
"""
Create Confusion Matrix Visualization
Generates a confusion matrix plot from tensor decomposition classification results
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

def create_confusion_matrix_plot():
    """Create and display confusion matrix from tensor decomposition results"""
    
    # Confusion matrix from the tensor decomposition results
    # Format: [fast_learner, slow_learner, explorer, exploiter, random]
    confusion_matrix = np.array([
        [114,   5,   0,   1,   0],  # fast_learner
        [  8,  54,   0,  58,   0],  # slow_learner
        [  0,   0,  89,   0,  31],  # explorer
        [  8,  52,   0,  60,   0],  # exploiter
        [  0,   0,  18,   0, 102]   # random
    ])
    
    # Phenotype labels in the new order
    phenotype_labels = ['fast_learner', 'slow_learner', 'explorer', 'exploiter', 'random']
    
    # Calculate accuracy
    total_correct = np.sum(np.diag(confusion_matrix))
    total_samples = np.sum(confusion_matrix)
    accuracy = total_correct / total_samples
    
    # Create the plot
    plt.figure(figsize=(10, 8))
    
    # Create heatmap using seaborn
    sns.heatmap(confusion_matrix, 
                annot=True, 
                fmt='d', 
                cmap='Blues',
                xticklabels=phenotype_labels,
                yticklabels=phenotype_labels,
                cbar_kws={'label': 'Number of Predictions'})
    
    # Customize the plot
    plt.title(f'Confusion Matrix - Tensor Decomposition Classification\nAccuracy: {accuracy:.3f} ({total_correct}/{total_samples})', 
              fontsize=14, fontweight='bold')
    plt.xlabel('Predicted Phenotype', fontsize=12, fontweight='bold')
    plt.ylabel('True Phenotype', fontsize=12, fontweight='bold')
    
    # Rotate x-axis labels for better readability
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    
    # Add text annotations for each cell
    for i in range(len(phenotype_labels)):
        for j in range(len(phenotype_labels)):
            count = confusion_matrix[i, j]
            if count > 0:
                # Calculate percentage
                percentage = (count / np.sum(confusion_matrix[i, :])) * 100
                plt.text(j + 0.5, i + 0.7, f'{percentage:.1f}%', 
                        ha='center', va='center', fontsize=9, color='darkred', fontweight='bold')
    
    # Adjust layout and save
    plt.tight_layout()
    plt.savefig('datasets/raw_datasets/confusion_matrix_tensor_decomp.png', 
                dpi=300, bbox_inches='tight')
    print(f"Confusion matrix saved to: datasets/raw_datasets/confusion_matrix_tensor_decomp.png")
    
    # Display the plot
    plt.show()
    
    # Print detailed analysis
    print("\n" + "="*60)
    print("CONFUSION MATRIX ANALYSIS")
    print("="*60)
    print(f"Overall Accuracy: {accuracy:.3f} ({total_correct}/{total_samples})")
    print("\nPer-Class Performance:")
    print("-" * 40)
    
    for i, phenotype in enumerate(phenotype_labels):
        true_positives = confusion_matrix[i, i]
        false_positives = np.sum(confusion_matrix[:, i]) - true_positives
        false_negatives = np.sum(confusion_matrix[i, :]) - true_positives
        
        precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0
        recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        
        print(f"{phenotype:12s}: Precision={precision:.3f}, Recall={recall:.3f}, F1={f1:.3f}")
    
    return confusion_matrix, phenotype_labels, accuracy

if __name__ == "__main__":
    create_confusion_matrix_plot()

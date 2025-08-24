#!/usr/bin/env python3
"""
Analyze Confusion Matrix
Provides detailed analysis of the confusion matrix from tensor decomposition results
"""

import numpy as np
import pandas as pd

def analyze_confusion_matrix():
    """Analyze the confusion matrix and provide detailed insights"""
    
    # Confusion matrix from tensor decomposition results
    # Format: [fast_learner, slow_learner, explorer, exploiter, random]
    confusion_matrix = np.array([
        [114,   5,   0,   1,   0],  # fast_learner
        [  8,  54,   0,  58,   0],  # slow_learner
        [  0,   0,  89,   0,  31],  # explorer
        [  8,  52,   0,  60,   0],  # exploiter
        [  0,   0,  18,   0, 102]   # random
    ])
    
    phenotype_labels = ['fast_learner', 'slow_learner', 'explorer', 'exploiter', 'random']
    
    print("=" * 80)
    print("CONFUSION MATRIX DETAILED ANALYSIS")
    print("=" * 80)
    
    # Create DataFrame for better visualization
    df = pd.DataFrame(confusion_matrix, 
                     index=phenotype_labels, 
                     columns=phenotype_labels)
    
    print("\nConfusion Matrix (Raw Counts):")
    print("-" * 50)
    print(df.to_string())
    
    # Calculate metrics
    print("\n" + "=" * 80)
    print("PERFORMANCE METRICS")
    print("=" * 80)
    
    # Overall accuracy
    total_correct = np.sum(np.diag(confusion_matrix))
    total_samples = np.sum(confusion_matrix)
    overall_accuracy = total_correct / total_samples
    
    print(f"\nOverall Accuracy: {overall_accuracy:.3f} ({total_correct}/{total_samples})")
    
    # Per-class metrics
    print("\nPer-Class Performance:")
    print("-" * 80)
    print(f"{'Phenotype':<15} {'Precision':<10} {'Recall':<10} {'F1-Score':<10} {'Support':<10}")
    print("-" * 80)
    
    class_metrics = []
    
    for i, phenotype in enumerate(phenotype_labels):
        true_positives = confusion_matrix[i, i]
        false_positives = np.sum(confusion_matrix[:, i]) - true_positives
        false_negatives = np.sum(confusion_matrix[i, :]) - true_positives
        support = np.sum(confusion_matrix[i, :])
        
        precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0
        recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        
        print(f"{phenotype:<15} {precision:<10.3f} {recall:<10.3f} {f1:<10.3f} {support:<10}")
        
        class_metrics.append({
            'phenotype': phenotype,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'support': support
        })
    
    # Calculate macro and weighted averages
    macro_precision = np.mean([m['precision'] for m in class_metrics])
    macro_recall = np.mean([m['recall'] for m in class_metrics])
    macro_f1 = np.mean([m['f1'] for m in class_metrics])
    
    weighted_precision = np.sum([m['precision'] * m['support'] for m in class_metrics]) / total_samples
    weighted_recall = np.sum([m['recall'] * m['support'] for m in class_metrics]) / total_samples
    weighted_f1 = np.sum([m['f1'] * m['support'] for m in class_metrics]) / total_samples
    
    print("-" * 80)
    print(f"{'Macro Avg':<15} {macro_precision:<10.3f} {macro_recall:<10.3f} {macro_f1:<10.3f}")
    print(f"{'Weighted Avg':<15} {weighted_precision:<10.3f} {weighted_recall:<10.3f} {weighted_f1:<10.3f}")
    
    # Error analysis
    print("\n" + "=" * 80)
    print("ERROR ANALYSIS")
    print("=" * 80)
    
    print("\nMost Common Misclassifications:")
    print("-" * 50)
    
    errors = []
    for i, true_label in enumerate(phenotype_labels):
        for j, pred_label in enumerate(phenotype_labels):
            if i != j and confusion_matrix[i, j] > 0:
                errors.append({
                    'true': true_label,
                    'predicted': pred_label,
                    'count': confusion_matrix[i, j],
                    'percentage': (confusion_matrix[i, j] / np.sum(confusion_matrix[i, :])) * 100
                })
    
    # Sort by count (descending)
    errors.sort(key=lambda x: x['count'], reverse=True)
    
    for error in errors[:10]:  # Top 10 errors
        print(f"{error['true']:>12} → {error['predicted']:<12}: {error['count']:>3} ({error['percentage']:>5.1f}%)")
    
    # Class imbalance analysis
    print("\n" + "=" * 80)
    print("CLASS DISTRIBUTION ANALYSIS")
    print("=" * 80)
    
    print("\nClass Distribution:")
    print("-" * 30)
    for i, phenotype in enumerate(phenotype_labels):
        count = np.sum(confusion_matrix[i, :])
        percentage = (count / total_samples) * 100
        print(f"{phenotype:<15}: {count:>4} ({percentage:>5.1f}%)")
    
    # Identify problematic classes
    print("\n" + "=" * 80)
    print("INSIGHTS & RECOMMENDATIONS")
    print("=" * 80)
    
    print("\nKey Observations:")
    print("-" * 30)
    
    # Find best and worst performing classes
    best_class = max(class_metrics, key=lambda x: x['f1'])
    worst_class = min(class_metrics, key=lambda x: x['f1'])
    
    print(f"• Best performing class: {best_class['phenotype']} (F1: {best_class['f1']:.3f})")
    print(f"• Worst performing class: {worst_class['phenotype']} (F1: {worst_class['f1']:.3f})")
    
    # Identify major confusion patterns
    major_errors = [e for e in errors if e['count'] > 10]
    if major_errors:
        print(f"\n• Major confusion patterns:")
        for error in major_errors[:3]:
            print(f"  - {error['true']} often misclassified as {error['predicted']} ({error['count']} times)")
    
    print(f"\n• Overall model performance: {'Good' if overall_accuracy > 0.8 else 'Fair' if overall_accuracy > 0.6 else 'Poor'}")
    print(f"• Balanced performance: {'Yes' if abs(macro_f1 - weighted_f1) < 0.1 else 'No'}")
    
    return confusion_matrix, class_metrics, errors

if __name__ == "__main__":
    analyze_confusion_matrix()

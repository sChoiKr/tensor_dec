#!/usr/bin/env python3
"""
Agent-Level Classification with Random Forest
Uses agent-level datasets where each row represents one agent with all trial features flattened.
Training set includes phenotype labels, test set excludes them for proper evaluation.
"""

import os
import sys
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt
import seaborn as sns

def load_train_test_datasets():
    """Load the separate train and test datasets"""
    train_path = 'datasets/raw_datasets/raw_train_dataset.csv'
    test_path = 'datasets/raw_datasets/raw_test_dataset.csv'
    
    if not os.path.exists(train_path):
        raise FileNotFoundError(f"Train dataset not found at {train_path}")
    if not os.path.exists(test_path):
        raise FileNotFoundError(f"Test dataset not found at {test_path}")
    
    train_data = pd.read_csv(train_path)
    test_data = pd.read_csv(test_path)
    
    return train_data, test_data

def prepare_agent_features(train_data, test_data):
    """Prepare features for agent-level classification"""
    
    # For training data: separate features and target
    feature_cols = [col for col in train_data.columns if col not in ['agent_id', 'phenotype']]
    
    X_train = train_data[feature_cols].values
    y_train = train_data['phenotype'].values
    
    # For test data: only features (no phenotype)
    X_test = test_data[feature_cols].values
    
    print(f"Training set shape: {X_train.shape}")
    print(f"Test set shape: {X_test.shape}")
    print(f"Number of features per agent: {len(feature_cols)}")
    print(f"Feature columns: {len(feature_cols)} (150 trials × 6 features)")
    
    return X_train, X_test, y_train, feature_cols

def train_random_forest(X_train, y_train, random_state=42):
    """Train Random Forest classifier"""
    le = LabelEncoder()
    y_train_encoded = le.fit_transform(y_train)
    
    print(f"Training on {len(le.classes_)} phenotypes: {list(le.classes_)}")
    
    rf = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=random_state,
        n_jobs=-1
    )
    
    rf.fit(X_train, y_train_encoded)
    
    return rf, le

def predict_and_evaluate(rf, le, X_test, test_data):
    """Make predictions on test set and evaluate"""
    
    # Make predictions
    y_pred_encoded = rf.predict(X_test)
    y_pred_proba = rf.predict_proba(X_test)
    
    # Decode predictions back to phenotype names
    y_pred = le.inverse_transform(y_pred_encoded)
    
    # Add predictions to test data for analysis
    test_data_with_predictions = test_data.copy()
    test_data_with_predictions['predicted_phenotype'] = y_pred
    test_data_with_predictions['prediction_confidence'] = np.max(y_pred_proba, axis=1)
    
    # Save predictions for analysis
    output_path = 'datasets/raw_datasets/test_predictions.csv'
    test_data_with_predictions.to_csv(output_path, index=False)
    print(f"\nPredictions saved to: {output_path}")
    
    return y_pred, y_pred_proba, test_data_with_predictions

def generate_test_set_with_phenotypes():
    """Generate test set WITH phenotypes for evaluation (1000 agents)"""
    from bandit.bandit_phenotypes_observable import PhenotypeExperimentObservable
   
    # Generate test dataset with phenotypes (same as training set structure)
    exp_test = PhenotypeExperimentObservable(n_agents=1000, n_trials=150)
    test_data_with_phenotypes = exp_test.run_experiment_ultra_minimal(include_phenotype=True)
    
    # Save test dataset with phenotypes
    test_path = 'datasets/raw_datasets/raw_test_dataset_with_phenotypes.csv'
    test_data_with_phenotypes.to_csv(test_path, index=False)
    print(f"Test dataset with phenotypes saved to: {test_path}")
    
    return test_data_with_phenotypes

def calculate_accuracy_and_confusion_matrix(rf, le, test_data_with_phenotypes):
    """Calculate accuracy and confusion matrix on test dataset with phenotypes"""
    
    # Prepare features for evaluation
    feature_cols = [col for col in test_data_with_phenotypes.columns if col not in ['agent_id', 'phenotype']]
    X_eval = test_data_with_phenotypes[feature_cols].values
    y_eval_true = test_data_with_phenotypes['phenotype'].values
    
    # Make predictions on evaluation set
    y_eval_pred_encoded = rf.predict(X_eval)
    y_eval_pred = le.inverse_transform(y_eval_pred_encoded)
    
    # Calculate accuracy
    accuracy = accuracy_score(y_eval_true, y_eval_pred)
    
    # Create confusion matrix
    y_eval_true_encoded = le.transform(y_eval_true)
    cm = confusion_matrix(y_eval_true_encoded, y_eval_pred_encoded)
    
    # Reorder classes to desired sequence: fast, slow, explorer, exploiter, random
    desired_order = ['fast_learner', 'slow_learner', 'explorer', 'exploiter', 'random']
    ordered_classes = [cls for cls in desired_order if cls in le.classes_]
    
    # Reorder confusion matrix
    class_indices = [list(le.classes_).index(cls) for cls in ordered_classes]
    cm_ordered = cm[np.ix_(class_indices, class_indices)]


    print(f"Overall Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    
    print(f"\nClassification Report:")
    print(classification_report(y_eval_true, y_eval_pred, target_names=ordered_classes))
    

    # Plot confusion matrix with reordered classes
    plot_confusion_matrix_heatmap(cm_ordered, ordered_classes, accuracy)
    
    return accuracy, cm_ordered, y_eval_true, y_eval_pred

def plot_confusion_matrix_heatmap(cm, classes, accuracy):
    """Plot confusion matrix as a heatmap"""
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=classes, yticklabels=classes,
                cbar_kws={'label': 'Number of Agents'})
    
    plt.title(f'Confusion Matrix\nAccuracy: {accuracy:.4f} ({accuracy*100:.2f}%)')
    plt.xlabel('Predicted Phenotype')
    plt.ylabel('True Phenotype')
    plt.xticks(rotation=45)
    plt.yticks(rotation=0)
    plt.tight_layout()
    
    # Save plot
    plt.savefig('datasets/raw_datasets/confusion_matrix.png', dpi=300, bbox_inches='tight')
    print(f"Confusion matrix heatmap saved to: datasets/raw_datasets/confusion_matrix.png")
    plt.show()

def analyze_predictions(y_pred, y_pred_proba, test_data):
    """Analyze prediction results"""
    
    print(f"\nPrediction Summary:")
    print(f"Total test agents: {len(y_pred)}")
    
    # Count predictions for each phenotype
    pred_counts = pd.Series(y_pred).value_counts()
    print(f"\nPredicted phenotype distribution:")
    for phenotype, count in pred_counts.items():
        print(f"  {phenotype}: {count} agents")
    
    # Analyze confidence scores
    confidence_scores = np.max(y_pred_proba, axis=1)
    print(f"\nConfidence Analysis:")
    print(f"  Average confidence: {np.mean(confidence_scores):.3f}")
    print(f"  Min confidence: {np.min(confidence_scores):.3f}")
    print(f"  Max confidence: {np.max(confidence_scores):.3f}")
    
    # High confidence predictions
    high_conf_threshold = 0.8
    high_conf_count = np.sum(confidence_scores >= high_conf_threshold)
    print(f"  High confidence predictions (≥{high_conf_threshold}): {high_conf_count}/{len(y_pred)} ({high_conf_count/len(y_pred)*100:.1f}%)")

def run_multiple_seeds(seeds=[42, 123, 456, 789, 999]):
    """Run classification with multiple random seeds"""
    print("=" * 60)
    print("RUNNING MULTIPLE SEEDS ANALYSIS")
    print("=" * 60)
    
    results = []
    
    for seed in seeds:
        print(f"\n--- Running with seed {seed} ---")
        try:
            # Load separate train and test datasets
            train_data, test_data = load_train_test_datasets()
            
            # Prepare features for both datasets
            X_train, X_test, y_train, _ = prepare_agent_features(train_data, test_data)
            
            # Train model
            rf, le = train_random_forest(X_train, y_train, random_state=seed)
            
            # Make predictions on test set
            y_pred, y_pred_proba, _ = predict_and_evaluate(rf, le, X_test, test_data)
            
            # Generate test set WITH phenotypes for evaluation
            test_data_with_phenotypes = generate_test_set_with_phenotypes()
            
            # Calculate accuracy
            accuracy, _, _, _ = calculate_accuracy_and_confusion_matrix(rf, le, test_data_with_phenotypes)
            
            results.append({'seed': seed, 'accuracy': accuracy})
            print(f"Seed {seed}: Accuracy = {accuracy:.4f} ({accuracy*100:.2f}%)")
            
        except Exception as e:
            print(f"Error with seed {seed}: {e}")
            continue
    
    # Summary of results
    if results:
        print(f"\n" + "="*50)
        print("MULTIPLE SEEDS SUMMARY")
        print("="*50)
        accuracies = [r['accuracy'] for r in results]
        print(f"Seeds tested: {len(results)}")
        print(f"Mean accuracy: {np.mean(accuracies):.4f} ({np.mean(accuracies)*100:.2f}%)")
        print(f"Std accuracy: {np.std(accuracies):.4f} ({np.std(accuracies)*100:.2f}%)")
        print(f"Min accuracy: {np.min(accuracies):.4f} ({np.min(accuracies)*100:.2f}%)")
        print(f"Max accuracy: {np.max(accuracies):.4f} ({np.max(accuracies)*100:.2f}%)")
        
        # Plot accuracy distribution
        plt.figure(figsize=(10, 6))
        plt.bar([r['seed'] for r in results], accuracies, alpha=0.7, color='lightcoral')
        plt.xlabel('Random Seed')
        plt.ylabel('Accuracy')
        plt.title('Accuracy Variation Across Different Random Seeds')
        plt.axhline(y=np.mean(accuracies), color='red', linestyle='--', label=f'Mean: {np.mean(accuracies):.4f}')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig('datasets/raw_datasets/accuracy_vs_seed.png', dpi=300, bbox_inches='tight')
        print(f"Accuracy vs seed plot saved to: datasets/raw_datasets/accuracy_vs_seed.png")
        plt.show()
    
    return results

def main():
    """Main function"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Agent-level phenotype classification")
    parser.add_argument("--rf-seed", type=int, default=42, help="Random Forest seed (default: 42)")
    parser.add_argument("--multiple-seeds", action="store_true", help="Run with multiple random seeds")
    
    args = parser.parse_args()
    
    if args.multiple_seeds:
        return run_multiple_seeds()
    
    try:
        # Load separate train and test datasets
        print("\nLoading datasets...")
        train_data, test_data = load_train_test_datasets()
        
        # Prepare features for both datasets
        print("\nPreparing features...")
        X_train, X_test, y_train, _ = prepare_agent_features(train_data, test_data)
        
        # Train model
        print("\nTraining Random Forest classifier...")
        rf, le = train_random_forest(X_train, y_train, random_state=args.rf_seed)
        
        # Make predictions on test set
        print("\nMaking predictions on test set...")
        y_pred, y_pred_proba, _ = predict_and_evaluate(rf, le, X_test, test_data)
        
        # Analyze predictions
        print("\nAnalyzing predictions...")
        analyze_predictions(y_pred, y_pred_proba, test_data)
 
        # Generate test set WITH phenotypes for evaluation (1000 agents)
        test_data_with_phenotypes = generate_test_set_with_phenotypes()
        
        # Calculate accuracy and confusion matrix on full test set
        accuracy, _, _, _ = calculate_accuracy_and_confusion_matrix(rf, le, test_data_with_phenotypes)
        
        print(f"Model trained on {X_train.shape[0]} agents with {X_train.shape[1]} features each")
        print(f"Predictions made for {X_test.shape[0]} test agents")
        print(f"Accuracy evaluated on {len(test_data_with_phenotypes)} test agents WITH phenotypes")
        print(f"Overall Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
        print(f"Results saved to datasets/raw_datasets/")
        
        return accuracy
        
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        return None

if __name__ == "__main__":
    main()

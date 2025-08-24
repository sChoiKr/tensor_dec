#!/usr/bin/env python3
"""
Minimal Dataset Classification with Random Forest
Uses the minimal dataset (14 features) to create train/test splits with 1000 agents each
and performs Random Forest classification with different random seeds.
"""

import os
import sys
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt
import seaborn as sns

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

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

def prepare_agent_features(data):
    """Prepare features for each agent by flattening trial data"""
    agent_ids = data['agent_id'].unique()
    phenotypes = data.groupby('agent_id')['phenotype'].first()
    
    all_feature_cols = [
        'trial_index', 'action', 'reward', 'cumulative_reward', 
        'win_streak', 'action_switch'
    ]
    
    feature_cols = [col for col in all_feature_cols if col in data.columns]
    
    agent_features = []
    agent_phenotypes = []
    
    for agent_id in agent_ids:
        agent_data = data[data['agent_id'] == agent_id]
        
        agent_feature_vector = []
        for col in feature_cols:
            agent_feature_vector.extend(agent_data[col].values)
        
        agent_features.append(agent_feature_vector)
        agent_phenotypes.append(agent_data.iloc[0]['phenotype'])
    
    X = np.array(agent_features)
    y = np.array(agent_phenotypes)
    
    return X, y

def create_train_test_split(X, y, n_train=1000, n_test=1000, train_seed=42, test_seed=123):
    """Create train/test splits with specified number of agents and different seeds"""
    total_agents = len(X)
    if total_agents < n_train + n_test:
        raise ValueError(f"Not enough agents: {total_agents} < {n_train + n_test}")
    
    np.random.seed(train_seed)
    train_indices = np.random.choice(total_agents, n_train, replace=False)
    X_train = X[train_indices]
    y_train = y[train_indices]
    
    remaining_indices = np.setdiff1d(np.arange(total_agents), train_indices)
    np.random.seed(test_seed)
    test_indices = np.random.choice(remaining_indices, n_test, replace=False)
    X_test = X[test_indices]
    y_test = y[test_indices]
    
    return X_train, X_test, y_train, y_test

def train_random_forest(X_train, y_train, random_state=42):
    """Train Random Forest classifier"""
    le = LabelEncoder()
    y_train_encoded = le.fit_transform(y_train)
    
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

def evaluate_model(rf, le, X_test, y_test_encoded):
    """Evaluate the trained model"""
    
    # Make predictions
    y_pred = rf.predict(X_test)
    y_pred_proba = rf.predict_proba(X_test)
    
    # Calculate metrics
    accuracy = accuracy_score(y_test_encoded, y_pred)
    
    print(f"Test Accuracy: {accuracy:.4f}")
    print(f"\nClassification Report:")
    print(classification_report(y_test_encoded, y_pred, target_names=le.classes_))
    
    # Confusion matrix
    cm = confusion_matrix(y_test_encoded, y_pred)
    print(f"\nConfusion Matrix:")
    print(cm)
    
    return accuracy, y_pred, y_pred_proba

def plot_results(y_test, y_pred, le, accuracy):
    """Plot classification results"""

    
    # Create figure
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Plot 1: Actual vs Predicted
    y_test_decoded = le.inverse_transform(y_test)
    y_pred_decoded = le.inverse_transform(y_pred)
    
    # Count actual vs predicted
    actual_counts = pd.Series(y_test_decoded).value_counts()
    pred_counts = pd.Series(y_pred_decoded).value_counts()
    
    x = np.arange(len(le.classes_))
    width = 0.35
    
    ax1.bar(x - width/2, [actual_counts.get(cls, 0) for cls in le.classes_], 
             width, label='Actual', alpha=0.8)
    ax1.bar(x + width/2, [pred_counts.get(cls, 0) for cls in le.classes_], 
             width, label='Predicted', alpha=0.8)
    
    ax1.set_xlabel('Phenotype')
    ax1.set_ylabel('Count')
    ax1.set_title(f'Actual vs Predicted Phenotypes\nAccuracy: {accuracy:.4f}')
    ax1.set_xticks(x)
    ax1.set_xticklabels(le.classes_, rotation=45)
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Confusion Matrix
    create_confusion_matrix(y_test_decoded, y_pred_decoded, accuracy, ax2)
    
    plt.tight_layout()
    plt.savefig('minimal_dataset_classification_results.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("Results saved to: minimal_dataset_classification_results.png")

def create_confusion_matrix(y_true, y_pred, accuracy, ax=None):
    """Create and plot confusion matrix with proper phenotype ordering"""
    desired_order = ['fast_learner', 'slow_learner', 'explorer', 'exploiter', 'random']
    
    # Create confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    
    # Get unique labels in current order
    current_labels = np.unique(np.concatenate([y_true, y_pred]))
    
    # Create mapping for reordering
    order_indices = [list(current_labels).index(phenotype) 
                    for phenotype in desired_order 
                    if phenotype in current_labels]
    
    # Reorder confusion matrix and labels
    cm_reordered = cm[order_indices][:, order_indices]
    labels_reordered = [current_labels[i] for i in order_indices]
    
    if ax is None:
        # Create new figure if no axis provided
        plt.figure(figsize=(10, 8))
        ax = plt.gca()
    
    # Plot confusion matrix
    im = ax.imshow(cm_reordered, cmap='Blues', interpolation='nearest')
    
    # Add count annotations
    for i in range(len(labels_reordered)):
        for j in range(len(labels_reordered)):
            count = cm_reordered[i, j]
            text = ax.text(j, i, str(count),
                          ha="center", va="center", 
                          color="black" if cm_reordered[i, j] < cm_reordered.max()/2 else "white",
                          fontsize=10)
    
    # Set labels and title
    ax.set_title(f'Confusion Matrix - Raw Features\nAccuracy: {accuracy:.3f}', 
                 fontsize=12, pad=15)
    ax.set_xlabel('Predicted Phenotype', fontsize=11)
    ax.set_ylabel('True Phenotype', fontsize=11)
    
    # Set tick labels
    ax.set_xticks(range(len(labels_reordered)))
    ax.set_xticklabels(labels_reordered, rotation=45, ha='right')
    ax.set_yticks(range(len(labels_reordered)))
    ax.set_yticklabels(labels_reordered)
    
    # Add colorbar
    plt.colorbar(im, ax=ax, shrink=0.8)
    
    return cm_reordered

def main():
    """Main function"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Raw dataset classification")
    parser.add_argument("--rf-seed", type=int, default=42, help="Random Forest seed (default: 42)")
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("RAW DATASET CLASSIFICATION WITH RANDOM FOREST")
    print("=" * 60)
    
    try:
        # Load separate train and test datasets
        train_data, test_data = load_train_test_datasets()
        
        # Prepare features for both datasets
        print("\nPreparing features...")
        X_train, y_train = prepare_agent_features(train_data)
        X_test, y_test = prepare_agent_features(test_data)
        
        # Train model
        rf, le = train_random_forest(X_train, y_train, random_state=args.rf_seed)
        
        # Ensure test labels are encoded with the same encoder
        y_test_encoded = le.transform(y_test)
        
        # Evaluate model
        accuracy, y_pred, y_pred_proba = evaluate_model(rf, le, X_test, y_test_encoded)
        
        # Plot results
        plot_results(y_test_encoded, y_pred, le, accuracy)
        
        print("\n" + "=" * 60)
        print("CLASSIFICATION COMPLETED SUCCESSFULLY!")
        print("=" * 60)
        
        return accuracy
        
    except Exception as e:
        print(f"Error: {e}")
        return None

if __name__ == "__main__":
    main()

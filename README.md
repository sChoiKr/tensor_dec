# Raw Dataset Classification Pipeline

A clean, focused pipeline for behavioral phenotype classification using only 6 core observable features.

## 🎯 Overview

This pipeline demonstrates phenotype classification based purely on behavioral patterns, with **zero information leakage**. It uses only observable features that could be measured in real-world experiments.

## 📊 Features Used

**6 Core Behavioral Features:**
1. `trial_index` - Normalized trial position (0.0 to 1.0)
2. `action` - Binary action choice (0 or 1)
3. `reward` - Binary reward outcome (0 or 1)
4. `cumulative_reward` - Running total of rewards
5. `win_streak` - Consecutive successful trials
6. `action_switch` - Whether action changed from previous trial

**Excluded (Information Leakage):**
- `initial_alpha`, `learning_rate`, `temperature` - Agent parameters
- `agent_id`, `trial`, `phenotype` - Identifiers

## 🚀 Quick Start

### 1. Generate Train and Test Datasets
```bash
# Default: 1000 train + 1000 test agents
python generate_raw_dataset.py

# Custom agent counts and seeds
python generate_raw_dataset.py --train-agents 800 --test-agents 1200 --train-seed 42 --test-seed 123

# Legacy mode: single dataset (2000 agents)
python generate_raw_dataset.py --legacy --agents 2000 --seed 42
```
- Creates: `datasets/raw_datasets/raw_train_dataset.csv` (1000 agents)
- Creates: `datasets/raw_datasets/raw_test_dataset.csv` (1000 agents)
- Each dataset: 1000 agents × 150 trials = 150,000 samples
- 6 behavioral features per trial
- Different random seeds ensure independence

### 2. Run Classification
```bash
python minimal_dataset_classification.py
```
- Loads raw dataset
- Uses pre-generated train/test datasets (1000/1000 agents)
- Trains Random Forest classifier
- Evaluates performance
- Generates visualizations

## 📁 Repository Structure

```
├── README.md                           # This file
├── generate_raw_dataset.py             # Dataset generation
├── minimal_dataset_classification.py   # Classification pipeline
├── bandit/                             # Core bandit simulation
│   ├── __init__.py
│   ├── bandit_phenotypes_observable.py # Phenotype definitions
│   └── qlearning_agent.py             # Q-learning implementation
├── datasets/                           # Generated datasets
│   └── raw_datasets/
│       ├── raw_train_dataset.csv      # Training dataset (1000 agents)
│       └── raw_test_dataset.csv       # Testing dataset (1000 agents)
└── requirements.txt                    # Dependencies
```

## 📈 Performance Results

**Classification Accuracy**: 50.4% (no information leakage)

**Performance by Phenotype:**
- **fast_learner**: 58% F1-score
- **random**: 58% F1-score  
- **explorer**: 56% F1-score
- **slow_learner**: 43% F1-score
- **exploiter**: 36% F1-score

## 🔧 Dependencies

```bash
pip install numpy pandas scikit-learn matplotlib seaborn
```

## 🎯 Use Cases

- **Behavioral Research**: Phenotype classification from trial data
- **Educational**: Understanding feature importance in ML
- **Benchmarking**: Baseline for behavioral analysis
- **Real-time Systems**: Low-latency phenotype identification

## 🚨 Key Features

- ✅ **Zero Information Leakage**: Only observable behavioral features
- ✅ **Minimal Complexity**: 6 features × 150 trials = 900 features per agent
- ✅ **Reproducible**: Fixed random seeds for consistent results
- ✅ **Scalable**: 2000 agents for robust analysis
- ✅ **Clean Code**: Well-documented, modular design

## 📝 License

MIT License - Feel free to use and modify!

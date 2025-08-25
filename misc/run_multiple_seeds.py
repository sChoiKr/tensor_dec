#!/usr/bin/env python3
"""
Run Pipeline Multiple Times with Different Random Seeds
Tests the stability and consistency of the ultra-minimal classification pipeline.
"""

import os
import sys
import numpy as np
import pandas as pd
import subprocess
import time
from datetime import datetime

def run_pipeline_with_seed(seed, output_dir="results/multi_seed"):
    """Run the complete pipeline with a specific random seed"""
    print(f"\nRunning pipeline with seed: {seed}")
    print("-" * 50)
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Set environment variable for the seed
    env = os.environ.copy()
    env['PYTHONHASHSEED'] = str(seed)
    
    try:
        # Step 1: Generate dataset with seed
        print(f"Generating dataset with seed {seed}...")
        start_time = time.time()
        
        result = subprocess.run([
            sys.executable, "generate_raw_dataset.py", "--seed", str(seed)
        ], env=env, capture_output=True, text=True, timeout=120)
        
        if result.returncode != 0:
            print(f"Dataset generation failed: {result.stderr}")
            return None
            
        dataset_time = time.time() - start_time
        print(f"Dataset generated in {dataset_time:.2f}s")
        
        # Step 2: Run classification
        print(f"Running classification with seed {seed}...")
        start_time = time.time()
        
        result = subprocess.run([
            sys.executable, "minimal_dataset_classification.py", 
            "--rf-seed", str(seed + 200)
        ], env=env, capture_output=True, text=True, timeout=180)
        
        if result.returncode != 0:
            print(f"Classification failed: {result.stderr}")
            return None
            
        classification_time = time.time() - start_time
        print(f"Classification completed in {classification_time:.2f}s")
        
        # Extract accuracy from output
        output_lines = result.stdout.split('\n')
        accuracy = None
        for line in output_lines:
            if 'Test Accuracy:' in line:
                accuracy = float(line.split(':')[1].strip())
                break
        
        if accuracy is None:
            print("Could not extract accuracy from output")
            return None
            
        results = {
            'seed': seed,
            'dataset_time': dataset_time,
            'classification_time': classification_time,
            'total_time': dataset_time + classification_time,
            'accuracy': accuracy,
            'status': 'success'
        }
        
        print(f"Accuracy: {accuracy:.4f}")
        return results
        
    except subprocess.TimeoutExpired:
        print(f"Pipeline timed out for seed {seed}")
        return {'seed': seed, 'status': 'timeout'}
    except Exception as e:
        print(f"Error for seed {seed}: {e}")
        return {'seed': seed, 'status': 'error', 'error': str(e)}

def run_multiple_seeds(n_runs=10, base_seed=42):
    """Run pipeline multiple times with different seeds"""
    print("MULTI-SEED PIPELINE TESTING")
    print("=" * 60)
    print(f"Running pipeline {n_runs} times with different seeds")
    print(f"Base seed: {base_seed}")
    print(f"Start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    seeds = [base_seed + i for i in range(n_runs)]
    
    # Store results
    all_results = []
    successful_runs = 0
    
    for i, seed in enumerate(seeds, 1):
        print(f"\nRun {i}/{n_runs}")
        result = run_pipeline_with_seed(seed)
        
        if result and result['status'] == 'success':
            successful_runs += 1
            all_results.append(result)
        
        # Small delay between runs
        time.sleep(1)
        
    df = pd.DataFrame(all_results)
    
    print(f"Total runs: {n_runs}")
    print(f"Successful runs: {successful_runs}")
    print(f"Success rate: {successful_runs/n_runs*100:.1f}%")
    
    if successful_runs > 0:
        print(f"\nAccuracy Statistics:")
        print(f"  Mean: {df['accuracy'].mean():.4f}")
        print(f"  Std:  {df['accuracy'].std():.4f}")
        print(f"  Min:  {df['accuracy'].min():.4f}")
        print(f"  Max:  {df['accuracy'].max():.4f}")
        print(f"  Range: {df['accuracy'].max() - df['accuracy'].min():.4f}")
        
        print(f"\nTiming Statistics:")
        print(f"  Dataset generation - Mean: {df['dataset_time'].mean():.2f}s")
        print(f"  Classification - Mean: {df['classification_time'].mean():.2f}s")
        print(f"  Total - Mean: {df['total_time'].mean():.2f}s")
        
        # Save results
        output_file = f"results/multi_seed_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        os.makedirs(os.path.dirname(output_file), exist_ok=True)
        df.to_csv(output_file, index=False)
        print(f"\nResults saved to: {output_file}")
        
        # Check stability
        accuracy_std = df['accuracy'].std()
        if accuracy_std < 0.01:
            stability = "Very Stable"
        elif accuracy_std < 0.02:
            stability = "Stable"
        elif accuracy_std < 0.05:
            stability = "Moderately Stable"
        else:
            stability = "Variable"
            
        print(f"\nStability Assessment: {stability} (std: {accuracy_std:.4f})")
        
        # Show individual results
        print(f"\nIndividual Results:")
        for _, row in df.iterrows():
            print(f"  Seed {row['seed']:3d}: Accuracy {row['accuracy']:.4f} (Time: {row['total_time']:.1f}s)")
    
    print(f"\nTesting completed at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

def main():
    """Main function"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Run pipeline multiple times with different seeds")
    parser.add_argument("--runs", type=int, default=10, help="Number of runs (default: 10)")
    parser.add_argument("--base-seed", type=int, default=42, help="Base seed (default: 42)")
    
    args = parser.parse_args()
    
    run_multiple_seeds(n_runs=args.runs, base_seed=args.base_seed)

if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Multiple CP Decomposition Runs with Different Random Seeds
Runs the CP decomposition pipeline multiple times to test stability and robustness.
"""

import os
import sys
import numpy as np
import pandas as pd
from datetime import datetime
import subprocess

def run_single_cp_decomposition(seed, rank=5, preprocessing='minmax'):
    """Run a single CP decomposition with specified parameters using subprocess"""
    try:
        # Run the tensor decomposition script as a subprocess
        cmd = [
            'python', 'raw_dataset_tensor_decomposition.py',
            '--rank', str(rank),
            '--preprocessing', preprocessing,
            '--random-state', str(seed),
            '--no-viz'
        ]
        
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        
        if result.returncode == 0:
            # Parse the output to extract accuracy and reconstruction error
            output_lines = result.stdout.split('\n')
            
            accuracy = None
            reconstruction_error = None
            
            for line in output_lines:
                if 'Classification accuracy:' in line:
                    try:
                        accuracy = float(line.split(':')[1].strip())
                    except:
                        pass
                elif 'Reconstruction error:' in line:
                    try:
                        reconstruction_error = float(line.split(':')[1].strip())
                    except:
                        pass
            
            if accuracy is not None and reconstruction_error is not None:
                return {
                    'seed': seed,
                    'accuracy': accuracy,
                    'reconstruction_error': reconstruction_error,
                    'status': 'success'
                }
            else:
                return {
                    'seed': seed,
                    'accuracy': None,
                    'reconstruction_error': None,
                    'status': 'failed: could not parse output'
                }
        else:
            return {
                'seed': seed,
                'accuracy': None,
                'reconstruction_error': None,
                'status': f'failed: return code {result.returncode}'
            }
            
    except subprocess.TimeoutExpired:
        return {
            'seed': seed,
            'accuracy': None,
            'reconstruction_error': None,
            'status': 'failed: timeout'
        }
    except Exception as e:
        return {
            'seed': seed,
            'accuracy': None,
            'reconstruction_error': None,
            'status': f'error: {str(e)}'
        }

def run_multiple_decompositions(n_runs=50, start_seed=42, rank=5, preprocessing='minmax'):
    """Run multiple CP decompositions with different random seeds"""
    
    print(f"Running {n_runs} CP decompositions with rank {rank}")
    print(f"Preprocessing method: {preprocessing}")
    print(f"Starting seed: {start_seed}")
    print("=" * 60)
    
    results = []
    
    for i in range(n_runs):
        seed = start_seed + i
        print(f"Run {i+1}/{n_runs} with seed {seed}...", end=" ")
        
        result = run_single_cp_decomposition(
            seed=seed,
            rank=rank,
            preprocessing=preprocessing
        )
        
        results.append(result)
        
        if result['status'] == 'success':
            print(f"✓ Accuracy: {result['accuracy']:.4f}, Error: {result['reconstruction_error']:.6f}")
        else:
            print(f"✗ {result['status']}")
    
    return results

def analyze_results(results):
    """Analyze the results from multiple runs"""
    
    successful_runs = [r for r in results if r['status'] == 'success']
    failed_runs = [r for r in results if r['status'] != 'success']
    
    print("\n" + "=" * 60)
    print("ANALYSIS RESULTS")
    print("=" * 60)
    
    print(f"Total runs: {len(results)}")
    print(f"Successful runs: {len(successful_runs)}")
    print(f"Failed runs: {len(failed_runs)}")
    
    if successful_runs:
        accuracies = [r['accuracy'] for r in successful_runs]
        reconstruction_errors = [r['reconstruction_error'] for r in successful_runs]
        
        print(f"\nAccuracy Statistics:")
        print(f"  Mean: {np.mean(accuracies):.4f}")
        print(f"  Std:  {np.std(accuracies):.4f}")
        print(f"  Min:  {np.min(accuracies):.4f}")
        print(f"  Max:  {np.max(accuracies):.4f}")
        print(f"  Median: {np.median(accuracies):.4f}")
        
        print(f"\nReconstruction Error Statistics:")
        print(f"  Mean: {np.mean(reconstruction_errors):.6f}")
        print(f"  Std:  {np.std(reconstruction_errors):.6f}")
        print(f"  Min:  {np.min(reconstruction_errors):.6f}")
        print(f"  Max:  {np.max(reconstruction_errors):.6f}")
        print(f"  Median: {np.median(reconstruction_errors):.6f}")
        
        # Calculate confidence intervals (95%)
        acc_ci_lower = np.percentile(accuracies, 2.5)
        acc_ci_upper = np.percentile(accuracies, 97.5)
        print(f"\n95% Confidence Interval for Accuracy:")
        print(f"  [{acc_ci_lower:.4f}, {acc_ci_upper:.4f}]")
        
        # Stability analysis
        acc_std_percent = (np.std(accuracies) / np.mean(accuracies)) * 100
        print(f"\nStability Analysis:")
        print(f"  Coefficient of variation (accuracy): {acc_std_percent:.2f}%")
        
        if acc_std_percent < 5:
            stability = "Very Stable"
        elif acc_std_percent < 10:
            stability = "Stable"
        elif acc_std_percent < 20:
            stability = "Moderately Stable"
        else:
            stability = "Unstable"
        
        print(f"  Stability rating: {stability}")
    
    if failed_runs:
        print(f"\nFailed Runs Analysis:")
        for run in failed_runs:
            print(f"  Seed {run['seed']}: {run['status']}")

def save_results(results, filename=None):
    """Save results to CSV file"""
    if filename is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"cp_decomposition_multiple_runs_{timestamp}.csv"
    
    # Convert results to DataFrame
    df = pd.DataFrame(results)
    
    # Save to CSV
    df.to_csv(filename, index=False)
    print(f"\nResults saved to: {filename}")
    
    return filename

def main():
    """Main function for multiple CP decomposition runs"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Multiple CP Decomposition Runs")
    parser.add_argument("--n-runs", type=int, default=50, help="Number of runs (default: 50)")
    parser.add_argument("--start-seed", type=int, default=42, help="Starting random seed (default: 42)")
    parser.add_argument("--rank", type=int, default=5, help="CP rank (default: 5)")
    parser.add_argument("--preprocessing", type=str, default="minmax", 
                       choices=["minmax", "standard", "none"],
                       help="Preprocessing method (default: minmax)")
    parser.add_argument("--output", type=str, help="Output CSV filename")
    
    args = parser.parse_args()
    
    try:
        print("=" * 60)
        print("MULTIPLE CP DECOMPOSITION RUNS")
        print("=" * 60)
        
        # Run multiple decompositions
        results = run_multiple_decompositions(
            n_runs=args.n_runs,
            start_seed=args.start_seed,
            rank=args.rank,
            preprocessing=args.preprocessing
        )
        
        # Analyze results
        analyze_results(results)
        
        # Save results
        save_results(results, args.output)
        
        print("\n" + "=" * 60)
        print("MULTIPLE RUNS COMPLETED SUCCESSFULLY!")
        print("=" * 60)
        
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()

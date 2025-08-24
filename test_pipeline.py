#!/usr/bin/env python3
"""
Test script for Raw Dataset Classification Pipeline
"""

import os
import sys
import subprocess

def test_dataset_generation():
    """Test if dataset generation works"""
    print(" Testing dataset generation...")
    
    if os.path.exists("generate_raw_dataset.py"):
        try:
            result = subprocess.run([sys.executable, "generate_raw_dataset.py"], 
                                  capture_output=True, text=True, timeout=60)
            if result.returncode == 0:
                print(" Dataset generation successful!")
                return True
            else:
                print(f" Dataset generation failed: {result.stderr}")
                return False
        except subprocess.TimeoutExpired:
            print("Dataset generation timed out")
            return False
    else:
        print(" generate_raw_dataset.py not found")
        return False

def test_classification():
    """Test if classification works"""
    print(" Testing classification...")
    
    if os.path.exists("minimal_dataset_classification.py"):
        try:
            result = subprocess.run([sys.executable, "minimal_dataset_classification.py"], 
                                  capture_output=True, text=True, timeout=120)
            if result.returncode == 0:
                print(" Classification successful!")
                return True
            else:
                print(f" Classification failed: {result.stderr}")
                return False
        except subprocess.TimeoutExpired:
            print(" Classification timed out")
            return False
    else:
        print(" minimal_dataset_classification.py not found")
        return False

def check_files():
    """Check if all required files exist"""
    print(" Checking required files...")
    
    required_files = [
        "README.md",
        "requirements.txt",
        "setup.py",
        "generate_raw_dataset.py",
        "minimal_dataset_classification.py",
        "bandit/bandit_phenotypes_observable.py"
    ]
    
    missing_files = []
    for file in required_files:
        if os.path.exists(file):
            print(f" {file}")
        else:
            print(f" {file}")
            missing_files.append(file)
    
    return len(missing_files) == 0

def main():
    """Run all tests"""
    print(" Testing Raw Dataset Classification Pipeline")
    print("=" * 60)
    
    # Check files
    files_ok = check_files()
    print()
    
    if not files_ok:
        print(" Some required files are missing. Please check the repository.")
        return False
    
    # Test dataset generation
    dataset_ok = test_dataset_generation()
    print()
    
    # Test classification
    classification_ok = test_classification()
    print()
    
    # Summary
    print("=" * 60)
    if files_ok and dataset_ok and classification_ok:
        print(" All tests passed! Pipeline is working correctly.")
        return True
    else:
        print(" Some tests failed. Please check the errors above.")
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)

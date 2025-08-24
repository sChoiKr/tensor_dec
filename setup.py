#!/usr/bin/env python3
"""
Setup script for raw behavioral Dataset Classification Pipeline
"""

from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

with open("requirements.txt", "r", encoding="utf-8") as fh:
    requirements = [line.strip() for line in fh if line.strip() and not line.startswith("#")]

setup(
    name="minimal-dataset-classification",
    version="1.0.0",
    author="Your Name",
    author_email="your.email@example.com",
    description="A clean pipeline for behavioral phenotype classification using only 6 core observable features",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/yourusername/minimal_classification",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Scientific/Engineering :: Information Analysis",
    ],
    python_requires=">=3.8",
    install_requires=requirements,
    extras_require={
        "dev": [
            "pytest>=6.0",
            "black>=21.0",
            "flake8>=3.8",
        ],
    },
    entry_points={
        "console_scripts": [
            "generate-dataset=generate_raw_dataset:main",
            "run-classification=minimal_dataset_classification:main",
        ],
    },
)

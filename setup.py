"""
FluxiumPy setup configuration
"""

from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

setup(
    name="fluxiumpy",
    version="0.1.0",
    author="FluxiumPy Contributors",
    description="A PyTorch-like ML framework with TensorFlow-style tooling",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/bouclem/fluxium.py",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
    python_requires=">=3.8",
    install_requires=[
        "numpy>=1.19.0",
    ],
    extras_require={
        "cuda": [
            "cupy-cuda11x>=10.0.0",  # For NVIDIA GPU support
        ],
        "rocm": [
            "torch>=2.0.0",  # PyTorch with ROCm for AMD GPU support
        ],
        "viz": [
            "fastapi>=0.100.0",
            "uvicorn>=0.23.0",
            "protobuf>=4.0.0",
        ],
        "serve": [
            "fastapi>=0.100.0",
            "uvicorn>=0.23.0",
            "pydantic>=2.0.0",
        ],
        "dev": [
            "pytest>=7.0.0",
            "pytest-cov>=4.0.0",
            "black>=23.0.0",
            "flake8>=6.0.0",
            "mypy>=1.0.0",
        ],
        "all": [
            "cupy-cuda11x>=10.0.0",
            "torch>=2.0.0",
            "fastapi>=0.100.0",
            "uvicorn>=0.23.0",
            "protobuf>=4.0.0",
            "pydantic>=2.0.0",
            "pytest>=7.0.0",
            "pytest-cov>=4.0.0",
            "black>=23.0.0",
            "flake8>=6.0.0",
            "mypy>=1.0.0",
        ],
    },
)

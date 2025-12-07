"""Setup script for TRM Engine."""

from setuptools import setup, find_packages
from pathlib import Path

# Read README
readme_file = Path(__file__).parent / "README.md"
long_description = readme_file.read_text(encoding="utf-8") if readme_file.exists() else ""

setup(
    name="trm-engine",
    version="0.1.0",
    description="TRM Recursive Reasoning Engine using Ollama",
    long_description=long_description,
    long_description_content_type="text/markdown",
    author="TRM Engine Contributors",
    packages=find_packages(),
    install_requires=[
        "ollama>=0.1.0",
        "fastapi>=0.104.0",
        "uvicorn[standard]>=0.24.0",
        "pydantic>=2.0.0",
        "click>=8.1.0",
        "torch>=2.0.0",
        "transformers>=4.35.0",
        "peft>=0.6.0",
        "numpy>=1.24.0",
    ],
    extras_require={
        "training": [
            "litgpt>=0.1.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "trm=trm_engine.cli.trm_cli:main",
        ],
    },
    python_requires=">=3.8",
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Developers",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
    ],
)


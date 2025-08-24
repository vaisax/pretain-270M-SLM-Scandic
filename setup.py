from setuptools import setup, find_packages

# keep it simple, no fancy stuff
setup(
    name="scandinavian-gemma3",
    version="0.1.0",
    description="Training Gemma 3 on Scandinavian data because why not",
    author="relaxed coder",
    packages=find_packages(),
    python_requires=">=3.8",
    install_requires=[
        "torch>=2.0.0",
        "tokenizers>=0.13.0",
        "datasets>=2.0.0",
        "numpy>=1.20.0",
        "tqdm>=4.60.0",
        "transformers>=4.20.0",
    ],
    extras_require={
        "dev": ["pytest", "black", "flake8"],
        "jupyter": ["jupyter", "matplotlib", "seaborn"],
    },
    entry_points={
        "console_scripts": [
            "train-gemma3=scripts.train:main",
            "generate-gemma3=scripts.generate:main",
        ],
    },
)
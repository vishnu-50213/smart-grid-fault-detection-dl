from setuptools import setup, find_packages

setup(
    name="smart-grid-fault-detection-dl",
    version="0.1.0",
    description="Deep Learning for Fault Detection & Self-Healing in Smart Distribution Networks",
    author="Vishnu",
    author_email="vishnuken49@gmail.com",
    url="https://github.com/vishnu-50213/smart-grid-fault-detection-dl",
    packages=find_packages(exclude=["tests*", "notebooks*", "data*"]),
    python_requires=">=3.10",
    install_requires=[
        "pandapower>=2.13.0",
        "numpy>=1.24.0",
        "pandas>=2.0.0",
        "torch>=2.0.0",
        "scikit-learn>=1.3.0",
        "matplotlib>=3.7.0",
        "networkx>=3.1.0",
        "tqdm>=4.65.0",
    ],
    extras_require={
        "gnn": ["torch-geometric>=2.3.0"],
    },
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Scientific/Engineering :: Physics",
    ],
)

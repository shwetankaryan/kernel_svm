from setuptools import setup, find_packages

setup(
    name="kernel-svm",
    version="0.1.0",
    packages=find_packages(),
    install_requires=[
        "numpy>=1.21",
        "matplotlib>=3.4",
        "scikit-learn>=1.0",
    ],
)

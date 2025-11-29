from setuptools import setup, find_packages

setup(
    name="lsp-translator",
    version="1.0.0",
    packages=find_packages(),
    install_requires=[
        "numpy==1.26.3",
        "tensorflow==2.15.0",
        "opencv-python==4.8.1.78",
        "mediapipe==0.10.9",
        "fastapi==0.104.1",
        "uvicorn==0.24.0",
        "scikit-learn==1.3.2",
    ]
)
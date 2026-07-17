#!/usr/bin/env python
"""
BioVertebra-ML Environment Setup and Verification Tool
------------------------------------------------------
This script helps set up the project environment cleanly.
It respects pre-installed PyTorch versions (preserving CUDA/GPU support)
and installs remaining dependencies using pip to avoid OpenMP/MKL conflicts on Windows.
"""

import sys
import subprocess
import importlib.util
import os


def print_banner(text):
    print("=" * 60)
    print(f" {text}")
    print("=" * 60)


def check_torch():
    print_banner("Checking PyTorch & CUDA status...")
    try:
        import torch
        print(f"[+] PyTorch is installed (version: {torch.__version__})")
        
        # Check CUDA
        cuda_available = torch.cuda.is_available()
        if cuda_available:
            print(f"[+] GPU Acceleration: AVAILABLE")
            print(f"    - CUDA Version: {torch.version.cuda}")
            print(f"    - Device Name: {torch.cuda.get_device_name(0)}")
        else:
            print("[!] GPU Acceleration: NOT AVAILABLE (Running on CPU)")
            print("    If you have a GPU, you may need to reinstall PyTorch with CUDA support.")
        return True, cuda_available
    except ImportError:
        print("[!] PyTorch is NOT installed in this environment.")
        return False, False


def suggest_torch_install():
    print_banner("PyTorch Installation Guide")
    print("To install PyTorch with GPU support for your specific CUDA version, run:")
    print("\n  For CUDA 12.4:")
    print("    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124")
    print("\n  For CUDA 12.1:")
    print("    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121")
    print("\n  For CUDA 11.8:")
    print("    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118")
    print("\n  For CPU-only:")
    print("    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu")
    print("\nAfter installing PyTorch, rerun this setup script.")


def install_requirements():
    print_banner("Installing Project Dependencies...")
    requirements_path = os.path.join(os.path.dirname(__file__), "requirements.txt")
    if not os.path.exists(requirements_path):
        print(f"[!] Error: requirements.txt not found at {requirements_path}")
        sys.exit(1)

    print(f"[*] Installing requirements from {requirements_path}...")
    try:
        # We run pip install to install dependencies.
        # Since PyTorch is not listed in requirements.txt, pip will NOT touch or change the existing PyTorch.
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-r", requirements_path],
            check=True
        )
        print("[+] Dependencies successfully installed.")
    except subprocess.CalledProcessError as e:
        print(f"[!] Error installing dependencies: {e}")
        sys.exit(1)


def install_editable():
    print_banner("Installing BioVertebra-ML in editable mode...")
    try:
        # Install in editable mode without dependencies to avoid any accidental torch override
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "--no-deps", "-e", "."],
            check=True
        )
        print("[+] Package installed in editable mode successfully.")
    except subprocess.CalledProcessError as e:
        print(f"[!] Error registering package: {e}")
        sys.exit(1)


def verify_imports():
    print_banner("Verifying environment and imports...")
    
    modules_to_test = {
        "numpy": "numpy",
        "pandas": "pandas",
        "nibabel": "nibabel",
        "SimpleITK": "SimpleITK",
        "cv2": "opencv-python",
        "skimage": "scikit-image",
        "sklearn": "scikit-learn",
        "scipy": "scipy",
        "PIL": "pillow",
        "matplotlib": "matplotlib",
        "yaml": "PyYAML",
        "tqdm": "tqdm",
        "git": "GitPython",
        "openpyxl": "openpyxl",
    }
    
    all_ok = True
    for module_name, pip_name in modules_to_test.items():
        spec = importlib.util.find_spec(module_name)
        if spec is not None:
            print(f"[+] Import '{module_name}' ({pip_name}) -> OK")
        else:
            print(f"[X] Import '{module_name}' ({pip_name}) -> FAILED")
            all_ok = False
            
    # Check project imports
    try:
        import biovertebra
        print("[+] Import 'biovertebra' (Project Package) -> OK")
    except Exception as e:
        print(f"[X] Import 'biovertebra' (Project Package) -> FAILED: {e}")
        all_ok = False

    if all_ok:
        print("\n[+] Verification successful! All dependencies are correctly installed and imported.")
    else:
        print("\n[!] Verification completed with errors. Some modules failed to import.")
    return all_ok


def main():
    print_banner("BioVertebra-ML Setup & Diagnostic Assistant")
    
    torch_installed, cuda_available = check_torch()
    
    if not torch_installed:
        suggest_torch_install()
        # Ask if they want to proceed with installing other requirements anyway
        ans = input("\nDo you want to install the remaining dependencies anyway? (y/n): ").strip().lower()
        if ans != 'y':
            print("Exiting setup.")
            sys.exit(0)
            
    install_requirements()
    install_editable()
    
    success = verify_imports()
    if success:
        print("\nSetup complete! You can now run training and evaluation scripts.")
    else:
        print("\nSetup finished, but some dependencies had import issues. Please check the logs above.")


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""
Environment Verification Script
Tests that all updated packages are properly installed and compatible.
"""

import sys

def check_python_version():
    """Check Python version."""
    print("=" * 60)
    print("Python Version Check")
    print("=" * 60)
    major, minor, micro = sys.version_info[:3]
    print(f"Python version: {major}.{minor}.{micro}")

    if major == 3 and minor >= 13:
        print("✅ Python 3.13+ detected (recommended)")
    elif major == 3 and minor == 12:
        print("⚠️  Python 3.12 detected (security-only mode since Oct 2024)")
        print("    Recommendation: Upgrade to Python 3.13+ or 3.14+")
    else:
        print("❌ Python version too old")
    print()

def check_packages():
    """Check package versions."""
    print("=" * 60)
    print("Package Version Check")
    print("=" * 60)

    packages = {
        'numpy': '2.2.2',
        'scipy': '1.16.0',
        'pandas': '2.2.2',
        'scikit-learn': '1.7.0',
        'torch': '2.9.0',
        'tensorflow': '2.20.0',
        'h5py': '3.8.0',
        'tables': '3.8.0',
        'matplotlib': '3.7.0',
        'seaborn': '0.12.0',
        'plotly': '5.14.0',
        'statsmodels': '0.14.0',
        'pingouin': '0.5.3',
        'gensim': '4.3.0',
        'jupyter': '1.0.0',
        'pytest': '7.3.0',
        'black': '23.3.0',
        'flake8': '6.0.0',
        'mypy': '1.3.0',
    }

    all_ok = True

    for package, min_version in packages.items():
        try:
            if package == 'scikit-learn':
                import sklearn
                version = sklearn.__version__
                pkg_name = 'sklearn'
            elif package == 'tables':
                import tables
                version = tables.__version__
                pkg_name = 'tables'
            else:
                module = __import__(package)
                version = module.__version__
                pkg_name = package

            # Simple version comparison
            installed = tuple(map(int, version.split('.')[:3]))
            required = tuple(map(int, min_version.split('.')[:3]))

            if installed >= required:
                print(f"✅ {pkg_name:20s} {version:15s} (>= {min_version})")
            else:
                print(f"❌ {pkg_name:20s} {version:15s} (< {min_version})")
                all_ok = False

        except ImportError:
            print(f"❌ {package:20s} NOT INSTALLED")
            all_ok = False
        except Exception as e:
            print(f"⚠️  {package:20s} Error checking: {e}")

    print()
    return all_ok

def check_numpy_compatibility():
    """Check NumPy 2.0 compatibility."""
    print("=" * 60)
    print("NumPy 2.0 Compatibility Check")
    print("=" * 60)

    try:
        import numpy as np
        major_version = int(np.__version__.split('.')[0])

        if major_version >= 2:
            print(f"✅ NumPy {np.__version__} (2.x series)")

            # Test basic operations
            arr = np.array([1, 2, 3])
            print(f"✅ Basic array operations work")

            # Check if pandas works with NumPy 2.x
            import pandas as pd
            df = pd.DataFrame(np.random.rand(5, 3))
            print(f"✅ Pandas {pd.__version__} compatible with NumPy 2.x")

        else:
            print(f"❌ NumPy {np.__version__} (1.x series)")
            print("    Update required: NumPy 2.x needed")
            return False

    except Exception as e:
        print(f"❌ NumPy compatibility check failed: {e}")
        return False

    print()
    return True

def check_cuda_support():
    """Check CUDA support for deep learning."""
    print("=" * 60)
    print("CUDA Support Check")
    print("=" * 60)

    # PyTorch CUDA
    try:
        import torch
        print(f"PyTorch version: {torch.__version__}")

        if torch.cuda.is_available():
            print(f"✅ CUDA available (PyTorch)")
            print(f"   Device: {torch.cuda.get_device_name(0)}")
            print(f"   CUDA version: {torch.version.cuda}")
        else:
            print("⚠️  CUDA not available (PyTorch) - CPU mode only")
    except Exception as e:
        print(f"❌ PyTorch check failed: {e}")

    # TensorFlow CUDA
    try:
        import tensorflow as tf
        print(f"\nTensorFlow version: {tf.__version__}")

        gpus = tf.config.list_physical_devices('GPU')
        if gpus:
            print(f"✅ {len(gpus)} GPU(s) available (TensorFlow)")
            for i, gpu in enumerate(gpus):
                print(f"   GPU {i}: {gpu.name}")
        else:
            print("⚠️  No GPU available (TensorFlow) - CPU mode only")
    except Exception as e:
        print(f"❌ TensorFlow check failed: {e}")

    print()

def check_project_package():
    """Check if casas_ssm package is installed."""
    print("=" * 60)
    print("Project Package Check")
    print("=" * 60)

    try:
        import casas_ssm
        print(f"✅ casas_ssm package installed")
        print(f"   Version: {casas_ssm.__version__}")
    except ImportError:
        print("❌ casas_ssm package not installed")
        print("   Run: pip install -e .")
    except Exception as e:
        print(f"⚠️  casas_ssm check failed: {e}")

    print()

def main():
    """Run all verification checks."""
    print("\n" + "=" * 60)
    print("EVENT-DRIVEN SSM ENVIRONMENT VERIFICATION")
    print("=" * 60)
    print()

    check_python_version()
    packages_ok = check_packages()
    numpy_ok = check_numpy_compatibility()
    check_cuda_support()
    check_project_package()

    print("=" * 60)
    print("VERIFICATION SUMMARY")
    print("=" * 60)

    if packages_ok and numpy_ok:
        print("✅ Environment is properly configured")
        print("✅ All packages meet minimum requirements")
        print("✅ NumPy 2.0 compatibility verified")
        print("\n🚀 Ready to begin Phase I implementation!")
    else:
        print("❌ Some issues detected")
        print("   Please review the output above and fix any issues")
        print("   Run: pip install -r requirements.txt")

    print("=" * 60)
    print()

if __name__ == "__main__":
    main()

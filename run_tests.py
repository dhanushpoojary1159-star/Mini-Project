"""
Universal Test Runner for Quantum Cancer Discovery Project
Runs full pytest test suite (if pytest is installed) or unittest discovery runner.
Exits with code 0 on all tests passing, non-zero on failure.
"""

import sys
import os

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

def main():
    print("=" * 70)
    print("RUNNING COMPLETE TEST SUITE: QUANTUM CANCER THERAPEUTICS DISCOVERY")
    print("=" * 70)

    try:
        import pytest
        print("[Runner] Running tests via pytest...")
        exit_code = pytest.main(["-v", "tests"])
        sys.exit(exit_code)
    except ImportError:
        import unittest
        print("[Runner] pytest not installed in current environment; running via standard unittest...")
        loader = unittest.TestLoader()
        suite = loader.discover(start_dir=os.path.join(CURRENT_DIR, "tests"), pattern="test_*.py")
        runner = unittest.TextTestRunner(verbosity=2)
        result = runner.run(suite)
        sys.exit(0 if result.wasSuccessful() else 1)

if __name__ == "__main__":
    main()

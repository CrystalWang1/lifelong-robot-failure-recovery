"""Selected V1.3–V2.2 regression suite (no live simulator/model required)."""
import sys
import unittest

SUITE = """test_v22.Tests test_v21.Tests test_v21.RecoveryTests test_v20.Tests
test_v19.Tests test_v18.Tests test_v17.Tests test_v16.Tests test_v15.Tests
test_v146.Tests test_v145.Tests test_v144.Tests test_v143.Tests test_v142
test_v141 test_v14 test_v13""".split()

if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromNames(SUITE)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful() or result.testsRun == 0:
        sys.exit(1)

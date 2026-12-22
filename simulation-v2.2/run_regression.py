"""Selected ML-CARP V2.3.1 regression suite.

No live simulator or live language model required.
"""

import sys
import unittest

SUITE = """
test_v22.Tests
test_v21.Tests
test_v21.RecoveryTests
test_v20.Tests
test_v19.Tests
test_v18.Tests
test_v17.Tests
test_v16.Tests
test_v15.Tests
test_v146.Tests
test_v145.Tests
test_v144.Tests
test_v143.Tests
test_v142
test_v141
test_v14
test_v13
test_experiment_llm_rescue
test_experiment_llm_discovery
test_extended_skill
test_extended_transfer
""".split()

if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromNames(SUITE)
    result = unittest.TextTestRunner(verbosity=2).run(suite)

    if not result.wasSuccessful() or result.testsRun == 0:
        sys.exit(1)

import json
import unittest

from safety.live_safety_policy import (
    normalize_diagnostic,
    aggregate_diagnostics,
)


class DiagnosticCompatibilityTests(unittest.TestCase):

    def test_byte_ok(self):
        self.assertEqual(normalize_diagnostic(b"\x00"), 0)

    def test_byte_warning(self):
        self.assertEqual(normalize_diagnostic(b"\x01"), 1)

    def test_byte_error(self):
        self.assertEqual(normalize_diagnostic(b"\x02"), 2)

    def test_byte_stale(self):
        self.assertEqual(normalize_diagnostic(b"\x03"), 3)

    def test_integer_levels(self):
        for value in range(4):
            self.assertEqual(normalize_diagnostic(value), value)

    def test_bytearray(self):
        self.assertEqual(
            normalize_diagnostic(bytearray([2])), 2
        )

    def test_invalid_values(self):
        for value in (
            None, b"", b"\x00\x02", b"\xff",
            -1, 4, True, False, 2.0, "2"
        ):
            with self.subTest(value=value):
                self.assertIsNone(normalize_diagnostic(value))

    def test_mixed_representations(self):
        self.assertEqual(
            aggregate_diagnostics([0, b"\x02", 1]), 2
        )

    def test_highest_severity(self):
        self.assertEqual(
            aggregate_diagnostics([b"\x01", 3, b"\x02"]), 3
        )

    def test_empty_diagnostics(self):
        self.assertIsNone(aggregate_diagnostics([]))

    def test_invalid_with_ok(self):
        self.assertIsNone(
            aggregate_diagnostics([0, b"\xff"])
        )

    def test_invalid_with_error(self):
        self.assertEqual(
            aggregate_diagnostics([None, b"\x02"]), 2
        )

    def test_all_ok(self):
        self.assertEqual(
            aggregate_diagnostics([0, b"\x00"]), 0
        )

    def test_json_serialization(self):
        for values in (
            [b"\x02"],
            [b"\x00"],
            [b"\xff"],
            [0, b"\x03"],
            []
        ):
            with self.subTest(values=values):
                level = aggregate_diagnostics(values)
                record = {"diagnostic": level}
                encoded = json.dumps(record, allow_nan=False)
                self.assertEqual(json.loads(encoded), record)


if __name__ == "__main__":
    unittest.main()

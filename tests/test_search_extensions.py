import unittest
from unittest.mock import MagicMock

from app.rag.extensions import ExtensionError, ensure_extensions


class SearchExtensionsTest(unittest.TestCase):
    def test_existing(self):
        conn = MagicMock()
        conn.execute.return_value.fetchone.return_value = ("0.8.7",)
        ensure_extensions(conn)
        self.assertEqual(conn.execute.call_count, 1)

    def test_install_and_recheck(self):
        conn = MagicMock()
        conn.execute.return_value.fetchone.side_effect = [None, ("0.8.7",)]
        ensure_extensions(conn)
        calls = conn.execute.call_args_list
        self.assertEqual(len(calls), 3)
        self.assertEqual(calls[1].args[0], "CREATE EXTENSION IF NOT EXISTS vector")
        self.assertEqual(calls[2], calls[0])

    def test_missing_after_install_stops_build(self):
        conn = MagicMock()
        conn.execute.return_value.fetchone.return_value = None
        with self.assertRaisesRegex(ExtensionError, "vector: missing"):
            ensure_extensions(conn)

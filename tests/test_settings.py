import unittest
from unittest.mock import patch

from config.settings import load_settings


class TestSettings(unittest.TestCase):

    @patch.dict("os.environ", {
        "GAIOS_MODEL": "custom-model",
        "GAIOS_THINKING": "yes",
        "GAIOS_TIMEOUT": "60",
    })
    def test_environment_overrides(self):
        settings = load_settings()

        self.assertEqual(settings.model, "custom-model")
        self.assertTrue(settings.thinking)
        self.assertEqual(settings.timeout, 60)

    @patch.dict("os.environ", {
        "GAIOS_TIMEOUT": "-5",
    })
    def test_invalid_timeout(self):
        with self.assertRaises(ValueError):
            load_settings()

    @patch.dict("os.environ", {
        "GAIOS_DATABASE_PATH": "test-data.db",
    })
    def test_database_path_override(self):
        settings = load_settings()

        self.assertEqual(
            str(settings.database_path),
            "test-data.db",
        )
    
    @patch.dict("os.environ", {
        "GAIOS_MEMORY_DATABASE_PATH": "test-memories.db",
    })
    def test_memory_database_path_override(self):
        settings = load_settings()

        self.assertEqual(
            str(settings.memory_database_path),
            "test-memories.db",
        )


if __name__ == "__main__":
    unittest.main()

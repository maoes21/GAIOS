import unittest

from core.main import get_status


class TestGAIOSCore(unittest.TestCase):

    def test_system_status(self):
        status = get_status()

        self.assertEqual(status["name"], "GAIOS")
        self.assertEqual(status["version"], "0.0.1")
        self.assertEqual(status["status"], "initialized")


if __name__ == "__main__":
    unittest.main()

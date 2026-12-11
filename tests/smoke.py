import errno
import subprocess
import sys
import unittest

binary = sys.argv.pop(1)

class CommandTests(unittest.TestCase):
    def run_command(self, *args):
        try:
            return subprocess.run([binary, *args], capture_output=True, text=True)
        except OSError as exc:
            if exc.errno != errno.ENOEXEC or not sys.platform.startswith("linux") or not binary.endswith(".com"):
                raise
            return subprocess.run(["/bin/sh", binary, *args], capture_output=True, text=True)

    def test_help(self):
        result = self.run_command('--help')
        self.assertEqual(result.returncode, 0)
        self.assertIn('Usage:', result.stdout)

    def test_version(self):
        result = self.run_command('--version')
        self.assertEqual(result.returncode, 0)
        self.assertEqual(result.stdout.strip(), 'CosmoGGUF 0.0.1-dev')

    def test_unknown(self):
        result = self.run_command('--unknown')
        self.assertEqual(result.returncode, 2)
        self.assertIn('Unsupported', result.stderr)

    def test_no_arguments(self):
        self.assertEqual(self.run_command().returncode, 2)

    def test_extra_arguments(self):
        self.assertEqual(self.run_command('--version', 'extra').returncode, 2)

if __name__ == '__main__':
    unittest.main()

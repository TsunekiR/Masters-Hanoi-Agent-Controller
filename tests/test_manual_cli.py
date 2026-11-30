import sys
import subprocess
import unittest


class ManualCLITests(unittest.TestCase):
    def test_manual_cli_can_start_and_stop(self) -> None:
        completed = subprocess.run(
            [
                sys.executable,
                "-m",
                "src.manual_cli",
                "--disks",
                "3",
                "--max-turns",
                "1",
            ],
            input="\n",
            text=True,
            capture_output=True,
            check=False,
        )

        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("EPISODE FINISHED", completed.stdout)
        self.assertIn("TERMINATION: AGENT_STOPPED", completed.stdout)

    def test_manual_cli_prints_action_feedback(self) -> None:
        completed = subprocess.run(
            [
                sys.executable,
                "-m",
                "src.manual_cli",
                "--disks",
                "3",
                "--max-turns",
                "2",
            ],
            input="(move d1 d2 peg3)\n\n",
            text=True,
            capture_output=True,
            check=False,
        )

        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("ACTION RESULT: VALID", completed.stdout)
        self.assertIn("ERROR TYPE: NONE", completed.stdout)
        self.assertIn("STATE CHANGED: True", completed.stdout)
        self.assertIn("LAST ACTION RESULT: VALID", completed.stdout)


if __name__ == "__main__":
    unittest.main()

"""Privacy checks use fake paths and never open recordings or load models."""

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
import unittest
from unittest.mock import patch

import main


MARKER = "SYNTHETIC_PRIVATE_PATH"


class PrivacyTests(unittest.TestCase):
    def run_cli(self, args):
        output = StringIO()
        with redirect_stdout(output), redirect_stderr(output):
            try:
                status = main.main(args)
            except SystemExit as exc:
                status = exc.code
        self.assertNotIn(MARKER, output.getvalue())
        return status, output.getvalue()

    @patch("main.load_recognition_models")
    @patch("main.video_files")
    def test_bad_arguments_are_redacted_before_any_processing(self, files, load):
        for args in ([MARKER, MARKER], [f"--recognize={MARKER}", MARKER],
                     ["--recog", MARKER], [f"--unknown={MARKER}"]):
            self.assertEqual(self.run_cli(args)[0], 2)
        files.assert_not_called()
        load.assert_not_called()

    @patch("main.video_files", side_effect=PermissionError(MARKER))
    def test_unreadable_directory_diagnostic_is_private(self, files):
        status, diagnostic = self.run_cli(["--videos", MARKER])
        self.assertEqual(status, 2)
        self.assertIn("permissions", diagnostic)

    @patch("main.load_recognition_models", side_effect=RuntimeError(MARKER))
    @patch("main.video_files", return_value=[Path(MARKER)])
    def test_optional_prerequisite_failure(self, files, load):
        status, diagnostic = self.run_cli(["--recognize", MARKER])
        self.assertEqual(status, 2)
        self.assertIn("Preview unavailable", diagnostic)

    @patch("main.inspect_video", side_effect=OSError(MARKER))
    @patch("main.video_files", return_value=[Path(MARKER)])
    def test_recording_failure_references_only_the_index(self, files, inspect):
        status, diagnostic = self.run_cli([MARKER])
        self.assertEqual(status, 1)
        self.assertIn("Video 1", diagnostic)

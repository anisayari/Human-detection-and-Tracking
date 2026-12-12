import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import main


class MotionTests(unittest.TestCase):
    def test_selects_regular_files_only_in_stable_order(self):
        with tempfile.TemporaryDirectory() as root:
            directory = Path(root)
            for name in ("b.MP4", "a[1].avi", "note.txt"):
                (directory / name).touch()
            (directory / "folder.mov").mkdir()
            self.assertEqual([item.name for item in main.video_files(directory)], ["a[1].avi", "b.MP4"])

    @patch("main.cv2.VideoCapture")
    def test_unreadable_input_is_released(self, factory):
        factory.return_value.read.return_value = (False, None)
        with self.assertRaises(ValueError):
            main.inspect_video("empty.mp4")
        factory.return_value.release.assert_called_once()

    @patch("main.cv2.VideoCapture")
    def test_motion_counts_skip_resolution_changes_and_use_no_preview(self, factory):
        blank = np.zeros((100, 120, 3), np.uint8)
        changed = blank.copy()
        changed[20:70, 30:80] = 255
        factory.return_value.read.side_effect = [
            (True, blank), (True, blank), (True, changed), (True, blank[:50]), (False, None),
        ]
        with patch("main.cv2.imshow") as show, patch("main.load_recognition_models") as models:
            frames, count, elapsed, stopped = main.inspect_video("dummy.mp4")
        self.assertEqual((frames, count, stopped), (4, 1, False))
        self.assertGreaterEqual(elapsed, 0)
        factory.return_value.release.assert_called_once()
        models.assert_not_called()
        show.assert_not_called()

    @patch("main.cv2.VideoCapture")
    def test_exception_in_decoder_releases_capture(self, factory):
        factory.return_value.read.side_effect = RuntimeError("decoder")
        with self.assertRaises(RuntimeError):
            main.inspect_video("dummy.mp4")
        factory.return_value.release.assert_called_once()

    @patch("main.cv2.VideoCapture")
    def test_quit_is_handled_even_without_movement(self, factory):
        factory.return_value.read.return_value = (True, np.zeros((80, 90, 3), np.uint8))
        with patch("main.cv2.waitKey", return_value=ord("q")):
            self.assertTrue(main.inspect_video("dummy.mp4", recognize=True)[-1])
        factory.return_value.release.assert_called_once()

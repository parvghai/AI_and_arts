import importlib
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch


class PackagingTests(unittest.TestCase):
    def test_frozen_startup_never_spawns_or_installs(self):
        import startup
        with patch.object(sys, 'frozen', True, create=True), patch.object(startup, 'runtime_ready') as check, patch.object(startup, 'install_runtime') as install:
            self.assertTrue(startup.ensure_runtime())
            check.assert_not_called()
            install.assert_not_called()

    def test_frozen_resources_and_writable_data_are_separate(self):
        import config
        with tempfile.TemporaryDirectory() as tmp:
            try:
                with patch.object(sys, 'frozen', True, create=True), patch.object(sys, '_MEIPASS', str(Path(tmp)/'bundle'), create=True), patch.dict(os.environ, {'LOCALAPPDATA': tmp}):
                    importlib.reload(config)
                    self.assertEqual(config.APP_DIR, Path(tmp)/'bundle')
                    self.assertEqual(config.LOG_DIR, Path(tmp)/'Vinyl Studio'/'logs')
                    self.assertFalse(config.LOG_DIR.is_relative_to(config.APP_DIR))
            finally:
                importlib.reload(config)

    def test_models_exist_independently_of_current_directory(self):
        from config import model_checkpoint
        original = Path.cwd()
        with tempfile.TemporaryDirectory() as tmp:
            try:
                os.chdir(tmp)
                for name in ('best_model_3x512.pt', 'best_model_4x768.pt'):
                    self.assertTrue(model_checkpoint(name).is_file())
            finally:
                os.chdir(original)

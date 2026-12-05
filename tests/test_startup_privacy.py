"""Startup and export privacy contracts; only synthetic paths and local test databases."""

from __future__ import annotations

import asyncio
import json
import os
import runpy
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from app.core import config


class StartupPrivacyTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="fam-startup-")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.path = self.root / "config.json"
        isolate = patch.dict(os.environ, {"FAM_DISABLE_WARM": "1"})
        isolate.start()
        self.addCleanup(isolate.stop)
        for key in ("FAM_DISABLE_AUTO_SCAN", "FAM_PASSWORD", "FAM_EXTRA_LIBRARY"):
            os.environ.pop(key, None)

    def stored(self):
        return json.loads(self.path.read_text(encoding="utf-8"))

    def test_fresh_config_never_looks_up_home_or_preselects_media(self):
        # Exercise module-level defaults as well as first-time loading: the old
        # implementation probed Pictures while importing config, before load_config.
        with patch.object(Path, "home", side_effect=AssertionError("unexpected home lookup")):
            fresh = runpy.run_path(config.__file__)
            loaded = fresh["load_config"](self.path)
        self.assertFalse(loaded.auto_scan_on_startup)
        self.assertFalse(hasattr(loaded, "default_scan_dir"))
        self.assertNotIn("default_scan_dir", self.stored())
        self.assertIs(self.stored()["auto_scan_on_startup"], False)
        self.assertNotIn(os.environ["HOME"], json.dumps(self.stored(), ensure_ascii=False).replace("\\\\", "\\"))

    def test_disable_override_applies_on_first_create_but_is_not_saved(self):
        # The real shipping default is False (tested above). Use an opted-in
        # default here so an early return on the create branch is observable.
        with patch.dict(config.DEFAULT_CONFIG, {"auto_scan_on_startup": True}):
            with patch.dict(os.environ, {"FAM_DISABLE_AUTO_SCAN": "1"}):
                self.assertFalse(config.load_config(self.path).auto_scan_on_startup)
            self.assertIs(self.stored()["auto_scan_on_startup"], True)
            self.assertTrue(config.load_config(self.path).auto_scan_on_startup)

    def test_disable_override_preserves_an_existing_explicit_opt_in(self):
        self.path.write_text(json.dumps({"auto_scan_on_startup": True}), encoding="utf-8")
        # A missing code also forces a write; that write must not persist the override.
        with patch.dict(os.environ, {"FAM_DISABLE_AUTO_SCAN": "true"}):
            self.assertFalse(config.load_config(self.path).auto_scan_on_startup)
        self.assertIs(self.stored()["auto_scan_on_startup"], True)
        self.assertTrue(config.load_config(self.path).auto_scan_on_startup)

    def test_legacy_settings_and_environment_do_not_register_or_scan_a_library(self):
        from app.main import create_app
        from app.models.database import Database

        old_library = self.root / "legacy-album"
        old_library.mkdir()
        extra = self.root / "extra-album"
        extra.mkdir()
        self.path.write_text(json.dumps({"default_scan_dir": str(old_library), "auto_scan_on_startup": True}),
                             encoding="utf-8")
        os.environ["FAM_EXTRA_LIBRARY"] = str(extra)
        db = Database(self.root / "app.db")  # the first migration used to import this env path
        with patch("app.main.Database", return_value=db), patch("app.main.load_config", lambda: config.load_config(self.path)):
            app = create_app()
        self.assertEqual(db.list_libraries(), [])
        self.assertNotIn("default_scan_dir", self.stored())
        self.assertIs(self.stored()["auto_scan_on_startup"], False)
        self.assertFalse(app.state.config.auto_scan_on_startup)

        # A real upgrade can also have an already-registered library. The
        # migration must not schedule a scan of it. Intercept jobs before dispatch.
        db.ensure_library("fixture", str(old_library), enabled=True)

        async def startup_without_a_listener():
            async with app.router.lifespan_context(app):
                pass

        with patch.object(app.state.tasks, "submit") as submit:
            asyncio.run(startup_without_a_listener())
        submit.assert_not_called()

    def test_config_export_is_a_filtered_json_attachment(self):
        from app.api.routes import export_config

        marker = self.root.name  # unique, synthetic value to detect leaks even under a renamed key
        local_only = str(self.root / "local-only")
        settings = {
            "password": marker,
            "default_scan_dir": local_only,
            "test_only_field": marker,
            "thumbnail_size": 234,
            "insightface": {"models_root": local_only, "test_only_field": marker},
            "clustering": {"min_samples": 6, "test_only_field": marker},
        }
        state = SimpleNamespace(config=config.AppConfig.from_dict(settings))
        response = export_config(SimpleNamespace(app=SimpleNamespace(state=state)))
        self.assertEqual(response.status_code, 200)
        self.assertIn("application/json", response.headers["content-type"])
        self.assertEqual(response.headers["content-disposition"].split(";", 1)[0].lower(), "attachment")
        payload = json.loads(response.body)
        self.assertEqual(payload["thumbnail_size"], 234)
        self.assertEqual(payload["clustering"]["min_samples"], 6)
        for forbidden in ("password", "default_scan_dir", "models_root", "test_only_field", marker):
            self.assertNotIn(forbidden, response.body.decode("utf-8"))

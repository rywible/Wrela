#!/usr/bin/env python3
"""Exercise the native-only gate in isolated, intentionally invalid trees."""
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from check_native_visuals import PINS, ROOT, WEB, check_tree
from v2_walk import require_film


class NativeVisuals(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        for name in PINS:
            dest = self.root/name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes((ROOT/name).read_bytes())
        check_tree(self.root)

    def test_unreviewed_bytes(self):
        for name in PINS:
            with self.subTest(path=name):
                path = self.root/name
                original = path.read_bytes()
                path.write_bytes(original + b"\n")
                with self.assertRaisesRegex(ValueError, "Unreviewed"):
                    check_tree(self.root)
                path.write_bytes(original)

    def test_extra_files(self):
        for name in (WEB/"backup", WEB/"old.js", Path("scripts/preview.html"),
                     Path("shader.WGSL"), Path("view.glsl"), Path("app.css"),
                     Path("external.mjs"), Path("scene.wasm")):
            with self.subTest(path=name):
                path = self.root/name
                path.write_bytes(b"")
                with self.assertRaises(ValueError):
                    check_tree(self.root)
                path.unlink()
        (self.root/WEB/"vendor").mkdir()
        with self.assertRaises(ValueError):
            check_tree(self.root)

    def test_embedded_player(self):
        path = self.root/"scripts/old_preview.py"
        path.write_bytes(b'PAGE = "<canvas></canvas><script>paint()</script>"')
        with self.assertRaisesRegex(ValueError, "Embedded browser"):
            check_tree(self.root)

    def test_symlink(self):
        path = self.root/WEB/"walk.js"
        dest = self.root/"alias"
        path.rename(dest)
        path.symlink_to(dest)
        with self.assertRaisesRegex(ValueError, "symlink"):
            check_tree(self.root)

    def test_forbidden_even_if_rehashed(self):
        for name, extra in (
                ("index.html", b"<style>body{background:black}</style>"),
                ("index.html", b"<img src='still.png'>"),
                ("walk.js", b"canvas.getContext('2d')"),
                ("walk.js", b"canvas.getContext('webgl2')"),
                ("walk.js", b"import 'three'"),
                ("walk.js", b"document.createElement('canvas')"),
                ("walk.js", b"device.createShaderModule({code:source})"),
                ("walk-worker.js", b"device.createRenderPipeline({})"),
                ("walk-worker.js", b"device.createShaderModule({code:source})"),
                ("walk-worker.js", b"const shader = '@compute fn scene() {}'")):
            with self.subTest(extra=extra):
                rel = str(WEB/name)
                path = self.root/rel
                original = path.read_bytes()
                path.write_bytes(original + extra)
                with patch.dict(PINS, {rel:hashlib.sha256(path.read_bytes()).hexdigest()}):
                    with self.assertRaises(ValueError):
                        check_tree(self.root)
                path.write_bytes(original)

    def test_no_default_observer(self):
        view = dict(authoredFilm=True, filmPlanChecked=True, shape="gallery", filmEntry="gallery_pixel")
        require_film(view)
        for field, wrong in dict(authoredFilm=1, filmPlanChecked=False, shape="basin",
                                 filmEntry="other").items():
            with self.subTest(field=field):
                invalid = dict(view)
                del invalid[field]
                with self.assertRaises(ValueError):
                    require_film(invalid)
                invalid[field] = wrong
                with self.assertRaises(ValueError):
                    require_film(invalid)


if __name__ == "__main__":
    unittest.main()

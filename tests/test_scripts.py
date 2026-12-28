"""Tests for the maintenance scripts in scripts/."""

import importlib.util
from pathlib import Path
from unittest.mock import patch

import pytest

_SCRIPTS = Path(__file__).parent.parent / "scripts"


def _load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, _SCRIPTS / f"{name}.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestResaveRawNet2Checkpoint:
    def test_convert_reads_the_legacy_revision_not_the_runtime_pin(self, tmp_path):
        # the runtime pin now points at the already-converted checkpoint, so
        # converting from it would only re-save the zip file
        from Jabberjay.Utilities.hugging_face import revision_for

        script = _load_script("resave_rawnet2_checkpoint")
        with (
            patch.object(script, "_torch_version", return_value=(2, 15)),
            patch.object(
                script, "hf_hub_download", side_effect=RuntimeError("stop")
            ) as mock_download,
            pytest.raises(RuntimeError, match="stop"),
        ):
            script.convert(tmp_path / "out.pth")

        revision = mock_download.call_args.kwargs["revision"]
        assert revision == script.LEGACY_REVISION
        assert revision != revision_for(script.REPO_ID)

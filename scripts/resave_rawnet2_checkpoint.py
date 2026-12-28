#!/usr/bin/env python3
"""Re-save the RawNet2 checkpoint in torch's zipfile serialization format.

The original ``pre_trained_DF_RawNet2.pth`` (revision ``LEGACY_REVISION``)
predates PyTorch 1.6 and uses the legacy (non-zip) format, which torch >= 2.16 refuses to load with
``weights_only=True``. This script rewrites it with ``torch.save`` so it loads
safely on current torch, without ever unpickling it with ``weights_only=False``.

1. Convert, on a torch that can still read the legacy format safely:

       uv run --with "torch==2.15.0" python scripts/resave_rawnet2_checkpoint.py \\
           convert OUTPUT.pth

   This downloads ``LEGACY_REVISION`` (not Jabberjay's runtime pin, which
   already points at the converted file), loads it with ``weights_only=True``,
   writes OUTPUT.pth, then reloads OUTPUT.pth and checks that every tensor
   is identical to the original and that it loads into ``RawNet``.

2. Check the result on the project's own torch (>= 2.16):

       uv run python scripts/resave_rawnet2_checkpoint.py check OUTPUT.pth

3. Upload OUTPUT.pth to MattyB95/pre_trained_DF_RawNet2 under the same
   filename, update its commit hash in
   ``src/Jabberjay/Utilities/hugging_face.py``, and run
   ``just test-integration``.
"""

import argparse
import hashlib
import sys
import zipfile
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download

from Jabberjay.Models.RawNet2.model import RawNet
from Jabberjay.Models.RawNet2.run import FILENAME, REPO_ID, _load_config

# The legacy (pre-1.6 format) checkpoint this script converts. Jabberjay's
# runtime pin now points at the converted revision, so conversion must read
# this one explicitly rather than follow the pin.
LEGACY_REVISION = "7853bd7b723aeed2ada7ce92684c4c5a3c75627f"

# The first torch release that refuses legacy checkpoints with weights_only=True
_LEGACY_LOAD_LIMIT = (2, 16)


def _torch_version() -> tuple[int, int]:
    major, minor = torch.__version__.split("+")[0].split(".")[:2]
    return int(major), int(minor)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load(path: Path) -> dict:
    state_dict = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(state_dict, dict):
        sys.exit(f"ERROR: {path} holds a {type(state_dict).__name__}, not a dict")
    return state_dict


def _same(a: object, b: object) -> bool:
    if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor):
        return a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b)
    return type(a) is type(b) and a == b


def _check_loads_into_model(state_dict: dict) -> None:
    # Mirrors RawNet2/run.py: the model recomputes the sinc filter bank itself
    weights = {k: v for k, v in state_dict.items() if k != "Sinc_conv.filters"}
    RawNet(_load_config(), "cpu").load_state_dict(weights)  # strict by default


def _check_file(path: Path) -> dict:
    if not zipfile.is_zipfile(path):
        sys.exit(f"ERROR: {path} is not in torch's zipfile format")
    state_dict = _load(path)
    _check_loads_into_model(state_dict)
    return state_dict


def convert(output: Path) -> None:
    if _torch_version() >= _LEGACY_LOAD_LIMIT:
        sys.exit(
            f"ERROR: torch {torch.__version__} cannot read the legacy checkpoint "
            'with weights_only=True; run this under uv run --with "torch==2.15.0"'
        )
    if output.exists():
        sys.exit(f"ERROR: {output} already exists; choose another path")

    source = Path(
        hf_hub_download(repo_id=REPO_ID, filename=FILENAME, revision=LEGACY_REVISION)
    )
    print(f"Source: {source}")
    print(f"  sha256 {_sha256(source)}")
    original = _load(source)

    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(original, output)  # zipfile format is torch.save's default

    resaved = _check_file(output)
    if resaved.keys() != original.keys():
        sys.exit("ERROR: re-saved checkpoint has different keys")
    changed = [k for k in original if not _same(original[k], resaved[k])]
    if changed:
        sys.exit(f"ERROR: re-saved values differ for: {', '.join(changed)}")

    print(f"Wrote: {output}")
    print(f"  sha256 {_sha256(output)}")
    print(f"  {len(original)} entries identical to the original; loads into RawNet")


def check(path: Path) -> None:
    state_dict = _check_file(path)
    print(f"OK: {path} loads with weights_only=True on torch {torch.__version__}")
    print(f"  {len(state_dict)} entries; loads into RawNet")
    print(f"  sha256 {_sha256(path)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("convert", help="re-save the pinned checkpoint").add_argument(
        "output", type=Path
    )
    sub.add_parser("check", help="verify a re-saved checkpoint").add_argument(
        "path", type=Path
    )
    args = parser.parse_args()
    if args.command == "convert":
        convert(args.output)
    else:
        check(args.path)


if __name__ == "__main__":
    main()

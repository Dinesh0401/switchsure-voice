"""Render the managed GPU deployment using public identifiers and immutable image digests."""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from string import Template

_LABEL = r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?"
_IMAGE = r"[a-z0-9][-a-z0-9./_]+/[a-z0-9][-a-z0-9._]*@sha256:[0-9a-f]{64}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    patterns = {
        "project": r"[a-z][a-z0-9-]{4,28}[a-z0-9]",
        "hostname": rf"{_LABEL}(?:\.{_LABEL})+",
        "certificate-map": _LABEL,
        "api-image": _IMAGE,
        "worker-image": _IMAGE,
    }
    for field in patterns:
        parser.add_argument("--" + field, required=True)
    values: dict[str, str] = vars(parser.parse_args())
    for field, pattern in patterns.items():
        if not re.fullmatch(pattern, values[field.replace("-", "_")]):
            parser.error(f"--{field} has an invalid identifier or missing image digest")
    template = Path(__file__).with_name("managed.yaml.in").read_text(encoding="utf-8")
    sys.stdout.write(Template(template).substitute(values))


if __name__ == "__main__":
    main()

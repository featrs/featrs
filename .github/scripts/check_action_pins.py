"""Reject GitHub Actions references that a moved tag or branch could change.

Every external action and reusable workflow must be pinned to a full-length
commit SHA, and every `docker://` image to a sha256 digest. Local references
(`./...`) are allowed. Keep the release in a trailing comment, which
Dependabot updates together with the SHA:

    uses: actions/checkout@<full-length commit SHA> # v4.4.0

Usage: python3 .github/scripts/check_action_pins.py [PATH ...]

Each PATH is a YAML file or a directory searched recursively for `*.yml` and
`*.yaml` files. The default is `.github`.
"""

import pathlib
import re
import sys

# A `uses:` key, as a list item or a mapping entry, and its unquoted value.
USES = re.compile(r"""^\s*(?:-\s+)?uses\s*:\s*["']?([^\s"'#]+)""")
COMMIT_SHA = re.compile(r"@[0-9a-f]{40}$")
IMAGE_DIGEST = re.compile(r"@sha256:[0-9a-f]{64}$")


def unpinned_refs(path):
    """Yield (line number, reference, expected pin) for each mutable `uses:`."""
    lines = path.read_text(encoding="utf-8").splitlines()
    for number, line in enumerate(lines, start=1):
        match = USES.match(line)
        if match is None:
            continue
        ref = match.group(1)
        if ref.startswith("./"):
            continue
        if ref.startswith("docker://"):
            if not IMAGE_DIGEST.search(ref):
                yield number, ref, "a sha256 image digest"
        elif not COMMIT_SHA.search(ref):
            yield number, ref, "a full-length commit SHA"


def yaml_files(paths):
    """Expand directories into the YAML files below them."""
    for path in paths:
        if path.is_dir():
            yield from sorted(
                p
                for p in path.rglob("*")
                if p.suffix in (".yml", ".yaml") and p.is_file()
            )
        else:
            yield path


def main(args):
    paths = [pathlib.Path(arg) for arg in args] or [pathlib.Path(".github")]
    files = list(yaml_files(paths))
    failures = 0
    for path in files:
        for number, ref, pin in unpinned_refs(path):
            print(f"{path}:{number}: {ref} is not pinned to {pin}")
            failures += 1
    if failures:
        print(
            f"{failures} reference(s) use a tag or branch that can move. Pin "
            "each one to a full-length commit SHA and keep the release in a "
            "comment, for example: uses: actions/checkout@<sha> # v4.4.0"
        )
        return 1
    print(f"Checked {len(files)} file(s): every external reference is pinned.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

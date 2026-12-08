"""Reject GitHub Actions references that a moved tag or branch could change.

Every external action and reusable workflow must be pinned to a full-length
commit SHA, and every `docker://` image to a sha256 digest. Local references
(`./...`) are allowed. Keep the release in a trailing comment, which
Dependabot updates together with the SHA:

    uses: actions/checkout@<full-length commit SHA> # v4.4.0

Usage: python3 .github/scripts/check_action_pins.py [PATH ...]

Each PATH is a YAML file or a directory searched recursively for `*.yml` and
`*.yaml` files. The default is `.github`.

The files are read line by line, so the check needs only the runner's
python3. It finds `uses` keys in block style and in flow collections
(`- { uses: ... }`), quoted or not, also on the later lines of a flow
collection that spans several lines, and it ignores the text of block scalars
such as `run: |` and of quoted strings, where `uses:` is not a key. A quoted
string can continue on later lines that are indented beyond its key. The
reference must be on the same line as its key: a `uses` key whose value
starts on a later line, or is a block scalar, fails the check, because the
line-by-line scan cannot read that value.
"""

import pathlib
import re
import sys

# A double- or single-quoted string. In a single-quoted one, `''` is a quote.
QUOTED = re.compile(r""""(?:[^"\\]|\\.)*"|'(?:[^']|'')*'(?!')""")
# The rest of a string that an earlier line opened, up to its closing quote.
STRING_END = {
    '"': re.compile(r'(?:[^"\\]|\\.)*"'),
    "'": re.compile(r"(?:[^']|'')*'(?!')"),
}
# Quoted text that holds no YAML structure, such as a quoted key or reference.
WORD = re.compile(r"""[^\s{}\[\],#"']*""")
# A comment: `#` at the start of a line or after whitespace.
COMMENT = re.compile(r"(?:^|\s)#.*")
# A `uses` key in block style, after any list dashes, and its value, which is
# empty when the value does not start on the key's line.
BLOCK_USES = re.compile(r"^\s*(?:-\s+)*uses\s*:\s*([^\s,}\]#]*)")
# A `uses` key inside a flow collection, after its `{` or `[` or a `,`, and
# its value.
FLOW_USES = re.compile(r"[\[{,]\s*uses\s*:\s*([^\s,}\]#]*)")
# A line whose value starts a block scalar: `key: |`, `key: >-`, `- |`.
BLOCK_SCALAR = re.compile(r"(?::|(?:^|\s)-)\s+[|>][-+1-9]*$")
# The indentation and the list dashes before a key.
PREFIX = re.compile(r"^( *)((?:-\s+)*)")
# The start of a value in block style: after the indentation, any list dashes,
# a key and its `:`, and properties such as an anchor or a tag.
BLOCK_VALUE = re.compile(
    r"""^ *(?:-\s+)*(?:(?:""|[^\s:#{\[\]"'][^:#]*?)\s*:\s+)?(?:[&!]\S*\s+)*"""
)
# A quote that starts a value inside a flow collection: after its `[` or `{`,
# a `,`, or a `:` and a space. `""` is what unquote() leaves of a string.
FLOW_QUOTE = re.compile(r"""(?:[\[{,]|:\s)\s*(?:[&!]\S*\s+)*(?=["'])(?!"")""")
COMMIT_SHA = re.compile(r"@[0-9a-f]{40}$")
IMAGE_DIGEST = re.compile(r"@sha256:[0-9a-f]{64}$")


def unquote(line):
    """Replace each quoted string with its text if that is a single word, such
    as a quoted key or reference, and with "" otherwise, so that `uses:`, `{`
    or `#` inside a string is not taken for YAML."""

    def replace(match):
        text = match.group(0)[1:-1]
        return text if WORD.fullmatch(text) else '""'

    return QUOTED.sub(replace, line)


def opening_quote(code, in_flow):
    """Return the index of a quote in `code` that opens a string the line
    does not close, or -1.

    unquote() has already replaced the strings that the line closes, so a
    quote left at the start of a value opens a string that continues on the
    next lines. A quote inside a plain value, as in `run: echo "it's`, is
    text."""
    start = BLOCK_VALUE.match(code).end()
    first = code[start : start + 1]
    if first in ('"', "'") and not code.startswith('""', start):
        return start
    if not in_flow and first not in ("{", "["):
        return -1
    match = FLOW_QUOTE.search(code, 0 if in_flow else start)
    return match.end() if match else -1


def block_scalar_column(code):
    """Return the column that the text of a block scalar started on this line
    is indented beyond, or None if the line starts no block scalar."""
    if not BLOCK_SCALAR.search(code):
        return None
    indent, dashes = PREFIX.match(code).groups()
    if code[len(indent) + len(dashes) :].startswith(("|", ">")):
        # `- |`: the list item is the scalar, so its text is indented beyond
        # the item's dash.
        return len(indent) + dashes.rstrip().rfind("-")
    # `key: |` or `- key: |`: the text is indented beyond the key.
    return len(indent) + len(dashes)


def unpinned_refs(path):
    """Yield (line number, problem) for each `uses` whose reference can move
    or is not on the same line as its key."""
    lines = path.read_text(encoding="utf-8").splitlines()
    block_column = None
    # The number of flow collections (`{ ... }`, `[ ... ]`) still open at the
    # start of the line, so that keys on their continuation lines are found.
    flow_depth = 0
    # The quote of a string that an earlier line opened and has not closed,
    # and the column that the later lines of that string are indented beyond.
    open_quote = None
    string_column = 0
    for number, line in enumerate(lines, start=1):
        if block_column is not None:
            text = line.lstrip(" ")
            if not text.strip() or len(line) - len(text) > block_column:
                continue
            block_column = None
        indent, dashes = PREFIX.match(line).groups()
        if open_quote:
            text = line.lstrip(" ")
            if text.strip() and len(line) - len(text) <= string_column:
                # The string cannot continue on a line indented no further
                # than its key, so a quote that was not closed does not hide
                # the keys after it: read the line as YAML.
                open_quote = None
            else:
                end = STRING_END[open_quote].match(line)
                if not end:
                    continue
                # Read what follows the string, such as `, key: value }`.
                line = "_" + line[end.end() :]
                open_quote = None
        code = COMMENT.sub("", unquote(line)).rstrip()
        quote = opening_quote(code, flow_depth > 0)
        if quote >= 0:
            open_quote = code[quote]
            # After a key, the string continues on lines indented beyond
            # the key; a string that starts the line, as in `- "text`,
            # continues on lines indented as far as its quote.
            column = len(indent) + len(dashes)
            string_column = column - 1 if quote == column else column
            code = code[:quote].rstrip()
        refs = []
        match = BLOCK_USES.match(code)
        if match:
            refs.append(match.group(1))
        if flow_depth or "{" in code or "[" in code:
            refs.extend(flow.group(1) for flow in FLOW_USES.finditer(code))
        opened = code.count("{") + code.count("[")
        closed = code.count("}") + code.count("]")
        flow_depth = max(0, flow_depth + opened - closed)
        for ref in refs:
            if not ref or ref.startswith(("|", ">")):
                yield number, (
                    "uses has no reference on its own line; write the pinned "
                    "reference on the same line as the key"
                )
            elif ref.startswith("./"):
                continue
            elif ref.startswith("docker://"):
                if not IMAGE_DIGEST.search(ref):
                    yield number, f"{ref} is not pinned to a sha256 image digest"
            elif not COMMIT_SHA.search(ref):
                yield number, f"{ref} is not pinned to a full-length commit SHA"
        block_column = block_scalar_column(code)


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
        for number, problem in unpinned_refs(path):
            print(f"{path}:{number}: {problem}")
            failures += 1
    if failures:
        print(
            f"{failures} reference(s) are not pinned on their line. Pin each "
            "one to a full-length commit SHA on the same line as its `uses` "
            "key and keep the release in a comment, for example: "
            "uses: actions/checkout@<sha> # v4.4.0"
        )
        return 1
    print(f"Checked {len(files)} file(s): every external reference is pinned.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

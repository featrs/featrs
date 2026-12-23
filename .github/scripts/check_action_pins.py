r"""Reject GitHub Actions references that a moved tag or branch could change.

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
such as `run: |` and of quoted strings, where `uses:` is not a key. A quote
opens a string only where a key or a value starts; one inside a plain
scalar, as in `name: it's`, is text. A quoted string can continue on later
lines that are indented beyond its key.
Escapes in double-quoted keys and references are decoded (`"\x75ses"` is
`uses`). Anchors and tags (`&step`, `!!map`, `!<tag:...>`) are skipped
wherever a key or a value starts, so `- &step { uses: ... }` is read as a
flow mapping and `run: &script |` as a block scalar, also when the `|` is on
a line of its own after its key. The `---` that starts a document, as in
`--- { ... }`, and a byte order mark are skipped too. The reference must be
on the same line as its key: a `uses` key whose value starts on a later
line, or is a block scalar, fails the check, because the line-by-line scan
cannot read that value. So does an alias key (`*name : ...`) or an explicit
key (`? ...`), because the scan cannot tell which key it is.
"""

import pathlib
import re
import sys

# A quote, which opens a string only where a key or a value starts.
QUOTE = re.compile(r"""["']""")
# A double- or single-quoted string. In a single-quoted one, `''` is a quote.
QUOTED = re.compile(r""""(?:[^"\\]|\\.)*"|'(?:[^']|'')*'(?!')""")
# The rest of a string that an earlier line opened, up to its closing quote.
STRING_END = {
    '"': re.compile(r'(?:[^"\\]|\\.)*"'),
    "'": re.compile(r"(?:[^']|'')*'(?!')"),
}
# An escape in a double-quoted string, and what the one-letter escapes that
# do not stand for their own letter (as `\"` does) stand for.
ESCAPE = re.compile(r"\\(x[0-9A-Fa-f]{2}|u[0-9A-Fa-f]{4}|U[0-9A-Fa-f]{8}|.)")
ESCAPED = dict(
    zip("0abtnvfreN_LP", "\0\a\b\t\n\v\f\r\x1b\x85\xa0\u2028\u2029")
)
# Quoted text that holds no YAML structure, such as a quoted key or reference,
# and does not start with an indicator such as `&`, `!`, `*` or `|`.
WORD = re.compile(r"""(?:[^\s{}\[\],#"'&!*|>?:%@`-][^\s{}\[\],#"']*)?""")
# A comment: `#` at the start of a line or after whitespace.
COMMENT = re.compile(r"(?:^|\s)#.*")
# An anchor (`&step`) or a tag (`!!map`, `!local`, `!<tag:yaml.org,2002:map>`)
# before a key or a value. It ends at whitespace or at a flow indicator.
PROPERTY = (
    r"(?:&[^\s,\[\]{}]*|!<[^\s>]*>|!(?!<)[^\s,\[\]{}]*)(?=[\s,\[\]{}]|$)"
)
# Any anchors and tags, in either order.
PROPERTIES = r"(?:" + PROPERTY + r"\s*)*"
# A `uses` key followed by any properties of its value. Comments have already
# been removed; flow delimiters are ordinary scalar text outside collections.
USES = PROPERTIES + r"uses\s*:\s*" + PROPERTIES
LINE_USES = r"^\s*(?:-\s+)*" + USES
BLOCK_USES = re.compile(LINE_USES + r"(.*)")
FLOW_REFERENCE = r"([^,}\]]*)"
FLOW_LINE_USES = re.compile(LINE_USES + FLOW_REFERENCE)
FLOW_USES = re.compile(r"[\[{,]\s*" + USES + FLOW_REFERENCE)
# A key that the check cannot read: an alias (`*name :`) or an explicit key
# (`? ...`), in block style or inside a flow collection.
UNREADABLE = r"(?:\*[^\s,\[\]{}]+\s*:(?:\s|$)|\?(?:\s|$))"
BLOCK_UNREADABLE = re.compile(r"^\s*(?:-\s+)*" + PROPERTIES + UNREADABLE)
FLOW_UNREADABLE = re.compile(r"[\[{,]\s*" + PROPERTIES + UNREADABLE)
# A block scalar header: `|` or `>`, then an indentation indicator and a
# chomping indicator in either order, as in `|2-` or `>+`.
BLOCK_SCALAR = re.compile(r"[|>](?:[1-9][-+]?|[-+][1-9]?)?")
# The indentation and the list dashes before a key.
PREFIX = re.compile(r"^( *)((?:-(?:\s+|$))*)")
# A key in block style: "" (what unquote() leaves of a string) or a plain key,
# which does not start with an indicator such as `&` or `*`, and in which a
# `:` is not followed by a space, as in `a:b`.
KEY = r"""(?:""|(?:[^\s:#{\[\]"'&!*]|:(?=\S))(?:[^:]|:(?!\s|$))*?)"""
# The start of a value in block style: after the indentation, any list dashes
# and properties, a key and its `:`, and the properties of the value.
BLOCK_VALUE = re.compile(
    r"^ *(?:-(?:\s+|$))*"
    + PROPERTIES
    + r"(?:(?P<key>"
    + KEY
    + r"?\s*:(?:\s+|$))"
    + PROPERTIES
    + r")?"
)
# A quote that starts a value inside a flow collection: after its `[` or `{`,
# a `,`, or a `:` and a space. `""` is what unquote() leaves of a string.
FLOW_QUOTE = re.compile(
    r"(?:[\[{,]|:\s)\s*" + PROPERTIES + r"""(?=["'])(?!"")"""
)
# The text before a key or a value, such as a quoted string: a flow
# indicator, a `-`, `?` or `:` indicator and a space, or the `:` after a
# flow collection as in `[a]:"b"`, then any properties. At the start of a
# line (LINE_START), only the indentation and any properties.
NODE_START = re.compile(
    r"(?:[\[{,]|(?<!\S)[-?]\s|:\s|[\]}]\s*:)\s*(?:" + PROPERTY + r"\s+)*$"
)
LINE_START = re.compile(r"\s*(?:" + PROPERTY + r"\s+)*")
# The `---` that starts a document, which can be followed by its first node,
# as in `--- { ... }`.
DOCUMENT_START = re.compile(r"---(?:\s+|$)")
COMMIT_SHA = re.compile(r"^[^@]+@[0-9a-f]{40}$")
IMAGE_DIGEST = re.compile(r"^docker://[^@]+@sha256:[0-9a-f]{64}$")


def decode(text):
    r"""Decode the escapes of a double-quoted string: `"\x75ses"` is `uses`."""

    def replace(match):
        escape = match.group(1)
        if len(escape) == 1:
            return ESCAPED.get(escape, escape)
        value = int(escape[1:], 16)
        return chr(value) if value <= sys.maxunicode else "\ufffd"

    return ESCAPE.sub(replace, text)


def unquote(line, line_start=True):
    """Replace each quoted string with its text if that is a single word, such
    as a quoted key or reference, and with "" otherwise, so that `uses:`, `{`
    or `#` inside a string is not taken for YAML.

    A quote opens a string only where a node starts: after a flow indicator,
    after a `-`, `?` or `:` indicator, after the `:` of a quoted key as in
    `"a":"b"`, after properties, and at the start of the line unless
    `line_start` is False. A quote inside a plain scalar, as in
    `name: it's`, is text."""

    def replace(match):
        text = match.group(0)
        if text.startswith('"'):
            text = decode(text[1:-1])
        else:
            text = text[1:-1].replace("''", "'")
        return text if WORD.fullmatch(text) else '""'

    out = ""
    pos = 0
    # Where the last string ended in `out`.
    string_end = None
    while True:
        found = QUOTE.search(line, pos)
        if not found:
            return out + line[pos:]
        out += line[pos : found.start()]
        pos = found.start()
        if (
            NODE_START.search(out)
            or (line_start and LINE_START.fullmatch(out))
            or (string_end is not None and out[string_end:].strip() == ":")
        ):
            match = QUOTED.match(line, pos)
            if not match:
                # The string continues on the next line.
                return out + line[pos:]
            out += replace(match)
            string_end = len(out)
            pos = match.end()
        else:
            out += line[pos]
            pos += 1


def flow_start(code, in_flow):
    """Return where the part of `code` inside a flow collection starts: 0 if
    the line starts inside one, the start of a value that opens one, or -1.
    A `{` or `[` inside a plain value, as in `run: echo ${{ x }}`, is text."""
    if in_flow:
        return 0
    start = BLOCK_VALUE.match(code).end()
    return start if code[start : start + 1] in ("{", "[") else -1


def opening_quote(code, flow, line_start):
    """Return the index of a quote in `code` that opens a string the line
    does not close, or -1. `flow` is where the part of `code` inside a flow
    collection starts, or -1, and `line_start` is as for unquote().

    unquote() has already replaced the strings that the line closes, so a
    quote left at the start of a value opens a string that continues on the
    next lines. A quote inside a plain value, as in `run: echo "it's`, is
    text."""
    match = BLOCK_VALUE.match(code)
    start = match.end()
    first = code[start : start + 1]
    if (
        first in ('"', "'")
        and not code.startswith('""', start)
        and (line_start or match.group("key") is not None)
    ):
        return start
    if flow < 0:
        return -1
    match = FLOW_QUOTE.search(code, flow)
    return match.end() if match else -1


def block_scalar(code, pending):
    """Return (column, pending) for a line outside flow collections.

    `column` is the column that the text of a block scalar started on the
    line is indented beyond, or None if the line starts none. The returned
    `pending` is that column for a value that starts on a later line, as
    after `run:`, `- &step` or `run: &script`, or None. The `pending` of
    the line before lets a `|` on a line of its own be read as the value of
    the key or dash before it."""
    if not code:
        # A blank line or a comment.
        return None, pending
    match = BLOCK_VALUE.match(code)
    indent, dashes = PREFIX.match(code).groups()
    if match.group("key") is not None:
        # `key: |` or `- key: &x |`: the text is indented beyond the key.
        column = len(indent) + len(dashes)
    elif dashes:
        # `- |` or `- &x |`: the list item is the scalar, so its text is
        # indented beyond the item's dash.
        column = len(indent) + dashes.rstrip().rfind("-")
    elif pending is not None and len(indent) >= pending:
        # `|` or properties on a line of their own.
        column = pending
    else:
        column = None
    rest = code[match.end() :]
    if not rest:
        return None, column
    if BLOCK_SCALAR.fullmatch(rest):
        return column, None
    return None, None


def unpinned_refs(path):
    """Yield (line number, problem) for each `uses` whose reference can move
    or is not on the same line as its key, and for each key the check cannot
    read."""
    # "utf-8-sig" drops a byte order mark, which would hide a `{` or a `---`
    # at the start of the first line.
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    block_column = None
    # The column that a value which starts on a later line is indented
    # beyond, as after `run:` or `run: &script`.
    pending = None
    # The number of flow collections (`{ ... }`, `[ ... ]`) still open at the
    # start of the line, so that keys on their continuation lines are found.
    flow_depth = 0
    # Whether a node can start at the start of the line. Inside a flow
    # collection, a line can continue the plain scalar that ends the line
    # before, as `'s` continues `it` in `{ name: it` and `'s, uses: ... }`.
    line_start = True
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
        document = DOCUMENT_START.match(line)
        if document:
            # Read the first node of the document, as in `--- { ... }`, as if
            # it started the line.
            line = " " * document.end() + line[document.end() :]
        code = COMMENT.sub("", unquote(line, line_start)).rstrip()
        flow = flow_start(code, flow_depth > 0)
        quote = opening_quote(code, flow, line_start)
        if quote >= 0:
            open_quote = code[quote]
            # After a key, the string continues on lines indented beyond
            # the key; a string that starts the line, as in `- "text`,
            # continues on lines indented as far as its quote.
            column = len(indent) + len(dashes)
            string_column = column - 1 if quote == column else column
            code = code[:quote].rstrip()
        if BLOCK_UNREADABLE.match(code) or (
            flow >= 0 and FLOW_UNREADABLE.search(code, flow)
        ):
            yield number, (
                "the key is an alias or a `?` key, which the check cannot "
                "read; write it as a plain key"
            )
        refs = []
        match = (FLOW_LINE_USES if flow_depth else BLOCK_USES).match(code)
        if match:
            refs.append(match.group(1))
        if flow >= 0:
            refs.extend(m.group(1) for m in FLOW_USES.finditer(code, flow))
            part = code[flow:]
            opened = part.count("{") + part.count("[")
            closed = part.count("}") + part.count("]")
            flow_depth = max(0, flow_depth + opened - closed)
        for ref in refs:
            ref = ref.rstrip()
            if not ref or ref.startswith(("|", ">")):
                yield number, (
                    "uses has no reference on its own line; write the pinned "
                    "reference on the same line as the key"
                )
            elif ref.startswith("./"):
                continue
            elif ref.startswith("docker://"):
                if not IMAGE_DIGEST.fullmatch(ref):
                    yield number, f"{ref} is not pinned to a sha256 image digest"
            elif not COMMIT_SHA.search(ref):
                yield number, f"{ref} is not pinned to a full-length commit SHA"
        if code:
            line_start = flow_depth == 0 or bool(NODE_START.search(code + " "))
        if quote < 0 and flow_depth == 0:
            block_column, pending = block_scalar(code, pending)
        else:
            # A block scalar cannot start inside a flow collection or a
            # string.
            pending = None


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
            f"{failures} problem(s). Pin each reference to a full-length "
            "commit SHA on the same line as its plain `uses` key and keep "
            "the release in a comment, for example: "
            "uses: actions/checkout@<sha> # v4.4.0"
        )
        return 1
    print(f"Checked {len(files)} file(s): every external reference is pinned.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

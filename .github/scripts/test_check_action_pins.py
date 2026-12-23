"""Tests for check_action_pins.py.

Run: python3 -B -m unittest discover -s .github/scripts -p "test_*.py"
"""

import contextlib
import io
import pathlib
import tempfile
import unittest

import check_action_pins

SHA = "11d5960a326750d5838078e36cf38b85af677262"
DIGEST = "sha256:" + "0" * 64
TAG_PROBLEM = "actions/checkout@v4 is not pinned to a full-length commit SHA"
NOT_ON_LINE = (
    "uses has no reference on its own line; write the pinned reference on "
    "the same line as the key"
)
UNREADABLE = (
    "the key is an alias or a `?` key, which the check cannot read; write "
    "it as a plain key"
)


def problems(workflow):
    """Return what the check reports for one workflow file."""
    with tempfile.TemporaryDirectory() as directory:
        path = pathlib.Path(directory, "workflow.yml")
        path.write_text(workflow, encoding="utf-8")
        return list(check_action_pins.unpinned_refs(path))


class UnpinnedRefsTest(unittest.TestCase):
    def test_sha_on_the_key_line_passes(self):
        workflow = f"steps:\n  - uses: actions/checkout@{SHA} # v4.4.0\n"
        self.assertEqual(problems(workflow), [])

    def test_decoy_sha_suffix_fails(self):
        ref = "actions/checkout@v4@0123456789abcdef0123456789abcdef01234567"
        self.assertEqual(
            problems(f"steps:\n  - uses: {ref}\n"),
            [(2, f"{ref} is not pinned to a full-length commit SHA")],
        )

    def test_tag_on_the_key_line_fails(self):
        workflow = "steps:\n  - uses: actions/checkout@v4\n"
        self.assertEqual(problems(workflow), [(2, TAG_PROBLEM)])

    def test_block_plain_reference_keeps_punctuation(self):
        for suffix in (",preview", "]preview", "}preview", "#preview"):
            with self.subTest(suffix=suffix):
                ref = f"example/action@v1{suffix}"
                workflow = f"steps:\n  - uses: {ref} # release\n"
                self.assertEqual(
                    problems(workflow),
                    [(2, f"{ref} is not pinned to a full-length commit SHA")],
                )

    def test_tag_on_the_next_line_fails(self):
        workflow = "steps:\n  - uses:\n      actions/checkout@v4\n"
        self.assertEqual(problems(workflow), [(2, NOT_ON_LINE)])

    def test_sha_on_the_next_line_fails_closed(self):
        # Valid YAML, but the line-by-line scan cannot read the value.
        workflow = f"steps:\n  - uses:\n      actions/checkout@{SHA}\n"
        self.assertEqual(problems(workflow), [(2, NOT_ON_LINE)])

    def test_block_scalar_value_fails_closed(self):
        workflow = f"steps:\n  - uses: >-\n      actions/checkout@{SHA}\n"
        self.assertEqual(problems(workflow), [(2, NOT_ON_LINE)])

    def test_flow_mapping_value_on_the_next_line_fails(self):
        workflow = "steps:\n  - { uses:\n      actions/checkout@v4 }\n"
        self.assertEqual(problems(workflow), [(2, NOT_ON_LINE)])

    def test_flow_mapping_on_one_line(self):
        workflow = (
            "steps:\n"
            "  - { uses: actions/checkout@v4 }\n"
            f"  - {{ name: Check out, uses: actions/checkout@{SHA} }}\n"
        )
        self.assertEqual(problems(workflow), [(2, TAG_PROBLEM)])

    def test_flow_mapping_over_several_lines(self):
        # The `uses` line of the first step has no `{` of its own.
        workflow = (
            "steps:\n"
            "  - { name: Check out,\n"
            "      id: checkout, uses: actions/checkout@v4 }\n"
            "  - { name: Check out,\n"
            f"      uses: actions/checkout@{SHA}, id: pinned }}\n"
        )
        self.assertEqual(problems(workflow), [(3, TAG_PROBLEM)])

    def test_flow_sequence(self):
        workflow = (
            "steps: [ uses: actions/checkout@v4,\n"
            f"  {{ name: Pinned, uses: actions/checkout@{SHA} }},\n"
            "  { name: Check out, id: checkout,\n"
            "    if: true, uses: actions/checkout@v4 } ]\n"
        )
        self.assertEqual(
            problems(workflow), [(1, TAG_PROBLEM), (4, TAG_PROBLEM)]
        )

    def test_expression_over_several_lines(self):
        # The braces of a `${{ }}` expression close on a later line; the
        # key after it is still read.
        workflow = (
            "steps:\n"
            "  - if: ${{ github.event_name == 'push' &&\n"
            "      github.ref == 'refs/heads/main' }}\n"
            "    uses: actions/checkout@v4\n"
        )
        self.assertEqual(problems(workflow), [(4, TAG_PROBLEM)])

    def test_quoted_string_over_several_lines(self):
        workflow = (
            "steps:\n"
            '  - name: "Check the\n'
            '      uses: example"\n'
            "    run: echo ok\n"
            "  - name: 'It''s\n"
            "      { uses: example'\n"
            "    uses: actions/checkout@v4\n"
        )
        self.assertEqual(problems(workflow), [(7, TAG_PROBLEM)])

    def test_quoted_string_in_a_flow_mapping_over_several_lines(self):
        workflow = (
            "steps:\n"
            '  - { name: "Check the\n'
            '      uses: example", uses: actions/checkout@v4 }\n'
        )
        self.assertEqual(problems(workflow), [(3, TAG_PROBLEM)])

    def test_quote_inside_a_plain_value(self):
        # The quotes of `echo "it's` are text and open no string.
        workflow = (
            "steps:\n"
            "  - run: echo \"it's\n"
            "    uses: actions/checkout@v4\n"
        )
        self.assertEqual(problems(workflow), [(3, TAG_PROBLEM)])

    def test_quote_inside_a_plain_scalar_hides_no_key(self):
        # A quote inside a plain scalar, also one that continues on the next
        # line of a flow mapping, does not pair with a later quote.
        workflow = (
            "steps:\n"
            "  - { name: it's, uses: actions/checkout@v4, with: { a: 'b' } }\n"
            '  - { name: say "hi, uses: actions/checkout@v4, id: "x" }\n'
            "  - it's: { uses: actions/checkout@v4, n: 'y' }\n"
            "  - { name: it\n"
            "      's, uses: actions/checkout@v4, id: 'x' }\n"
            f'  - {{"name":"it\'s","uses":"actions/checkout@{SHA}"}}\n'
            "  - { name: a'b, uses: ./local } # it's 'x', uses: y\n"
        )
        self.assertEqual(
            problems(workflow), [(n, TAG_PROBLEM) for n in (2, 3, 4, 6)]
        )

    def test_unclosed_quote_does_not_hide_later_keys(self):
        # A missing closing quote: a line indented no further than the key
        # cannot continue the string, so it is read as YAML.
        workflow = (
            "steps:\n"
            '  - name: "Check out\n'
            "    uses: actions/checkout@v4\n"
        )
        self.assertEqual(problems(workflow), [(3, TAG_PROBLEM)])

    def test_escaped_key_and_reference(self):
        workflow = (
            "steps:\n"
            '  - "\\x75ses": actions/checkout@v4\n'
            '  - { "use\\u0073": actions/checkout@v4 }\n'
            '  - uses: "\\x61ctions/checkout@v4"\n'
            f'  - "\\x75ses": "actions\\x2fcheckout@{SHA}"\n'
        )
        self.assertEqual(
            problems(workflow),
            [(2, TAG_PROBLEM), (3, TAG_PROBLEM), (4, TAG_PROBLEM)],
        )

    def test_anchors_and_tags(self):
        workflow = (
            "steps:\n"
            "  - !!str uses: actions/checkout@v4\n"
            "  - &step uses: !!str actions/checkout@v4\n"
            "  - { &key uses: &ref actions/checkout@v4 }\n"
            f"  - !!str uses: !!str actions/checkout@{SHA}\n"
        )
        self.assertEqual(
            problems(workflow),
            [(2, TAG_PROBLEM), (3, TAG_PROBLEM), (4, TAG_PROBLEM)],
        )

    def test_anchors_and_tags_before_a_flow_collection(self):
        # A step written as a flow collection, with its anchor or tag before
        # the `{` or `[`, also on the line before.
        workflow = (
            "steps:\n"
            "  - &step {uses: actions/checkout@v4}\n"
            "  - !!map {uses: actions/checkout@v4}\n"
            "  - &s { name: x, uses: actions/checkout@v4 }\n"
            "  - &a !!map { uses: actions/checkout@v4 }\n"
            "  - !<tag:yaml.org,2002:map> &b { uses: actions/checkout@v4 }\n"
            "  - !local [ uses: actions/checkout@v4 ]\n"
            "  - &c\n"
            "    !!map { uses: actions/checkout@v4 }\n"
            f"  - &d {{ uses: actions/checkout@{SHA} }}\n"
        )
        self.assertEqual(
            problems(workflow),
            [(n, TAG_PROBLEM) for n in (2, 3, 4, 5, 6, 7, 9)],
        )

    def test_anchors_and_tags_before_a_block_scalar(self):
        # The text of these block scalars is not YAML, and the key after
        # the last one is.
        workflow = (
            "steps:\n"
            "  - run: &script |\n"
            "      uses: example\n"
            "  - run: !!str >-\n"
            "      uses: example\n"
            "  - run: &s !!str |2-\n"
            "      uses: example\n"
            "  - &x |\n"
            "    uses: example\n"
            "  - run: &t\n"
            "      !!str >+\n"
            "      uses: example\n"
            "    uses: actions/checkout@v4\n"
        )
        self.assertEqual(problems(workflow), [(13, TAG_PROBLEM)])

    def test_document_that_starts_on_its_marker_line(self):
        # The first node of a document can be on the line of its `---`, and
        # a byte order mark can come before it.
        workflow = (
            "--- {name: x, steps: [{uses: actions/checkout@v4}]}\n"
            "--- &w !!map {name: x, steps: [{uses: actions/checkout@v4}]}\n"
            "--- # a comment\n"
            "{name: x, steps: [{uses: actions/checkout@v4}]}\n"
            f"--- {{name: x, steps: [{{uses: actions/checkout@{SHA}}}]}}\n"
        )
        self.assertEqual(
            problems(workflow), [(n, TAG_PROBLEM) for n in (1, 2, 4)]
        )
        for start in ("", "--- "):
            workflow = (
                "\N{BYTE ORDER MARK}"
                + start
                + "{name: x, steps: [{uses: actions/checkout@v4}]}\n"
            )
            self.assertEqual(problems(workflow), [(1, TAG_PROBLEM)])

    def test_alias_and_explicit_keys_fail(self):
        # An alias step (`- *step`) is checked where its anchor is.
        workflow = (
            "keys: [&key uses, &step { uses: ./local }]\n"
            "steps:\n"
            "  - *key : actions/checkout@v4\n"
            "  - ? uses\n"
            "    : actions/checkout@v4\n"
            "  - { ? uses : actions/checkout@v4 }\n"
            "  - *step\n"
        )
        self.assertEqual(
            problems(workflow),
            [(3, UNREADABLE), (4, UNREADABLE), (6, UNREADABLE)],
        )

    def test_quoted_key_and_reference(self):
        workflow = 'steps:\n  - "uses": "actions/checkout@v4"\n'
        self.assertEqual(problems(workflow), [(2, TAG_PROBLEM)])

    def test_block_scalar_text_is_not_a_key(self):
        workflow = (
            "steps:\n"
            "  - run: |\n"
            "      uses:\n"
            "      uses: actions/checkout@v4\n"
        )
        self.assertEqual(problems(workflow), [])

    def test_local_and_docker_references(self):
        workflow = (
            "steps:\n"
            "  - uses: ./.github/actions/setup\n"
            f"  - uses: docker://alpine@{DIGEST}\n"
            "  - uses: docker://alpine:3.20\n"
        )
        self.assertEqual(
            problems(workflow),
            [(4, "docker://alpine:3.20 is not pinned to a sha256 image digest")],
        )


    def test_docker_decoy_digest_fails(self):
        ref = f"docker://alpine@latest@{DIGEST}"
        self.assertEqual(
            problems(f"steps:\n  - uses: {ref}\n"),
            [(2, f"{ref} is not pinned to a sha256 image digest")],
        )


class MainTest(unittest.TestCase):
    def test_exit_status(self):
        with tempfile.TemporaryDirectory() as directory:
            pinned = pathlib.Path(directory, "pinned.yml")
            pinned.write_text(
                f"steps:\n  - uses: actions/checkout@{SHA}\n", encoding="utf-8"
            )
            pathlib.Path(directory, "next-line.yml").write_text(
                "steps:\n  - uses:\n      actions/checkout@v4\n", encoding="utf-8"
            )
            with contextlib.redirect_stdout(io.StringIO()) as output:
                self.assertEqual(check_action_pins.main([str(pinned)]), 0)
                self.assertEqual(check_action_pins.main([directory]), 1)
            self.assertIn("next-line.yml:2: " + NOT_ON_LINE, output.getvalue())


if __name__ == "__main__":
    unittest.main()

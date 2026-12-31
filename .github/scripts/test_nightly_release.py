"""Exercise the nightly decision with local commits and offline responses."""

import os
import pathlib
import subprocess
import sys
import tempfile
import textwrap
import unittest


MANIFEST = """\
[package]
name = "featrs"
version = "0.6.0"

[dependencies.sample]
version = "1.0.0"

[features]
default = []
"""

STUBS = """\
git() {
    if [ "$1" = fetch ]; then
        return 0
    fi
    command git "$@"
}

python3() { "$TEST_PYTHON" "$@"; }

curl() {
    case "$*" in
        */crates/featrs/0.6.1) printf '%s' "$CRATE_STATUS" ;;
        */crates/featrs) printf '{"crate":{"max_stable_version":"%s"}}' "$REGISTRY_VERSION" ;;
        *) return 1 ;;
    esac
}

gh() {
    [ "$*" = 'release view v0.6.1' ] && [ "$GITHUB_RELEASED" = true ]
}

cargo() {
    [ "$*" = 'metadata --no-deps --format-version 1' ]
    printf '%s' '{"packages":[{"version":"0.6.0"}]}'
}

jq() {
    case "$*" in
        *max_stable_version*) python3 -c 'import json, sys; print(json.load(sys.stdin)["crate"]["max_stable_version"])' ;;
        *packages*) python3 -c 'import json, sys; print(json.load(sys.stdin)["packages"][0]["version"])' ;;
        *) return 1 ;;
    esac
}
"""


CARGO_PUBLISH_STUB = """\
cargo() { printf '%s\\n' "$*" >> "$PUBLISH_LOG"; }
"""


def decision_script():
    path = pathlib.Path(__file__).parents[1] / "workflows" / "nightly.yml"
    text = path.read_text(encoding="utf-8")
    step = text.split("      - name: Decide nightly version\n", 1)[1]
    body = step.split("        run: |\n", 1)[1].split("\n      - name: ", 1)[0]
    return textwrap.dedent(body)


def publish_script():
    path = pathlib.Path(__file__).parents[1] / "workflows" / "release-crate.yml"
    text = path.read_text(encoding="utf-8")
    step = text.split("      - name: Publish to crates.io\n", 1)[1]
    body = step.split("        run: |\n", 1)[1].split("\n      - name: ", 1)[0]
    return textwrap.dedent(body)


class NightlyDecisionTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.repo = pathlib.Path(temporary.name)
        self.manifest = self.repo / "Cargo.toml"
        self.output = self.repo / "step-output"
        self.env = os.environ.copy()
        for name in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE"):
            self.env.pop(name, None)
        self.env.update(
            GIT_AUTHOR_NAME="Test",
            GIT_AUTHOR_EMAIL="test@example.com",
            GIT_COMMITTER_NAME="Test",
            GIT_COMMITTER_EMAIL="test@example.com",
        )
        self.git("init", "-q")
        self.commit_manifest(MANIFEST)
        base = self.git("rev-parse", "HEAD").strip()
        nightly_manifest = MANIFEST.replace('version = "0.6.0"', 'version = "0.6.1"')
        self.commit_manifest(nightly_manifest)
        self.git("tag", "v0.6.1")
        self.git("checkout", "-q", "--detach", base)

    def git(self, *args):
        return subprocess.run(
            [
                "git",
                "-c", f"core.hooksPath={os.devnull}",
                "-c", "commit.gpgsign=false",
                "-c", "tag.gpgsign=false",
                *args,
            ],
            cwd=self.repo,
            env=self.env,
            capture_output=True,
            text=True,
            check=True,
        ).stdout

    def commit_manifest(self, text):
        self.manifest.write_text(text, encoding="utf-8")
        self.git("add", "Cargo.toml")
        self.git("commit", "-qm", "Write manifest")

    def run_decision(self, *, crate_status="200", github_released="true", registry_version="0.6.1"):
        env = dict(
            self.env,
            CRATE_STATUS=crate_status,
            GITHUB_OUTPUT=self.output.name,
            GITHUB_RELEASED=github_released,
            REGISTRY_VERSION=registry_version,
            TEST_PYTHON=sys.executable,
        )
        return subprocess.run(
            ["bash", "--noprofile", "--norc", "-eo", "pipefail", "-c", STUBS + decision_script()],
            cwd=self.repo,
            env=env,
            capture_output=True,
            text=True,
        )

    def decide(self, **kwargs):
        result = self.run_decision(**kwargs)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return dict(line.split("=", 1) for line in self.output.read_text().splitlines())

    def test_skip_when_only_the_package_version_differs(self):
        self.assertEqual(self.decide(), {"release": "false"})

    def test_dependency_version_change_bumps_nightly(self):
        self.commit_manifest(MANIFEST.replace('version = "1.0.0"', 'version = "1.1.0"'))
        self.assertEqual(
            self.decide(),
            {"release": "true", "bump": "true", "version": "0.6.2", "tag": "v0.6.2"},
        )

    def test_feature_change_bumps_nightly(self):
        self.commit_manifest(MANIFEST + "nightly = []\n")
        self.assertEqual(
            self.decide(),
            {"release": "true", "bump": "true", "version": "0.6.2", "tag": "v0.6.2"},
        )

    def test_retry_only_github_release_when_crate_is_published(self):
        self.assertEqual(
            self.decide(github_released="false"),
            {"release": "true", "bump": "false", "version": "0.6.1", "tag": "v0.6.1"},
        )

    def test_retry_unpublished_tag(self):
        self.assertEqual(
            self.decide(crate_status="404", github_released="false", registry_version="0.6.0"),
            {"release": "true", "bump": "true", "version": "0.6.1", "tag": "v0.6.1"},
        )

    def test_unknown_registry_status_fails_closed(self):
        for status in ("429", "503"):
            with self.subTest(status=status):
                result = self.run_decision(crate_status=status, github_released="true")
                self.assertNotEqual(
                    result.returncode,
                    0,
                    f"crates.io status {status} was treated as unpublished",
                )
                self.assertFalse(
                    self.output.exists() and self.output.read_text(),
                    f"crates.io status {status} wrote a release decision",
                )

    def test_first_nightly_has_no_tag_to_compare(self):
        self.git("tag", "-d", "v0.6.1")
        self.assertEqual(
            self.decide(registry_version="0.6.0"),
            {"release": "true", "bump": "true", "version": "0.6.1", "tag": "v0.6.1"},
        )


class ReleaseCratePublishTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.log = pathlib.Path(temporary.name) / "cargo-calls"

    def run_publish(self, crate_status):
        env = dict(
            os.environ,
            CARGO_REGISTRY_TOKEN="test-token",
            CRATE_STATUS=crate_status,
            PUBLISH_LOG=str(self.log),
            VERSION="0.6.1",
        )
        return subprocess.run(
            ["bash", "--noprofile", "--norc", "-eo", "pipefail", "-c", STUBS + CARGO_PUBLISH_STUB + publish_script()],
            cwd=self.log.parent,
            env=env,
            capture_output=True,
            text=True,
        )

    def published(self):
        return self.log.exists() and "publish" in self.log.read_text()

    def test_already_published_skips_publish(self):
        result = self.run_publish("200")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertFalse(self.published())

    def test_unpublished_version_is_published(self):
        result = self.run_publish("404")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue(self.published())

    def test_unknown_status_fails_closed_without_publishing(self):
        for status in ("429", "500", "503"):
            with self.subTest(status=status):
                if self.log.exists():
                    self.log.unlink()
                result = self.run_publish(status)
                self.assertNotEqual(
                    result.returncode,
                    0,
                    f"crates.io status {status} was treated as unpublished",
                )
                self.assertFalse(
                    self.published(),
                    f"crates.io status {status} led to cargo publish",
                )

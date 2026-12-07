//! Release workflows keep untrusted text out of shell source and step outputs
//! (#390).
//!
//! Milestone text and tag names reach the crates.io publish job. These tests
//! read the workflow files and run the scripts that guard that path.

use std::path::Path;

const WORKFLOWS: [&str; 3] = ["release-crate.yml", "nightly.yml", "milestone-release.yml"];

fn workflow(name: &str) -> String {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join(".github/workflows")
        .join(name);
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()))
}

fn indent(line: &str) -> usize {
    line.len() - line.trim_start().len()
}

/// The script of the `run:` key on `lines[at]`, with the block indent removed.
fn run_block(lines: &[&str], at: usize) -> Option<String> {
    let line = lines[at];
    let key = line.trim_start().trim_start_matches("- ");
    let value = key.strip_prefix("run:")?.trim();
    if !value.starts_with('|') && !value.starts_with('>') {
        return Some(value.to_string());
    }
    let key_indent = line.len() - key.len();
    let body: Vec<&str> = lines[at + 1..]
        .iter()
        .take_while(|l| l.trim().is_empty() || indent(l) > key_indent)
        .copied()
        .collect();
    let strip = body
        .iter()
        .filter(|l| !l.trim().is_empty())
        .map(|l| indent(l))
        .min()
        .unwrap_or(0);
    let script: Vec<&str> = body.iter().map(|l| l.get(strip..).unwrap_or("")).collect();
    Some(script.join("\n"))
}

fn run_blocks(text: &str) -> Vec<String> {
    let lines: Vec<&str> = text.lines().collect();
    (0..lines.len())
        .filter_map(|i| run_block(&lines, i))
        .collect()
}

#[test]
fn release_workflow_scripts_never_expand_expressions() {
    for name in WORKFLOWS {
        for script in run_blocks(&workflow(name)) {
            assert!(
                !script.contains("${{"),
                "{name} expands an expression inside a run script; pass it through env instead:\n{script}"
            );
        }
    }
}

#[test]
fn milestone_description_never_reaches_step_outputs() {
    let text = workflow("milestone-release.yml");
    assert!(
        !text.contains(".description"),
        "milestone-release.yml reads the milestone description, which can rewrite step outputs"
    );
}

#[test]
fn release_inputs_are_validated_before_checkout() {
    let text = workflow("release-crate.yml");
    let validate = text
        .find("- name: Validate release inputs")
        .expect("release-crate.yml has no input validation step");
    let checkout = text
        .find("- name: Checkout release tag")
        .expect("release-crate.yml has no checkout step");
    assert!(
        validate < checkout,
        "inputs must be validated before checkout"
    );
}

#[cfg(unix)]
mod shell {
    use super::{run_block, workflow};
    use std::path::PathBuf;
    use std::process::{Command, Output};

    fn bash(script: &str, dir: Option<&PathBuf>, env: &[(&str, &str)]) -> Output {
        let mut cmd = Command::new("bash");
        // The same flags GitHub Actions uses for `shell: bash`.
        cmd.args(["--noprofile", "--norc", "-eo", "pipefail", "-c", script]);
        if let Some(dir) = dir {
            cmd.current_dir(dir);
        }
        // Keep git inside the scratch repository even when the test itself runs
        // from a git hook or another repository.
        cmd.env_remove("GIT_DIR")
            .env_remove("GIT_WORK_TREE")
            .env_remove("GIT_INDEX_FILE");
        cmd.envs(env.iter().copied());
        cmd.output().expect("run bash")
    }

    /// A scratch repository with release tags and tags that only look like
    /// releases. Remove it with `std::fs::remove_dir_all`.
    fn tagged_repo(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("featrs-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let setup = "g() { git -c core.hooksPath=/dev/null -c commit.gpgsign=false -c tag.gpgsign=false \"$@\"; } \
            && g init -q \
            && g -c user.name=t -c user.email=t@example.com commit -q --allow-empty -m init \
            && g tag v0.6.0 && g tag v0.5.9 && g tag 'v0.6.1#\";id;\"' \
            && g tag 'v0.7.0-evil' && g tag 'v99.0.0-x' && g tag 'w9.9.9'";
        let ready = bash(setup, Some(&dir), &[]);
        assert!(
            ready.status.success(),
            "git setup failed: {}",
            String::from_utf8_lossy(&ready.stderr)
        );
        dir
    }

    fn validation_script() -> String {
        let text = workflow("release-crate.yml");
        let lines: Vec<&str> = text.lines().collect();
        let step = lines
            .iter()
            .position(|l| l.trim() == "- name: Validate release inputs")
            .expect("release-crate.yml has no input validation step");
        (step + 1..lines.len())
            .find_map(|i| run_block(&lines, i))
            .expect("validation step has no run script")
    }

    #[test]
    fn release_inputs_accept_only_a_matching_version_and_tag() {
        let script = validation_script();
        let accepts = |version: &str, tag: &str| {
            bash(&script, None, &[("VERSION", version), ("TAG", tag)])
                .status
                .success()
        };

        assert!(accepts("0.6.0", "v0.6.0"));
        assert!(accepts("12.34.56", "v12.34.56"));

        let crafted = "0.6.1#\";id;\"";
        assert!(!accepts(crafted, &format!("v{crafted}")));
        assert!(!accepts("0.6.0\nversion=9.9.9", "v0.6.0\nversion=9.9.9"));
        assert!(!accepts("0.6.0$(id)", "v0.6.0$(id)"));
        assert!(!accepts("0.6.0-rc.1", "v0.6.0-rc.1"));
        assert!(!accepts("0.6.0", "v0.6.1"));
        assert!(!accepts("0.6.0", "0.6.0"));
        assert!(!accepts("", ""));
    }

    #[test]
    fn nightly_ignores_tags_that_are_not_versions() {
        let text = workflow("nightly.yml");
        let select = text
            .lines()
            .map(str::trim)
            .find(|l| l.starts_with("latest_tag="))
            .expect("nightly.yml no longer selects latest_tag")
            .to_string();

        let dir = tagged_repo("nightly-tags");
        let out = bash(
            &format!("{select}\nprintf '%s' \"$latest_tag\""),
            Some(&dir),
            &[],
        );
        let _ = std::fs::remove_dir_all(&dir);
        assert!(out.status.success());
        assert_eq!(String::from_utf8_lossy(&out.stdout), "v0.6.0");
    }

    #[test]
    fn milestone_changelog_guard_only_reads_release_tags() {
        let text = workflow("milestone-release.yml");
        let source = text
            .lines()
            .map(str::trim)
            .find_map(|l| l.strip_prefix("done < <(")?.strip_suffix(')'))
            .expect("milestone-release.yml no longer loops over tags")
            .to_string();

        let dir = tagged_repo("milestone-tags");
        let out = bash(&source, Some(&dir), &[]);
        let _ = std::fs::remove_dir_all(&dir);
        assert!(out.status.success());
        assert_eq!(String::from_utf8_lossy(&out.stdout), "v0.6.0\nv0.5.9\n");
    }

    #[test]
    fn milestone_title_and_url_must_be_one_line() {
        let text = workflow("milestone-release.yml");
        let lines: Vec<&str> = text.lines().map(str::trim).collect();
        let start = lines
            .iter()
            .position(|l| *l == "case \"$title$url\" in")
            .expect("milestone-release.yml has no title/URL line-break guard");
        let end = start
            + lines[start..]
                .iter()
                .position(|l| *l == "esac")
                .expect("unterminated case block");
        let guard = lines[start..=end].join("\n");

        let accepts = |title: &str, url: &str| {
            bash(&guard, None, &[("title", title), ("url", url)])
                .status
                .success()
        };
        let url = "https://github.com/featrs/featrs/milestone/7";

        assert!(accepts("v0.7.0 - Pipeline Composition", url));
        assert!(!accepts("v0.7.0\nbranch=main", url));
        assert!(!accepts("v0.7.0\rbranch=main", url));
        assert!(!accepts("v0.7.0", &format!("{url}\nbump=false")));
    }
}

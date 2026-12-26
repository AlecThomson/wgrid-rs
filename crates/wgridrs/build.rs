//! Adds the commit to the version, unless this is a release.

use std::process::Command;

fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    let version = env!("CARGO_PKG_VERSION");
    let commit = commit(version).unwrap_or_default();
    println!("cargo::rustc-env=WGRIDRS_VERSION={version}{commit}");
}

/// Returns what to add to the version, or nothing without the history of this repository.
fn commit(version: &str) -> Option<String> {
    // The sources can also be a copy within the repository of another project.
    if git(&["rev-parse", "--show-prefix"])? != "crates/wgridrs/" {
        return None;
    }

    // The log changes with every commit and checkout, and the files with every edit.
    let log = git(&["rev-parse", "--git-path", "logs/HEAD"])?;
    let files = git(&["ls-files", ":/"])?;
    for path in files.lines().chain([log.as_str()]) {
        println!("cargo::rerun-if-changed={path}");
    }

    let head = git(&["rev-parse", "--short", "HEAD"])?;
    let changed = !git(&["status", "--porcelain", "--untracked-files=no"])?.is_empty();
    // Only releases have a version other than 0.0.0. CD builds them before it makes their tag.
    let is_release = version != "0.0.0"
        && git(&["rev-parse", "--short", &format!("v{version}^{{commit}}")])
            .is_none_or(|tagged| tagged == head && !changed);
    let marker = if changed { ".dirty" } else { "" };
    (!is_release).then(|| format!("+g{head}{marker}"))
}

/// Returns the output of git, if it succeeds.
fn git(arguments: &[&str]) -> Option<String> {
    let output = Command::new("git")
        .arg("--no-optional-locks")
        .args(arguments)
        .output()
        .ok()?;
    let text = String::from_utf8(output.stdout).ok()?;
    output.status.success().then(|| text.trim_end().to_owned())
}

"""The notes of a release, as `tools/release-templates` writes them.

semantic-release cuts the release notes from the commits since the last tag. For a
full release that follows release candidates, the last tag is a candidate, so the
template has to gather the changes of the candidates itself. The tests build a
small git history and render the notes with semantic-release.
"""

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest


git = pytest.importorskip("git")
pytest.importorskip("semantic_release")

from semantic_release.changelog.release_history import ReleaseHistory  # noqa: E402
from semantic_release.cli.changelog_writer import generate_release_notes  # noqa: E402
from semantic_release.commit_parser import ConventionalCommitParser  # noqa: E402
from semantic_release.hvcs.github import Github  # noqa: E402
from semantic_release.version.translator import VersionTranslator  # noqa: E402


TEMPLATES = Path(__file__).resolve().parent.parent / "tools" / "release-templates"

# The commits, oldest first, with the tag that each one gets.
HISTORY = [
    ("feat: first feature", "v1.0.0"),
    ("feat(a): in candidate one", "v1.1.0-rc.1"),
    ("fix: in candidate two", None),
    ("feat(b): also in candidate two", "v1.1.0-rc.2"),
    ("ci: after the candidates", "v1.1.0"),
    ("fix: the next patch", "v1.1.1"),
]


@pytest.fixture(scope="module")
def notes(tmp_path_factory):
    """The release notes of every version of `HISTORY`, by tag."""
    root = tmp_path_factory.mktemp("history")
    author = git.Actor("Tester", "tester@example.com")
    when = datetime(2026, 1, 1, tzinfo=UTC)
    with git.Repo.init(root) as repo:
        # An annotated tag needs an identity, and a runner has none. The settings
        # of the machine (a signing key, for example) must not reach this history.
        with repo.config_writer() as config:
            config.set_value("user", "name", author.name)
            config.set_value("user", "email", author.email)
            config.set_value("tag", "gpgsign", "false")
        for message, tag in HISTORY:
            when += timedelta(hours=1)
            (root / "file").write_text(message)
            repo.index.add(["file"])
            commit = repo.index.commit(
                message,
                author=author,
                committer=author,
                author_date=when,
                commit_date=when,
            )
            if tag:
                repo.create_tag(tag, ref=commit, message=tag)
        history = ReleaseHistory.from_git_history(
            repo, VersionTranslator(tag_format="v{version}"), ConventionalCommitParser()
        )
        hvcs = Github(remote_url="git@github.com:eigenorbit/eigenkit.git")
        return {
            release["version"].as_tag(): generate_release_notes(
                hvcs,
                release,
                TEMPLATES,
                history,
                style="conventional",
                mask_initial_release=True,
                license_name="Apache-2.0",
            )
            for release in history.released.values()
        }


def test_a_full_release_lists_the_changes_of_its_candidates(notes):
    full = notes["v1.1.0"]
    for change in (
        "**a**: In candidate one",
        "In candidate two",
        "**b**: Also in candidate two",
        "After the candidates",
    ):
        assert full.count(change) == 1, change
    assert "First feature" not in full  # it belongs to the full release before


def test_a_full_release_has_one_section_for_each_kind_of_change(notes):
    full = notes["v1.1.0"]
    for section in ("### Features", "### Bug Fixes", "### Continuous Integration"):
        assert full.count(section) == 1, section
    features = full[full.index("### Features") : full.index("### Bug Fixes")]
    assert "In candidate one" in features and "Also in candidate two" in features


def test_a_full_release_is_compared_with_the_last_full_release(notes):
    assert "**Detailed Changes**: [v1.0.0...v1.1.0](" in notes["v1.1.0"]


def test_a_candidate_lists_only_its_own_changes(notes):
    candidate = notes["v1.1.0-rc.2"]
    assert "In candidate two" in candidate and "Also in candidate two" in candidate
    assert "In candidate one" not in candidate
    assert "**Detailed Changes**: [v1.1.0-rc.1...v1.1.0-rc.2](" in candidate


def test_a_release_with_no_candidate_lists_the_changes_since_the_last_tag(notes):
    patch = notes["v1.1.1"]
    assert "The next patch" in patch
    assert "candidate" not in patch
    assert "**Detailed Changes**: [v1.1.0...v1.1.1](" in patch

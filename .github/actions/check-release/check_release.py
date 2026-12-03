#!/usr/bin/env python3
"""Verify that CI-built release distributions agree on one version and match the release tag.

A release workflow runs CI on the released ref and ships the distributions CI built
(``python-package-distributions``). Before anything creates a GitHub Release or uploads to PyPI,
this script checks every visible file under ``DIST_DIR``:

- ignores hidden files such as the ``.gitignore`` written by ``uv build``;
- refuses any visible file that is neither a ``.whl`` wheel nor a ``.tar.gz`` sdist;
- requires at least one wheel and at least one sdist;
- reads ``Version`` from wheel ``*.dist-info/METADATA`` and sdist ``*/PKG-INFO`` and requires
  exact agreement on one version;
- requires ``RUN_REF == refs/tags/v<version>``;
- when ``TARGET == REQUIRE_VERSION_TAG_FOR`` (non-empty), requires ``RELEASE_TAG == v<version>``.
"""

from __future__ import annotations

import os
import sys
import tarfile
import zipfile
from email.parser import Parser
from pathlib import Path


def distribution_version(path: Path) -> str:
    """Read the ``Version`` header from a wheel or source distribution archive.

    Args:
        path: Path to a ``.whl`` or ``.tar.gz`` distribution file.

    Returns:
        The ``Version`` metadata value declared in the archive.

    Raises:
        ValueError: If the archive is missing its metadata file or ``Version`` header.
    """
    if path.suffix == ".whl":
        with zipfile.ZipFile(path) as archive:
            name = next(
                (n for n in archive.namelist() if n.endswith(".dist-info/METADATA")),
                None,
            )
            if name is None:
                raise ValueError(f"{path.name} has no .dist-info/METADATA")
            version = Parser().parsestr(archive.read(name).decode())["Version"]
    else:
        with tarfile.open(path) as archive:
            info = next(
                (
                    member
                    for member in archive.getmembers()
                    if member.name.count("/") == 1 and member.name.endswith("/PKG-INFO")
                ),
                None,
            )
            if info is None:
                raise ValueError(f"{path.name} has no top-level PKG-INFO")
            extracted = archive.extractfile(info)
            if extracted is None:
                raise ValueError(f"{path.name} PKG-INFO is not a regular file")
            version = Parser().parsestr(extracted.read().decode())["Version"]
    if not version:
        raise ValueError(f"{path.name} declares no Version metadata")
    return version


def check_release(
    dist_dir: Path,
    *,
    run_ref: str,
    target: str = "",
    release_tag: str = "",
    require_version_tag_for: str = "github-release",
) -> str:
    """Validate built distributions in ``dist_dir`` against ``run_ref`` and ``release_tag``.

    Args:
        dist_dir: Directory containing the built distributions.
        run_ref: Git ref the workflow run checked out (expected ``refs/tags/v<version>``).
        target: Optional manual dispatch target name.
        release_tag: Explicit tag input supplied for a manual release target.
        require_version_tag_for: Target name that requires ``release_tag == v<version>``.

    Returns:
        The verified release tag string (``v<version>``).
    """
    if not dist_dir.is_dir():
        sys.exit(f"dist directory does not exist: {dist_dir}")

    # Publishing uploads dist/*, every visible file, so each must be a distribution checked
    # here; a hidden one, such as the .gitignore uv build writes, is never uploaded.
    files = sorted(path for path in dist_dir.iterdir() if not path.name.startswith("."))
    wheels = [path for path in files if path.name.endswith(".whl")]
    sdists = [path for path in files if path.name.endswith(".tar.gz")]
    others = [path.name for path in files if path not in wheels + sdists]
    if others:
        sys.exit(f"dist/ holds files that are no distribution: {others}")
    if not wheels or not sdists:
        sys.exit(
            "a release ships a wheel and an sdist, as the gates' Build makes, "
            f"not {[path.name for path in files]}"
        )
    versions = sorted({distribution_version(path) for path in files})
    if len(versions) != 1:
        sys.exit(f"the distributions should carry one version, not {versions}")
    tag = f"v{versions[0]}"
    if run_ref != f"refs/tags/{tag}":
        sys.exit(
            f"the distributions are {tag}, but this run is on {run_ref}: run it from the tag {tag}"
        )
    if require_version_tag_for and target == require_version_tag_for and release_tag != tag:
        sys.exit(f"version_tag is {release_tag!r}, but the distributions are {tag}")
    return tag


def main() -> None:
    """Entry point reading action inputs from environment variables."""
    tag = check_release(
        Path(os.environ.get("DIST_DIR", "dist")),
        run_ref=os.environ["RUN_REF"],
        target=os.environ.get("TARGET", ""),
        release_tag=os.environ.get("RELEASE_TAG", ""),
        require_version_tag_for=os.environ.get("REQUIRE_VERSION_TAG_FOR", "github-release"),
    )
    print(f"releasing {tag}")


if __name__ == "__main__":
    main()

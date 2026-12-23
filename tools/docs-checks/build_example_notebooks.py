# -*- coding: utf-8 -*-
"""Rebuild `examples/notebooks/*.ipynb` from the pages in `docs/examples/`.

The example pages are the source of truth: they are what the site publishes and
what the documentation checks run against. A hand-written notebook drifts from
its page as the library changes; a generated one cannot.

Each page becomes one notebook. It opens with two cells of its own, so that it
runs in Google Colab or any fresh kernel:

  an "Open in Colab" badge for the notebook on `main`
  `%pip install "eigenkit[...]"` with the extras the page lists in its front
  matter (`extras: [torch, viz]`); a page with none installs plain `eigenkit`.
  Packages that are not part of `eigenkit` go into `packages: [undoket]`

The page follows:

  prose            markdown cell
  ```python        code cell, empty output, ready to run
  ```text          markdown cell holding the output the page records, so a
                   re-run can be read against what was published

It closes with one markdown cell of its own, `QPU_POINTER`: how to take the
example to a real quantum processor, with links to the QPU guide. It is markdown,
so running the notebook top to bottom never submits a job or needs an account. A
page that runs no gate-based circuit sets `qpu_pointer: false` in its front
matter, and its notebook gets no such cell.

Relative links and image paths are rewritten so they still resolve from
`examples/notebooks/`, and a `!!!` admonition becomes a blockquote, which is the
closest thing a notebook renders.

Output is deterministic — same page, same bytes — so a rebuild that changes
nothing leaves the working tree clean.

The notebooks ship without outputs. The pages already show every result, so
outputs in the notebooks would only add weight (training progress bars, mostly)
and go stale. A rebuild therefore writes each notebook from scratch, and
`--check` compares the whole file: a notebook that has drifted from its page,
or that was saved after running it, fails.

`examples/notebooks/` is excluded from ruff (`extend-exclude` in `pyproject.toml`), and
has to stay excluded. Ruff formats the Python blocks of the pages themselves;
formatting the generated copy separately would only make it disagree with its
page.

The `example-notebooks` pre-commit hook runs this script, locally and in the
`lint` workflow, so a commit that edits a page rewrites its notebook.

Standard library only.

Usage:
    python tools/docs-checks/build_example_notebooks.py            # rebuild
    python tools/docs-checks/build_example_notebooks.py --check    # drift only
"""

import hashlib
import io
import json
import os
import posixpath
import re
import sys


REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(REPO)

PAGES_DIR = "docs/examples"
NOTEBOOK_DIR = "examples/notebooks"
COLAB_URL = "https://colab.research.google.com/github/eigenorbit/eigenkit/blob/main/"
COLAB_BADGE = "https://colab.research.google.com/assets/colab-badge.svg"

FENCE = re.compile(r"^```(\w*)\s*$")
EXTRAS = re.compile(r"^extras:\s*\[([\w\s,-]*)\]\s*$")
PACKAGES = re.compile(r"^packages:\s*\[([\w\s,.-]*)\]\s*$")
QPU_POINTER_KEY = re.compile(r"^qpu_pointer:\s*(true|false)\s*$")
ADMONITION = re.compile(r'^!!!\s+(\w+)(?:\s+"(.*)")?\s*$')
LINK = re.compile(r"(!?)\[([^\]]*)\]\(([^)\s]+)\)")
IMAGE_ATTR = re.compile(r"\{\s*\.theme-image-(light|dark)\s*\}\s*$")

# The closing cell. Absolute links: a notebook opened in Colab cannot resolve a
# path into `docs/`. The code is in a fence inside markdown, so it is shown and
# never run.
QPU_GUIDE = "https://docs.kit.eigenorbit.com/user-guide/qpu/"
QPU_POINTER = """## Run this on a real QPU

This notebook runs on a simulator. The quantum classes in it take a `provider=`
argument, and a device configuration passed there runs them on a quantum
processing unit (QPU). The [QPU guide](%(guide)s) covers Braket, Qiskit Runtime,
IQM and EigenOrbit Router, and what changes on hardware: shots and cost warnings.

Train on the simulator and send only the trained model to the device, as the
[recommended workflow](%(guide)s#recommended-workflow-train-on-a-simulator-run-on-the-qpu)
shows. Training on a device is costly: every gradient evaluation and every batch
row is a separate paid job. On a QPU, gradients are off by default, so training
raises an error.

[EigenOrbit Router](%(guide)s#eigenorbit-router) is a paid service by EigenOrbit.
It needs `pip install "eigenkit[router]"` and an API key in the
`EIGENORBIT_ROUTER_API_KEY` environment variable. The configuration for the
trained model is one line:

```python
from eigenorbit_router_client import RouterConfig

# braket/sv1 is a simulator. On a QPU: device="braket/iqm_garnet".
provider = RouterConfig(device="braket/sv1", shots=1000)
```

This code is not run here: router jobs need an API key and are billed.""" % {
    "guide": QPU_GUIDE
}

KERNELSPEC = {
    "display_name": "Python 3",
    "language": "python",
    "name": "python3",
}


def rewrite_target(target):
    """Point a page-relative link at the same file from the notebook directory.

    Args:
        target (str): The link target as the page writes it.

    Returns:
        The target rewritten relative to `NOTEBOOK_DIR`, or unchanged when it
        is absolute, external, or a bare anchor.
    """
    if re.match(r"^([a-z][a-z0-9+.-]*:|//|#)", target):
        return target
    resolved = posixpath.normpath(posixpath.join(PAGES_DIR, target))
    return posixpath.relpath(resolved, NOTEBOOK_DIR)


def rewrite_links(line):
    """Rewrite every relative link and image path on one line.

    Args:
        line (str): A line of page markdown.

    Returns:
        The line with page-relative targets pointed at `NOTEBOOK_DIR`.
    """
    return LINK.sub(
        lambda m: "%s[%s](%s)" % (m.group(1), m.group(2), rewrite_target(m.group(3))),
        line,
    )


def convert_prose(lines):
    """Turn page markdown into markdown a notebook renders.

    Drops the dark half of a light/dark image pair — a notebook has no theme to
    switch on, so rendering both would show the same plot twice. An admonition
    becomes a blockquote, its indented body dedented into the quote.

    Args:
        lines (list): The prose lines of one page section.

    Returns:
        The converted lines.
    """
    out = []
    in_admonition = False
    for line in lines:
        attr = IMAGE_ATTR.search(line)
        if attr:
            if attr.group(1) == "dark":
                continue
            line = IMAGE_ATTR.sub("", line).rstrip()

        admonition = ADMONITION.match(line)
        if admonition:
            kind, title = admonition.group(1), admonition.group(2)
            out.append("> **%s**%s" % (kind.capitalize(), " — " + title if title else ""))
            in_admonition = True
            continue

        if in_admonition:
            if not line.strip():
                out.append(">")
                continue
            if line.startswith("    "):
                out.append("> " + rewrite_links(line[4:]))
                continue
            in_admonition = False

        out.append(rewrite_links(line))
    return out


def split_front_matter(lines, path):
    """Separate a page's YAML front matter from its body.

    Three keys are read: `extras` and `packages`, as flow lists on one line, and
    `qpu_pointer`, as `true` or `false`. The generator is standard library only,
    so it parses those shapes and rejects any other line for a key rather than
    guess.

    Args:
        lines (list): The page's lines.
        path (str): The page, for the error message.

    Returns:
        The list of extras, the list of other packages, whether the notebook gets
        `QPU_POINTER`, and the body lines after the front matter.
    """
    if not lines or lines[0] != "---":
        return [], [], True, lines
    end = lines.index("---", 1)
    extras = []
    packages = []
    qpu_pointer = True
    for line in lines[1:end]:
        if line.startswith("extras:"):
            match = EXTRAS.match(line)
            if not match:
                sys.exit("%s: write extras as a list, e.g. extras: [torch, viz]" % path)
            extras = [name.strip() for name in match.group(1).split(",") if name.strip()]
        elif line.startswith("packages:"):
            match = PACKAGES.match(line)
            if not match:
                sys.exit("%s: write packages as a list, e.g. packages: [undoket]" % path)
            packages = [n.strip() for n in match.group(1).split(",") if n.strip()]
        elif line.startswith("qpu_pointer:"):
            match = QPU_POINTER_KEY.match(line)
            if not match:
                sys.exit("%s: write qpu_pointer: true or qpu_pointer: false" % path)
            qpu_pointer = match.group(1) == "true"
    return extras, packages, qpu_pointer, lines[end + 1 :]


def cell(kind, source, index, slug):
    """Build one notebook cell.

    The id is derived from the page and the cell's position so that rebuilding
    an unchanged page produces byte-identical JSON.

    Args:
        kind (str): `"markdown"` or `"code"`.
        source (str): The cell's text, without a trailing newline.
        index (int): The cell's position in the notebook.
        slug (str): The page's filename stem, which seeds the id.

    Returns:
        The cell as a dict.
    """
    digest = hashlib.sha1(("%s:%d" % (slug, index)).encode("utf-8")).hexdigest()
    lines = source.split("\n")
    out = {
        "cell_type": kind,
        "id": digest[:12],
        "metadata": {},
        "source": [line + "\n" for line in lines[:-1]] + [lines[-1]],
    }
    if kind == "code":
        out["execution_count"] = None
        out["outputs"] = []
    return out


def build(path):
    """Convert one page into a notebook.

    Args:
        path (str): Path to the page, relative to the repository root.

    Returns:
        The notebook as a dict, ready for `json.dump`.
    """
    slug = os.path.basename(path)[: -len(".md")]
    lines = io.open(path, encoding="utf-8").read().split("\n")
    extras, packages, qpu_pointer, lines = split_front_matter(lines, path)

    # No generated-from banner. That the page is the source of truth is written
    # down in this module's docstring; a cell repeating it inside the artefact
    # is one that people delete by hand, and `--check` would then report an
    # extra cell where there is no real difference.
    package = '"eigenkit[%s]"' % ",".join(extras) if extras else "eigenkit"
    install = " ".join([package] + packages)
    url = "%s%s/%s.ipynb" % (COLAB_URL, NOTEBOOK_DIR, slug)
    cells = [
        cell("markdown", "[![Open in Colab](%s)](%s)" % (COLAB_BADGE, url), 0, slug),
        cell("code", "%%pip install -q %s" % install, 1, slug),
    ]
    prose = []
    last_was_code = False

    def flush_prose():
        """Emit the accumulated prose as one markdown cell, if it has content."""
        body = "\n".join(convert_prose(prose)).strip("\n")
        del prose[:]
        if body:
            cells.append(cell("markdown", body, len(cells), slug))

    index = 0
    while index < len(lines):
        fence = FENCE.match(lines[index])
        if not fence:
            prose.append(lines[index])
            index += 1
            continue

        language = fence.group(1)
        close = index + 1
        while close < len(lines) and not FENCE.match(lines[close]):
            close += 1
        block = "\n".join(lines[index + 1 : close]).strip("\n")
        index = close + 1

        if language == "python":
            flush_prose()
            cells.append(cell("code", block, len(cells), slug))
            last_was_code = True
            continue

        # A `text` block straight after a code block is that block's recorded
        # output. One anywhere else — after prose, after another `text` block —
        # is a literal the page is showing, and stays in the prose.
        if language == "text" and last_was_code and not "".join(prose).strip():
            del prose[:]
            cells.append(
                cell(
                    "markdown",
                    "*Output recorded in the documentation:*\n\n```text\n%s\n```" % block,
                    len(cells),
                    slug,
                )
            )
            last_was_code = False
            continue

        prose.append("```%s" % language)
        prose.extend(block.split("\n"))
        prose.append("```")
        last_was_code = False

    flush_prose()
    if qpu_pointer:
        cells.append(cell("markdown", QPU_POINTER, len(cells), slug))

    return {
        "cells": cells,
        "metadata": {
            "kernelspec": KERNELSPEC,
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def render(notebook):
    """Serialise a notebook the way Jupyter writes one.

    Args:
        notebook (dict): The notebook.

    Returns:
        Its JSON text, with the trailing newline Jupyter leaves.
    """
    return json.dumps(notebook, indent=1, ensure_ascii=False) + "\n"


def signature(cells):
    """Reduce cells to what the page actually determines.

    Args:
        cells (list): The cells of a notebook.

    Returns:
        One `(cell_type, source)` pair per cell.
    """
    return [(c["cell_type"], "".join(c["source"])) for c in cells]


check = "--check" in sys.argv[1:]
pages = sorted(
    os.path.join(PAGES_DIR, name).replace("\\", "/")
    for name in os.listdir(PAGES_DIR)
    if name.endswith(".md")
)

if not check and not os.path.isdir(NOTEBOOK_DIR):
    os.makedirs(NOTEBOOK_DIR)

drift = []
written = 0
for page in pages:
    slug = os.path.basename(page)[: -len(".md")]
    path = "%s/%s.ipynb" % (NOTEBOOK_DIR, slug)
    target = build(page)
    text = render(target)
    current = io.open(path, encoding="utf-8").read() if os.path.exists(path) else None

    if text == current:
        note = "up to date"
    elif check:
        drift.append((path, current, target))
        continue
    else:
        io.open(path, "w", encoding="utf-8", newline="\n").write(text)
        written += 1
        note = "created" if current is None else "rebuilt"
    code = sum(1 for c in target["cells"] if c["cell_type"] == "code")
    print("%-46s %2d cells, %2d runnable  %s" % (path, len(target["cells"]), code, note))

print()
print("pages converted:", len(pages))
if check:
    for path, current, target in drift:
        if current is None:
            print("FAIL  %s does not exist; its page would generate one" % path)
            continue
        old, new = signature(json.loads(current)["cells"]), signature(target["cells"])
        if old == new:
            print(
                "FAIL  %s carries outputs or metadata its page does not generate" % path
            )
        elif len(old) != len(new):
            print(
                "FAIL  %s has %d cells, its page generates %d"
                % (path, len(old), len(new))
            )
        else:
            first = next(i for i in range(len(old)) if old[i] != new[i])
            print(
                "FAIL  %s: cell %d no longer matches the page (%s)"
                % (path, first, new[first][0])
            )
    if drift:
        print("FAILED:", len(drift))
        print("run: python tools/docs-checks/build_example_notebooks.py")
        sys.exit(1)
    print("every notebook matches its page")
else:
    print("notebooks written:", written)

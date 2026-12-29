"""The documentation: its Python runs, its links lead somewhere, its indexes are complete."""

import re
import runpy
from pathlib import Path
from typing import Any, ClassVar

import pytest

ROOT = Path(__file__).parent.parent


class Page:
    """One Markdown file."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.text = path.read_text(encoding="utf-8")

    @staticmethod
    def every() -> list[Page]:
        paths = [
            ROOT / "README.md",
            ROOT / "AGENTS.md",
            *ROOT.glob("skills/**/*.md"),
            *ROOT.glob("docs/**/*.md"),
        ]
        return [Page(path) for path in sorted(paths)]

    @property
    def name(self) -> str:
        return self.path.relative_to(ROOT).as_posix()

    @property
    def program(self) -> str:
        """The Python blocks, each on its lines of the page, so that errors name them."""
        lines: list[str] = []
        inside = False
        for line in self.text.splitlines():
            if inside and line == "```":
                inside = False
            lines.append(line if inside else "")
            if line == "```python":
                inside = True
        return "\n".join(lines)

    def run(
        self, folder: Path, defined: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        """Run the program, given what is ``defined`` already. Returns what is then."""
        script = folder / f"{self.path.stem}.py"
        script.write_text(self.program, encoding="utf-8")
        return runpy.run_path(str(script), defined)

    def links(self) -> list[str]:
        """The targets of links and images, without those in code."""
        prose = re.sub(
            r"^```.*?^```|`[^`\n]*`", "", self.text, flags=re.MULTILINE | re.DOTALL
        )
        return [
            *re.findall(r"\]\(<?([^)>\s]+)>?\)", prose),
            *re.findall(r"(?:src|srcset|href)=\"([^\"]+)\"", prose),
        ]

    def anchors(self) -> set[str]:
        """What GitHub calls the headings."""
        headings = re.findall(r"^#+ (.+)$", self.text, re.MULTILINE)
        return {
            re.sub(r"[^\w\- ]", "", heading.lower()).replace(" ", "-")
            for heading in headings
        }


class TestPython:
    CONTINUES: ClassVar = {"docs/guides/visualization.md": "docs/getting-started.md"}
    """Pages that use what another page has defined."""

    NEEDS_DATA: ClassVar = {"docs/guides/datasets.md"}

    @pytest.mark.parametrize(
        "page", [p for p in Page.every() if "```python" in p.text], ids=lambda p: p.name
    )
    def test_blocks_run(
        self, page: Page, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        if page.name in self.NEEDS_DATA:
            pytest.skip("needs a recording")
        monkeypatch.chdir(tmp_path)
        defined: dict[str, Any] = {}
        if page.name in self.CONTINUES:
            defined = Page(ROOT / self.CONTINUES[page.name]).run(tmp_path)
        page.run(tmp_path, defined)


class TestLinks:
    @pytest.mark.parametrize("page", Page.every(), ids=lambda p: p.name)
    def test_relative_links_resolve(self, page: Page) -> None:
        broken: list[str] = []
        for link in page.links():
            if re.match(r"[a-z]+:", link):
                continue
            path, _, anchor = link.partition("#")
            target = page.path.parent / path if path else page.path
            if not target.exists() or (anchor and anchor not in Page(target).anchors()):
                broken.append(link)
        assert not broken

    @pytest.mark.parametrize("section", ["decisions", "results"])
    def test_index_lists_every_page(self, section: str) -> None:
        folder = ROOT / "docs" / section
        listed = set(Page(folder / "index.md").links())
        assert {p.name for p in folder.glob("*.md")} - {"index.md"} <= listed

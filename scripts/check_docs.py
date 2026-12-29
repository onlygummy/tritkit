"""Check generated local links and coverage of the public Python API."""

import ast
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "site"
PREFIX = "/tritkit/"


class Page(HTMLParser):
    def __init__(self, path: Path):
        super().__init__()
        self.ids: set[str] = set()
        self.links: list[str] = []
        self.feed(path.read_text(encoding="utf-8"))

    def handle_starttag(self, tag, attrs):
        attributes = dict(attrs)
        if attributes.get("id"):
            self.ids.add(attributes["id"])
        if tag == "a" and attributes.get("href"):
            self.links.append(attributes["href"])


def public_names() -> list[str]:
    tree = ast.parse((ROOT / "src/tritkit/__init__.py").read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "__all__"
            for target in node.targets
        ):
            return ast.literal_eval(node.value)
    raise RuntimeError("Missing __all__ in tritkit")


def main() -> None:
    pages = {path: Page(path) for path in SITE.rglob("*.html")}
    if not pages:
        raise SystemExit("No built documentation; run zensical build first.")
    failures = []
    for source, page in pages.items():
        for href in page.links:
            url = urlsplit(href)
            if url.netloc or url.scheme:
                continue
            part = unquote(url.path)
            if part.startswith(PREFIX):
                destination = SITE / part[len(PREFIX) :]
            elif part.startswith("/"):
                continue
            else:
                destination = source.parent / part if part else source
            if destination.is_dir():
                destination /= "index.html"
            destination = destination.resolve()
            if not destination.exists():
                failures.append(f"{source.relative_to(SITE)}: broken link {href}")
            elif (
                url.fragment
                and destination in pages
                and unquote(url.fragment) not in pages[destination].ids
            ):
                failures.append(f"{source.relative_to(SITE)}: missing anchor {href}")

    api_ids = {
        anchor
        for path, page in pages.items()
        if "reference" in path.relative_to(SITE).parts
        for anchor in page.ids
    }
    # The public function names shadow modules; use their fully-qualified paths.
    alias = {
        "pretrain": "tritkit.pretrain.pretrain",
        "generate": "tritkit.generate.generate",
    }
    names = public_names()
    for name in names:
        if alias.get(name, f"tritkit.{name}") not in api_ids:
            failures.append(f"Missing API documentation for tritkit.{name}")
    if failures:
        raise SystemExit("\n".join(failures))
    links = sum(len(page.links) for page in pages.values())
    print(
        f"Verified {len(pages)} HTML pages, {links} links, {len(names)} public names."
    )


if __name__ == "__main__":
    main()

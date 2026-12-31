"""Check resource files in the built wheel and source distribution."""
from pathlib import Path
import re
import tarfile
import zipfile


def check_links():
    """Resolve relative Markdown links in the checkout, including heading fragments."""
    for path in [*Path(".").glob("*.md"), *Path("docs").rglob("*.md")]:
        for target in re.findall(r"\]\(([^)]+)\)", path.read_text()):
            if "://" in target or target.startswith("mailto:"):
                continue
            name, _, fragment = target.partition("#")
            linked = path.parent / name if name else path
            if not linked.is_file():
                raise SystemExit(f"{path} links to missing file {target}")
            if fragment:
                headings = re.findall(r"^#+ (.+)$", linked.read_text(), re.MULTILINE)
                anchors = {re.sub(r"[^a-z0-9 -]", "", h.lower()).replace(" ", "-") for h in headings}
                if fragment not in anchors:
                    raise SystemExit(f"{path} links to missing heading {target}")


def main():
    check_links()
    dist = Path("dist")
    wheel, = dist.glob("*.whl")
    archive, = dist.glob("*.tar.gz")
    resources = {"peaktriage/report.html", "peaktriage/strategy/conv_algo/conv_cap.cpp"}
    notices = {"LICENSE", "THIRD_PARTY_NOTICES.md"}
    with zipfile.ZipFile(wheel) as z:
        files = set(z.namelist())
        missing = resources - files
        for name in notices:
            if not any(path.endswith(".dist-info/licenses/" + name) for path in files):
                missing.add(name)
        if missing:
            raise SystemExit(f"wheel missing {sorted(missing)}")
    with tarfile.open(archive) as tar:
        files = {p.split("/", 1)[-1] for p in tar.getnames()}
        expected = notices | resources | {"requirements.txt", "CITATION.cff", "CONTRIBUTING.md",
                                          "README.md", ".github/workflows/ci.yml"}
        for folder, patterns in (("docs", ["*.md", "*.png", "*.html"]), ("examples", ["*.py"]),
                                 ("tests", ["*.py"]), ("scripts", ["*.py"])):
            for pattern in patterns:
                expected.update(str(p) for p in Path(folder).rglob(pattern))
        if expected - files:
            raise SystemExit(f"sdist missing {sorted(expected - files)}")
    print(f"Verified {wheel.name} and {archive.name}")


if __name__ == "__main__":
    main()

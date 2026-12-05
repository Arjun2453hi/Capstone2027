"""fetch_references.py -- download a subject's trusted reference documents as plain text.

    python references/fetch_references.py references/cloud-computing          # only missing files
    python references/fetch_references.py references/cloud-computing --force  # re-download all

Reads <dir>/sources.json and writes <dir>/<name>.txt for each source, whose
first lines record where it came from and its licence. Only openly licensed
public sources belong here. The editor's fact-check and writer search these
files (05_agentic_editor/src/references.py); nothing else reads them.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import httpx

HEADERS = {"User-Agent": "lecture-gap-editor-reference-fetcher/1.0 (educational project)"}
WIKI_API = "https://en.wikipedia.org/w/api.php"
# Where the main text lives on each documentation site (first match wins).
MAIN_XPATHS = ["//*[@role='main']", "//*[@id='main-col-body']", "//div[contains(@class,'document')]",
               "//*[@id='docContent']", "//pre", "//main", "//article", "//body"]


def wikipedia(title: str) -> tuple:
    import time

    for attempt in range(5):  # Wikipedia answers bursts with 429: back off and retry
        time.sleep(2 + 10 * attempt)
        r = httpx.get(WIKI_API, params={"action": "query", "prop": "extracts", "explaintext": 1, "redirects": 1,
                                       "titles": title, "format": "json"}, headers=HEADERS, timeout=30)
        if r.status_code != 429:
            break
    r.raise_for_status()
    page = next(iter(r.json()["query"]["pages"].values()))
    if "extract" not in page:
        raise ValueError(f"no Wikipedia article {title!r}")
    url = "https://en.wikipedia.org/wiki/" + page["title"].replace(" ", "_")
    return page["extract"], url, "CC BY-SA 4.0 (Wikipedia)"


def webpage(url: str) -> str:
    import lxml.html

    r = httpx.get(url, headers=HEADERS, timeout=30, follow_redirects=True)
    r.raise_for_status()
    doc = lxml.html.fromstring(r.content)
    for bad in doc.xpath("//script|//style|//nav|//header|//footer|//*[@role='navigation']"):
        bad.drop_tree()
    for xpath in MAIN_XPATHS:
        found = doc.xpath(xpath)
        if found:
            text = "\n".join(el.text_content() for el in found)
            if len(text.split()) > 150:
                return text
    return doc.text_content()


def clean(text: str) -> str:
    text = re.sub(r"[ \t ]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n\n", text)
    text = re.sub(r"\n== (See also|References|External links|Further reading|Notes) ==.*", "", text, flags=re.S)
    return text.strip()


def main(directory: str) -> None:
    folder = Path(directory)
    spec = json.loads((folder / "sources.json").read_text(encoding="utf-8"))
    force = "--force" in sys.argv
    for source in spec["sources"]:
        if (folder / f"{source['name']}.txt").exists() and not force:
            print(f"have {source['name']}")
            continue
        try:
            if "wikipedia" in source:
                text, url, license_ = wikipedia(source["wikipedia"])
            else:
                url, license_ = source["url"], source["license"]
                text = webpage(url)
            text = clean(text)
            (folder / f"{source['name']}.txt").write_text(
                f"Source: {url}\nLicense: {license_}\n\n{text}\n", encoding="utf-8")
            print(f"ok   {source['name']:32} {len(text.split()):6} words")
        except Exception as exc:  # one unreachable page must not stop the rest
            print(f"FAIL {source['name']:32} {type(exc).__name__}: {str(exc)[:120]}")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    main(args[0] if args else "references/cloud-computing")

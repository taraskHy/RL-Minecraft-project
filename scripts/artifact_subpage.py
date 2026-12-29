"""Wrap an HTML fragment as a standalone page with the shared base styles.

    python scripts/artifact_subpage.py IN.html OUT.html [--back-label TEXT]

The optional back link points to the parent page. Omit it for iframe content.
"""
import argparse
import html
import re
from pathlib import Path

SKELETON_HEAD = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<style>
/* Shared base styles for embedded and standalone pages. */
:root { color-scheme: light; padding-top: env(safe-area-inset-top, 0px); padding-bottom: env(safe-area-inset-bottom, 0px); }
body { margin: 0; font: 14px system-ui, -apple-system, "Segoe UI", sans-serif; }
img { max-width: 100%; }
[hidden] { display: none !important; }
.subpage-back { display: block; padding-block: 10px 0; padding-left: max(16px, env(safe-area-inset-left, 0px));
  padding-right: max(16px, env(safe-area-inset-right, 0px)); font-size: 15px; }
.subpage-back a { color: inherit; }
</style>
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inp", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--back-label", default="", help="a link back to the main page, with this text")
    a = ap.parse_args()
    page = a.inp.read_text(encoding="utf-8")
    if re.match(r"\s*<!doctype", page, re.I):
        raise SystemExit(f"{a.inp} already has a doctype: it is a whole document")
    m = re.search(r"<style[\s>].*?</style>", page, re.S | re.I)
    if not m:
        raise SystemExit(f"{a.inp} has no <style>")
    head = re.sub(r'''<meta\s+(?:charset=|name=["']viewport["'])[^>]*>\s*''', "", page[:m.end()], flags=re.I)
    body = page[m.end():]
    back = (f'<nav class="subpage-back"><a href="./">&larr; {html.escape(a.back_label)}</a></nav>\n'
            if a.back_label else "")
    a.out.write_text(SKELETON_HEAD + head.strip() + "\n</head>\n<body>\n" + back + body.strip() + "\n</body>\n</html>\n",
                     encoding="utf-8")
    print(f"wrote {a.out} ({a.out.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()

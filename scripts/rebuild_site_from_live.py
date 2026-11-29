"""Rebuild the results site from an already-built page, without the Clock 1 run data.

`pitlab site --run-id NAME` needs the run's outputs. When they are not on this computer, this
script reuses the Clock 1 numbers already embedded in a built page (e.g. the live gh-pages
index.html) and applies the *current* template plus the current home and Clock 2 content
(`pitlab.site.clock2_payload()`). Clock 1 payload values are copied unchanged.

Usage:
  git show origin/gh-pages:index.html > /tmp/live.html
  python scripts/rebuild_site_from_live.py /tmp/live.html out/index.html
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from pitlab import site

PAYLOAD_RE = re.compile(r'<script id="payload" type="application/json">(.*?)</script>', re.S)


def split_built_page(html: str) -> tuple[str, dict]:
    """Return (plotly.js source, payload dict) from a page built from site_template.html."""
    m = PAYLOAD_RE.search(html)
    if not m:
        raise ValueError("no payload script in page")
    # Plotly is inlined in the last plain <script> before the payload. A script body can't
    # contain a literal "</script>", so the tag pair delimits it exactly.
    before = html[: m.start()]
    start = before.rindex("<script>") + len("<script>")
    js = before[start : before.index("</script>", start)]
    return js, json.loads(m.group(1))


def rebuild(html: str) -> tuple[str, list[str]]:
    js, payload = split_built_page(html)
    old = dict(payload)
    payload.update(site.clock2_payload())
    changed = sorted(k for k in payload if old.get(k) != payload[k])
    data = json.dumps(payload, separators=(",", ":")).replace("</", "<\\/")
    tmpl = site.TEMPLATE.read_text(encoding="utf-8")
    return tmpl.replace("/*__PLOTLY__*/", js).replace("__PAYLOAD__", data), changed


if __name__ == "__main__":
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    out, changed = rebuild(src.read_text(encoding="utf-8"))
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(out, encoding="utf-8")
    print(f"wrote {dst}; payload keys replaced: {changed}")

#!/usr/bin/env python3
"""Export results/lm05b_hybrid_pretrain_v1/REPORT.md, with its figures, to an A4 PDF through headless Chrome.

Relative links become GitHub addresses (a relative link is dead inside a PDF); images stay relative and load from
the package's figures/ folder. Usage: python3 build_pdf.py <package root> <out.pdf> "<export time>"
"""
import posixpath
import re
import subprocess
import sys
import urllib.parse
from pathlib import Path

from playwright.sync_api import sync_playwright

PKG = Path(sys.argv[1])
OUT = Path(sys.argv[2])
EXPORTED = sys.argv[3]
REPO_DIR = "results/lm05b_hybrid_pretrain_v1"
SRC = PKG / REPO_DIR / "REPORT.md"
GH = "https://github.com/ds-new/LLM_test"
GH_CLONE = Path(sys.argv[4]) if len(sys.argv) > 4 else None  # a checkout of the repo, to check targets outside the package

md = SRC.read_text(encoding="utf-8")
missing, n_links = [], 0


def target_exists(path):
    p = path.rstrip("/")
    if (PKG / p).exists():
        return True, (PKG / p).is_dir()
    if GH_CLONE and (GH_CLONE / p).exists():
        return True, (GH_CLONE / p).is_dir()
    return False, path.endswith("/")


def fix(m):
    global n_links
    bang, text, target = m.group(1), m.group(2), m.group(3)
    if bang or re.match(r"^[a-z]+:", target) or target.startswith("#"):
        return m.group(0)
    n_links += 1
    path, _, frag = target.partition("#")
    repo_path = posixpath.normpath(posixpath.join(REPO_DIR, urllib.parse.unquote(path)))
    ok, is_dir = target_exists(repo_path)
    if not ok:
        missing.append(target)
    kind = "tree" if is_dir else "blob"
    url = f"{GH}/{kind}/main/{urllib.parse.quote(repo_path, safe='/')}" + (f"#{frag}" if frag else "")
    return f"[{text}]({url})"


md2 = re.sub(r"(!?)\[([^\[\]\n]*)\]\(([^)\s]+)\)", fix, md)
body = subprocess.run(["pandoc", "-f", "gfm", "-t", "html5", "--wrap=none"], input=md2, capture_output=True,
                      text=True, check=True).stdout

title = re.search(r"^# (.+)$", md, re.M).group(1).strip()
byline = (f'<p class="byline">lm05b · 2026-12-25 至 12-31 · 本份导出于 {EXPORTED} · '
          f'Markdown 原文：<a href="{GH}/blob/main/{REPO_DIR}/REPORT.md">{REPO_DIR}/REPORT.md</a></p>')
body = re.sub(r"(</h1>)", r"\1" + byline, body, count=1)

css = """
@page { size: A4; }
html { -webkit-print-color-adjust: exact; }
body { font-family: "Noto Sans CJK SC", "Noto Sans", sans-serif; font-size: 9.8pt; line-height: 1.68; color: #1d1d1f; margin: 0; }
h1 { font-size: 20pt; line-height: 1.3; font-weight: 600; margin: 0 0 4pt 0; }
p.byline { font-size: 8.5pt; color: #6b6b6b; margin: 0 0 14pt 0; }
h2 { font-size: 14.5pt; font-weight: 600; margin: 20pt 0 6pt 0; break-after: avoid; }
h3 { font-size: 11.5pt; font-weight: 600; margin: 14pt 0 5pt 0; break-after: avoid; }
p { margin: 0 0 7pt 0; orphans: 3; widows: 3; }
ul, ol { margin: 0 0 7pt 0; padding-left: 17pt; }
li { margin: 0 0 3pt 0; }
a { color: #2a5bb5; text-decoration: none; overflow-wrap: anywhere; }
strong { font-weight: 700; }
code { font-family: "DejaVu Sans Mono", "Noto Sans Mono CJK SC", monospace; font-size: 0.88em; background: #f2f2f4;
       padding: 0 2px; border-radius: 2px; overflow-wrap: anywhere; }
table { border-collapse: collapse; width: 100%; margin: 4pt 0 10pt 0; font-size: 8.1pt; line-height: 1.45; }
thead { display: table-header-group; }
tr { break-inside: avoid; }
th, td { border: 0.6pt solid #cfcfd4; padding: 2.5pt 4pt; vertical-align: top; text-align: left; overflow-wrap: break-word; }
th { background: #f3f3f6; font-weight: 600; }
img { display: block; max-width: 100%; margin: 6pt auto 4pt auto; break-inside: avoid; }
p:has(> img) { break-after: avoid; margin-bottom: 2pt; }
blockquote { margin: 0 0 7pt 0; padding: 0 0 0 9pt; border-left: 2pt solid #d6d6dc; color: #444; }
hr { border: none; border-top: 0.6pt solid #d6d6dc; margin: 12pt 0; }
"""
base = (PKG / REPO_DIR).resolve().as_uri() + "/"
html = (f'<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8"><base href="{base}">'
        f"<title>{title}</title><style>{css}</style></head><body>{body}</body></html>")
OUT.parent.mkdir(parents=True, exist_ok=True)
import tempfile
html_path = Path(tempfile.mkdtemp(prefix="report_pdf_")) / "report.html"  # scratch, not beside the PDF
html_path.write_text(html, encoding="utf-8")

footer = ('<div style="font-family:\'Noto Sans CJK SC\',sans-serif;font-size:7.5px;color:#888;width:100%;'
          'padding:0 17mm;display:flex;justify-content:space-between;"><span>lm05b 实验报告</span>'
          '<span><span class="pageNumber"></span> / <span class="totalPages"></span></span></div>')
with sync_playwright() as p:
    b = p.chromium.launch(executable_path="/usr/bin/google-chrome", args=["--no-sandbox", "--allow-file-access-from-files", "--disable-background-networking", "--disable-sync", "--no-first-run", "--disable-component-update"])
    pg = b.new_page()
    pg.goto(html_path.resolve().as_uri(), wait_until="networkidle")
    broken = pg.evaluate("Array.from(document.images).filter(i => !i.complete || i.naturalWidth === 0).map(i => i.src)")
    n_img = pg.evaluate("document.images.length")
    pg.pdf(path=str(OUT), format="A4", print_background=True, display_header_footer=True,
           header_template="<span></span>", footer_template=footer,
           margin={"top": "16mm", "bottom": "17mm", "left": "17mm", "right": "17mm"})
    b.close()
print(f"title: {title}\nlinks rewritten: {n_links}; targets not found: {len(missing)} {missing}")
print(f"images: {n_img}, not loaded: {broken}")
print(f"pdf: {OUT} ({OUT.stat().st_size} bytes)")

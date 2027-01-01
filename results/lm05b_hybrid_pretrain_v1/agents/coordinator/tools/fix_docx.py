"""Post-process the Docs export: Chinese font and language, parameter-table widths, a break point in one header.

    python fix_docx.py <unpacked dir>
"""
import re
import sys

root = sys.argv[1]

# 1. East-Asian text: Microsoft YaHei in the default run fonts, zh-CN as the East-Asian language.
sp = f"{root}/word/styles.xml"
s = open(sp, encoding="utf-8").read()
s, n_font = re.subn(r'(<w:rFonts w:ascii="Calibri" w:hAnsi="Calibri" w:eastAsia=")Calibri(")', r"\1Microsoft YaHei\2", s, count=1)
s, n_lang = re.subn(r'<w:lang w:val="en-US"/>', '<w:lang w:val="en-US" w:eastAsia="zh-CN"/>', s, count=1)
assert n_font == 1 and n_lang == 1, (n_font, n_lang)
open(sp, "w", encoding="utf-8").write(s)

# 2. Parameter table (header cell "层数与模式"): widths that keep each header on at most two lines.
WIDTHS = [1546, 1150, 950, 1048, 850, 720, 860, 860, 1376]
dp = f"{root}/word/document.xml"
d = open(dp, encoding="utf-8").read()
i = d.find("层数与模式")
t0 = d.rfind("<w:tbl>", 0, i)
t1 = d.find("</w:tbl>", i)
tbl = d[t0:t1]
grid = iter(WIDTHS)
tbl = re.sub(r'<w:gridCol w:w="\d+"/>', lambda m: f'<w:gridCol w:w="{next(grid)}"/>', tbl)


def fix_row(m):
    cells = iter(WIDTHS)
    return re.sub(r'<w:tcW w:w="\d+" w:type="dxa"/>', lambda c: f'<w:tcW w:w="{next(cells)}" w:type="dxa"/>', m.group(0))


tbl = re.sub(r"<w:tr[ >].*?</w:tr>", fix_row, tbl, flags=re.S)
d = d[:t0] + tbl + d[t1:]

# 3. Let the long header break after the slash instead of mid-word.
d, n_zw = re.subn("训练 GFLOPs/token（4K）", "训练 GFLOPs/\u200btoken（4K）", d)
assert n_zw == 1, n_zw
open(dp, "w", encoding="utf-8").write(d)
print("fixed: font, lang, table widths, header break")

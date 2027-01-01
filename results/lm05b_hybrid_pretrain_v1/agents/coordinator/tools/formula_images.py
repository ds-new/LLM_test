"""Make a PDF-only copy of the exported plan: each OMML display formula becomes a LaTeX-rendered PNG.

LibreOffice in this container has no formula module, so it draws OMML equations as blank space. Word typesets the
OMML itself, so the .docx that users edit keeps the equations; only the copy converted to PDF gets images.

    python formula_images.py <unpacked docx dir> <output dir for the PDF-source copy>
"""
import os
import re
import shutil
import subprocess
import sys

TEX = [
    r"""\begin{aligned}
M_t &= \beta M_{t-1} + (1-\beta) G_t, \qquad U_t = (1-\beta) G_t + \beta M_t \\
O^{(h)} &= \mathrm{PolarExpress}_5\big(U_t^{(h)}\big) \quad \text{(each head block } h\text{, BF16)} \\
\tilde O^{(h)} &= \mathrm{NorMuon}\big(O^{(h)}\big) \quad \text{(row-wise EMA second moment, Frobenius norm kept)} \\
W &\leftarrow W - \eta\lambda\, W \odot \mathbb{1}[\tilde O \odot W \ge 0] - \eta \cdot 0.2\sqrt{\max(m,n)}\, \tilde O
\end{aligned}""",
    r"S_t = \alpha_t S_{t-1} + \beta_t\, k_t \left(v_t - \alpha_t S_{t-1}^{\top} k_t\right)^{\top}, \qquad o_t = \tfrac{1}{\sqrt{d_k}}\, S_t^{\top} q_t",
    r"g_t = -\min\!\left(e^{A_{\log}},\, 620\right)\cdot \operatorname{softplus}\!\left(a(x_t) + b_{dt}\right), \qquad g_t \leftarrow \max(g_t,\, -20)",
    r"O = \operatorname{NorMuon}\big(\operatorname{PolarExpress}(U)\big)\cdot 0.2\sqrt{\max(m,n)}, \qquad W \leftarrow W - \eta\lambda\, W \odot \mathbb{1}[O \odot W \ge 0] - \eta\, O",
    r"\eta(t) = \eta_{\max}\left(1 - \sqrt{t / T_{\text{decay}}}\right), \qquad 0 \le t \le T_{\text{decay}}",
    r"\tau_t = \min\!\big(1.0,\ \mu_t + 2.5\,\sigma_t\big), \qquad g \leftarrow g \cdot \min\!\big(1,\ \tau_t / \lVert g \rVert\big)",
    r"\mathcal{L} = \mathcal{L}_{\text{CE}} + \lambda\,(\log Z)^2, \qquad \log Z = \log \sum_{v} e^{z_v}, \qquad \lambda = 10^{-4}",
    r"\text{BPB} = \frac{\sum_{i} -\ln p\left(x_i \mid x_{<i}\right)}{\ln 2 \cdot N_{\text{bytes}}}",
    r"f(s) = 0.9163 + 0.2443\,\left(s / 1000\right)^{-0.5872}",
]
DPI = 300
TEXT_WIDTH_EMU = 9360 * 635  # A4 text width: 11906 - 2 x 1273 twips; 1 twip = 635 EMU

DRAWING = (
    '<w:r><w:drawing><wp:inline distT="0" distB="0" distL="0" distR="0"><wp:extent cx="{cx}" cy="{cy}"/>'
    '<wp:docPr id="{id}" name="Formula {n}"/><wp:cNvGraphicFramePr><a:graphicFrameLocks noChangeAspect="1"/>'
    '</wp:cNvGraphicFramePr><a:graphic><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture">'
    '<pic:pic xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture"><pic:nvPicPr>'
    '<pic:cNvPr id="{id}" name="formula{n}.png"/><pic:cNvPicPr/></pic:nvPicPr><pic:blipFill><a:blip r:embed="{rid}"/>'
    '<a:stretch><a:fillRect/></a:stretch></pic:blipFill><pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/>'
    '</a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr></pic:pic></a:graphicData></a:graphic>'
    '</wp:inline></w:drawing></w:r>'
)


def render(n: int, tex: str, work: str) -> tuple[str, int, int]:
    body = tex.replace(r"\mathbb{1}", r"\mathbf{1}")  # no bbm/dsfont here; a bold 1 reads as the indicator
    src = os.path.join(work, f"f{n}.tex")
    with open(src, "w", encoding="utf-8") as f:
        f.write("\\documentclass[11pt,border=2pt]{standalone}\n\\usepackage{amsmath,amssymb}\n"
                "\\begin{document}\n$\\displaystyle " + body + "$\n\\end{document}\n")
    subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", f"f{n}.tex"], cwd=work, check=True,
                   stdout=subprocess.DEVNULL)
    subprocess.run(["pdftoppm", "-png", "-r", str(DPI), "-singlefile", f"f{n}.pdf", f"formula{n}"], cwd=work, check=True)
    png = os.path.join(work, f"formula{n}.png")
    with open(png, "rb") as f:
        head = f.read(24)
    w, h = int.from_bytes(head[16:20], "big"), int.from_bytes(head[20:24], "big")
    return png, w, h


def main(src_dir: str, out_dir: str):
    work = os.path.join(out_dir + "_tex")
    os.makedirs(work, exist_ok=True)
    if os.path.exists(out_dir):
        shutil.rmtree(out_dir)
    shutil.copytree(src_dir, out_dir)
    dp = os.path.join(out_dir, "word", "document.xml")
    d = open(dp, encoding="utf-8").read()
    paras = list(re.finditer(r"<m:oMathPara\b.*?</m:oMathPara>", d, flags=re.S))
    assert len(paras) == len(TEX), (len(paras), len(TEX))
    os.makedirs(os.path.join(out_dir, "word", "media"), exist_ok=True)
    rels_p = os.path.join(out_dir, "word", "_rels", "document.xml.rels")
    rels = open(rels_p, encoding="utf-8").read()
    pieces, last = [], 0
    for n, (m, tex) in enumerate(zip(paras, TEX), start=1):
        png, w, h = render(n, tex, work)
        shutil.copy(png, os.path.join(out_dir, "word", "media", f"formula{n}.png"))
        cx, cy = w * 914400 // DPI, h * 914400 // DPI
        if cx > TEXT_WIDTH_EMU:
            cy = cy * TEXT_WIDTH_EMU // cx
            cx = TEXT_WIDTH_EMU
        rid = f"rIdFx{n}"
        rels = rels.replace("</Relationships>", f'<Relationship Id="{rid}" Type="http://schemas.openxmlformats.org/'
                            f'officeDocument/2006/relationships/image" Target="media/formula{n}.png"/></Relationships>')
        start = m.start()
        pre = d[last:start]
        if pre.endswith("<w:pPr></w:pPr>"):
            pre = pre[: -len("<w:pPr></w:pPr>")] + '<w:pPr><w:jc w:val="center"/></w:pPr>'
        pieces.append(pre)
        pieces.append(DRAWING.format(cx=cx, cy=cy, id=9000 + n, n=n, rid=rid))
        last = m.end()
        print(f"formula {n}: {w}x{h} px -> {cx / 914400:.2f} x {cy / 914400:.2f} in")
    pieces.append(d[last:])
    open(dp, "w", encoding="utf-8").write("".join(pieces))
    open(rels_p, "w", encoding="utf-8").write(rels)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])

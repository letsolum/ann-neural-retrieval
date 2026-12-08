#!/usr/bin/env python3
"""Отчёт: report.tpl.tex + analysis/numbers.json → report.tex → report.pdf (XeLaTeX) и дубль report.md (pandoc).

  python report/build_report.py
"""
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
numbers = json.loads((HERE.parent / "analysis" / "numbers.json").read_text())["values"]
src = (HERE / "report.tpl.tex").read_text(encoding="utf-8")
missing = sorted({k for k in re.findall(r"\{\{(\w+)\}\}", src) if k not in numbers})
if missing:
    sys.exit("нет чисел для ключей: " + ", ".join(missing))
tex = re.sub(r"\{\{(\w+)\}\}", lambda m: numbers[m.group(1)].replace("%", r"\%"), src)
tex = tex.replace("→", r"\ensuremath{\rightarrow}")  # в STIX Two Text нет стрелки
(HERE / "report.tex").write_text(tex, encoding="utf-8")

# PDF
tl = next(iter(sorted((Path.home() / "texlive").glob("20*/bin/*/xelatex"))), None)
xelatex = shutil.which("xelatex") or (str(tl) if tl else None)
if not xelatex:
    sys.exit("нет xelatex")
env = dict(os.environ, PATH=str(Path(xelatex).parent) + os.pathsep + os.environ["PATH"])
for _ in range(2):
    r = subprocess.run([xelatex, "-interaction=nonstopmode", "-halt-on-error", "report.tex"], cwd=HERE, env=env,
                       capture_output=True, text=True)
    if r.returncode:
        print(r.stdout[-3000:])
        sys.exit("ошибка xelatex")
warn = [l for l in r.stdout.splitlines() if "Overfull" in l or "Warning" in l]
print("report.pdf готов;", len(warn), "предупреждений")
for l in warn[:10]:
    print("  ", l)

# Markdown-дубль для GitHub
import pypandoc  # noqa: E402
template = HERE / "md_template.md"
template.write_text("# $title$\n\n$author$\n\n**Аннотация.** $abstract$\n\n$body$\n", encoding="utf-8")
# переопределения \\section в преамбуле pandoc принимает за свои макросы и теряет заголовки
tex_md = re.sub(r"\\makeatletter.*?\\makeatother", "", tex, flags=re.S)
tex_md = tex_md.replace("[label={[\\arabic*]},leftmargin=2.2em,itemsep=0pt]", "")
md = pypandoc.convert_text(tex_md, "gfm", format="latex",
                           extra_args=["--standalone", "--template", str(template), "--wrap=none", "--shift-heading-level-by=1"])
template.unlink()
md = re.sub(r'<embed src="([^"]+)\.pdf"[^>]*/>', r"![](\1.png)", md)
fig_no = iter(range(1, 100))
md = re.sub(r"<figcaption>(.*?)</figcaption>", lambda m: f"*Рис. {next(fig_no)}. {m.group(1)}*", md, flags=re.S)
for tag in [r"<figure[^>]*>", r"</figure>", r'<div class="minipage">', r"</div>", r"<p>", r"</p>", r"<br />",
            r"<span>\((а|б)\)</span>"]:
    md = re.sub(tag, "", md)
md = md.replace("$`\\rightarrow`$", "→").replace("$`\\Delta`$", "Δ")
md = re.sub(r"\n{3,}", "\n\n", md)
(HERE / "report.md").write_text(md, encoding="utf-8")
print("report.md готов")

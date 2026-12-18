"""Atjauno Life Lexicon rakstu lokālo kopiju no Golly."""
from concurrent.futures import ThreadPoolExecutor
from html import unescape
import json
from pathlib import Path
import re
import string
from urllib.request import urlopen

URL = "https://raw.githubusercontent.com/AlephAlpha/golly/master/Help/Lexicon/lex_{}.htm"


def read_page(letter):
    with urlopen(URL.format(letter), timeout=30) as f:
        html = f.read().decode("latin1")
    for entry in re.split(r"<p><a name=[^>]+>:</a>", html, flags=re.I)[1:]:
        title = re.match(r"<b>(.*?)</b>", entry, re.I)
        if not title:
            continue
        name = unescape(re.sub("<[^>]+>", "", title[1]))
        blocks = re.findall(r'<a href="lexpatt:">\s*([.O\s]+)</a>', entry, re.I)
        for i, block in enumerate(blocks):
            rows = block.strip().split()
            if rows and max(map(len, rows)) <= 64 and len(rows) <= 40 and "O" in block:
                yield name + (f" ({i+1})" if i else ""), rows


def page(letter):
    return list(read_page(letter))


if __name__ == "__main__":
    with ThreadPoolExecutor(4) as pool:
        data = dict(pair for group in pool.map(page, "1" + string.ascii_lowercase) for pair in group)
    print(len(data), list(data)[:15])
    if "119P4H1V0" in data:
        Path(__file__).with_name("lexicon.json").write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")

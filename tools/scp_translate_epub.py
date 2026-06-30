#!/usr/bin/env python3
from __future__ import annotations

import json
import os
import re
import shutil
import sys
import time
import zipfile
from pathlib import Path
from typing import Iterable

import requests
import torch
from bs4 import BeautifulSoup, NavigableString
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

REPO = "lselden/scp-to-epub"
MODEL = os.environ.get("TRANSLATION_MODEL", "Helsinki-NLP/opus-mt-tc-big-en-ko")
WORK = Path(os.environ.get("WORK_DIR", "work"))
SRC_EPUB = WORK / "SCP.Pixel.Art.Collab.epub"
OUT_EPUB = Path("SCP.Pixel.Art.Collab.KO.epub")
OUT_PDF = Path("SCP.Pixel.Art.Collab.KO.pdf")
CACHE_PATH = WORK / "translation_cache.json"

EXACT = {
    "Contents": "목차",
    "Preface": "서문",
    "Pixel Art Credits": "픽셀 아트 제작진",
    "SCP-001 PROPOSALS": "SCP-001 제안",
    "SERIES I": "시리즈 I",
    "SERIES II": "시리즈 II",
    "SERIES III": "시리즈 III",
    "SERIES IV": "시리즈 IV",
    "SERIES V": "시리즈 V",
    "By:": "작성자:",
    "Posted:": "게시일:",
    "Rating:": "평점:",
    "Wilson Score:": "윌슨 점수:",
    "Original Version": "원문",
    "Audio Adaptations": "오디오 각색",
    "Item #:": "일련번호:",
    "Object Class:": "객체 등급:",
    "Special Containment Procedures:": "특수 격리 절차:",
    "Description:": "설명:",
    "Addendum:": "부록:",
    "Addendum": "부록",
    "Experiment:": "실험:",
    "Result:": "결과:",
    "Secure. Contain. Protect.": "확보. 격리. 보호.",
    "Loading...": "불러오는 중...",
    "Loading..": "불러오는 중..",
    "[SIGNAL LOST]": "[신호 소실]",
}

# Text that must not be translated or altered.
PROTECTED_RE = re.compile(
    r"(https?://\S+|www\.\S+|\bSCP-[0-9A-Z_]+(?:-[A-Z]+)?\b|\bO5-\d+\b|"
    r"\[[A-Z0-9 _-]{3,}\]|@[A-Za-z0-9_]+|\b[A-Za-z0-9_.+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b)"
)

SKIP_PARENTS = {"script", "style", "svg", "math", "textarea"}
BLOCK_TAGS = {"p", "li", "dd", "dt", "div", "blockquote", "figcaption", "td", "th", "h1", "h2", "h3", "h4", "h5", "h6"}


def get_release_epub() -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    if SRC_EPUB.exists() and SRC_EPUB.stat().st_size > 100_000:
        return
    assets = []
    for page in range(1, 6):
        u = f"https://api.github.com/repos/{REPO}/releases?per_page=100&page={page}"
        r = requests.get(u, timeout=60)
        r.raise_for_status()
        releases = r.json()
        if not releases:
            break
        for rel in releases:
            for asset in rel.get("assets", []):
                name = asset.get("name", "")
                assets.append((name, asset.get("browser_download_url", ""), rel.get("tag_name", "")))
    print("EPUB assets discovered:")
    for name, url, tag in assets:
        if name.lower().endswith(".epub"):
            print(f"  {tag}: {name}")
    candidates = []
    for name, url, tag in assets:
        low = name.lower()
        if low.endswith(".epub") and "pixel" in low and ("collab" in low or "art" in low):
            score = ("collab" in low) * 10 + ("pixel-art" in low) * 4 + ("pixel_art" in low) * 4
            candidates.append((score, name, url))
    if not candidates:
        raise RuntimeError("Could not find the SCP Pixel Art Collab EPUB release asset")
    _, name, url = sorted(candidates, reverse=True)[0]
    print(f"Downloading source EPUB: {name} from {url}")
    with requests.get(url, stream=True, timeout=180) as r:
        r.raise_for_status()
        with SRC_EPUB.open("wb") as f:
            for chunk in r.iter_content(1024 * 1024):
                if chunk:
                    f.write(chunk)
    print(f"Downloaded {SRC_EPUB.stat().st_size:,} bytes")


def load_title_map() -> dict[str, str]:
    maps: dict[str, str] = {}
    urls = [
        "https://raw.githubusercontent.com/Kzky-Works/data-scp-docs/main/list/ko/manifest_scp-main.json",
        "https://raw.githubusercontent.com/Kzky-Works/data-scp-docs/main/list/ko/manifest_scp001-proposals.json",
        "https://raw.githubusercontent.com/Kzky-Works/data-scp-docs/main/list/ko/manifest_jokes.json",
    ]
    for url in urls:
        try:
            data = requests.get(url, timeout=60).json()
            for e in data.get("entries", []):
                ident = e.get("i", "").lower()
                title = e.get("t", "")
                if ident and title:
                    maps[ident] = title
        except Exception as exc:
            print(f"Title map warning: {url}: {exc}")
    print(f"Loaded {len(maps):,} Korean official titles")
    return maps


def unpack_epub() -> Path:
    root = WORK / "epub"
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True)
    with zipfile.ZipFile(SRC_EPUB) as zf:
        zf.extractall(root)
    return root


def should_skip(text: str, parent_name: str | None) -> bool:
    s = text.strip()
    if not s or not re.search(r"[A-Za-z]", s):
        return True
    if parent_name in SKIP_PARENTS:
        return True
    if re.fullmatch(r"[\W_]*", s):
        return True
    if re.fullmatch(r"(?:SCP|O5|D)-?[0-9A-Z_.-]+", s):
        return True
    if re.fullmatch(r"https?://\S+", s):
        return True
    if len(s) <= 2 and s.upper() == s:
        return True
    # Usernames, file names, and identifiers without spaces are left intact.
    if " " not in s and re.fullmatch(r"[@A-Za-z0-9_.:/+-]+", s) and not s.lower() in {"contents", "preface", "description", "result"}:
        return True
    return False


def direct_translate(s: str, title_map: dict[str, str]) -> str | None:
    stripped = s.strip()
    if stripped in EXACT:
        return s.replace(stripped, EXACT[stripped])

    # Metadata labels followed by names/numbers: translate only the label.
    metadata = [
        (r"^By:\s*", "작성자: "),
        (r"^Posted:\s*", "게시일: "),
        (r"^Rating:\s*", "평점: "),
        (r"^Wilson Score:\s*", "윌슨 점수: "),
        (r"^Item #:\s*", "일련번호: "),
        (r"^Object Class:\s*", "객체 등급: "),
    ]
    for pat, repl in metadata:
        if re.match(pat, stripped, flags=re.I):
            return re.sub(pat, repl, s, count=1, flags=re.I)

    # Use official Korean title when the node is an SCP title line.
    m = re.match(r"^(SCP-[0-9]+(?:-[A-Z]+)?)\s*(?:[-–—:]\s*)?(.+)?$", stripped, flags=re.I)
    if m:
        ident = m.group(1).lower()
        if ident in title_map and m.group(2):
            prefix_ws = s[: len(s) - len(s.lstrip())]
            suffix_ws = s[len(s.rstrip()):]
            return f"{prefix_ws}{m.group(1).upper()} - {title_map[ident]}{suffix_ws}"
    return None


def split_long(text: str, limit: int = 850) -> list[str]:
    if len(text) <= limit:
        return [text]
    parts = re.split(r"(?<=[.!?])\s+|(?<=\n)", text)
    out, cur = [], ""
    for p in parts:
        if not p:
            continue
        if len(cur) + len(p) + 1 <= limit:
            cur = (cur + " " + p).strip() if cur else p
        else:
            if cur:
                out.append(cur)
            while len(p) > limit:
                cut = p.rfind(" ", 0, limit)
                if cut < limit // 2:
                    cut = limit
                out.append(p[:cut])
                p = p[cut:].lstrip()
            cur = p
    if cur:
        out.append(cur)
    return out


def preserve_translate_segments(text: str) -> tuple[list[str], list[tuple[str, str]]]:
    """Return translatable segments and reconstruction tokens.

    reconstruction entries are ('T', source segment) or ('P', protected replacement).
    """
    pieces: list[tuple[str, str]] = []
    translatable: list[str] = []
    last = 0
    for m in PROTECTED_RE.finditer(text):
        if m.start() > last:
            seg = text[last:m.start()]
            pieces.append(("T", seg))
            translatable.append(seg)
        token = m.group(0)
        repl = {
            "[DATA REDACTED]": "[데이터 말소]",
            "[DATA EXPUNGED]": "[데이터 삭제]",
            "[REDACTED]": "[말소됨]",
            "[EXPUNGED]": "[삭제됨]",
            "[SIGNAL LOST]": "[신호 소실]",
        }.get(token, token)
        pieces.append(("P", repl))
        last = m.end()
    if last < len(text):
        seg = text[last:]
        pieces.append(("T", seg))
        translatable.append(seg)
    return translatable, pieces


def collect_nodes(root: Path, title_map: dict[str, str]):
    html_files = sorted([p for p in root.rglob("*") if p.suffix.lower() in {".xhtml", ".html", ".htm"}])
    records = []
    direct_count = skip_count = 0
    for path in html_files:
        raw = path.read_bytes()
        soup = BeautifulSoup(raw, "lxml-xml")
        for node in list(soup.find_all(string=True)):
            if not isinstance(node, NavigableString):
                continue
            parent = node.parent.name.lower() if node.parent and node.parent.name else None
            text = str(node)
            if should_skip(text, parent):
                skip_count += 1
                continue
            direct = direct_translate(text, title_map)
            if direct is not None:
                node.replace_with(direct)
                direct_count += 1
                continue
            records.append((path, soup, node, text))
        path._scp_soup = soup  # type: ignore[attr-defined]
    print(f"HTML files: {len(html_files)}, model nodes: {len(records):,}, direct: {direct_count:,}, skipped: {skip_count:,}")
    return html_files, records


def load_cache() -> dict[str, str]:
    if CACHE_PATH.exists():
        try:
            return json.loads(CACHE_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {}


def save_cache(cache: dict[str, str]) -> None:
    tmp = CACHE_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
    tmp.replace(CACHE_PATH)


def model_translate(records, title_map: dict[str, str]) -> dict[str, str]:
    cache = load_cache()
    unique = []
    seen = set(cache)
    for _, _, _, text in records:
        if text not in seen:
            seen.add(text)
            unique.append(text)
    print(f"Unique text nodes: {len(unique):,}; cached: {len(cache):,}")
    if not unique:
        return cache

    print(f"Loading translation model: {MODEL}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL)
    model.eval()
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 2)))

    # Build translation jobs from unprotected subsegments and long chunks.
    jobs = []
    text_plans = {}
    for original in unique:
        segments, pieces = preserve_translate_segments(original)
        plan = []
        seg_iter = iter(segments)
        for typ, val in pieces:
            if typ == "P":
                plan.append(("P", val))
            else:
                seg = next(seg_iter)
                if not seg.strip() or not re.search(r"[A-Za-z]", seg):
                    plan.append(("P", seg))
                    continue
                chunks = split_long(seg)
                ids = []
                for chunk in chunks:
                    key = (original, len(plan), len(ids), chunk)
                    ids.append(key)
                    jobs.append(key)
                plan.append(("T", ids))
        text_plans[original] = plan

    outputs = {}
    batch_size = int(os.environ.get("BATCH_SIZE", "16"))
    started = time.time()
    for start in range(0, len(jobs), batch_size):
        batch = jobs[start:start + batch_size]
        texts = [x[3] for x in batch]
        encoded = tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=512)
        with torch.inference_mode():
            generated = model.generate(
                **encoded,
                max_new_tokens=512,
                num_beams=1,
                do_sample=False,
                early_stopping=False,
            )
        translated = tokenizer.batch_decode(generated, skip_special_tokens=True)
        for key, value in zip(batch, translated):
            outputs[key] = value
        done = min(start + len(batch), len(jobs))
        if done % 160 == 0 or done == len(jobs):
            elapsed = time.time() - started
            rate = done / elapsed if elapsed else 0
            eta = (len(jobs) - done) / rate if rate else 0
            print(f"Translated chunks {done:,}/{len(jobs):,} ({rate:.2f}/s, ETA {eta/60:.1f} min)", flush=True)

    for original, plan in text_plans.items():
        rebuilt = []
        for typ, val in plan:
            if typ == "P":
                rebuilt.append(val)
            else:
                rebuilt.append(" ".join(outputs[k].strip() for k in val))
        result = "".join(rebuilt)
        # Standard SCP terminology cleanup.
        result = re.sub(r"특별 격리 절차", "특수 격리 절차", result)
        result = re.sub(r"항목 번호", "일련번호", result)
        result = re.sub(r"객체 클래스", "객체 등급", result)
        result = result.replace("SCP 재단", "SCP 재단")
        cache[original] = result
    save_cache(cache)
    return cache


def inject_korean_font_css(root: Path) -> None:
    css = """
/* Korean translation font fallback */
html, body, p, li, dd, dt, div, blockquote, figcaption, td, th,
h1, h2, h3, h4, h5, h6, a, span {
  font-family: 'Noto Sans CJK KR', 'Noto Sans KR', 'Noto Sans CJK', sans-serif;
}
pre, code, kbd, samp { font-family: 'D2Coding', 'Noto Sans Mono CJK KR', monospace; }
"""
    css_path = root / "korean-translation.css"
    css_path.write_text(css, encoding="utf-8")
    for path in root.rglob("*"):
        if path.suffix.lower() not in {".xhtml", ".html", ".htm"}:
            continue
        soup = getattr(path, "_scp_soup", None)
        if soup is None:
            continue
        head = soup.find("head")
        if head is not None:
            rel = os.path.relpath(css_path, path.parent).replace(os.sep, "/")
            tag = soup.new_tag("link", rel="stylesheet", type="text/css", href=rel)
            head.append(tag)


def apply_and_write(html_files, records, cache: dict[str, str], root: Path) -> None:
    for _, _, node, text in records:
        node.replace_with(cache.get(text, text))
    inject_korean_font_css(root)
    for path in html_files:
        soup = getattr(path, "_scp_soup", None)
        if soup is not None:
            path.write_bytes(soup.encode(formatter="minimal"))

    # Ensure CSS is declared in OPF manifest so strict EPUB readers can see it.
    for opf in root.rglob("*.opf"):
        soup = BeautifulSoup(opf.read_bytes(), "lxml-xml")
        manifest = soup.find("manifest")
        if manifest:
            href = os.path.relpath(root / "korean-translation.css", opf.parent).replace(os.sep, "/")
            if not manifest.find("item", attrs={"href": href}):
                manifest.append(soup.new_tag("item", id="korean-translation-css", href=href, media_type="text/css"))
        opf.write_bytes(soup.encode(formatter="minimal"))


def repack_epub(root: Path) -> None:
    if OUT_EPUB.exists():
        OUT_EPUB.unlink()
    with zipfile.ZipFile(OUT_EPUB, "w") as zf:
        mime = root / "mimetype"
        if mime.exists():
            zf.write(mime, "mimetype", compress_type=zipfile.ZIP_STORED)
        for p in sorted(root.rglob("*")):
            if not p.is_file() or p == mime:
                continue
            zf.write(p, p.relative_to(root).as_posix(), compress_type=zipfile.ZIP_DEFLATED)
    print(f"Created {OUT_EPUB}: {OUT_EPUB.stat().st_size:,} bytes")


def main() -> None:
    get_release_epub()
    title_map = load_title_map()
    root = unpack_epub()
    html_files, records = collect_nodes(root, title_map)
    cache = model_translate(records, title_map)
    apply_and_write(html_files, records, cache, root)
    repack_epub(root)
    print("Translation stage complete")


if __name__ == "__main__":
    main()

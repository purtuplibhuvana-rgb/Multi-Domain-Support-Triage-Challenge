"""Live support site scraper with daily cache."""

from __future__ import annotations

import os
import time
from typing import Dict, List
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup
from tqdm import tqdm

from utils import (
    MAX_ARTICLES_PER_SITE,
    SCRAPE_DELAY_SECONDS,
    SCRAPE_TIMEOUT_SECONDS,
    SCRAPE_URLS,
    SCRAPED_CORPUS_DIR,
    corpus_cache_is_fresh,
    ensure_directories,
    normalize_whitespace,
)


def _read_cached_corpus() -> Dict[str, List[str]]:
    corpus: Dict[str, List[str]] = {k: [] for k in SCRAPE_URLS}
    if not os.path.isdir(SCRAPED_CORPUS_DIR):
        return corpus
    for filename in sorted(os.listdir(SCRAPED_CORPUS_DIR)):
        if not filename.lower().endswith(".txt"):
            continue
        product = filename.split("_", 1)[0]
        if product not in corpus:
            continue
        with open(os.path.join(SCRAPED_CORPUS_DIR, filename), "r", encoding="utf-8") as fh:
            corpus[product].append(fh.read())
    return corpus


def _extract_links(base_url: str, html: str) -> List[str]:
    soup = BeautifulSoup(html, "html.parser")
    domain = urlparse(base_url).netloc
    links: List[str] = []
    seen = set()
    for anchor in soup.find_all("a", href=True):
        href = anchor.get("href", "").strip()
        if not href or href.startswith("#") or href.startswith("mailto:"):
            continue
        full_url = urljoin(base_url, href)
        parsed = urlparse(full_url)
        if parsed.netloc != domain:
            continue
        clean_url = parsed._replace(fragment="").geturl()
        if clean_url not in seen:
            seen.add(clean_url)
            links.append(clean_url)
    return links


def _extract_text(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()
    title = normalize_whitespace(soup.title.get_text()) if soup.title else ""
    body = normalize_whitespace(soup.get_text(" ", strip=True))
    return f"{title}\n\n{body}".strip()


def scrape_or_load_corpus() -> Dict[str, List[str]]:
    """Scrape support docs unless daily cache is available."""
    ensure_directories()
    if corpus_cache_is_fresh(SCRAPED_CORPUS_DIR):
        print("Using cached scraped corpus from today.")
        return _read_cached_corpus()

    session = requests.Session()
    session.headers.update({"User-Agent": "SupportTriageAgent/1.0"})
    corpus: Dict[str, List[str]] = {k: [] for k in SCRAPE_URLS}

    for product, base_url in SCRAPE_URLS.items():
        try:
            resp = session.get(base_url, timeout=SCRAPE_TIMEOUT_SECONDS)
            resp.raise_for_status()
        except requests.RequestException:
            continue

        links = _extract_links(base_url, resp.text)
        candidate_links = [base_url] + links[:MAX_ARTICLES_PER_SITE]
        progress = tqdm(candidate_links, desc=f"Scraping {product}", unit="page")

        article_count = 0
        for idx, link in enumerate(progress, start=1):
            progress.set_postfix_str(f"{idx}/{len(candidate_links)}")
            try:
                page = session.get(link, timeout=SCRAPE_TIMEOUT_SECONDS)
                if page.status_code != 200:
                    continue
                text = _extract_text(page.text)
                if len(text.split()) < 40:
                    continue
                article_count += 1
                filename = f"{product}_{article_count:03d}.txt"
                out_path = os.path.join(SCRAPED_CORPUS_DIR, filename)
                with open(out_path, "w", encoding="utf-8") as fh:
                    fh.write(text)
                corpus[product].append(text)
                if article_count >= MAX_ARTICLES_PER_SITE:
                    break
                time.sleep(SCRAPE_DELAY_SECONDS)
            except requests.RequestException:
                continue

    return corpus

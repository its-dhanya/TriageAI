"""
corpus_builder.py
Phase 1: Scrape all 3 support domains, chunk into passages, build TF-IDF index.

Run this FIRST before anything else:
    python code/corpus_builder.py

Output:
    data/hackerrank/*.json
    data/claude/*.json
    data/visa/*.json
    data/chunks_all.json       ← all chunks with metadata
    data/tfidf_index.pkl       ← prebuilt TF-IDF vectorizer + matrix
"""

import os
import re
import json
import time
import pickle
import hashlib
import logging
import requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin, urlparse
from sklearn.feature_extraction.text import TfidfVectorizer
from tqdm import tqdm

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("logs/corpus_builder.log"),
    ],
)
log = logging.getLogger(__name__)

# ── Config ────────────────────────────────────────────────────────────────────

CHUNK_SIZE    = 300   # tokens (approx words)
CHUNK_OVERLAP = 50    # overlap between chunks
MIN_CHUNK_LEN = 40    # discard chunks shorter than this (words)
REQUEST_DELAY = 1.2   # seconds between requests (be polite)
MAX_PAGES     = 200   # safety cap per domain

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (compatible; SupportTriageBot/1.0; "
        "+https://github.com/support-triage)"
    )
}

DOMAINS = {
    "hackerrank": {
        # HackerRank uses a custom KB platform (NOT /hc/ Zendesk)
        # Articles live at support.hackerrank.com/articles/<id>-<slug>
        # The homepage lists featured articles; BFS will discover the rest.
        "seed_urls": [
            "https://support.hackerrank.com/",
        ],
        "allow_pattern": r"support\.hackerrank\.com(/articles/|/?$)",
        "data_dir": "data/hackerrank",
        "max_pages": 300,
        "content_selectors": [
            ".kb-article-main",
            ".kb-content",
            ".kb-article-page-content",
            "article",
            "main",
        ],
    },
    "claude": {
        "seed_urls": [
            "https://support.claude.com/en",
        ],
        "allow_pattern": r"support\.claude\.(ai|com)",
        "data_dir": "data/claude",
        "max_pages": 200,
        "content_selectors": [
            "article",
            ".article-body",
            ".article-content",
            "main",
        ],
    },
    "visa": {
        # visa.co.in/support.html is the ONLY authorised entry point.
        # It links to /support/consumer/lost-stolen-card.html and
        # /support/consumer/travel-support.html — we seed those too.
        "seed_urls": [
            "https://www.visa.co.in/support.html",
            "https://www.visa.co.in/support/consumer/lost-stolen-card.html",
            "https://www.visa.co.in/support/consumer/travel-support.html",
        ],
        "allow_pattern": r"visa\.co\.in/(support|contact-us)",
        "data_dir": "data/visa",
        "max_pages": 50,
        "content_selectors": [
            "main",
            ".content",
            "#content",
            "body",
        ],
    },
}


# ── Scraper ───────────────────────────────────────────────────────────────────

class DomainScraper:
    def __init__(self, domain_name: str, config: dict):
        self.name    = domain_name
        self.config  = config
        self.visited = set()
        self.queue   = list(config["seed_urls"])
        self.articles = []
        os.makedirs(config["data_dir"], exist_ok=True)

    def _allowed(self, url: str) -> bool:
        return bool(re.search(self.config["allow_pattern"], url))

    def _fetch(self, url: str) -> BeautifulSoup | None:
        try:
            resp = requests.get(url, headers=HEADERS, timeout=15)
            if resp.status_code != 200:
                log.warning(f"  {resp.status_code} → {url}")
                return None
            return BeautifulSoup(resp.text, "html.parser")
        except Exception as e:
            log.warning(f"  fetch error {url}: {e}")
            return None

    def _extract_links(self, soup: BeautifulSoup, base_url: str) -> list[str]:
        links = []
        for tag in soup.find_all("a", href=True):
            href = urljoin(base_url, tag["href"])
            # strip fragments and query strings for dedup
            clean = href.split("#")[0].split("?")[0].rstrip("/")
            if self._allowed(clean) and clean not in self.visited:
                links.append(clean)
        return links

    def _extract_text(self, soup: BeautifulSoup, url: str) -> dict | None:
        """Pull title + body text from a support article page."""

        # Try to find the article title
        title = ""
        for sel in ["h1", ".kb-article-title", ".article-title", ".page-title", "title"]:
            el = soup.select_one(sel)
            if el:
                title = el.get_text(" ", strip=True)
                break

        # Use per-domain content selectors if configured
        content_selectors = self.config.get("content_selectors", [
            "article",
            ".article-body",
            ".article-content",
            "[class*='article']",
            "main",
            ".content-body",
            "#content",
        ])

        content = ""
        for sel in content_selectors:
            el = soup.select_one(sel)
            if el:
                # Remove nav, footer, scripts, style, breadcrumbs
                for tag in el.find_all(["script", "style", "nav",
                                        "footer", ".breadcrumbs",
                                        ".related-articles", ".feedback",
                                        ".kb-header", ".kb-footer"]):
                    tag.decompose()
                content = el.get_text(" ", strip=True)
                if len(content.split()) > 30:
                    break

        # Fallback: body text
        if len(content.split()) < 30:
            for tag in soup.find_all(["script", "style", "nav", "footer"]):
                tag.decompose()
            content = soup.get_text(" ", strip=True)

        # Clean up whitespace
        content = re.sub(r"\s+", " ", content).strip()
        if len(content.split()) < 30:
            return None

        return {
            "domain":  self.name,
            "url":     url,
            "title":   title[:200],
            "content": content,
        }

    def scrape(self) -> list[dict]:
        log.info(f"[{self.name}] Starting scrape. Seeds: {self.queue}")
        page_count = 0
        max_pages = self.config.get("max_pages", MAX_PAGES)  # per-domain override

        while self.queue and page_count < max_pages:
            url = self.queue.pop(0)
            if url in self.visited:
                continue
            self.visited.add(url)
            page_count += 1

            log.info(f"  [{self.name}] {page_count}/{MAX_PAGES} {url}")
            soup = self._fetch(url)
            if not soup:
                time.sleep(REQUEST_DELAY)
                continue

            # Discover more links
            new_links = self._extract_links(soup, url)
            for link in new_links:
                if link not in self.visited:
                    self.queue.append(link)

            # Extract article
            article = self._extract_text(soup, url)
            if article:
                self.articles.append(article)

                # Save individual article
                slug = hashlib.md5(url.encode()).hexdigest()[:12]
                fpath = os.path.join(self.config["data_dir"], f"{slug}.json")
                with open(fpath, "w", encoding="utf-8") as f:
                    json.dump(article, f, ensure_ascii=False, indent=2)

            time.sleep(REQUEST_DELAY)

        log.info(f"[{self.name}] Done. Articles: {len(self.articles)}, Pages visited: {page_count}")
        return self.articles


# ── Chunker ───────────────────────────────────────────────────────────────────

def chunk_article(article: dict) -> list[dict]:
    """
    Split article content into overlapping word-level chunks.
    Each chunk carries domain/url/title metadata.
    """
    words  = article["content"].split()
    chunks = []
    start  = 0

    while start < len(words):
        end  = min(start + CHUNK_SIZE, len(words))
        text = " ".join(words[start:end])

        if len(words[start:end]) >= MIN_CHUNK_LEN:
            chunks.append({
                "domain":     article["domain"],
                "url":        article["url"],
                "title":      article["title"],
                "text":       text,
                "chunk_idx":  len(chunks),
                "word_start": start,
                "word_end":   end,
            })

        if end == len(words):
            break
        start += CHUNK_SIZE - CHUNK_OVERLAP  # slide with overlap

    return chunks


def chunk_all(articles: list[dict]) -> list[dict]:
    all_chunks = []
    for art in articles:
        all_chunks.extend(chunk_article(art))
    log.info(f"Total chunks: {len(all_chunks)}")
    return all_chunks


# ── TF-IDF index builder ───────────────────────────────────────────────────────

def build_tfidf_index(chunks: list[dict]) -> TfidfVectorizer:
    """
    Fit a TF-IDF vectorizer over all chunks.
    Returns the fitted vectorizer (matrix stored separately for RAM efficiency).
    """
    log.info("Building TF-IDF index...")
    texts = [c["text"] for c in chunks]

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),     # unigrams + bigrams
        max_features=60_000,    # vocabulary cap
        sublinear_tf=True,      # log(1 + tf) — helps with long docs
        strip_accents="unicode",
        analyzer="word",
        min_df=2,               # ignore terms appearing in < 2 chunks
        max_df=0.95,            # ignore near-universal terms
    )

    matrix = vectorizer.fit_transform(texts)
    log.info(f"TF-IDF shape: {matrix.shape}  nnz: {matrix.nnz}")
    return vectorizer, matrix


# ── Main ──────────────────────────────────────────────────────────────────────

def _rebuild_index(all_articles: list[dict]) -> None:
    """Chunk + build TF-IDF + save. Shared by full and partial builds."""
    chunks = chunk_all(all_articles)
    with open("data/chunks_all.json", "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)
    log.info(f"Saved {len(chunks)} chunks → data/chunks_all.json")

    vectorizer, matrix = build_tfidf_index(chunks)
    with open("data/tfidf_index.pkl", "wb") as f:
        pickle.dump({"vectorizer": vectorizer, "matrix": matrix}, f)
    log.info("Saved TF-IDF index → data/tfidf_index.pkl")

    # Delete stale embedding cache so retriever recomputes
    embed_cache = "data/chunk_embeddings.npy"
    if os.path.exists(embed_cache):
        os.remove(embed_cache)
        log.info("Deleted stale embedding cache — retriever will recompute.")

    from collections import Counter
    domain_counts = Counter(c["domain"] for c in chunks)
    print("\n" + "="*50)
    print("CORPUS BUILD COMPLETE")
    print("="*50)
    print(f"Total articles : {len(all_articles)}")
    print(f"Total chunks   : {len(chunks)}")
    for d, cnt in domain_counts.items():
        print(f"  {d:15s} : {cnt} chunks")
    print(f"\nTF-IDF vocab   : {len(vectorizer.vocabulary_)} terms")
    print("="*50)


def main(hackerrank_only: bool = False):
    os.makedirs("logs", exist_ok=True)

    if hackerrank_only:
        # ── Partial rebuild: only re-scrape HackerRank, keep others ──────
        log.info("=== HACKERRANK-ONLY REBUILD MODE ===")

        # Load previously scraped articles for claude + visa
        existing_articles = []
        if os.path.exists("data/articles_all.json"):
            with open("data/articles_all.json", "r", encoding="utf-8") as f:
                prev = json.load(f)
            existing_articles = [a for a in prev if a["domain"] != "hackerrank"]
            log.info(f"Kept {len(existing_articles)} non-HackerRank articles from previous run.")

        scraper = DomainScraper("hackerrank", DOMAINS["hackerrank"])
        hr_articles = scraper.scrape()
        log.info(f"[hackerrank] {len(hr_articles)} articles scraped.")

        all_articles = existing_articles + hr_articles
    else:
        # ── Full rebuild: all domains ─────────────────────────────────────
        all_articles = []
        for name, config in DOMAINS.items():
            scraper  = DomainScraper(name, config)
            articles = scraper.scrape()
            all_articles.extend(articles)
            log.info(f"[{name}] {len(articles)} articles scraped.")

    if not all_articles:
        log.error("No articles scraped — check your network / URLs.")
        return

    # Save combined articles
    with open("data/articles_all.json", "w", encoding="utf-8") as f:
        json.dump(all_articles, f, ensure_ascii=False, indent=2)
    log.info(f"Saved {len(all_articles)} articles → data/articles_all.json")

    _rebuild_index(all_articles)
    print("\nNext: run python code/retriver.py")


if __name__ == "__main__":
    import sys
    hackerrank_only = "--hackerrank-only" in sys.argv
    main(hackerrank_only=hackerrank_only)

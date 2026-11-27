"""Recent drug / adverse-event news for the homepage popup.

Pulls two official FDA RSS feeds (MedWatch safety alerts and press releases),
keeps only drug-related items, tags each one (safety / approval / news) and
caches the result in memory so the homepage never waits on FDA more than once
per TTL. Failures never raise: the endpoint just returns what it has.
"""
import asyncio
import html
import logging
import re
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from xml.etree import ElementTree as ET

import httpx

logger = logging.getLogger(__name__)

FEEDS = [
    {
        "source": "FDA MedWatch",
        "url": "https://www.fda.gov/about-fda/contact-fda/stay-informed/rss-feeds/medwatch/rss.xml",
        "kind": "safety",
    },
    {
        "source": "FDA Press",
        "url": "https://www.fda.gov/about-fda/contact-fda/stay-informed/rss-feeds/press-releases/rss.xml",
        "kind": "press",
    },
]

CACHE_TTL = 30 * 60          # seconds before a successful fetch is refreshed
RETRY_AFTER = 5 * 60         # after a total failure, retry sooner
FETCH_TIMEOUT = 8.0
MAX_ITEMS = 30               # cached items (endpoint slices to ?limit=)
SUMMARY_CHARS = 220
HEADERS = {
    "User-Agent": "MedDRA-Coding-Assistant/1.0 (drug news widget)",
    "Accept": "application/rss+xml, application/xml;q=0.9, */*;q=0.8",
}

# Keyword filters. Tune these here, not in the route.
DRUG_RE = re.compile(
    r"\b(drug|drugs|medication|medicines?|tablets?|capsules?|injections?|vaccines?|biologics?|"
    r"opioids?|antibiotics?|generics?|therap\w*|approv\w*|label\w*|adverse|side effects?|"
    r"safety|warnings?|recalls?|clinical|dosing|doses?|prescription|pharmac\w*|boxed|"
    r"indications?|withdr\w*)\b",
    re.I,
)
STRONG_DRUG_RE = re.compile(
    r"\b(drugs?|medications?|medicines?|tablets?|capsules?|injections?|vaccines?|biologics?|"
    r"opioids?|antibiotics?|generics?|prescription)\b",
    re.I,
)
NONDRUG_RE = re.compile(
    r"\b(devices?|tobacco|cigarettes?|vapes?|e-cigarettes?|food|dietary|cosmetics?|"
    r"infant formula|animal|veterinary|pets?)\b",
    re.I,
)
SAFETY_RE = re.compile(
    r"\b(safety|adverse|warnings?|risks?|recalls?|label\w*|deaths?|serious|contamin\w*|"
    r"boxed|withdr\w*|hepat\w*|signal|side effects?)\b",
    re.I,
)
APPROVAL_RE = re.compile(r"\b(approv\w*|authoriz\w*|clears?)\b", re.I)

_cache: dict = {"items": [], "fetched_at": 0.0, "errors": []}
_lock = asyncio.Lock()


def _strip_html(s: str) -> str:
    s = re.sub(r"<[^>]+>", " ", s or "")
    s = html.unescape(s)
    return re.sub(r"\s+", " ", s).strip()


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _child_text(el, name: str) -> str:
    for child in el:
        if _local(child.tag) == name:
            return (child.text or "").strip()
    return ""


def _parse_date(s: str):
    if not s:
        return None
    try:
        dt = parsedate_to_datetime(s)
    except (TypeError, ValueError):
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def _is_drug_related(title: str, text: str) -> bool:
    if not DRUG_RE.search(text):
        return False
    # Drop device / food / tobacco items unless the title itself is about a drug.
    if NONDRUG_RE.search(title) and not STRONG_DRUG_RE.search(title):
        return False
    return True


def _classify(title: str, kind: str) -> str:
    if kind == "safety" or SAFETY_RE.search(title):
        return "safety"
    if APPROVAL_RE.search(title):
        return "approval"
    return "news"


def _parse_feed(xml_bytes: bytes, feed: dict) -> list[dict]:
    root = ET.fromstring(xml_bytes)
    out = []
    for el in root.iter():
        if _local(el.tag) != "item":
            continue
        title = _strip_html(_child_text(el, "title"))
        link = _child_text(el, "link")
        desc = _strip_html(_child_text(el, "description"))
        if not title or not link.startswith("https://"):
            continue
        if not _is_drug_related(title, f"{title} {desc}"):
            continue
        dt = _parse_date(_child_text(el, "pubDate"))
        summary = desc[:SUMMARY_CHARS] + ("…" if len(desc) > SUMMARY_CHARS else "")
        out.append({
            "title": title,
            "link": link,
            "source": feed["source"],
            "tag": _classify(title, feed["kind"]),
            "published": dt.isoformat() if dt else None,
            "summary": summary,
            "_ts": dt.timestamp() if dt else 0.0,
        })
    return out


async def _fetch_feed(client: httpx.AsyncClient, feed: dict) -> list[dict]:
    resp = await client.get(feed["url"], headers=HEADERS, timeout=FETCH_TIMEOUT, follow_redirects=True)
    resp.raise_for_status()
    return _parse_feed(resp.content, feed)


async def _refresh() -> None:
    async with httpx.AsyncClient() as client:
        results = await asyncio.gather(
            *(_fetch_feed(client, f) for f in FEEDS), return_exceptions=True
        )

    items, errors = [], []
    for feed, res in zip(FEEDS, results):
        if isinstance(res, BaseException):
            errors.append(f"{feed['source']}: {type(res).__name__}")
            logger.warning("News feed %s failed: %s", feed["source"], res)
        else:
            items.extend(res)

    now = time.time()
    if items:
        seen, unique = set(), []
        for it in sorted(items, key=lambda x: x["_ts"], reverse=True):
            if it["link"] in seen:
                continue
            seen.add(it["link"])
            unique.append(it)
        _cache.update(items=unique[:MAX_ITEMS], fetched_at=now, errors=errors)
    else:
        # Keep whatever we had (possibly empty) and retry sooner.
        _cache.update(fetched_at=now - CACHE_TTL + RETRY_AFTER, errors=errors)


async def get_drug_news(limit: int = 10) -> dict:
    if time.time() - _cache["fetched_at"] > CACHE_TTL:
        async with _lock:
            # Re-check inside the lock: another request may have just refreshed.
            if time.time() - _cache["fetched_at"] > CACHE_TTL:
                try:
                    await _refresh()
                except Exception as e:  # never let the widget break the page
                    logger.error("News refresh crashed: %s", e)
                    _cache["fetched_at"] = time.time() - CACHE_TTL + RETRY_AFTER
                    _cache["errors"] = [f"refresh: {type(e).__name__}"]

    items = [{k: v for k, v in it.items() if not k.startswith("_")} for it in _cache["items"][:limit]]
    fetched = _cache["fetched_at"]
    return {
        "items": items,
        "count": len(items),
        "fetched_at": datetime.fromtimestamp(fetched, timezone.utc).isoformat() if fetched else None,
        "errors": list(_cache["errors"]),
    }

"""Hacker News data acquisition with caching and offline fallback."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import pandas as pd
import requests

from src.utils import set_seed


API_BASE = "https://hacker-news.firebaseio.com/v0"


def _fetch_item(item_id: int) -> Optional[Dict[str, Any]]:
    url = f"{API_BASE}/item/{item_id}.json"
    try:
        resp = requests.get(url, timeout=6)
        if resp.status_code != 200:
            return None
        return resp.json()
    except Exception:
        return None


def _fallback_posts(limit: int) -> List[Dict[str, Any]]:
    """Deterministic lightweight dataset to keep the pipeline runnable offline."""

    titles = [
        "Python conquers data science again",
        "Understanding probabilistic topic models",
        "Distributed systems lessons from real world",
        "Why stream processing matters",
        "New GPU released for machine learning",
        "Tips for building recommender systems",
        "Scaling analytics on cheap hardware",
        "A gentle guide to Bayesian inference",
    ]
    posts: List[Dict[str, Any]] = []
    for idx in range(min(limit, len(titles))):
        posts.append(
            {
                "id": idx + 1,
                "title": titles[idx],
                "text": titles[idx],
                "by": f"user_{idx % 5}",
                "score": 10 - idx,
            }
        )
    return posts


class HackerNewsFetcher:
    """Fetch and cache Hacker News stories."""

    def __init__(self, limit: int, cache_path: Path, story_kinds: Optional[Sequence[str]] = None) -> None:
        self.limit = limit
        self.cache_path = cache_path
        self.story_kinds = (
            list(story_kinds)
            if story_kinds
            else ["topstories", "newstories", "beststories", "askstories", "showstories", "jobstories"]
        )

    def _load_cache(self) -> Optional[List[Dict[str, Any]]]:
        if self.cache_path.exists():
            with self.cache_path.open("r", encoding="utf-8") as f:
                return json.load(f)
        return None

    def _save_cache(self, posts: List[Dict[str, Any]]) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        with self.cache_path.open("w", encoding="utf-8") as f:
            json.dump(posts, f, indent=2)

    def _fetch_story_ids(self) -> List[int]:
        ids: List[int] = []
        for kind in self.story_kinds:
            try:
                resp = requests.get(f"{API_BASE}/{kind}.json", timeout=8)
                resp.raise_for_status()
                ids.extend(resp.json())
            except Exception:
                continue
        # deduplicate while preserving order
        seen = set()
        uniq = []
        for sid in ids:
            if sid not in seen:
                uniq.append(sid)
                seen.add(sid)
            if len(uniq) >= self.limit:
                break
        return uniq[: self.limit]

    def fetch(self, seed: int = 42, force_refresh: bool = False) -> pd.DataFrame:
        """Fetch posts, caching results and falling back gracefully."""

        set_seed(seed)
        cached = self._load_cache()
        if cached and len(cached) >= self.limit and not force_refresh:
            return pd.DataFrame(cached[: self.limit])

        try:
            story_ids = self._fetch_story_ids()
            posts: List[Dict[str, Any]] = []
            with ThreadPoolExecutor(max_workers=24) as exe:
                futures = {exe.submit(_fetch_item, sid): sid for sid in story_ids}
                for fut in as_completed(futures):
                    post = fut.result()
                    if not post or post.get("type") != "story":
                        continue
                    posts.append(
                        {
                            "id": post.get("id"),
                            "title": post.get("title", ""),
                            "text": post.get("text", post.get("title", "")) or "",
                            "by": post.get("by", "anonymous"),
                            "score": post.get("score", 0),
                            "time": post.get("time"),
                            "descendants": post.get("descendants", 0),
                            "url": post.get("url", ""),
                        }
                    )
        except Exception:
            posts = _fallback_posts(self.limit)

        if not posts:
            posts = _fallback_posts(self.limit)
        self._save_cache(posts)
        return pd.DataFrame(posts[: self.limit])

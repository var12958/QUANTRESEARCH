"""
Disk-based caching with TTL support.
Uses diskcache for persistent, process-safe caching.
"""

import functools
import hashlib
import json
from typing import Any, Callable, Optional
from loguru import logger

try:
    import diskcache
    _DISKCACHE_AVAILABLE = True
except ImportError:
    _DISKCACHE_AVAILABLE = False
    logger.warning("diskcache not installed. Caching will be disabled.")

import config


class CacheManager:
    """Wraps diskcache for the application. Falls back to no-op if unavailable."""

    def __init__(self, cache_dir: str = config.CACHE_DIR):
        if _DISKCACHE_AVAILABLE:
            self._cache = diskcache.Cache(cache_dir)
            logger.debug(f"Cache initialized at: {cache_dir}")
        else:
            self._cache = None

    def get(self, key: str) -> Optional[Any]:
        if self._cache is None:
            return None
        try:
            return self._cache.get(key)
        except Exception as e:
            logger.warning(f"Cache read error for key={key}: {e}")
            return None

    def set(self, key: str, value: Any, ttl: int = 3600) -> None:
        if self._cache is None:
            return
        try:
            self._cache.set(key, value, expire=ttl)
        except Exception as e:
            logger.warning(f"Cache write error for key={key}: {e}")

    def delete(self, key: str) -> None:
        if self._cache is None:
            return
        try:
            self._cache.delete(key)
        except Exception as e:
            logger.warning(f"Cache delete error for key={key}: {e}")

    def clear(self) -> None:
        if self._cache is not None:
            try:
                self._cache.clear()
                logger.info("Cache cleared.")
            except Exception as e:
                logger.warning(f"Cache clear error: {e}")

    def make_key(self, *args, **kwargs) -> str:
        """Generate a deterministic cache key from arguments."""
        raw = json.dumps({"args": args, "kwargs": kwargs}, sort_keys=True, default=str)
        return hashlib.sha256(raw.encode()).hexdigest()


# Singleton instance
_cache_manager: Optional[CacheManager] = None


def get_cache() -> CacheManager:
    """Return the singleton CacheManager instance."""
    global _cache_manager
    if _cache_manager is None:
        _cache_manager = CacheManager()
    return _cache_manager


def cached(ttl: int = 3600, key_prefix: str = ""):
    """
    Decorator to cache function results.

    Usage:
        @cached(ttl=config.CACHE_TTL_FINANCIAL, key_prefix="financials")
        def get_financials(ticker: str) -> dict:
            ...
    """
    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            cache = get_cache()
            cache_key = key_prefix + ":" + cache.make_key(*args, **kwargs)
            cached_value = cache.get(cache_key)
            if cached_value is not None:
                logger.debug(f"Cache HIT: {func.__name__} key={cache_key[:16]}...")
                return cached_value
            logger.debug(f"Cache MISS: {func.__name__} key={cache_key[:16]}...")
            result = func(*args, **kwargs)
            if result is not None:
                cache.set(cache_key, result, ttl=ttl)
            return result
        return wrapper
    return decorator

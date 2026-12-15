"""HCMPL v2: Hierarchical Content-Addressed & Prefix-Aware Scientific Cache."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import hashlib
import json
import threading
from typing import Any, Dict, Optional, Tuple


@dataclass
class CacheLookupResult:
    hit: bool
    tier: str  # "L1_EXACT", "L2_PREFIX", "MISS"
    value: Any = None
    prefix_match_ratio: float = 0.0


class HCMPLCache:
    """Two-tier thread-safe scientific cache with real bounded LRU reclamation.

    - L1: Exact content-addressed cache keyed by SHA-256 of canonical (tool, inputs).
    - L2: Prefix / canonical signature cache for shared LLM system/target prefixes and
      reusable domain artifacts (e.g., PDB target encodings, Teeth3DS arch meshes).
    """

    def __init__(self, l1_capacity: int = 2048, l2_capacity: int = 1024):
        self.l1_capacity = max(8, int(l1_capacity))
        self.l2_capacity = max(8, int(l2_capacity))
        self._l1: "OrderedDict[str, Any]" = OrderedDict()
        self._l2: "OrderedDict[str, Tuple[str, Any]]" = OrderedDict()
        self._lock = threading.RLock()

        # Telemetry counters
        self.l1_hits: int = 0
        self.l2_hits: int = 0
        self.misses: int = 0
        self.saved_latency_s: float = 0.0
        self.saved_cost_usd: float = 0.0
        self.saved_tokens: int = 0

    @staticmethod
    def content_key(tool: str, inputs: Dict[str, Any]) -> str:
        payload = json.dumps({"tool": tool, "inputs": inputs}, sort_keys=True, default=str)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def lookup(self, tool: str, inputs: Dict[str, Any], prompt_prefix: str = "") -> CacheLookupResult:
        ckey = self.content_key(tool, inputs)
        with self._lock:
            if ckey in self._l1:
                self._l1.move_to_end(ckey)
                self.l1_hits += 1
                return CacheLookupResult(hit=True, tier="L1_EXACT", value=self._l1[ckey], prefix_match_ratio=1.0)

            if prompt_prefix:
                best_ratio = 0.0
                best_key: Optional[str] = None
                for k, (stored_prefix, _) in self._l2.items():
                    if k.startswith(f"{tool}::"):
                        ratio = self._prefix_overlap_ratio(prompt_prefix, stored_prefix)
                        if ratio > best_ratio:
                            best_ratio = ratio
                            best_key = k
                if best_key is not None and best_ratio >= 0.65:
                    self._l2.move_to_end(best_key)
                    self.l2_hits += 1
                    _, val = self._l2[best_key]
                    return CacheLookupResult(hit=True, tier="L2_PREFIX", value=val, prefix_match_ratio=best_ratio)

            self.misses += 1
            return CacheLookupResult(hit=False, tier="MISS", value=None, prefix_match_ratio=0.0)

    def probe_affinity(self, tool: str, inputs: Dict[str, Any], prompt_prefix: str = "") -> float:
        """Non-mutating cache affinity score in [0.0, 1.0] used by ATSLP scheduler."""
        ckey = self.content_key(tool, inputs)
        with self._lock:
            if ckey in self._l1:
                return 1.0
            if prompt_prefix:
                best = 0.0
                for k, (stored_prefix, _) in self._l2.items():
                    if k.startswith(f"{tool}::"):
                        r = self._prefix_overlap_ratio(prompt_prefix, stored_prefix)
                        if r > best:
                            best = r
                return best
            return 0.0

    def put(self, tool: str, inputs: Dict[str, Any], value: Any, prompt_prefix: str = "") -> None:
        ckey = self.content_key(tool, inputs)
        with self._lock:
            self._l1[ckey] = value
            self._l1.move_to_end(ckey)
            while len(self._l1) > self.l1_capacity:
                self._l1.popitem(last=False)

            if prompt_prefix:
                p_hash = hashlib.sha1(prompt_prefix.encode("utf-8")).hexdigest()[:12]
                l2_key = f"{tool}::{p_hash}"
                self._l2[l2_key] = (prompt_prefix, value)
                self._l2.move_to_end(l2_key)
                while len(self._l2) > self.l2_capacity:
                    self._l2.popitem(last=False)

    def record_savings(self, latency_s: float, cost_usd: float, tokens: int) -> None:
        with self._lock:
            self.saved_latency_s += latency_s
            self.saved_cost_usd += cost_usd
            self.saved_tokens += tokens

    @property
    def hit_rate(self) -> float:
        total = self.l1_hits + self.l2_hits + self.misses
        return (self.l1_hits + self.l2_hits) / total if total > 0 else 0.0

    @staticmethod
    def _prefix_overlap_ratio(a: str, b: str) -> float:
        if not a or not b:
            return 0.0
        n = min(len(a), len(b))
        common = 0
        for i in range(n):
            if a[i] == b[i]:
                common += 1
            else:
                break
        return common / max(len(a), len(b))

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "l1_hits": self.l1_hits,
                "l2_hits": self.l2_hits,
                "misses": self.misses,
                "hit_rate": round(self.hit_rate, 4),
                "saved_latency_s": round(self.saved_latency_s, 4),
                "saved_cost_usd": round(self.saved_cost_usd, 4),
                "saved_tokens": self.saved_tokens,
            }

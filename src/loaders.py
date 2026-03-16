"""
Document Loaders — PDF, CSV, web URL, plain text ingestion.
Author: Vamshi Krishna Janagama | github.com/vamshijanagama
"""
from __future__ import annotations
import csv
import logging
import os
import re
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional

from langchain.schema import Document

log = logging.getLogger(__name__)


class TextLoader:
    """Load plain .txt files from a directory or single file."""

    def load(self, path: str) -> List[Document]:
        p = Path(path)
        files = list(p.rglob("*.txt")) if p.is_dir() else [p]
        docs = []
        for f in files:
            text = f.read_text(encoding="utf-8", errors="ignore")
            docs.append(Document(
                page_content=text,
                metadata={"source": str(f), "filename": f.name}
            ))
        log.info("TextLoader loaded %d files from %s", len(docs), path)
        return docs


class CSVLoader:
    """Load CSV rows as individual documents."""

    def __init__(self, text_col: str, metadata_cols: Optional[List[str]] = None):
        self.text_col      = text_col
        self.metadata_cols = metadata_cols or []

    def load(self, path: str) -> List[Document]:
        docs = []
        with open(path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for i, row in enumerate(reader):
                if self.text_col not in row:
                    raise KeyError(f"Column '{self.text_col}' not found in CSV")
                meta = {c: row[c] for c in self.metadata_cols if c in row}
                meta["source"] = path
                meta["row"]    = i
                docs.append(Document(page_content=row[self.text_col], metadata=meta))
        log.info("CSVLoader loaded %d rows from %s", len(docs), path)
        return docs


class WebLoader:
    """Fetch and parse raw text from a URL (no external deps)."""

    _TAG_RE = re.compile(r"<[^>]+>")
    _WSP_RE = re.compile(r"\s{2,}")

    def load(self, url: str) -> List[Document]:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=10) as resp:
            html = resp.read().decode("utf-8", errors="ignore")
        text = self._TAG_RE.sub(" ", html)
        text = self._WSP_RE.sub(" ", text).strip()
        log.info("WebLoader fetched %d chars from %s", len(text), url)
        return [Document(page_content=text, metadata={"source": url})]


class DirectoryLoader:
    """Load all supported files from a directory tree."""

    LOADERS = {
        ".txt":  lambda: TextLoader(),
        ".csv":  lambda: CSVLoader(text_col="text"),
        ".md":   lambda: TextLoader(),
    }

    def load(self, directory: str, glob: str = "**/*") -> List[Document]:
        docs: List[Document] = []
        base = Path(directory)
        for path in base.rglob("*"):
            if path.suffix in self.LOADERS:
                loader = self.LOADERS[path.suffix]()
                try:
                    docs.extend(loader.load(str(path)))
                except Exception as e:
                    log.warning("Failed to load %s: %s", path, e)
        log.info("DirectoryLoader: %d documents from %s", len(docs), directory)
        return docs

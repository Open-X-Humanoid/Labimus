#!/usr/bin/env python3
"""Fail closed when private identifiers, secrets, or excluded projects remain."""
from pathlib import Path
import re, sys
ROOT=Path(__file__).resolve().parents[1]
RULES=[
 ("private path",re.compile("/home/[a-z0-9._-]+/|/"+"nfsroot1(?:/|\\b)|/mnt/(?:"+"eai-chemlab|"+"labimus)(?:/|\\b)|/"+"jushen/",re.I)),
 ("private identity",re.compile(r"\b[a-z0-9._%+-]+@(?:[a-z0-9-]+\.)*internal\b",re.I)),
 ("private network address",re.compile(r"\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|192\.168\.\d{1,3}\.\d{1,3}|223\.109\.\d{1,3}\.\d{1,3}|106\.13\.\d{1,3}\.\d{1,3})\b")),
 ("company GitLab",re.compile(r"(?:gitlab\.[\w.-]*eai|gitlab\.eai|gitlab\.corp)",re.I)),
 ("excluded project",re.compile(r"rss\s*2027|rss"+"2027|202[_ -]shaker|203[_ -]dry[_ -]bath|dex"+"vla|contact"+"-aug",re.I)),
 ("credential-like value",re.compile(r"(?i)(?:api[_-]?key|access[_-]?token|secret[_-]?key)\s*[:=]\s*['\"]?(?!example|dummy|placeholder|\$\{)[A-Za-z0-9_./+=-]{16,}")),
]
fail=[]; count=0
for p in ROOT.rglob('*'):
 if not p.is_file() or '.git' in p.parts or '__pycache__' in p.parts or p.suffix == '.pyc': continue
 count+=1
 try: data=p.read_bytes()
 except OSError: continue
 text=data.decode('utf-8','ignore')
 for label,rx in RULES:
  m=rx.search(text)
  if m: fail.append(f"{p.relative_to(ROOT)}: {label}: {m.group(0)[:90]}")
 if p.name.endswith('.local.toml'): fail.append(f"{p.relative_to(ROOT)}: private local configuration")
print(f"Scanned {count} controlled files; violations: {len(fail)}")
for item in fail: print(item)
sys.exit(bool(fail))

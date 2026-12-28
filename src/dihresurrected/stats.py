"""`dihresurrected-stats`: daily LLM usage, cache hit rate and cost from state.db.

Reads the usage table the bot fills on every call. Doesn't need the bot running or .env:
the database is found through DATA_DIR (default ./data), or pass a path.
"""

from __future__ import annotations

import argparse
import os
import sqlite3
from pathlib import Path

QUERY = """
SELECT date(ts) AS day, model, COUNT(*), COALESCE(SUM(prompt_tokens), 0),
       COALESCE(SUM(cached_tokens), 0), COALESCE(SUM(completion_tokens), 0),
       COALESCE(SUM(cost), 0)
FROM usage
WHERE date(ts) >= date('now', ?)
GROUP BY day, model
ORDER BY day, model
"""


def report(db: Path, days: int = 14) -> str:
    if not db.exists():
        return f"no database at {db}"
    with sqlite3.connect(db) as conn:
        rows = conn.execute(QUERY, (f"-{days - 1} days",)).fetchall()
    if not rows:
        return f"no LLM calls in the last {days} days"
    header = f"{'day (UTC)':<11} {'model':<34} {'calls':>5} {'prompt':>9} {'cache':>6} " + (
        f"{'output':>7} {'cost':>9}"
    )
    lines = [header, "-" * len(header)]
    total = [0, 0, 0, 0, 0.0]
    for day, model, calls, prompt, cached, completion, cost in rows:
        pct = f"{round(100 * cached / prompt)}%" if prompt else "-"
        lines.append(
            f"{day:<11} {model[:34]:<34} {calls:>5} {prompt:>9} {pct:>6} {completion:>7} "
            f"${cost:>8.4f}"
        )
        for i, v in enumerate((calls, prompt, cached, completion, cost)):
            total[i] += v
    calls, prompt, cached, completion, cost = total
    pct = f"{round(100 * cached / prompt)}%" if prompt else "-"
    lines.append("-" * len(header))
    lines.append(
        f"{'total':<11} {'':<34} {calls:>5} {prompt:>9} {pct:>6} {completion:>7} ${cost:>8.4f}"
    )
    return "\n".join(lines)


def main() -> None:
    default = Path(os.environ.get("DATA_DIR", "data")) / "state.db"
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("db", nargs="?", type=Path, default=default, help=f"default: {default}")
    parser.add_argument("--days", type=int, default=14, help="how far back (default 14)")
    args = parser.parse_args()
    print(report(args.db, args.days))

"""Command-line diagnostic and monitoring dashboard for live intrusion detection status."""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import sys

# Add repository root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from intrusion_system.events.database import EventDatabase


def show_status(db_path: str = "data/database/events.db", limit: int = 10) -> None:
    db_file = Path(db_path).resolve()
    if not db_file.exists():
        print(f"Error: Database not found at {db_file}")
        sys.exit(1)

    db = EventDatabase(db_file)
    count = db.count_events()
    recent = db.query_recent_events(limit=limit)

    print("================================================================================")
    print(" INTRUSION DETECTION SYSTEM — STATUS & EVENT AUDIT")
    print(f" Database: {db_file}")
    print(f" Total Recorded Events: {count}")
    print("================================================================================")
    print(f"{'EVENT ID':<26} {'TIMESTAMP (UTC)':<20} {'ZONE':<15} {'CONF':<6} {'STATUS':<10}")
    print("--------------------------------------------------------------------------------")

    for ev in recent:
        print(
            f"{ev['event_id']:<26} "
            f"{ev['timestamp_utc'][:19]:<20} "
            f"{ev['zone_name']:<15} "
            f"{ev['confidence']:<6.2f} "
            f"{ev['status']:<10}"
        )

    print("================================================================================")


def main() -> None:
    parser = argparse.ArgumentParser(description="Query intrusion detection system status and events.")
    parser.add_argument("--db", default="data/database/events.db", help="Path to events.db SQLite database")
    parser.add_argument("--limit", type=int, default=15, help="Number of recent events to display")
    args = parser.parse_args()
    show_status(args.db, args.limit)


if __name__ == "__main__":
    main()

"""Bounded, paper-only collector; never places orders."""
import time
import sqlite3
from pathlib import Path
import pandas as pd
from oracle15 import db_open, cycle


def main():
    deadline = time.monotonic() + 52 * 60
    db = db_open()
    try:
        while time.monotonic() < deadline:
            try:
                print(cycle(db), flush=True)
            except Exception as exc:
                db.rollback()
                print(f'Collection skipped: {type(exc).__name__}: {exc}', flush=True)
            time.sleep(15)
    finally:
        frame = pd.read_sql_query('SELECT * FROM observations ORDER BY recorded DESC', db)
        frame.to_csv('oracle15_cloud_journal.csv', index=False)
        db.close()

if __name__ == '__main__':
    main()

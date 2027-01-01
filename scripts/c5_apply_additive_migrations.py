from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.assistant.adapters.postgres_adapter import default_postgres_connection

with default_postgres_connection() as conn:
    with conn.cursor() as cur:
        cur.execute("SELECT tablename FROM pg_tables WHERE schemaname = 'public' ORDER BY tablename")
        print("BEFORE_TABLES:", [r["tablename"] for r in cur.fetchall()])
        for mig in [
            "database/migrations/001_extend_job_offers.sql",
            "database/migrations/002_recruitment_tracking.sql",
            "database/migrations/003_interviews.sql",
        ]:
            sql = (ROOT / mig).read_text(encoding="utf-8")
            cur.execute(sql)
            print("APPLIED:", mig)
    conn.commit()
    with conn.cursor() as cur:
        cur.execute("SELECT tablename FROM pg_tables WHERE schemaname = 'public' ORDER BY tablename")
        print("AFTER_TABLES:", [r["tablename"] for r in cur.fetchall()])

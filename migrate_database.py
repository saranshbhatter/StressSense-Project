"""
StressSense SQLite database migration
-------------------------------------
Run this from the StressSense project folder:
    python migrate_database.py

It creates a timestamped backup before changing the database.
It preserves the existing users table and migrates legacy assessments
into normalized assessments, predictions, recommendations, and feedback.
The original assessment table is retained as assessments_legacy.
"""

from datetime import datetime
from pathlib import Path
import json
import shutil
import sqlite3
import sys

DB_PATH = Path("data/stresssense_users.db")
BACKUP_DIR = Path("data/backups")


def load_json(value, default):
    if value in (None, ""):
        return default
    try:
        return json.loads(value)
    except (TypeError, json.JSONDecodeError):
        return default


def main():
    if not DB_PATH.exists():
        print(f"ERROR: Database not found: {DB_PATH}")
        print("Run this script from your StressSense project folder.")
        sys.exit(1)

    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_path = BACKUP_DIR / f"stresssense_users_before_migration_{stamp}.db"
    shutil.copy2(DB_PATH, backup_path)
    print(f"Backup created: {backup_path}")

    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys = ON")

    try:
        with con:
            tables = {
                row["name"]
                for row in con.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                )
            }

            if "users" not in tables:
                raise RuntimeError("The users table is missing. No migration was performed.")
            user_columns = {
                row["name"] for row in con.execute("PRAGMA table_info(users)")
            }
            required_user_columns = {
                "id", "email", "password_hash", "salt",
                "display_name", "user_type", "created_at"
            }
            if not required_user_columns.issubset(user_columns):
                raise RuntimeError(
                    "The users table does not match the expected StressSense structure. "
                    "No migration was performed."
                )

            # Do not overwrite an earlier migration or similarly named tables.
            target_tables = {"assessments", "predictions", "recommendations", "feedback"}
            if "assessments" in tables and "assessments_legacy" in tables:
                raise RuntimeError(
                    "Both assessments and assessments_legacy already exist. "
                    "The migration may have been run before; inspect the database before retrying."
                )

            legacy_rows = []
            if "assessments" in tables:
                legacy_columns = {
                    row["name"] for row in con.execute("PRAGMA table_info(assessments)")
                }
                expected = {
                    "id", "user_id", "created_at", "answers_json", "prediction",
                    "probabilities_json", "plan_json", "completed_json",
                    "feedback_rating", "feedback_text"
                }
                if not expected.issubset(legacy_columns):
                    raise RuntimeError(
                        "The existing assessments table has an unexpected structure. "
                        "No migration was performed."
                    )
                legacy_rows = con.execute(
                    "SELECT * FROM assessments ORDER BY id"
                ).fetchall()
                con.execute("ALTER TABLE assessments RENAME TO assessments_legacy")

            con.execute("""
                CREATE TABLE IF NOT EXISTS assessments (
                    assessment_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER NOT NULL,
                    assessment_date TEXT NOT NULL,
                    answers_json TEXT NOT NULL,
                    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
                )
            """)
            con.execute("""
                CREATE TABLE IF NOT EXISTS predictions (
                    prediction_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    assessment_id INTEGER NOT NULL UNIQUE,
                    stress_level TEXT NOT NULL
                        CHECK (stress_level IN ('Low', 'Moderate', 'High')),
                    probabilities_json TEXT,
                    explanation_json TEXT,
                    FOREIGN KEY (assessment_id)
                        REFERENCES assessments(assessment_id) ON DELETE CASCADE
                )
            """)
            con.execute("""
                CREATE TABLE IF NOT EXISTS recommendations (
                    recommendation_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    prediction_id INTEGER NOT NULL,
                    day_number INTEGER NOT NULL CHECK (day_number BETWEEN 1 AND 7),
                    recommendation_text TEXT NOT NULL,
                    is_completed INTEGER NOT NULL DEFAULT 0
                        CHECK (is_completed IN (0, 1)),
                    FOREIGN KEY (prediction_id)
                        REFERENCES predictions(prediction_id) ON DELETE CASCADE,
                    UNIQUE (prediction_id, day_number)
                )
            """)
            con.execute("""
                CREATE TABLE IF NOT EXISTS feedback (
                    feedback_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    assessment_id INTEGER NOT NULL UNIQUE,
                    rating INTEGER CHECK (rating BETWEEN 1 AND 5),
                    feedback_text TEXT,
                    submitted_at TEXT NOT NULL,
                    FOREIGN KEY (assessment_id)
                        REFERENCES assessments(assessment_id) ON DELETE CASCADE
                )
            """)
            con.execute(
                "CREATE INDEX IF NOT EXISTS idx_assessments_user_date "
                "ON assessments(user_id, assessment_date)"
            )

            migrated = 0
            for old in legacy_rows:
                # Preserve all old account IDs and connect each assessment to its owner.
                user_exists = con.execute(
                    "SELECT 1 FROM users WHERE id = ?", (old["user_id"],)
                ).fetchone()
                if not user_exists:
                    print(
                        f"WARNING: Skipping legacy assessment {old['id']}: "
                        f"user ID {old['user_id']} does not exist."
                    )
                    continue

                answers = load_json(old["answers_json"], {})
                cur = con.execute(
                    """INSERT INTO assessments
                       (assessment_id, user_id, assessment_date, answers_json)
                       VALUES (?, ?, ?, ?)""",
                    (
                        old["id"], old["user_id"], old["created_at"],
                        json.dumps(answers, ensure_ascii=False),
                    ),
                )
                assessment_id = cur.lastrowid

                level = str(old["prediction"]).title()
                if level == "Medium":
                    level = "Moderate"
                if level not in {"Low", "Moderate", "High"}:
                    # Preserve an unexpected label safely as Moderate rather than
                    # silently inserting an invalid category.
                    print(
                        f"WARNING: Assessment {old['id']} had unknown label "
                        f"{old['prediction']!r}; stored as Moderate. Please review it."
                    )
                    level = "Moderate"

                pred_cur = con.execute(
                    """INSERT INTO predictions
                       (assessment_id, stress_level, probabilities_json, explanation_json)
                       VALUES (?, ?, ?, ?)""",
                    (
                        assessment_id, level, old["probabilities_json"], None
                    ),
                )
                prediction_id = pred_cur.lastrowid

                plan = load_json(old["plan_json"], {})
                completed = set(load_json(old["completed_json"], []))
                day_items = plan.get("seven_day_plan", []) if isinstance(plan, dict) else []
                for item in day_items[:7]:
                    day = item.get("day")
                    focus = item.get("focus")
                    if not isinstance(day, int) or not 1 <= day <= 7 or not focus:
                        continue
                    con.execute(
                        """INSERT OR IGNORE INTO recommendations
                           (prediction_id, day_number, recommendation_text, is_completed)
                           VALUES (?, ?, ?, ?)""",
                        (prediction_id, day, str(focus), int(str(focus) in completed)),
                    )

                if old["feedback_rating"] is not None or old["feedback_text"]:
                    con.execute(
                        """INSERT INTO feedback
                           (assessment_id, rating, feedback_text, submitted_at)
                           VALUES (?, ?, ?, ?)""",
                        (
                            assessment_id, old["feedback_rating"],
                            old["feedback_text"] or "", old["created_at"],
                        ),
                    )
                migrated += 1

            print(f"Migration completed. Legacy assessments migrated: {migrated}")
            print("Your original records remain in the assessments_legacy table.")
            print("Existing user accounts and password hashes were not changed.")

    except Exception:
        con.rollback()
        print("Migration failed. Your backup is available at:")
        print(backup_path)
        raise
    finally:
        con.close()


if __name__ == "__main__":
    main()

"""MySQL connection and compatibility helpers for the structured business store."""
from __future__ import annotations

import re
from contextlib import contextmanager
from decimal import Decimal
from typing import Any, Iterator

from pymysql.cursors import DictCursor

from .config import get_settings

TABLES = ("candidates", "jobs", "interviews", "shortlist", "scorecard")


class MySQLConnection:
    def __init__(self, connection: Any):
        self._connection = connection

    @staticmethod
    def _sql(sql: str) -> str:
        for table in TABLES:
            sql = re.sub(rf"\b{table}\b", f"recruiter_{table}", sql)
        return sql.replace("datetime('now')", "NOW()").replace("?", "%s")

    def execute(self, sql: str, params: Any = ()) -> Any:
        with self._connection.cursor() as cursor:
            cursor.execute(self._sql(sql), params)
            return _BufferedCursor(cursor.fetchall() if cursor.description else [], cursor.rowcount)

    def executemany(self, sql: str, params: Any) -> Any:
        with self._connection.cursor() as cursor:
            cursor.executemany(self._sql(sql), params)
            return _BufferedCursor([], cursor.rowcount)


class _BufferedCursor:
    def __init__(self, rows: list[dict[str, Any]], rowcount: int):
        self._rows = [{k: float(v) if isinstance(v, Decimal) else v for k, v in row.items()} for row in rows]
        self._rowcount = rowcount

    def fetchone(self) -> dict[str, Any] | None:
        return self._rows.pop(0) if self._rows else None

    def fetchall(self) -> list[dict[str, Any]]:
        rows, self._rows = self._rows, []
        return rows

    def __iter__(self) -> Iterator[dict[str, Any]]:
        return iter(self.fetchall())


@contextmanager
def mysql_connection() -> Iterator[MySQLConnection]:
    import pymysql

    s = get_settings()
    connection = pymysql.connect(
        host=s.mysql_host, port=s.mysql_port, user=s.mysql_username,
        password=s.mysql_password, database=s.mysql_database, charset="utf8mb4",
        cursorclass=DictCursor, connect_timeout=s.mysql_connect_timeout,
        read_timeout=s.mysql_read_timeout, write_timeout=s.mysql_read_timeout,
        ssl={"check_hostname": False} if s.mysql_ssl else None,
        autocommit=False,
    )
    try:
        yield MySQLConnection(connection)
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


SCHEMA = """
CREATE TABLE IF NOT EXISTS recruiter_candidates (
 candidate_id VARCHAR(64) PRIMARY KEY, name VARCHAR(128) NOT NULL, title VARCHAR(255), years DECIMAL(5,2),
 city VARCHAR(64), education VARCHAR(32), edu_rank INT, school VARCHAR(255), major VARCHAR(128),
 skills_json LONGTEXT, domains_json LONGTEXT, projects_json LONGTEXT, highlights_json LONGTEXT, tags_json LONGTEXT,
 job_intent VARCHAR(32), expected_salary INT, current_salary INT, availability_days INT,
 stability_years_per_role DECIMAL(5,2), job_changes_3y INT, interview_json LONGTEXT, risks_json LONGTEXT, resume_text LONGTEXT,
 KEY idx_recruiter_candidates_city_years (city, years), KEY idx_recruiter_candidates_salary (expected_salary)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;
CREATE TABLE IF NOT EXISTS recruiter_jobs (
 job_id VARCHAR(64) PRIMARY KEY, title VARCHAR(255) NOT NULL, city VARCHAR(64), level VARCHAR(32),
 min_years DECIMAL(5,2), max_years DECIMAL(5,2), salary_min INT, salary_max INT,
 hard_skills_json LONGTEXT, nice_skills_json LONGTEXT, domains_json LONGTEXT, education_req VARCHAR(32),
 headcount INT, urgency VARCHAR(32), description LONGTEXT, KEY idx_recruiter_jobs_city (city)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;
CREATE TABLE IF NOT EXISTS recruiter_interviews (
 id BIGINT NOT NULL AUTO_INCREMENT PRIMARY KEY, candidate_id VARCHAR(64), candidate_name VARCHAR(128),
 interviewer VARCHAR(128), round VARCHAR(32), interview_date VARCHAR(16), start_hour INT, duration INT, status VARCHAR(32),
 KEY idx_recruiter_interviews_interviewer_date (interviewer, interview_date, start_hour), KEY idx_recruiter_interviews_candidate (candidate_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;
CREATE TABLE IF NOT EXISTS recruiter_shortlist (
 job_id VARCHAR(64), candidate_id VARCHAR(64), note TEXT, created_at DATETIME,
 PRIMARY KEY (job_id, candidate_id), KEY idx_recruiter_shortlist_candidate (candidate_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;
CREATE TABLE IF NOT EXISTS recruiter_scorecard (
 candidate_id VARCHAR(64), job_id VARCHAR(64), total DECIMAL(7,3), dimensions_json LONGTEXT, created_at DATETIME,
 PRIMARY KEY (candidate_id, job_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;
"""


def initialize_database() -> None:
    with mysql_connection() as con:
        for statement in SCHEMA.split(";"):
            if statement.strip():
                con.execute(statement)


def migrate_sqlite(path: Any) -> dict[str, int]:
    """Copy existing SQLite rows once without replacing existing MySQL records."""
    import sqlite3
    from pathlib import Path

    source = Path(path)
    if not source.exists():
        return {}
    initialize_database()
    migrated: dict[str, int] = {}
    with sqlite3.connect(source) as old, mysql_connection() as new:
        old.row_factory = sqlite3.Row
        available = {r[0] for r in old.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        for table in TABLES:
            if table not in available:
                continue
            rows = [dict(r) for r in old.execute(f"SELECT * FROM {table}")]
            if not rows:
                continue
            columns = list(rows[0])
            sql = (f"INSERT IGNORE INTO recruiter_{table} ({','.join(columns)}) VALUES "
                   f"({','.join('%s' for _ in columns)})")
            cur = new.executemany(sql, [[row[column] for column in columns] for row in rows])
            migrated[table] = cur._rowcount
    return migrated

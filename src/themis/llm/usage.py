"""Store usage records in Postgres (table ``llm_calls``), for cost reports and evals."""

from __future__ import annotations

from dataclasses import asdict

from sqlalchemy import Engine, insert

from themis.llm.wrappers import CallRecord
from themis.storage.tables import llm_calls


class DatabaseRecorder:
    def __init__(self, engine: Engine) -> None:
        self.engine = engine

    def record(self, call: CallRecord) -> None:
        with self.engine.begin() as conn:
            conn.execute(insert(llm_calls).values(**asdict(call)))

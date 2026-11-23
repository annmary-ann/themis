import os
from collections.abc import Iterator

import pytest
from sqlalchemy import Engine, select, text

from themis.db import make_engine
from themis.llm.base import LLMError, Message, Prices
from themis.llm.fake import FakeProvider
from themis.llm.usage import DatabaseRecorder
from themis.llm.wrappers import Recording
from themis.storage.tables import llm_calls

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        os.environ.get("THEMIS_RUN_INTEGRATION") != "1",
        reason="set THEMIS_RUN_INTEGRATION=1 with a migrated database",
    ),
]


@pytest.fixture
def engine() -> Iterator[Engine]:
    engine = make_engine()
    with engine.begin() as conn:
        conn.execute(text("TRUNCATE llm_calls RESTART IDENTITY"))
    yield engine
    engine.dispose()


def test_calls_and_failures_are_stored(engine: Engine) -> None:
    provider = FakeProvider(
        ["a short answer", LLMError("bad")], prices=Prices({"fake-model": (2, 4)})
    )
    llm = Recording(provider, DatabaseRecorder(engine), purpose="draft")

    llm.complete([Message("user", "what is bail")])
    with pytest.raises(LLMError):
        llm.complete([Message("user", "again")])

    with engine.connect() as conn:
        rows = conn.execute(select(llm_calls).order_by(llm_calls.c.id)).all()
    assert [(r.purpose, r.input_tokens, r.output_tokens, r.error) for r in rows] == [
        ("draft", 3, 3, None),
        ("draft", 0, 0, "LLMError: bad"),
    ]
    assert rows[0].cost_usd == pytest.approx((3 * 2 + 3 * 4) / 1_000_000)

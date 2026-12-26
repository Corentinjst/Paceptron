import importlib.util
import io
import json
from pathlib import Path
from types import ModuleType
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, urlparse

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "data" / "download_weather.py"


@pytest.fixture(scope="module")
def weather() -> ModuleType:
    spec = importlib.util.spec_from_file_location("download_weather", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def answer(**changes: Any) -> bytes:
    content: dict[str, Any] = {
        "hourly_units": {
            "time": "iso8601",
            "wind_speed_10m": "m/s",
            "wind_direction_10m": "°",
            "temperature_2m": "°C",
        },
        "hourly": {
            "time": ["2016-01-01T00:00", "2016-01-01T01:00"],
            "wind_speed_10m": [2.5, 3.0],
            "wind_direction_10m": [350, 10],
            "temperature_2m": [-1.0, -1.5],
        },
    }
    for key, values in changes.items():
        content[key] = {**content.get(key, {}), **values}
    return json.dumps(content).encode()


def test_requests_only_reveal_a_cell_and_a_year(weather: ModuleType) -> None:
    url = weather.request_url(weather.need_for(48.8584, 2.2945, 2016))
    query = parse_qs(urlparse(url).query)
    assert (query["latitude"], query["longitude"]) == (["48.75"], ["2.25"])
    assert (query["start_date"], query["end_date"]) == (["2016-01-01"], ["2016-12-31"])


def test_nearby_positions_share_a_file(weather: ModuleType) -> None:
    first, second = weather.need_for(48.80, 2.30, 2016), weather.need_for(48.70, 2.20, 2016)
    assert first == second
    assert weather.file_name(first) == "48.75_2.25_2016.csv"


def test_answer_becomes_csv(weather: ModuleType) -> None:
    assert weather.to_csv(answer()).splitlines() == [
        "time,wind_speed_mps,wind_from_deg,temperature_c",
        "2016-01-01T00:00,2.5,350,-1.0",
        "2016-01-01T01:00,3.0,10,-1.5",
    ]


def test_unexpected_answers_are_rejected(weather: ModuleType) -> None:
    with pytest.raises(ValueError, match="refused the request: bad model"):
        weather.to_csv(json.dumps({"error": True, "reason": "bad model"}).encode())
    with pytest.raises(ValueError, match="expected 'm/s'"):
        weather.to_csv(answer(hourly_units={"wind_speed_10m": "km/h"}))
    with pytest.raises(ValueError, match="missing values"):
        weather.to_csv(answer(hourly={"temperature_2m": [None, 1.0]}))


def test_network_failures_are_retried_but_refusals_are_not(
    weather: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    outcomes: list[Exception | io.BytesIO] = []
    calls: list[str] = []

    def urlopen(url: str, timeout: float) -> io.BytesIO:
        calls.append(url)
        outcome = outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(weather.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(weather.time, "sleep", lambda seconds: None)

    outcomes[:] = [URLError("timed out"), io.BytesIO(b"ok")]
    assert weather.fetch("https://example.org") == b"ok"

    outcomes[:] = [URLError("timed out")] * 3
    with pytest.raises(URLError):
        weather.fetch("https://example.org")

    calls.clear()
    outcomes[:] = [HTTPError("https://example.org", 429, "limit", None, None)]  # type: ignore[arg-type]
    with pytest.raises(HTTPError):
        weather.fetch("https://example.org")
    assert len(calls) == 1

"""Round 142: the HTTP API. Single-thumbnail routes take no more than they can use, and a
request without the key is refused before its body is read; a chunked body over the limit
gets 413; Claude suggestions need an API key and are capped in number; validation errors
don't echo their input; /track's 422 is only for the caller's mistakes; uploads to a model
without thumbnails aren't decoded; a non-ASCII key matches; the sentence-transformer models
are used by one thread at a time."""

import io
import threading
import time

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from ytviews.api import SINGLE_BODY_BYTES, create_app  # noqa: E402

VIDEO = {"title": "I Built a Treehouse", "subscribers": 50_000, "duration_s": 600}


@pytest.fixture
def client(trained):
    return TestClient(create_app(trained[0]))


def test_single_thumbnail_routes_take_no_more_than_they_can_use(trained):
    c = TestClient(create_app(trained[0]))
    pad = "x" * (SINGLE_BODY_BYTES + 10)
    r = c.post("/predict", content=f'{{"title": "a", "junk": "{pad}"}}',
               headers={"content-type": "application/json"})  # fmt: skip
    assert r.status_code == 413  # was read and parsed: /plan's 17.8 MB applied to every route


def test_no_key_is_refused_before_the_body_is_read(trained):
    c = TestClient(create_app(trained[0], api_key="s3cret"))
    read = []

    def body():
        read.append(1)
        yield b'{"title": "a"}'

    r = c.post("/predict", content=body(), headers={"content-type": "application/json"})
    assert r.status_code == 401 and not read
    assert c.get("/health").status_code == 200


def test_a_chunked_body_over_the_limit_is_413(trained):
    c = TestClient(create_app(trained[0]))

    def chunks():
        yield b'{"title": "a", "junk": "'
        for _ in range(SINGLE_BODY_BYTES // 100_000 + 2):
            yield b"x" * 100_000
        yield b'"}'

    r = c.post("/predict", content=chunks(), headers={"content-type": "application/json"})
    assert r.status_code == 413  # was 400 "There was an error parsing the body"


def test_claude_suggestions_need_a_key(trained, caplog):
    c = TestClient(create_app(trained[0], allow_llm=True))  # no key: open to anyone
    r = c.post("/suggest", json={"video": VIDEO, "use_llm": True})
    assert r.status_code == 403  # was a paid call for any caller


def test_paid_calls_are_capped(trained, monkeypatch):
    import ytviews.suggest as suggest

    gate, inside = threading.Event(), []

    def slow(p, v, use_llm=False, extra=None):
        inside.append(1)
        gate.wait(5)
        import pandas as pd

        return pd.DataFrame({"title": ["a"]})

    monkeypatch.setattr(suggest, "suggest_titles", slow)
    c = TestClient(create_app(trained[0], allow_llm=True, api_key="k"))
    h = {"X-API-Key": "k"}
    results = []
    threads = [threading.Thread(target=lambda: results.append(
        c.post("/suggest", json={"video": VIDEO, "use_llm": True}, headers=h).status_code))
        for _ in range(3)]  # fmt: skip
    for t in threads:
        t.start()
    deadline = time.time() + 5
    while len(inside) < 2 and time.time() < deadline:
        time.sleep(0.01)
    time.sleep(0.2)
    gate.set()
    for t in threads:
        t.join(10)
    assert sorted(results) == [200, 200, 503]  # the third didn't take a worker for 2 minutes


def test_validation_errors_do_not_echo_their_input(client):
    r = client.post("/predict", json=VIDEO | {"description": "d" * 20_000})
    assert r.status_code == 422 and "ddddd" not in r.text


def test_track_422_is_only_for_the_callers_mistakes(client, monkeypatch):
    from ytviews.predictor import Predictor

    def deep(*a, **k):
        raise ValueError("cannot identify image file '/tmp/tmpab12/thumbnail-0'")

    monkeypatch.setattr(Predictor, "track", deep)
    with pytest.raises(ValueError):  # a server error, not a 422 that names a server path
        client.post("/track", json={"video": VIDEO, "observed_views": 100, "observed_hours": 5})


def test_uploads_to_a_model_without_thumbnails_are_not_decoded(monkeypatch):
    import base64

    from PIL import Image

    import ytviews.images as images
    from ytviews.api import Video, _materialise

    calls = []
    monkeypatch.setattr(images, "clean_upload", lambda d: calls.append(1) or d)
    buf = io.BytesIO()
    Image.new("RGB", (320, 180)).save(buf, format="PNG")
    video = Video(**VIDEO, thumbnail_base64=base64.b64encode(buf.getvalue()).decode())
    with _materialise(video, [video.thumbnail_base64] * 3, use=False) as (v, alts):
        assert v.thumbnail_path is None and alts == []
    assert not calls  # each was decoded and re-encoded for a model that never reads it
    with _materialise(video, use=True) as (v, _):
        assert v.thumbnail_path


def test_a_non_ascii_key_matches(trained):
    c = TestClient(create_app(trained[0], api_key="clé-secrète"))
    r = c.get("/model", headers={"X-API-Key": "clé-secrète".encode()})
    assert r.status_code == 200  # a client sending the key's UTF-8 bytes was refused


def test_the_shared_text_model_is_used_by_one_thread_at_a_time(monkeypatch):
    import ytviews.text as text

    active, most = [0], [0]

    class Model:
        def encode(self, batch, **kw):
            active[0] += 1
            most[0] = max(most[0], active[0])
            time.sleep(0.05)
            active[0] -= 1
            import numpy as np

            return np.zeros((len(batch), 4), dtype="float32")

        def get_sentence_embedding_dimension(self):
            return 4

    monkeypatch.setitem(text._MODEL_CACHE, "fake-model", Model())
    monkeypatch.setenv("YTVIEWS_CACHE", "0")
    enc = text.SentenceTransformerEncoder("fake-model")
    threads = [threading.Thread(target=enc.transform, args=([f"t{i}"],)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert most[0] == 1  # tokenizers raise "Already borrowed" when shared across threads

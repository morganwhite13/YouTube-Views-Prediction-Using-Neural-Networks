import sys
import types

import numpy as np

from ytviews import text


def test_tfidf_encoder_shapes():
    enc = text.TfidfSvdEncoder(dim=8).fit(["a cat video", "a dog video", "minecraft build"] * 5)
    out = enc.transform(["cat build"])
    assert out.shape == (1, enc.output_dim) and out.dtype == np.float32


def test_auto_falls_back_to_tfidf(monkeypatch):
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)  # import fails
    text._MODEL_CACHE.clear()
    assert isinstance(text.make_encoder("auto"), text.TfidfSvdEncoder)


def test_sbert_encoder_with_fake_model(monkeypatch):
    class FakeST:
        def __init__(self, name, device):
            self.name = name

        def get_sentence_embedding_dimension(self):
            return 4

        def encode(self, texts, **kw):
            return np.ones((len(texts), 4))

    monkeypatch.setitem(
        sys.modules, "sentence_transformers", types.SimpleNamespace(SentenceTransformer=FakeST)
    )
    text._MODEL_CACHE.clear()
    enc = text.make_encoder("sbert")
    assert enc.kind == "sbert" and enc.output_dim == 4
    assert enc.transform(["x", "y"]).shape == (2, 4)
    text._MODEL_CACHE.clear()


def test_sbert_embeddings_are_cached_and_deduplicated(monkeypatch, tmp_path):
    calls = []

    class CountingST:
        def __init__(self, name, device):
            pass

        def get_sentence_embedding_dimension(self):
            return 3

        def encode(self, texts, **kw):
            calls.append(list(texts))
            return np.array([[len(t), 1.0, 2.0] for t in texts])

    monkeypatch.setenv("YTVIEWS_CACHE_DIR", str(tmp_path))
    monkeypatch.setitem(
        sys.modules, "sentence_transformers", types.SimpleNamespace(SentenceTransformer=CountingST)
    )
    text._MODEL_CACHE.clear()
    enc = text.make_encoder("sbert")
    first = enc.transform(["a", "bb", "a"])
    assert calls == [["a", "bb"]]  # duplicate encoded once
    second = enc.transform(["bb", "ccc"])
    assert calls[-1] == ["ccc"]  # "bb" came from the cache
    assert np.allclose(first[1], second[0]) and first[0][0] == 1
    monkeypatch.setenv("YTVIEWS_CACHE", "0")
    enc.transform(["bb"])
    assert calls[-1] == ["bb"]  # cache disabled
    text._MODEL_CACHE.clear()


def test_multilingual_encoder_uses_the_multilingual_model(monkeypatch, tmp_path):
    names = []

    class FakeST:
        def __init__(self, name, device):
            names.append(name)

        def get_sentence_embedding_dimension(self):
            return 2

        def encode(self, texts, **kw):
            return np.ones((len(texts), 2))

    monkeypatch.setenv("YTVIEWS_CACHE_DIR", str(tmp_path))
    monkeypatch.setitem(
        sys.modules, "sentence_transformers", types.SimpleNamespace(SentenceTransformer=FakeST)
    )
    text._MODEL_CACHE.clear()
    enc = text.make_encoder("sbert-multi")
    assert enc.model_name == text.MULTILINGUAL_SBERT_MODEL and names == [enc.model_name]
    assert enc.transform(["hola", "bonjour"]).shape == (2, 2)
    text._MODEL_CACHE.clear()


def test_tfidf_encoder_with_no_tokens_gives_a_constant_column():
    enc = text.TfidfSvdEncoder().fit([""] * 60)  # every description empty, as on a Shorts channel
    assert enc.output_dim == 1
    assert (enc.transform(["anything", ""]) == 0).all()


def test_features_fit_when_every_description_is_empty(synthetic_df):
    from ytviews.features import FeatureBuilder

    df = synthetic_df.assign(description="", tags="")
    fb = FeatureBuilder(text_encoder="tfidf", image_encoder="none").fit(df)
    x = fb.transform(df.head(5))
    assert all(v.shape[0] == 5 for v in (x.values() if isinstance(x, dict) else [x]))


def test_tfidf_encodes_each_distinct_text_once_with_the_same_result():
    titles = ["Minecraft speedrun", "Cooking pasta", "minecraft SPEEDRUN", "Cooking pasta"] * 10
    enc = text.TfidfSvdEncoder(dim=4).fit(titles)
    batch = enc.transform(titles)
    one_by_one = np.vstack([enc.transform([t]) for t in titles])
    assert np.allclose(batch, one_by_one, atol=1e-6)
    assert (batch[0] == batch[2]).all()  # case-insensitive, as before
    assert enc.transform([]).shape == (0, enc.output_dim)


def test_tfidf_counts_each_title_once_and_keeps_ngrams_when_words_are_all_rare():
    from ytviews.text import TfidfSvdEncoder

    # 60 distinct titles, each fetched 3 times; every word is in one title only
    titles = [f"zq{i}x vb{i}k" for i in range(60)] * 3
    enc = TfidfSvdEncoder(8).fit(titles)
    words = [p for _, p in enc._vectorizer.transformer_list if p.analyzer == "word"]
    assert not words  # no word is in 2 titles: repeats of one title don't count
    assert enc.output_dim > 1 and enc.transform(titles[:2]).any()  # char n-grams kept


def test_the_multilingual_encoder_is_recorded_as_itself():
    from ytviews.text import MULTILINGUAL_SBERT_MODEL, SentenceTransformerEncoder

    assert SentenceTransformerEncoder(MULTILINGUAL_SBERT_MODEL).kind == "sbert-multi"
    assert SentenceTransformerEncoder().kind == "sbert"


def test_fine_tuned_encoder_handles_an_empty_batch():
    import numpy as np

    from ytviews.text import FineTunedSentenceEncoder

    enc = FineTunedSentenceEncoder.__new__(FineTunedSentenceEncoder)
    enc._dim = 384
    out = FineTunedSentenceEncoder.transform(enc, [])
    assert out.shape[0] == 0 and out.ndim == 2 and isinstance(out, np.ndarray)

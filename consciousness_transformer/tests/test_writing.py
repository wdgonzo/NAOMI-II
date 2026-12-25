"""Splitting text into words: quotation marks and contractions; what depends on the language is in its lexicon file."""
import pytest

from nsm_ct.corpus_text import _split_raw_sentences, _tokenize_words, writing


@pytest.mark.parametrize("text, words", [
    ("'Do you want it?' said he.", "' do you want it ? ' said he ."),
    ("'but she can't,' he said", "' but she ca n't , ' he said"),
    ("They'd say 'no' again.", "they 'd say ' no ' again ."),
    ("'Tis John's.", "'tis john 's ."),
    ("john 's dog does n't bark .", "john 's dog does n't bark ."),       # already split: unchanged
    ("Cannot he?", "can not he ?"),
    ("She wouldn't've gone", "she would n't 've gone"),
])
def test_words(text, words):
    assert _tokenize_words(text) == words.split()


def test_language_files_decide():
    assert writing("en")["endings"] and not writing("es")["endings"]
    assert _tokenize_words("¿Dónde está?", lang="es") == ["¿", "dónde", "está", "?"]
    assert len(_split_raw_sentences("La Sra. Gómez duerme. Juan come.", "es")) == 2


@pytest.mark.parametrize("text,words", [("Fue al jardín del rey.", "Fue a el jardín de el rey ."), ("Quiere comprarlo.", "Quiere comprar lo ."), ("Está comiéndoselo.", "Está comiendo se lo ."), ("Los pícaros da la perla a Carla.", None)])
def test_spanish_words_that_are_written_as_one(text, words):
    got = " ".join(_tokenize_words(text, keep_case=True, lang="es"))
    assert got == words if words else "perla" in got.split() and "Carla" in got.split() and "da" in got.split()


@pytest.mark.parametrize("text, n", [("She said no. He left.", 2), ("Etc! He left.", 2), ("Mr. Fox left.", 1), ("“Go away.” He left.", 2), ('"Go away." He left.', 2), ("“Go,” he said. “Now!” She went.", 3)])
def test_where_a_sentence_ends(text, n):
    assert len(_split_raw_sentences(text)) == n

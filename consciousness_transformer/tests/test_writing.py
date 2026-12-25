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
    ("Pay $10,000 (3.5%) by 5:30 p.m.", "pay $ 10,000 ( 3.5 % ) by 5:30 p.m."),
    ("Mr. Lee's x-ray, half-eaten cat—and [this] tree/bush", "mr. lee 's x-ray , half - eaten cat — and [ this ] tree / bush"),
    ("the parents' house, dont they?", "the parents 's house , do not they ?"),
    ("Mail joe@x.com :) no.", "mail joe@x.com :) no ."),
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


def test_what_is_said_stays_with_who_says_it():
    assert _split_raw_sentences('"Who is there?" he said. She said no. \u201cGo!\u201d Tom left.') == ['"Who is there?" he said.', "She said no.", "\"Go!\"", "Tom left."]


@pytest.mark.parametrize("text, n", [("She said no. He left.", 2), ("Etc! He left.", 2), ("Mr. Fox left.", 1), ("“Go away.” He left.", 2), ('"Go away." He left.', 2), ("“Go,” he said. “Now!” She went.", 3)])
def test_where_a_sentence_ends(text, n):
    assert len(_split_raw_sentences(text)) == n

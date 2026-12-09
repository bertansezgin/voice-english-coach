from coach.text import SentenceChunker, normalize


def test_chunker_emits_sentences_as_they_end():
    c = SentenceChunker()
    out = []
    for d in ['Small fix: "I went to ', 'the cinema." That sounds ', "fun! What did you watch?"]:
        out += c.feed(d)
    out += c.flush()
    assert out == ['Small fix: "I went to the cinema."', "That sounds fun!", "What did you watch?"]


def test_chunker_merges_very_short_sentences():
    c = SentenceChunker(min_chars=12)
    assert c.feed("Nice! ") == []
    assert c.feed("Tell me more about it. ") == ["Nice! Tell me more about it."]


def test_chunker_does_not_split_inside_numbers():
    c = SentenceChunker()
    assert c.feed("It costs 3.50 dollars") == []
    assert c.flush() == ["It costs 3.50 dollars"]


def test_normalize():
    assert normalize("Small fix: “I’m interested in it.”") == "small fix i'm interested in it"

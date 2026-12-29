from contextlib import asynccontextmanager

from dihresurrected.discord_io.sender import chunk, send_reply, split_reply, typing_delay


def test_split_on_blank_lines_and_merge_overflow():
    assert split_reply("a\n\nb\n\n\nc\n\nd") == ["a", "b", "c\n\nd"]
    assert split_reply("one\ntwo") == ["one\ntwo"]
    assert split_reply("  \n\n ") == []


def test_split_keeps_code_blocks_whole_and_never_floods():
    code = "```py\na = 1\n\nb = 2\n```"
    assert split_reply(code) == [code]
    assert len(split_reply("word " * 3000)) == 3


def test_chunk_respects_limit():
    pieces = chunk("word " * 1000, limit=100)
    assert all(len(p) <= 100 for p in pieces) and "".join(pieces).count("word") == 1000


def test_typing_delay_bounds():
    assert 0.8 <= typing_delay("hi") < 1 and typing_delay("x" * 5000) == 9.0


class FakeChannel:
    def __init__(self):
        self.sent = []

    @asynccontextmanager
    async def typing(self):
        yield

    async def send(self, content, **kw):
        self.sent.append((content, kw))
        return content


async def test_send_reply_references_only_first_part():
    ch = FakeChannel()

    async def no_sleep(_):
        pass

    await send_reply(ch, "first\n\nsecond", reply_to="MSG", sleep=no_sleep)
    assert [c for c, _ in ch.sent] == ["first", "second"]
    assert ch.sent[0][1]["reference"] == "MSG" and "reference" not in ch.sent[1][1]

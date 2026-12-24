from dihresurrected.llm.prompt import PromptParts, build_messages


def parts(transcript="a\nb", tail="now 12:00", memory=""):
    return PromptParts("SYSTEM", "PERSONA", memory, transcript, tail)


def _flat(msgs):
    return "".join(m["content"] for m in msgs)


def test_identical_input_identical_output():
    assert build_messages(parts()) == build_messages(parts())


def test_tail_and_new_lines_only_change_the_end():
    a = _flat(build_messages(parts(transcript="a\nb", tail="now 12:00")))
    b = _flat(build_messages(parts(transcript="a\nb\nc", tail="now 12:05")))
    prefix = a[: a.index("a\nb") + len("a\nb")]  # everything up to the old transcript's end
    assert b.startswith(prefix)


def test_order_persona_system_memory():
    msgs = build_messages(parts(memory="- bob: likes trains"))
    sys = msgs[0]["content"]
    assert sys.startswith("# Who you are\nPERSONA")
    assert sys.index("PERSONA") < sys.index("SYSTEM") < sys.index("bob: likes trains")
    assert msgs[1]["content"].endswith("now 12:00")
    assert "Things you remember" not in build_messages(parts())[0]["content"]

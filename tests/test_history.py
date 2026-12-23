from zoneinfo import ZoneInfo

from conftest import make_view

from dihresurrected.discord_io.history import StickyWindow, format_reactions, render_line

UTC = ZoneInfo("UTC")


def test_render_plain_and_self():
    v = make_view(0, content="hey all")
    assert render_line(v, {v.id: "abc"}, UTC) == "[#abc | 12:00 | alice] hey all"
    me = make_view(1, author="dih", is_self=True, content="yo")
    assert render_line(me, {me.id: "def"}, UTC) == "[#def | 12:01 | dih (you)] yo"


def test_render_reply_attachments_multiline():
    v = make_view(2, content="look\nat this", reply_to_id=5, attachments=("image: cat.png",))
    line = render_line(v, {v.id: "a1", 5: "b2"}, UTC)
    assert line == "[#a1 | 12:02 | alice] (replying to #b2) look\n  at this (image: cat.png)"


def test_render_pin_and_timezone():
    v = make_view(3, author="bob", content="", kind="pin", pinned_id=7)
    assert render_line(v, {v.id: "p1", 7: "x9"}, UTC) == "[#p1 | 12:03] * bob pinned #x9"
    v2 = make_view(0)
    assert "| 14:00 |" in render_line(v2, {v2.id: "z"}, ZoneInfo("Europe/Kyiv"))


def test_format_reactions():
    assert format_reactions([("💀", 2), ("👍", 1)]) == "  [reactions: 💀×2 👍]"
    assert format_reactions([]) == ""


def _feed(w: StickyWindow, views):
    w.extend((v.id, f"L{v.id}") for v in w.new_items(views))


def test_window_first_fill_takes_newest_min():
    w = StickyWindow(min_size=3, max_size=5)
    _feed(w, [make_view(i) for i in range(10)])
    assert [mid for mid, _ in w.lines] == [1007, 1008, 1009]


def test_window_is_append_only_until_trim():
    w = StickyWindow(min_size=3, max_size=5)
    views = [make_view(i) for i in range(3)]
    _feed(w, views)
    before = w.render()
    views.append(make_view(3))
    _feed(w, views)
    after = w.render()
    assert after.startswith(before)  # prefix unchanged -> cache friendly
    # re-feeding the same views adds nothing
    _feed(w, views)
    assert w.render() == after


def test_window_trims_in_one_step():
    w = StickyWindow(min_size=3, max_size=5)
    views = [make_view(i) for i in range(3)]
    _feed(w, views)
    for i in range(3, 6):
        views.append(make_view(i))
        _feed(w, views)
    # 6 lines > max 5 -> back to newest 3
    assert [mid for mid, _ in w.lines] == [1003, 1004, 1005]


def test_window_reactions_only_on_tail():
    w = StickyWindow(min_size=10, max_size=20)
    _feed(w, [make_view(i) for i in range(4)])
    out = w.render({1000: " R0", 1003: " R3"}, reaction_lines=2).splitlines()
    assert out[0] == "L1000" and out[3] == "L1003 R3"

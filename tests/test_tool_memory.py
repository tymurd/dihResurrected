from dihresurrected.tools.memory import (
    memory_delete,
    memory_edit,
    memory_index,
    memory_save,
    memory_search,
    note_path,
    slugify,
)


def test_slugify_and_traversal(settings):
    assert slugify("Bob's Birthday!") == "bob-s-birthday"
    assert slugify("../../etc/passwd") == "etc-passwd"
    assert slugify("!!!") == ""
    p = note_path(settings.memory_dir, "../../../evil")
    assert p.parent == settings.memory_dir.resolve() and p.name == "evil.md"
    assert note_path(settings.memory_dir, "..") is None


async def test_save_search_read(ctx):
    assert await memory_save(ctx, "Bob", "bob, likes pizza", "bob is from kyiv\nhates mondays")
    assert "already exists" in await memory_save(ctx, "bob", "x", "y")
    await memory_save(ctx, "pizza incident", "the day of the pineapple war", "alice vs bob")

    hits = await memory_search(ctx, "pizza")
    # "pizza" is in the name of one note and the description of the other: name wins.
    assert hits.splitlines()[0] == "- pizza-incident: the day of the pineapple war"
    assert "- bob: bob, likes pizza" in hits

    full = await memory_search(ctx, "bob")  # exact name -> whole note
    assert full.startswith("# bob\n") and "hates mondays" in full
    assert "hates mondays" in await memory_search(ctx, "mondays", read=True)
    assert "no notes match" in await memory_search(ctx, "zebra")


async def test_any_alphabet(ctx, settings):
    assert "saved" in await memory_save(ctx, "Кіт 1", "кіт Богдана", "любить піцу")
    assert "saved" in await memory_save(ctx, "Пес 1", "пес", "спить")  # not the same note
    assert (settings.memory_dir / "кіт-1.md").exists()
    assert (await memory_search(ctx, "ПІЦУ")).startswith("- кіт-1: кіт Богдана")
    assert slugify("../Їжак_ґ") == "їжак-ґ"


async def test_overwrite_and_limits(ctx):
    await memory_save(ctx, "x", "first", "one")
    assert "saved" in await memory_save(ctx, "x", "second", "two", overwrite=True)
    assert "two" in await memory_search(ctx, "x")
    assert "error" in await memory_save(ctx, "y", "", "body")
    assert "error" in await memory_save(ctx, "y", "d", "a" * 9000)
    assert "error" in await memory_save(ctx, "???", "d", "body")


async def test_edit_rules(ctx):
    await memory_save(ctx, "bob", "bob", "likes cats. likes cats.")
    assert "2 times" in await memory_edit(ctx, "bob", "likes cats", "likes dogs")
    assert "not found" in await memory_edit(ctx, "bob", "zzz", "a")
    assert "no note" in await memory_edit(ctx, "nobody", "a", "b")
    assert "edited" in await memory_edit(ctx, "bob", "cats. likes cats.", "cats and dogs.")
    assert "cats and dogs." in await memory_search(ctx, "bob")
    assert "description" in await memory_edit(ctx, "bob", "description: bob", "")


async def test_index_sorted_and_delete(ctx, settings):
    await memory_save(ctx, "zed", "last one", "z")
    await memory_save(ctx, "amy", "first one", "a")
    assert memory_index(settings.memory_dir) == "- amy: first one\n- zed: last one"
    assert "deleted" in await memory_delete(ctx, "zed")
    assert memory_index(settings.memory_dir) == "- amy: first one"
    assert len(list((settings.memory_dir / ".trash").glob("zed-*.md"))) == 1
    assert "error" in await memory_delete(ctx, "zed")

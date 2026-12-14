"""The file list of a version: which paths and entries a file system can hold below a destination."""

import hashlib

import pytest

from tool.artifact_store.file_list import require_file_list, require_relative_path
from tool.artifact_store.refusal import Refusal

# The device names Windows reserves, among them the COM and LPT ports numbered with superscript digits.
DEVICE_NAMES = ("CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$",
                *(f"{port}{number}" for port in ("COM", "LPT") for number in "123456789\xb9\xb2\xb3"))
# Not allowed anywhere in a path: the Windows punctuation, the backslash and the control characters.
FORBIDDEN_CHARACTERS = ("\\", ":", "<", ">", '"', "|", "?", "*", *map(chr, range(32)))


def refusal_of(check, value) -> Refusal:
    with pytest.raises(Refusal) as refusal:
        check(value)
    return refusal.value


def refused_path(path):
    """The path alone is refused by its own name, and inside a file list by the list's."""
    refusal = refusal_of(require_relative_path, path)
    assert (refusal.name, refusal.detail) == ("file_path_unsafe", repr(path))
    refusal = refusal_of(require_file_list, [item(path)])
    assert (refusal.name, refusal.detail) == ("file_list_invalid", repr(path))


def digest(character):
    return hashlib.sha256(character.encode()).hexdigest()


def item(path, character="a", size=1):
    return {"path": path, "bytes": size, "sha256": digest(character)}


# ---------------------------------------------------------------------------- one path

@pytest.mark.parametrize("path", [
    "a.wav", "audio/a b.wav", "audio/zażółć.wav", ".hidden/x", "a/b/c/d", "x" * 1024, " a", "a/ b", "a..b",
    "a/..b", "a\x7f", "a\xa0", "a/.gitignore", ".github/x", "git/x",
    # Names that only begin like a device name, or hold one past the start or after the first dot.
    "console", "con-1/x", "conf.json", "COM0", "com10", "lpt", "LPT0.txt", "com", "prn1", "nullable.wav",
    "auxiliary/a", "a.con", ".con", "x/ nul", "co/n"])
def test_a_relative_path_is_accepted(path):
    assert require_relative_path(path) == path
    assert [entry.path for entry in require_file_list([item(path)])] == [path]


@pytest.mark.parametrize("path", [
    "/a", "a/", "a//b", "./a", "a/./b", "a/../b", "..", ".", "...", "a.", "a ", "a./b", "a /b",
    ".git/config", "a/.GIT/x", "a/.git", "C:/a", "a:stream", "x" * 1025, "x/" * 512 + "x"])
def test_a_path_that_could_leave_or_clash_is_refused(path):
    refusal = refusal_of(require_relative_path, path)
    detail = "not a relative file path" if len(path) > 1024 else repr(path)
    assert (refusal.name, refusal.detail) == ("file_path_unsafe", detail)


@pytest.mark.parametrize("path", ["", 7, None, b"a", ["a"]], ids=["empty", "a number", "none", "bytes", "a list"])
def test_a_value_that_is_not_a_path_is_refused(path):
    for check, name in ((require_relative_path, "file_path_unsafe"),
                        (lambda value: require_file_list([item(value)]), "file_list_invalid")):
        refusal = refusal_of(check, path)
        assert (refusal.name, refusal.detail) == (name, "not a relative file path")


@pytest.mark.parametrize("character", FORBIDDEN_CHARACTERS, ids=lambda character: f"U+{ord(character):04X}")
def test_a_forbidden_character_is_refused_wherever_it_stands(character):
    for path in (f"{character}a", f"a{character}b", f"a{character}", f"dir{character}/a", f"dir/{character}/a"):
        refused_path(path)


@pytest.mark.parametrize("name", DEVICE_NAMES, ids=ascii)
def test_a_device_name_is_refused_as_any_part_of_a_path(name):
    for part in (name, name.lower(), name.title(), f"{name}.wav", f"{name}.tar.gz", f"{name} .wav"):
        for path in (part, f"audio/{part}", f"{part}/a.wav"):
            refused_path(path)


def test_the_given_refusal_name_ends_a_refused_path():
    refusal = refusal_of(lambda value: require_relative_path(value, "stage_document_invalid"), "a/nul")
    assert (refusal.name, refusal.detail) == ("stage_document_invalid", "'a/nul'")


# ---------------------------------------------------------------------------- the list

def test_files_that_lie_side_by_side_are_listed_in_their_order():
    files = [item("b/c/d", "a"), item("b/c/e", "b"), item("b/f", "c"), item("a", "d"), item("b.c", "e"),
             item("bc/d", "a")]
    assert [entry.member() for entry in require_file_list(files)] == files


@pytest.mark.parametrize("path", [
    "sub/pull-receipt.json", "pull-receipt.json/x", "pull-receipt.json.bak", "x.partial.wav", "a.partials/b",
    "partial", "x-partial/y"])
def test_a_name_beside_those_the_transfer_writes_is_free(path):
    assert [entry.path for entry in require_file_list([item(path)])] == [path]


@pytest.mark.parametrize("path", [
    "pull-receipt.json", "Pull-Receipt.JSON", "x.partial", ".partial", "x.PARTIAL/y", "a/b.partial",
    "a/b.Partial/c"])
def test_a_name_the_transfer_writes_itself_is_refused(path):
    refusal = refusal_of(require_file_list, [item(path)])
    assert (refusal.name, refusal.detail) == ("file_list_invalid",
                                              f"{path!r} is a name the transfer writes itself")


@pytest.mark.parametrize("first, second", [("a", "a"), ("a", "A"), ("d/a", "D/A"), ("straße", "STRASSE")])
def test_two_paths_that_differ_at_most_in_case_are_refused(first, second):
    refusal = refusal_of(require_file_list, [item(first), item(second)])
    assert (refusal.name, refusal.detail) == ("file_list_invalid", f"{second!r} is listed twice")


@pytest.mark.parametrize("paths, clash", [
    (["a", "a/b"], "a"),
    (["A/b", "a"], "a"),
    (["x/y/z", "x"], "x"),
    (["x/y", "x/y/z"], "x/y"),
    (["x/y/z", "x/y/w", "X/Y"], "x/y"),
    (["x/y/z/w", "x/q", "x/y"], "x/y"),
    (["b/c", "a/c", "b", "a"], "a"),
], ids=["file first", "case only", "the top directory", "a middle directory", "after two files of it",
        "after another branch", "two clashes name the first"])
def test_a_path_that_is_a_file_and_a_directory_is_refused(paths, clash):
    files = [item(path, str(index)) for index, path in enumerate(paths)]
    refusal = refusal_of(require_file_list, files)
    assert (refusal.name, refusal.detail) == ("file_list_invalid", f"{clash!r} is a file and a directory")


def test_one_digest_of_two_sizes_is_refused():
    refusal = refusal_of(require_file_list, [item("a"), item("b", size=2)])
    assert (refusal.name, refusal.detail) == ("file_list_invalid", "'b' has the digest of a file of another size")


@pytest.mark.parametrize("size", [-1, True, 1.0, "1", None])
def test_a_size_that_is_not_a_whole_number_is_refused(size):
    refusal = refusal_of(require_file_list, [item("a", size=size)])
    assert (refusal.name, refusal.detail) == ("file_list_invalid", "a file size is not a whole number")


@pytest.mark.parametrize("value", ["a" * 63, "a" * 65, "A" * 64, "g" * 64, " " + "a" * 63, "a" * 63 + "\n", 1, None])
def test_a_digest_that_is_not_a_lowercase_sha256_is_refused(value):
    refusal = refusal_of(require_file_list, [{**item("a"), "sha256": value}])
    assert (refusal.name, refusal.detail) == ("file_list_invalid", "a file digest is not a lowercase sha256")


@pytest.mark.parametrize("entry", [
    {**item("a"), "extra": 1}, {"path": "a", "bytes": 1}, {}, ["a", 1, digest("a")], "a", None,
], ids=["a further member", "no digest", "no member", "a list", "text", "none"])
def test_a_file_entry_is_exactly_a_path_a_size_and_a_sha256(entry):
    refusal = refusal_of(require_file_list, [item("b"), entry])
    assert (refusal.name, refusal.detail) == ("file_list_invalid",
                                              "a file entry is not exactly path, bytes and sha256")

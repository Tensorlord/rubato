"""Where each value of a JSON text sits, and exact, reversible edits of those places.

The document migration rewrites a few values (kind, version, digests) and must leave
every other byte of a document alone. It therefore edits the text by position instead
of serializing the parsed document again.
"""

import json
import re


class JsonTextError(ValueError):
    """The text is not the strict JSON this tool can edit exactly."""


WHITESPACE = " \t\r\n"
# Exactly 64 hex digits that are not part of a longer hex run, in either letter case.
SHA256_TOKEN = re.compile(rb"(?<![0-9a-f])[0-9a-f]{64}(?![0-9a-f])", re.IGNORECASE)
SHA256_HEX_DIGITS = 64


def _no_duplicates(pairs):
    keys = [key for key, _ in pairs]
    if len(keys) != len(set(keys)):
        raise JsonTextError("document repeats an object key")
    return dict(pairs)


def _refuse_constant(name):
    raise JsonTextError(f"document contains non-standard number {name}")


def parse_strict(text):
    """Parse JSON that repeats no key and holds no NaN or infinity."""
    try:
        return json.loads(text, object_pairs_hook=_no_duplicates, parse_constant=_refuse_constant)
    except JsonTextError:
        raise
    except RecursionError as error:
        raise JsonTextError("document nesting is too deep") from error
    except json.JSONDecodeError as error:
        raise JsonTextError(f"document is not valid JSON: {error}") from error
    except ValueError as error:
        # An integer beyond the interpreter's digit limit.
        raise JsonTextError(f"document is not valid JSON: {error}") from error


class _Spans:
    """Minimal reader that records where each value and member sits in a text that is valid JSON."""

    def __init__(self, text):
        self.text = text
        self.position = 0
        self.root = self.value()

    def skip(self):
        while self.text[self.position] in WHITESPACE:
            self.position += 1

    def value(self):
        self.skip()
        start, character = self.position, self.text[self.position]
        if character == "{":
            return self.object(start)
        if character == "[":
            return self.array(start)
        if character == '"':
            end = self.string_end(start)
            self.position = end
            return {"type": "string", "start": start, "end": end, "value": json.loads(self.text[start:end])}
        while self.position < len(self.text) and self.text[self.position] not in ",}]" + WHITESPACE:
            self.position += 1
        return {"type": "other", "start": start, "end": self.position}

    def string_end(self, start):
        index = start + 1
        while self.text[index] != '"':
            index += 2 if self.text[index] == "\\" else 1
        return index + 1

    def object(self, start):
        members = []
        self.position += 1
        self.skip()
        while self.text[self.position] != "}":
            key_start = self.position
            key_end = self.string_end(key_start)
            self.position = key_end
            self.skip()
            self.position += 1
            self.skip()
            value = self.value()
            members.append({"key": json.loads(self.text[key_start:key_end]), "key_start": key_start,
                            "key_end": key_end, "separator": self.text[key_end:value["start"]],
                            "value": value})
            self.skip()
            if self.text[self.position] == ",":
                self.position += 1
                self.skip()
        self.position += 1
        return {"type": "object", "start": start, "end": self.position, "members": members}

    def array(self, start):
        items = []
        self.position += 1
        self.skip()
        while self.text[self.position] != "]":
            items.append(self.value())
            self.skip()
            if self.text[self.position] == ",":
                self.position += 1
                self.skip()
        self.position += 1
        return {"type": "array", "start": start, "end": self.position, "items": items}


def read_spans(text):
    """The span tree of a text that ``parse_strict`` accepted."""
    return _Spans(text).root


def whitespace_before_inserted_member(text, node, index):
    """Whitespace to put before a member inserted right after member ``index``, in the document's own style.

    A following member shows the style (a line break and indentation, or nothing, or one space); the last
    member shows it by what precedes it; a lone member in a spaced object gets one space.
    """
    members = node["members"]
    member = members[index]
    if index + 1 < len(members):
        return text[member["value"]["end"]:members[index + 1]["key_start"]].split(",", 1)[1]
    if index == 0:
        before = text[node["start"] + 1:member["key_start"]]
    else:
        before = text[members[index - 1]["value"]["end"]:member["key_start"]].split(",", 1)[1]
    if not before and member["separator"].endswith(" "):
        return " "
    return before


def apply_edits(text, edits):
    """Apply ``(start, end, replacement)`` edits that do not overlap."""
    pieces, last = [], 0
    for start, end, replacement in sorted(edits):
        if start < last:
            raise JsonTextError("overlapping edits")
        pieces.append(text[last:start])
        pieces.append(replacement)
        last = end
    pieces.append(text[last:])
    return "".join(pieces)


def edit_rows(text, edits):
    """The edits with the text each one replaces, enough to undo them."""
    return [[start, end, text[start:end], replacement] for start, end, replacement in sorted(edits)]


def restore(migrated, rows):
    """Undo ``edit_rows`` on the text they produced."""
    undo, shift = [], 0
    for start, end, original, replacement in rows:
        undo.append((start + shift, start + shift + len(replacement), original))
        shift += len(replacement) - (end - start)
    return apply_edits(migrated, undo)


def digest_counts(text):
    """How often each 64-hex-digit token occurs in a text, lowercased."""
    counts = {}
    for match in SHA256_TOKEN.findall(text.encode("utf-8")):
        token = match.decode("ascii").lower()
        counts[token] = counts.get(token, 0) + 1
    return counts

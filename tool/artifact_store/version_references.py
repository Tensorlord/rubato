"""Version references: how a command names one stored version.

A reference is a content id, or ``<line>@<release number>`` or ``<line>@<alias>``, where the release line is a
kind (``model@1.1.0``, ``model@on-phone``) and, for a source set, the kind with its source name
(``source-set/fleurs@1.0.0``). A content id needs no registry; the other forms are resolved through the registry
of the checkout the command runs in. Every command that takes a reference reads and resolves it here.
"""

from dataclasses import dataclass

from . import catalogue, registry
from .identity import KINDS, kind_of
from .refusal import require

_INVALID = "reference_invalid"


@dataclass(frozen=True)
class Reference:
    """Either ``content_id``, or ``name``, a release number or an alias, in the release line ``line``."""

    content_id: str | None = None
    line: registry.ReleaseLine | None = None
    name: str | None = None


def parse_reference(text: str) -> Reference:
    """Check the form of a reference; nothing is looked up."""
    line, separator, name = text.partition("@")
    if not separator:
        kind_of(text)
        return Reference(content_id=text)
    kind, slash, source_name = line.partition("/")
    require(kind in KINDS, _INVALID, f"{text!r}: {kind!r} is not a kind")
    if kind == registry.SOURCE_SET_KIND:
        require(registry.is_source_name(source_name), _INVALID,
                f"{text!r}: a source set is referenced as {kind}/<source name>@<release number or alias>")
    else:
        require(not slash, _INVALID, f"{text!r}: only the reference of a source set carries a source name")
    require(registry.is_release(name) or registry.is_alias(name), _INVALID,
            f"{text!r}: after @ stands a release number (1.0.0) or an alias")
    return Reference(line=registry.ReleaseLine(kind, source_name or None), name=name)


async def require_referenced_version(client, configuration, reference: Reference) -> dict:
    """The version manifest ``reference`` names; one found through the registry must be the registered version."""
    if reference.content_id is not None:
        return await catalogue.require_version(client, configuration, reference.content_id)
    registered = registry.read_checkout_registry(configuration.registry_directory)
    entry = registry.entry_named(registered, reference.line, reference.name)
    require(entry is not None, "reference_unknown",
            f"the registry of this checkout names no version {reference.line}@{reference.name}")
    version = await catalogue.require_version(client, configuration, entry["content_id"])
    registry.require_same_version(entry, version)
    return version

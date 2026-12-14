"""Promotion: give a stored version a release number and aliases in the registry of the checkout.

The first version promoted in a release line takes the number the owner gives. Every later one follows the
highest release of its line by one MAJOR, MINOR or PATCH step that agrees with the differences between the two
versions' facts. A model promoted for the first time takes the metric summary of its latest stored comparison,
if there is one. Promoting a version again, under its own number, only gives it aliases. The registry files are
the whole result: the store is only read, and committing the files is left to the owner.
"""

from dataclasses import dataclass

from . import catalogue, comparisons, registry
from .identity import kind_of
from .refusal import Refusal, require
from .registry import ReleaseLevel

LEVEL_WORDS = {level.name.lower(): level for level in sorted(ReleaseLevel, reverse=True)}


@dataclass(frozen=True)
class PromotionRequest:
    content_id: str
    release: str | ReleaseLevel
    aliases: tuple


def promotion_request(content_id: str, release: str, aliases) -> PromotionRequest:
    """Check the form of what ``promote`` was asked for; nothing is looked up."""
    kind_of(content_id)
    require(release in LEVEL_WORDS or registry.is_release(release), "release_invalid",
            f"{release!r}: a release number (1.0.0) or one of {', '.join(LEVEL_WORDS)}")
    for alias in aliases:
        require(registry.is_alias(alias), "alias_invalid",
                f"{alias!r}: lowercase letters, digits and single hyphens, beginning with a letter")
    return PromotionRequest(content_id, LEVEL_WORDS.get(release, release), tuple(aliases))


async def _previous_version(client, configuration, previous) -> dict:
    """The stored manifest of the registry entry a new release follows."""
    try:
        version = await catalogue.require_version(client, configuration, previous["content_id"])
    except Refusal as refusal:
        where = f"release {previous['release']} of {registry.line_of(previous)}"
        raise Refusal(refusal.name, f"{where}: {refusal.detail}") from None
    registry.require_same_version(previous, version)
    return version


async def _next_release(client, configuration, request, registered, version):
    """The number of a new release and the registry entry it follows, with the level asked for and the level the
    facts require. The first release of a line follows nothing and has no level."""
    line = registry.line_of_version(version)
    previous = registry.latest_release(registered, line)
    if previous is None:
        require(not isinstance(request.release, ReleaseLevel), "release_number_required",
                f"{line} has no release yet: give the number of the first one, for example 1.0.0")
        return request.release, None, None, None
    if isinstance(request.release, ReleaseLevel):
        level = request.release
        release = registry.next_release(previous["release"], level)
    else:
        release = request.release
        holder = registry.entry_named(registered, line, release)
        if holder is not None:
            raise Refusal("release_already_used", f"{line}@{release} is {holder['content_id']}")
        following = {registry.next_release(previous["release"], step): step for step in LEVEL_WORDS.values()}
        require(release in following, "release_not_next",
                f"after {line}@{previous['release']} comes one of {', '.join(following)}, not {release}")
        level = following[release]
    stored = await _previous_version(client, configuration, previous)
    required = registry.require_release_level(line.kind, stored["facts"], version["facts"], level)
    return release, previous, level, required


async def _metrics(client, configuration, version):
    """What the latest comparison of a model says about it, or None for a version without one."""
    if version["kind"] != "model":
        return None
    latest = await comparisons.latest_of(client, configuration, version)
    return None if latest is None else comparisons.metric_summary(latest, version["content_id"])


def _word(level):
    return None if level is None else level.name.lower()


async def promote(client, configuration, request: PromotionRequest) -> dict:
    """Record the release in the registry; the report names the files changed."""
    directory = configuration.registry_directory
    registered = registry.read_checkout_registry(directory)
    version = await catalogue.require_version(client, configuration, request.content_id)
    entry = registered.get(request.content_id)
    previous = level = required = None
    if entry is None:
        release, previous, level, required = await _next_release(client, configuration, request, registered,
                                                                 version)
        promoted = registry.new_entry(version, release, request.aliases,
                                      await _metrics(client, configuration, version))
    else:
        registry.require_same_version(entry, version)
        require(request.release == entry["release"], "version_already_promoted",
                f"{request.content_id} is release {entry['release']}: give --release {entry['release']} "
                "to give it aliases")
        promoted = registry.with_aliases(entry, request.aliases)
    changed = registry.record(directory, registered, promoted)
    return {"content_id": request.content_id, "line": str(registry.line_of(promoted)),
            "release": promoted["release"], "aliases": promoted["aliases"], "level": _word(level),
            "required_level": _word(required),
            "previous": None if previous is None else {member: previous[member]
                                                       for member in ("content_id", "release")},
            "files_changed": [str(path) for path in changed]}

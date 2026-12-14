"""Typed validators for intake metadata documents (maintained by hand).

A validator is named by the document member it checks: `<document>_<member>`,
`_item` for a list element, `_option_N` for one alternative of a union and
`_if`/`_then`/`_else` for the branches of a conditional rule. Shapes shared by
many members are named by shape (`_sha256_digest`, `_nonblank_string`). Each
takes `(value, path)` and raises `_Invalid(path)`; `VALIDATORS` is the public
table keyed by document kind.
"""
from datetime import date
import re
from tool.personal_wake_word.document_kinds import (
    INTAKE_DOCUMENT_SCHEMAS, PREPARED_STATUS, TRAIN_SPLIT)

# Closed vocabularies of recorded-sound categories. Providers are not listed here:
# the supported set is `policy.providers` in intake/profiles.json, enforced by
# admission, so the boundary only checks that a provider is a nonblank string.
# Categories of loud ambience.
AMBIENCE_KINDS = ('gym', 'street6')
# The context with no background recording: the foreground sits between two stretches of digital silence,
# no level applies, and the microphone channel adds its own floor after the mix.
CLEAN_BACKGROUND = 'clean'
# Categories a positive can be rendered over (mixed variant).
BACKGROUND_KINDS = (*AMBIENCE_KINDS, 'room_tone', CLEAN_BACKGROUND)
# Categories of an independent negative record. `negative_kind` is absent from
# records written before these categories existed; such a record stays valid.
# `background_only` is a background segment rendered alone at a grid level, with no foreground.
BACKGROUND_ONLY_KIND = 'background_only'
NEGATIVE_KINDS = (*AMBIENCE_KINDS, 'digital_silence', 'quiet_room', 'keyboard', 'mouse',
                  'knock_tap', 'speech', 'near_miss', 'music', BACKGROUND_ONLY_KIND)
# Categories whose audio holds a voice: a record states how the phrase was confirmed absent.
PHRASE_ABSENCE_KINDS = ('speech', 'near_miss')
PHRASE_ABSENCE_METHODS = ('owner_listening', 'transcript_check', 'synthesis_text_check')
# The two spellings of the mix recipe the dataset renderer wrote: the first fixed the mix length and the
# leading and trailing frames in the recipe; the second places the phrase in the middle of a whole
# background recording and records that placement on the row.
RECIPE_FIXED_LENGTH_KEYS = ('leading_frames', 'minimum_trailing_frames', 'mix_frames')
# How a mixed row's background component was levelled, oldest first.
# The third is the clean context's: the foreground alone, with the common attenuation and no background component.
COMPONENT_GAIN_POLICIES = ('single_common_attenuation_only', 'background_level_then_single_common_attenuation',
                           'foreground_common_attenuation_only')
LEVELLED_GAIN_POLICY = COMPONENT_GAIN_POLICIES[1]
CLEAN_GAIN_POLICY = COMPONENT_GAIN_POLICIES[2]
# Facts a levelled mix records about its background component.
MIX_LEVEL_KEYS = ('background_gain_db', 'background_level_dbfs', 'background_native_dbfs', 'context_zero_run')
# Members a row states when it is rendered over a whole recording (a phrase, a negative clip, or the recording alone):
# the recording and the level together, and, when there is a foreground, where it sits (`placement`).
ROW_CONTEXT_KEYS = ('background_id', 'background_target_dbfs')
# The members of a mix receipt that describe the foreground; a background rendered alone has none of them.
MIX_FOREGROUND_KEYS = ('foreground_end_frame', 'foreground_start_frame', 'foreground_preparation')
# A foreground whose level its mix drew (`dataset_batch.foreground_level`): the row states the level drawn, the receipt
# the level measured of the foreground and the gain that brought it to the drawn one, together.
FOREGROUND_TARGET = 'foreground_target_dbfs'
MIX_DRAWN_LEVEL_KEYS = ('foreground_gain_db', 'foreground_native_dbfs')
# The `selection_policy.backgrounds` lists written before `room_tone` existed and before the clean context did.
HISTORICAL_POLICY_BACKGROUNDS = (['gym', 'street6', None], ['gym', 'street6', 'room_tone', None])
# How a positive is prepared for the sampler: the target cropped and padded with zeros (`isolated`,
# every profile written before the member existed) or the rendered signal with its real context.
ISOLATED, CONTINUOUS = 'isolated', 'continuous'
REPRESENTATIONS = (ISOLATED, CONTINUOUS)
# A row rendered for a microphone channel (`dataset_batch.channel_rows`): its id is `<mix id>__<channel id>`, and its
# `channel` member is closed. A row a channel family transformed also names the family's definition by its digest and the
# concrete chain drawn for it, together. The renderer adds the rendered members together, after the channel step.
CHANNEL_ID_PATTERN = r'[a-z][a-z0-9]*(_[a-z0-9]+)*'
CHANNEL_RULES = ('transform', 'as_is')
CHANNEL_PLANNED_MEMBERS = ('id', 'rule', 'chain', 'parameter_digest', 'seed')
CHANNEL_FAMILY_MEMBERS = ('family_digest', 'concrete_chain')
CHANNEL_RENDERED_MEMBERS = ('zero_runs_added', 'level_after_dbfs', 'delivered')
# A foreign voice a channel of recorded routes simulated names the family member it was passed through: the family's id and
# digest, the kinds of its concrete chain and their digest, the seed of the pass and the concrete chain itself.
CHANNEL_VOICE_SIMULATION = 'voice_simulation'
CHANNEL_VOICE_SIMULATION_MEMBERS = ('id', 'family_digest', 'chain', 'parameter_digest', 'seed', 'concrete_chain')
# The facts of the signal the channel delivered (`dataset_batch.delivered_signal`): zero runs, the run-length histogram in
# the renderer's fixed bins, and the floor state (constant 20 ms frames, most frequent sample value).
CHANNEL_DELIVERED_MEMBERS = ('longest_zero_run', 'runs_over_limit', 'most_runs_in_second', 'run_length_histogram',
                             'constant_frame_share', 'modal_value')
CHANNEL_DELIVERED_HISTOGRAM_BINS = 6
# What the channel step records of a row it passed through its chain (`channel_receipt`): the hash of the signal that
# entered the chain, and for each transform its kind, its seed and the facts it reports.
CHANNEL_RECEIPT_MEMBERS = ('input_sha256', 'transforms')
# A voice that was turned down before its pass also states by how much, in dB (never above zero): `input_attenuation_db`.
CHANNEL_RECEIPT_TRANSFORM_MEMBERS = ('kind', 'seed')
CHANNEL_RECEIPT_MATERIAL_FACTS = ('material_id', 'material_sha256')
CHANNEL_RECEIPT_LIMITER_FACTS = ('limited_samples', 'largest_reduction_db')
# The two ways a channel policy is stated: every channel, or one channel chosen by a seed, by weight where it states one.
CHANNEL_POLICY_KINDS = ('all', 'one')
# The text a generated negative clip was rendered from: its id, and the group and family the owner's text list declares
# (null where the list declares none, as for a speech text). Never derived from the text itself.
TEXT_MEMBERS = ('id', 'group', 'family')
# Members only a negative record carries (`split_group` is also allowed on registry entries).
NEGATIVE_RECORD_MEMBERS = ('negative_kind', 'license', 'phrase_absence', 'text')
# Who may see the audio of a row (`dataset_batch.row_attributes`): public corpora, generated audio, or the owner's own
# recordings and everything derived from them. A row is as private as its most private source, in this order.
PRIVACY_CLASSES = ('public', 'synthetic', 'owner_private')
# The attributes every planned row states (`attributes`): the closed set that training and analysis read.
ATTRIBUTE_MEMBERS = ('channel', 'context', 'background_id', 'background_level_dbfs', 'voice', 'text_id', 'text_group',
                     'text_family', 'split', 'split_group', 'foreground_span', 'privacy')
# The attribute only a row whose foreign voice was simulated states: the id of the family it was passed through.
ATTRIBUTE_OPTIONAL_MEMBERS = ('voice_family',)

class _Invalid(Exception):
    def __init__(self, path): self.path = path

def _fail(path): raise _Invalid(path)
def _type(value, expected):
    if expected == "object": return type(value) is dict
    if expected == "array": return type(value) is list
    if expected == "integer": return type(value) is int
    if expected == "number": return type(value) in (int, float)
    if expected == "string": return type(value) is str
    if expected == "boolean": return type(value) is bool
    if expected == "null": return value is None
    return False

def _same_json(left, right):
    if type(left) is bool or type(right) is bool: return type(left) is type(right) and left == right
    if type(left) in (int, float) and type(right) in (int, float): return left == right
    if type(left) is not type(right): return False
    if type(left) is dict: return left.keys() == right.keys() and all(_same_json(left[k], right[k]) for k in left)
    if type(left) is list: return len(left) == len(right) and all(_same_json(a,b) for a,b in zip(left,right))
    return left == right

def _format(value, name):
    if name == "sha256": return type(value) is str and re.fullmatch(r"[0-9a-f]{64}", value) is not None
    if name == "nonblank": return type(value) is str and bool(value.strip())
    if name == "date":
        if type(value) is not str or re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", value) is None: return False
        try: date.fromisoformat(value); return True
        except ValueError: return False
    return True

def _matches(checker, value, path):
    try: checker(value, path); return True
    except _Invalid: return False

def _sha256_digest(value, path=()):
    if not (_type(value, 'string')): _fail(path)
    if not _format(value, 'sha256'): _fail(path)

def _sample_interval(value, path=()):
    if not (_type(value, 'array')): _fail(path)
    if len(value) < 2: _fail(path)
    if len(value) > 2: _fail(path)
    for index, item in enumerate(value): _nonnegative_integer(item, path + (index,))

def _nonnegative_integer(value, path=()):
    if not (_type(value, 'integer')): _fail(path)
    if value < 0: _fail(path)

def _occasion(value, path=()):
    if not (_type(value, 'object')): _fail(path)
    if type(value) is dict and any(key not in value for key in ['id', 'authority', 'recording_date']): _fail(path)
    for key, item in (value.items() if type(value) is dict else ()):
        if key == 'id': _nonblank_string(item, path + (key,))
        elif key == 'authority': _occasion_authority(item, path + (key,))
        elif key == 'recording_date': _occasion_recording_date(item, path + (key,))
        else: _fail(path + (key,))
    _occasion_undated_authority_rule(value, path)

def _nonblank_string(value, path=()):
    if not (_type(value, 'string')): _fail(path)
    if not _format(value, 'nonblank'): _fail(path)
    if len(value) < 1: _fail(path)

def _occasion_authority(value, path=()):
    if not any(_same_json(value, item) for item in ['source_manifest_synthetic_session', 'owner_confirmed_single_occasion_date_unknown', 'retained_source_occasion', 'conservative_group_not_independent_occasion_claim', 'owner_confirmed_shared_outing_with_source_7']): _fail(path)

def _occasion_recording_date(value, path=()):
    if not any(_matches(c, value, path) for c in (_null, _occasion_recording_date_iso_date)): _fail(path)

def _null(value, path=()):
    if not (_type(value, 'null')): _fail(path)

def _occasion_recording_date_iso_date(value, path=()):
    if not (_type(value, 'string')): _fail(path)
    if not _format(value, 'date'): _fail(path)

def _occasion_undated_authority_rule(value, path=()):
    if _matches(_occasion_undated_authority_rule_if, value, path):
        _occasion_undated_authority_rule_then(value, path)

def _occasion_undated_authority_rule_if(value, path=()):
    for key, item in (value.items() if type(value) is dict else ()):
        if key == 'authority': _occasion_undated_authority_rule_if_authority(item, path + (key,))

def _occasion_undated_authority_rule_if_authority(value, path=()):
    if not _same_json(value, 'owner_confirmed_single_occasion_date_unknown'): _fail(path)

def _occasion_undated_authority_rule_then(value, path=()):
    for key, item in (value.items() if type(value) is dict else ()):
        if key == 'recording_date': _null(item, path + (key,))

def _original(value, path=()):
    if not (_type(value, 'object')): _fail(path)
    for key, item in (value.items() if type(value) is dict else ()):
        if key == 'attempt_id': _nonblank_string(item, path + (key,))
        elif key == 'bytes': _nonnegative_integer(item, path + (key,))
        elif key == 'native_interval': _sample_interval(item, path + (key,))
        elif key == 'path': _nonblank_string(item, path + (key,))
        elif key == 'sample_rate_hz': _nonnegative_integer(item, path + (key,))
        elif key == 'sha256': _sha256_digest(item, path + (key,))
        elif key == 'source_pcm_sha256': _sha256_digest(item, path + (key,))
        elif key == 'acceptance': _nonblank_string(item, path + (key,))
        elif key == 'ancestry': _original_ancestry(item, path + (key,))
        elif key == 'channels': _nonnegative_integer(item, path + (key,))
        elif key == 'duration_seconds': _number(item, path + (key,))
        elif key == 'frames': _positive_integer(item, path + (key,))
        elif key == 'pcm_sha256': _sha256_digest(item, path + (key,))
        elif key == 'playback': _original_playback(item, path + (key,))
        elif key == 'rate': _nonnegative_integer(item, path + (key,))
        elif key == 'approved_native_interval': _sample_interval(item, path + (key,))
        elif key == 'authority_ids': _nonblank_string_list(item, path + (key,))
        elif key == 'reservation_lifted_by': _nonblank_string(item, path + (key,))
        elif key == 'cohort_ancestors': _nonblank_string_list(item, path + (key,))
        elif key == 'historical_listened_intervals': _original_historical_listened_intervals(item, path + (key,))
        elif key == 'native_pcm_sha256': _sha256_digest(item, path + (key,))
        elif key == 'sample_width_bytes': _nonnegative_integer(item, path + (key,))
        elif key == 'source_header_block_align': _nonnegative_integer(item, path + (key,))
        elif key == 'source_id': _nonblank_string(item, path + (key,))
        elif key == 'source_session': _nonblank_string(item, path + (key,))
        elif key == 'route': _nonblank_string(item, path + (key,))
        elif key == 'playlist_manifest_sha256': _sha256_digest(item, path + (key,))
        elif key == 're_recorded_original_id': _nonblank_string(item, path + (key,))
        elif key == 'privacy': _entry_privacy(item, path + (key,))
        elif key == 'target_absence_intervals': _original_target_absence_intervals(item, path + (key,))
        elif key == 'native_header': _original_native_header(item, path + (key,))
        elif key == 'transform': _original_transform(item, path + (key,))
        else: _fail(path + (key,))

def _original_ancestry(value, path=()):
    if not (_type(value, 'object')): _fail(path)
    if type(value) is dict and any(key not in value for key in ['provider', 'session_id', 'voice_family']): _fail(path)
    for key, item in (value.items() if type(value) is dict else ()):
        if key == 'provider': _nonblank_string(item, path + (key,))
        elif key == 'session_id': _nonblank_string(item, path + (key,))
        elif key == 'voice_family': _nonblank_string(item, path + (key,))
        else: _fail(path + (key,))

def _number(value, path=()):
    if not (_type(value, 'number')): _fail(path)

def _nonnegative_number(value, path=()):
    _number(value, path)
    if value < 0: _fail(path)

def _integer(value, path=()):
    if not (_type(value, 'integer')): _fail(path)

def _positive_integer(value, path=()):
    if not (_type(value, 'integer')): _fail(path)
    if value < 1: _fail(path)

def _original_playback(value, path=()):
    if not (_type(value, 'object')): _fail(path)
    if type(value) is dict and any(key not in value for key in ['bytes', 'relative_path', 'sha256']): _fail(path)
    for key, item in (value.items() if type(value) is dict else ()):
        if key == 'bytes': _nonnegative_integer(item, path + (key,))
        elif key == 'relative_path': _nonblank_string(item, path + (key,))
        elif key == 'sha256': _sha256_digest(item, path + (key,))
        else: _fail(path + (key,))

def _nonblank_string_list(value, path=()):
    if not (_type(value, 'array')): _fail(path)
    for index, item in enumerate(value): _nonblank_string(item, path + (index,))

def _original_historical_listened_intervals(value, path=()):
    if not (_type(value, 'array')): _fail(path)
    for index, item in enumerate(value): _original_historical_listened_intervals_item(item, path + (index,))

def _original_historical_listened_intervals_item(value, path=()):
    if not (_type(value, 'object')): _fail(path)
    if type(value) is dict and any(key not in value for key in ['authority_id', 'background_id', 'native_interval', 'native_pcm_sha256', 'scope']): _fail(path)
    for key, item in (value.items() if type(value) is dict else ()):
        if key == 'authority_id': _nonblank_string(item, path + (key,))
        elif key == 'background_id': _nonblank_string(item, path + (key,))
        elif key == 'native_interval': _sample_interval(item, path + (key,))
        elif key == 'native_pcm_sha256': _sha256_digest(item, path + (key,))
        elif key == 'scope': _nonblank_string(item, path + (key,))
        else: _fail(path + (key,))

def _original_target_absence_intervals(value, path=()):
    if not (_type(value, 'array')): _fail(path)
    for index, item in enumerate(value): _original_target_absence_intervals_item(item, path + (index,))

def _original_target_absence_intervals_item(value, path=()):
    if not any(_matches(c, value, path) for c in (_original_historical_listened_intervals_item, _target_absence_evidence_item)): _fail(path)

def _target_absence_evidence_item(value, path=()):
    if not (_type(value, 'object')): _fail(path)
    if type(value) is dict and any(key not in value for key in ['authority_id', 'native_interval', 'scope', 'target_absent']): _fail(path)
    for key, item in (value.items() if type(value) is dict else ()):
        if key == 'authority_id': _nonblank_string(item, path + (key,))
        elif key == 'native_interval': _sample_interval(item, path + (key,))
        elif key == 'scope': _nonblank_string(item, path + (key,))
        elif key == 'target_absent': _boolean(item, path + (key,))
        else: _fail(path + (key,))

def _boolean(value, path=()):
    if not (_type(value, 'boolean')): _fail(path)

def _original_native_header(value, path=()):
    if not (_type(value, 'object')): _fail(path)
    if type(value) is dict and any(key not in value for key in ['actual_frame_bytes', 'block_align_anomaly', 'header_block_align', 'native_pcm_sha256', 'payload_bytes', 'payload_offset', 'source_channels', 'source_frames', 'source_rate']): _fail(path)
    for key, item in (value.items() if type(value) is dict else ()):
        if key == 'actual_frame_bytes': _nonnegative_integer(item, path + (key,))
        elif key == 'block_align_anomaly': _boolean(item, path + (key,))
        elif key == 'header_block_align': _nonnegative_integer(item, path + (key,))
        elif key == 'native_pcm_sha256': _sha256_digest(item, path + (key,))
        elif key == 'payload_bytes': _nonnegative_integer(item, path + (key,))
        elif key == 'payload_offset': _nonnegative_integer(item, path + (key,))
        elif key == 'source_channels': _nonnegative_integer(item, path + (key,))
        elif key == 'source_frames': _nonnegative_integer(item, path + (key,))
        elif key == 'source_rate': _nonnegative_integer(item, path + (key,))
        else: _fail(path + (key,))

def _original_transform(value, path=()):
    if not (_type(value, 'object')): _fail(path)
    if type(value) is dict and any(key not in value for key in ['actual_frame_bytes', 'block_align_anomaly', 'eligible_hops', 'float_peak', 'float_rms', 'frames', 'header_block_align', 'native_pcm_sha256', 'payload_bytes', 'payload_offset', 'pcm_sha256', 'resample_down', 'resample_up', 'source_channels', 'source_crop_pcm_sha256', 'source_frames', 'source_interval', 'source_rate', 'trailing_samples']): _fail(path)
    for key, item in (value.items() if type(value) is dict else ()):
        if key == 'actual_frame_bytes': _nonnegative_integer(item, path + (key,))
        elif key == 'block_align_anomaly': _boolean(item, path + (key,))
        elif key == 'eligible_hops': _nonnegative_integer(item, path + (key,))
        elif key == 'float_peak': _number(item, path + (key,))
        elif key == 'float_rms': _number(item, path + (key,))
        elif key == 'frames': _nonnegative_integer(item, path + (key,))
        elif key == 'header_block_align': _nonnegative_integer(item, path + (key,))
        elif key == 'native_pcm_sha256': _sha256_digest(item, path + (key,))
        elif key == 'payload_bytes': _nonnegative_integer(item, path + (key,))
        elif key == 'payload_offset': _nonnegative_integer(item, path + (key,))
        elif key == 'pcm_sha256': _sha256_digest(item, path + (key,))
        elif key == 'resample_down': _nonnegative_integer(item, path + (key,))
        elif key == 'resample_up': _nonnegative_integer(item, path + (key,))
        elif key == 'source_channels': _nonnegative_integer(item, path + (key,))
        elif key == 'source_crop_pcm_sha256': _sha256_digest(item, path + (key,))
        elif key == 'source_frames': _nonnegative_integer(item, path + (key,))
        elif key == 'source_interval': _sample_interval(item, path + (key,))
        elif key == 'source_rate': _nonnegative_integer(item, path + (key,))
        elif key == 'trailing_samples': _nonnegative_integer(item, path + (key,))
        else: _fail(path + (key,))

def _preparation(value, path=()):
    if not (_type(value, 'object')): _fail(path)
    if type(value) is dict and any(key not in value for key in ['max_source_bytes', 'native_interval', 'operation']): _fail(path)
    for key, item in (value.items() if type(value) is dict else ()):
        if key == 'max_source_bytes': _nonnegative_integer(item, path + (key,))
        elif key == 'native_interval': _sample_interval(item, path + (key,))
        elif key == 'operation': _nonblank_string(item, path + (key,))
        elif key == 'corrected_float': _preparation_corrected_float(item, path + (key,))
        elif key == 'channel_policy': _nonblank_string(item, path + (key,))
        elif key == 'conversion': _preparation_conversion(item, path + (key,))
        elif key == 'gain_db': _nonnegative_integer(item, path + (key,))
        else: _fail(path + (key,))

def _preparation_corrected_float(value, path=()):
    if not (_type(value, 'object')): _fail(path)
    if type(value) is dict and any(key not in value for key in ['bytes', 'path', 'sha256']): _fail(path)
    for key, item in (value.items() if type(value) is dict else ()):
        if key == 'bytes': _nonnegative_integer(item, path + (key,))
        elif key == 'path': _nonblank_string(item, path + (key,))
        elif key == 'sha256': _sha256_digest(item, path + (key,))
        else: _fail(path + (key,))

def _preparation_conversion(value, path=()):
    if not (_type(value, 'object')): _fail(path)
    if type(value) is dict and any(key not in value for key in ['resampling', 'sample_rate']): _fail(path)
    for key, item in (value.items() if type(value) is dict else ()):
        if key == 'resampling': _preparation_conversion_resampling(item, path + (key,))
        elif key == 'sample_rate': _nonnegative_integer(item, path + (key,))
        else: _fail(path + (key,))

def _preparation_conversion_resampling(value, path=()):
    if not (_type(value, 'object')): _fail(path)
    if type(value) is dict and any(key not in value for key in ['beta', 'cval', 'padtype', 'window']): _fail(path)
    for key, item in (value.items() if type(value) is dict else ()):
        if key == 'beta': _number(item, path + (key,))
        elif key == 'cval': _number(item, path + (key,))
        elif key == 'padtype': _nonblank_string(item, path + (key,))
        elif key == 'window': _nonblank_string(item, path + (key,))
        else: _fail(path + (key,))

def _diagnostics(value, path=()):
    if not (_type(value, 'object')): _fail(path)
    for key, item in (value.items() if type(value) is dict else ()):
        if key == 'excluded_from_level_reference_only': _boolean(item, path + (key,))
        elif key == 'retain_content': _boolean(item, path + (key,))
        elif key == 'source_endpoint_hits_are_clipping_claim': _boolean(item, path + (key,))
        elif key == 'source_header_block_align': _nonnegative_integer(item, path + (key,))
        elif key == 'source_rail_samples': _nonnegative_integer(item, path + (key,))
        elif key == 'extra_padding_samples': _nonnegative_integer(item, path + (key,))
        elif key == 'original_header_anomaly': _boolean(item, path + (key,))
        elif key == 'whole_valid_context_retained': _boolean(item, path + (key,))
        else: _fail(path + (key,))

def _gain(value, path=()):
    if not (_type(value, 'object')): _fail(path)
    if type(value) is dict and any(key not in value for key in ['additional_gain_db', 'already_applied']): _fail(path)
    for key, item in (value.items() if type(value) is dict else ()):
        if key == 'additional_gain_db': _gain_additional_gain_db(item, path + (key,))
        elif key == 'already_applied': _boolean(item, path + (key,))
        elif key == 'policy': _nonblank_string(item, path + (key,))
        elif key == 'locked_gain_db': _number(item, path + (key,))
        else: _fail(path + (key,))

def _gain_additional_gain_db(value, path=()):
    if not any(_matches(c, value, path) for c in (_gain_db_integer_or_number, _number)): _fail(path)

def _gain_db_integer_or_number(value, path=()):
    if not any(_matches(c, value, path) for c in (_nonnegative_integer, _number)): _fail(path)

def _suitability(value, path=()):
    if not (_type(value, 'object')): _fail(path)
    if type(value) is dict and any(key not in value for key in ['accepted', 'authority', 'implies_target_absence']): _fail(path)
    for key, item in (value.items() if type(value) is dict else ()):
        if key == 'accepted': _boolean(item, path + (key,))
        elif key == 'authority': _nonblank_string(item, path + (key,))
        elif key == 'implies_target_absence': _boolean(item, path + (key,))
        else: _fail(path + (key,))

def _target_absence(value, path=()):
    if not (_type(value, 'object')): _fail(path)
    if type(value) is dict and any(key not in value for key in ['authority']): _fail(path)
    for key, item in (value.items() if type(value) is dict else ()):
        if key == 'authority': _nonblank_string(item, path + (key,))
        elif key == 'evidence': _target_absence_evidence(item, path + (key,))
        elif key == 'new_listening_claimed': _boolean(item, path + (key,))
        elif key == 'agent_listened': _boolean(item, path + (key,))
        elif key == 'human_full_recording_review_claimed': _boolean(item, path + (key,))
        elif key == 'speech_free_claimed': _boolean(item, path + (key,))
        else: _fail(path + (key,))

def _target_absence_evidence(value, path=()):
    if not (_type(value, 'array')): _fail(path)
    for index, item in enumerate(value): _target_absence_evidence_item(item, path + (index,))

def _source(value, path=()):
    if not (_type(value, 'object')): _fail(path)
    if type(value) is dict and any(key not in value for key in ['path', 'sha256']): _fail(path)
    for key, item in (value.items() if type(value) is dict else ()):
        if key == 'path': _nonblank_string(item, path + (key,))
        elif key == 'sha256': _sha256_digest(item, path + (key,))
        elif key == 'bytes': _positive_integer(item, path + (key,))
        elif key == 'native_pcm_sha256': _sha256_digest(item, path + (key,))
        else: _fail(path + (key,))

def _prepared_object(value, path=()):
    if not (_type(value, 'object')): _fail(path)
    if type(value) is dict and any(key not in value for key in ['path', 'sha256', 'bytes', 'frames']): _fail(path)
    for key, item in (value.items() if type(value) is dict else ()):
        if key == 'path': _nonblank_string(item, path + (key,))
        elif key == 'sha256': _sha256_digest(item, path + (key,))
        elif key == 'bytes': _positive_integer(item, path + (key,))
        elif key == 'frames': _positive_integer(item, path + (key,))
        else: _fail(path + (key,))

def _canonical_pcm(value, path=()):
    if not (_type(value, 'object')): _fail(path)
    if type(value) is dict and any(key not in value for key in ['sample_rate_hz', 'channels', 'sample_width_bytes', 'frames', 'pcm_sha256']): _fail(path)
    for key, item in (value.items() if type(value) is dict else ()):
        if key == 'sample_rate_hz': _canonical_pcm_sample_rate_hz(item, path + (key,))
        elif key == 'channels': _canonical_pcm_channels(item, path + (key,))
        elif key == 'sample_width_bytes': _canonical_pcm_sample_width_bytes(item, path + (key,))
        elif key == 'frames': _positive_integer(item, path + (key,))
        elif key == 'pcm_sha256': _sha256_digest(item, path + (key,))
        elif key == 'encoding': _canonical_pcm_encoding(item, path + (key,))
        elif key == 'path': _nonblank_string(item, path + (key,))
        elif key == 'sha256': _sha256_digest(item, path + (key,))
        else: _fail(path + (key,))

# The canonical audio format is configured once, as `frontend` in
# intake/profiles.json. The boundary checks only its shape; admission compares
# every row, recipe and selection policy with the selected profile.
def _canonical_pcm_sample_rate_hz(value, path=()):
    _positive_integer(value, path)

def _canonical_pcm_channels(value, path=()):
    _positive_integer(value, path)

def _canonical_pcm_sample_width_bytes(value, path=()):
    _positive_integer(value, path)

def _canonical_pcm_encoding(value, path=()):
    if not _same_json(value, 'PCM_S16LE'): _fail(path)

def _canonical_float(value, path=()):
    if not (_type(value, 'object')): _fail(path)
    if type(value) is dict and any(key not in value for key in ['sample_rate_hz', 'channels', 'sample_width_bytes', 'frames', 'float_sha256', 'encoding', 'representation']): _fail(path)
    for key, item in (value.items() if type(value) is dict else ()):
        if key == 'sample_rate_hz': _canonical_pcm_sample_rate_hz(item, path + (key,))
        elif key == 'channels': _canonical_pcm_channels(item, path + (key,))
        elif key == 'sample_width_bytes': _canonical_float_sample_width_bytes(item, path + (key,))
        elif key == 'frames': _positive_integer(item, path + (key,))
        elif key == 'float_sha256': _sha256_digest(item, path + (key,))
        elif key == 'encoding': _canonical_float_encoding(item, path + (key,))
        elif key == 'representation': _canonical_float_representation(item, path + (key,))
        else: _fail(path + (key,))

def _canonical_float_sample_width_bytes(value, path=()):
    if not (_type(value, 'integer')): _fail(path)
    if not _same_json(value, 8): _fail(path)

def _canonical_float_encoding(value, path=()):
    if not _same_json(value, 'FLOAT64_LE'): _fail(path)

def _canonical_float_representation(value, path=()):
    if not _same_json(value, 'internal_float_not_training_pcm'): _fail(path)

def _target(value, path=()):
    if not (_type(value, 'object')): _fail(path)
    if type(value) is dict and any(key not in value for key in ['schema', 'samples', 'sample_rate_hz', 'authority', 'verified', 'train_admitted', 'evaluation_eligible', 'outside_target_is_negative', 'clock', 'source_original_rate_hz', 'mapping', 'uncertain_context_intervals']): _fail(path)
    for key, item in (value.items() if type(value) is dict else ()):
        if key == 'authority': _nonblank_string(item, path + (key,))
        elif key == 'clock': _nonblank_string(item, path + (key,))
        elif key == 'evaluation_eligible': _boolean(item, path + (key,))
        elif key == 'mapping': _nonblank_string(item, path + (key,))
        elif key == 'outside_target_is_negative': _boolean(item, path + (key,))
        elif key == 'sample_rate_hz': _nonnegative_integer(item, path + (key,))
        elif key == 'samples': _sample_interval(item, path + (key,))
        elif key == 'schema': _target_schema(item, path + (key,))
        elif key == 'source_original_native_interval': _sample_interval(item, path + (key,))
        elif key == 'source_original_rate_hz': _nonnegative_integer(item, path + (key,))
        elif key == 'train_admitted': _boolean(item, path + (key,))
        elif key == 'uncertain_context_intervals': _target_uncertain_context_intervals(item, path + (key,))
        elif key == 'verified': _boolean(item, path + (key,))
        elif key == 'acceptance_origin': _nonblank_string(item, path + (key,))
        elif key == 'full_phrase_confirmed': _boolean(item, path + (key,))
        elif key == 'interval_changed': _boolean(item, path + (key,))
        elif key == 'listened_entirely': _boolean(item, path + (key,))
        elif key == 'proposal_samples': _sample_interval(item, path + (key,))
        elif key == 'resampler_context': _nonblank_string(item, path + (key,))
        elif key == 'source_original_frames': _nonnegative_integer(item, path + (key,))
        elif key == 'source_original_native_enclosure': _target_source_original_native_enclosure(item, path + (key,))
        else: _fail(path + (key,))

def _target_schema(value, path=()):
    if not _same_json(value, INTAKE_DOCUMENT_SCHEMAS['target'][0]): _fail(path)

def _target_uncertain_context_intervals(value, path=()):
    if not (_type(value, 'array')): _fail(path)
    for index, item in enumerate(value): _sample_interval(item, path + (index,))

def _target_source_original_native_enclosure(value, path=()):
    if not (_type(value, 'array')): _fail(path)
    for index, item in enumerate(value): _nonnegative_integer(item, path + (index,))

def _recipe(value, path=()):
    if not (_type(value, 'object')): _fail(path)
    if type(value) is dict and any(key not in value for key in ['channels', 'headroom_peak', 'sample_rate_hz', 'sample_width_bytes']): _fail(path)
    for key, item in (value.items() if type(value) is dict else ()):
        if key == 'channels': _nonnegative_integer(item, path + (key,))
        elif key == 'headroom_peak': _number(item, path + (key,))
        elif key == 'leading_frames': _nonnegative_integer(item, path + (key,))
        elif key == 'minimum_trailing_frames': _nonnegative_integer(item, path + (key,))
        elif key == 'mix_frames': _nonnegative_integer(item, path + (key,))
        elif key == 'sample_rate_hz': _nonnegative_integer(item, path + (key,))
        elif key == 'sample_width_bytes': _nonnegative_integer(item, path + (key,))
        else: _fail(path + (key,))
    if type(value) is dict and sum(key in value for key in RECIPE_FIXED_LENGTH_KEYS) not in (0, len(RECIPE_FIXED_LENGTH_KEYS)): _fail(path)

def _recipe_document(value, path=()):
    if not any(_matches(c, value, path) for c in (_recipe, _recipe_document_schema_only, _recipe_document_plan)): _fail(path)

def _recipe_document_schema_only(value, path=()):
    if not (_type(value, 'object')): _fail(path)
    if type(value) is dict and any(key not in value for key in ['schema']): _fail(path)
    for key, item in (value.items() if type(value) is dict else ()):
        if key == 'schema': _recipe_document_schema_only_schema(item, path + (key,))
        else: _fail(path + (key,))

def _recipe_document_schema_only_schema(value, path=()):
    if not _same_json(value, INTAKE_DOCUMENT_SCHEMAS['recipe_document'][0]): _fail(path)

def _recipe_document_plan(value, path=()):
    if not (_type(value, 'object')): _fail(path)
    if type(value) is dict and any(key not in value for key in ['config', 'plan_sha256', 'producer', 'runtime', 'source_closure']): _fail(path)
    for key, item in (value.items() if type(value) is dict else ()):
        if key == 'config': _recipe_document_plan_config(item, path + (key,))
        elif key == 'plan_sha256': _sha256_digest(item, path + (key,))
        elif key == 'producer': _nonblank_string(item, path + (key,))
        elif key == 'runtime': _recipe_document_plan_runtime(item, path + (key,))
        elif key == 'source_closure': _recipe_document_plan_source_closure(item, path + (key,))
        else: _fail(path + (key,))

def _recipe_document_plan_config(value, path=()):
    if not (_type(value, 'object')): _fail(path)
    if type(value) is dict and any(key not in value for key in ['expected_counts', 'limits', 'live_authorities', 'output_root', 'recipe', 'schema', 'selection_profile', 'source_config']): _fail(path)
    for key, item in (value.items() if type(value) is dict else ()):
        if key == 'expected_counts': _recipe_document_plan_config_expected_counts(item, path + (key,))
        elif key == 'limits': _recipe_document_plan_config_limits(item, path + (key,))
        elif key == 'live_authorities': _profiles_sources(item, path + (key,))
        elif key == 'output_root': _nonblank_string(item, path + (key,))
        elif key == 'recipe': _recipe(item, path + (key,))
        elif key == 'schema': _nonblank_string(item, path + (key,))
        elif key == 'selection_profile': _nonblank_string(item, path + (key,))
        elif key == 'source_config': _nonblank_string(item, path + (key,))
        elif key == 'input_profile': _recipe_document_plan_config_input_profile(item, path + (key,))
        elif key == 'background_levels_dbfs': _recipe_document_plan_config_background_levels(item, path + (key,))
        elif key == 'background_segmentation': _recipe_document_plan_config_background_segmentation(item, path + (key,))
        elif key == 'background_pairing': _recipe_document_plan_config_background_pairing(item, path + (key,))
        elif key == 'contexts': _recipe_document_plan_config_contexts(item, path + (key,))
        elif key == 'channels': _recipe_document_plan_config_channels(item, path + (key,))
        elif key == 'channel_policy': _recipe_document_plan_config_channel_policy(item, path + (key,))
        elif key == 'lc3_library': _nonblank_string(item, path + (key,))
        elif key == 'catalog_sample': _recipe_document_plan_config_catalog_sample(item, path + (key,))
        elif key == 'negative_rendering': _recipe_document_plan_config_negative_rendering(item, path + (key,))
        elif key == 'excluded_sources': _recipe_document_plan_config_excluded_sources(item, path + (key,))
        elif key == 'holdout': _recipe_document_plan_config_holdout(item, path + (key,))
        elif key == 'foreground_level': _recipe_document_plan_config_foreground_level(item, path + (key,))
        else: _fail(path + (key,))
    # The levels are stated at the top level or by the contexts, never both.
    if type(value) is dict and ('input_profile' in value) != (('background_levels_dbfs' in value) != ('contexts' in value)): _fail(path)
    if type(value) is dict and 'contexts' in value and any(key in value for key in ['background_levels_dbfs', 'background_pairing', 'negative_rendering', 'channel_policy']): _fail(path)
    # Channels and their policies come together: a policy for the top-level context, or one in every context.
    if type(value) is dict and ('channels' in value) != _recipe_document_plan_config_states_policies(value): _fail(path)

def _recipe_document_plan_config_states_policies(value):
    if 'contexts' in value: return all(type(context) is dict and 'channel_policy' in context for context in value['contexts'])
    return 'channel_policy' in value

def _recipe_document_plan_config_input_profile(value, path=()):
    if not (_type(value, 'object')): _fail(path)
    if type(value) is dict and any(key not in value for key in ['identity', 'path']): _fail(path)
    for key, item in (value.items() if type(value) is dict else ()):
        if key == 'identity': _nonblank_string(item, path + (key,))
        elif key == 'path': _nonblank_string(item, path + (key,))
        else: _fail(path + (key,))

def _recipe_document_plan_config_background_levels(value, path=()):
    if not (_type(value, 'array')) or not value: _fail(path)
    for index, item in enumerate(value):
        _number(item, path + (index,))
        if item > 0: _fail(path + (index,))
    if len(set(value)) != len(value): _fail(path)

def _recipe_document_plan_config_background_segmentation(value, path=()):
    # Whole recordings cut into segments of a length, at most a count per recording, placed by a seed.
    if not (_type(value, 'object')): _fail(path)
    if type(value) is dict and any(key not in value for key in ['maximum_segments_per_recording', 'seed', 'segment_seconds']): _fail(path)
    for key, item in (value.items() if type(value) is dict else ()):
        if key == 'maximum_segments_per_recording': _positive_integer(item, path + (key,))
        elif key == 'seed':
            if not _type(item, 'integer'): _fail(path + (key,))
        elif key == 'segment_seconds':
            _number(item, path + (key,))
            if item <= 0: _fail(path + (key,))
        else: _fail(path + (key,))

def _recipe_document_plan_config_background_pairing(value, path=()):
    # K backgrounds of the positive's own split per positive and level, drawn by a seed.
    if not (_type(value, 'object')): _fail(path)
    if type(value) is dict and any(key not in value for key in ['draws_per_level', 'seed']): _fail(path)
    for key, item in (value.items() if type(value) is dict else ()):
        if key == 'draws_per_level': _positive_integer(item, path + (key,))
        elif key == 'seed':
            if not _type(item, 'integer'): _fail(path + (key,))
        elif key == 'maximum_rows_per_segment_and_level': _recipe_document_plan_config_background_pairing_cap(item, path + (key,))
        else: _fail(path + (key,))

def _recipe_document_plan_config_background_pairing_cap(value, path=()):
    # The most rows of a class (positive, negative) one segment may back at one grid level.
    if not (_type(value, 'object')) or not value: _fail(path)
    for key, item in value.items():
        if key in ('positive', 'negative'): _positive_integer(item, path + (key,))
        else: _fail(path + (key,))

def _recipe_document_plan_config_negative_rendering(value, path=()):
    # Negatives of the listed kinds are rendered over the backgrounds the positives meet, some rows per clip.
    if not (_type(value, 'object')): _fail(path)
    if type(value) is dict and any(key not in value for key in ['background_only', 'rows_per_clip', 'seed']): _fail(path)
    for key, item in (value.items() if type(value) is dict else ()):
        if key == 'background_only': _boolean(item, path + (key,))
        elif key == 'seed':
            if not _type(item, 'integer'): _fail(path + (key,))
        elif key == 'rows_per_clip':
            if not (_type(item, 'object')) or not item: _fail(path + (key,))
            for kind, count in item.items():
                _row_negative_kind(kind, path + (key, kind))
                _positive_integer(count, path + (key, kind))
        else: _fail(path + (key,))

def _recipe_document_plan_config_contexts(value, path=()):
    # Contexts: the background kinds, the levels, the pairing and the negative rendering rows are planned over.
    if not (_type(value, 'array')) or not value: _fail(path)
    for index, item in enumerate(value): _recipe_document_plan_config_contexts_item(item, path + (index,))

def _recipe_document_plan_config_contexts_item(value, path=()):
    if not (_type(value, 'object')): _fail(path)
    # The clean context has no recording to level or draw from: it states neither levels nor pairing.
    clean = type(value) is dict and value.get('backgrounds') == [CLEAN_BACKGROUND]
    if type(value) is dict and any(key not in value for key in ['backgrounds', 'id'] + ([] if clean else ['background_pairing', 'levels_dbfs'])): _fail(path)
    if clean and any(key in value for key in ['background_pairing', 'levels_dbfs']): _fail(path)
    for key, item in (value.items() if type(value) is dict else ()):
        if key == 'id': _nonblank_string(item, path + (key,))
        elif key == 'backgrounds':
            if not (_type(item, 'array')) or not item or len(set(item)) != len(item): _fail(path + (key,))
            for position, kind in enumerate(item): _nonblank_string(kind, path + (key, position))
            if CLEAN_BACKGROUND in item and len(item) != 1: _fail(path + (key,))
        elif key == 'levels_dbfs': _recipe_document_plan_config_background_levels(item, path + (key,))
        elif key == 'background_pairing': _recipe_document_plan_config_background_pairing(item, path + (key,))
        elif key == 'negative_rendering': _recipe_document_plan_config_contexts_item_negative_rendering(item, path + (key,), clean)
        elif key == 'channel_policy': _recipe_document_plan_config_channel_policy(item, path + (key,))
        else: _fail(path + (key,))

def _recipe_document_plan_config_contexts_item_negative_rendering(value, path=(), clean=False):
    # The negative rendering of one context also states how its levels are assigned to the renderings of a clip;
    # the clean context has no levels to assign.
    if not (_type(value, 'object')): _fail(path)
    if clean:
        if 'level_assignment' in value: _fail(path + ('level_assignment',))
    elif type(value) is not dict or 'level_assignment' not in value: _fail(path)
    elif value['level_assignment'] not in ('ranked', 'hashed'): _fail(path + ('level_assignment',))
    _recipe_document_plan_config_negative_rendering({key: item for key, item in value.items() if key != 'level_assignment'}, path)

def _recipe_document_plan_config_channel_policy(value, path=()):
    # Every channel, or one channel per mix chosen by a seed, by the channels' weights where the policy states them.
    if not (_type(value, 'object')) or 'kind' not in value or value['kind'] not in CHANNEL_POLICY_KINDS: _fail(path)
    for key, item in value.items():
        if key == 'kind': continue
        elif key == 'seed' and value['kind'] == 'one':
            if not _type(item, 'integer'): _fail(path + (key,))
        elif key == 'weights' and value['kind'] == 'one':
            if not (_type(item, 'object')) or not item: _fail(path + (key,))
            for channel, weight in item.items():
                _row_channel_id(channel, path + (key, channel))
                _positive_number(weight, path + (key, channel))
        else: _fail(path + (key,))
    if value['kind'] == 'one' and 'seed' not in value: _fail(path)

def _recipe_document_plan_config_channels(value, path=()):
    # The microphone channels rows are rendered for: the policy of rows in no context and one definition per channel.
    if not (_type(value, 'object')): _fail(path)
    if type(value) is dict and any(key not in value for key in ['definitions', 'plain_rows_policy']): _fail(path)
    for key, item in (value.items() if type(value) is dict else ()):
        if key == 'plain_rows_policy': _recipe_document_plan_config_channel_policy(item, path + (key,))
        elif key == 'definitions':
            if not (_type(item, 'array')) or not item: _fail(path + (key,))
            for index, definition in enumerate(item): _recipe_document_plan_config_channel(definition, path + (key, index))
        else: _fail(path + (key,))
    if type(value) is dict and len({definition['id'] for definition in value['definitions']}) != len(value['definitions']): _fail(path + ('definitions',))

def _recipe_document_plan_config_channel(value, path=()):
    if not (_type(value, 'object')): _fail(path)
    if type(value) is dict and any(key not in value for key in ['chain', 'id', 'native_routes', 'rules', 'seed']): _fail(path)
    for key, item in (value.items() if type(value) is dict else ()):
        if key == 'id': _row_channel_id(item, path + (key,))
        elif key == 'native_routes': _nonblank_string_list(item, path + (key,))
        elif key == 'rules':
            if not (_type(item, 'object')): _fail(path + (key,))
            for route, rule in item.items():
                _nonblank_string(route, path + (key, route))
                if rule not in ('transform', 'as_is', 'exclude'): _fail(path + (key, route))
        elif key == 'chain': _recipe_document_plan_config_channel_chain(item, path + (key,))
        elif key == 'seed': _nonnegative_integer(item, path + (key,))
        elif key == 'foreign_voice_families': _nonblank_string_list(item, path + (key,))
        elif key == 'zero_run_envelope': _recipe_document_plan_config_channel_zero_run_envelope(item, path + (key,))
        elif key == 'splits': _distinct_splits(item, path + (key,))
        else: _fail(path + (key,))

def _distinct_splits(value, path=()):
    # The splits a channel or a selection takes, each named once.
    if not (_type(value, 'array')) or not value: _fail(path)
    for index, name in enumerate(value): _row_split(name, path + (index,))
    if len(set(value)) != len(value): _fail(path)

def _recipe_document_plan_config_channel_chain(value, path=(), nested=False):
    # A fixed chain, or a family's (`dataset_batch.channel_family`): an entry may carry the probability it is applied with,
    # and in place of a transform a weighted choice of sub-chains, which do not nest one. Parameter values, distributions
    # among them, are the renderer's to validate.
    if not (_type(value, 'array')) or not value: _fail(path)
    for index, entry in enumerate(value):
        at = path + (index,)
        if not (_type(entry, 'object')): _fail(at)
        members = set(entry) - {'probability'}
        if members == {'one_of'} and not nested:
            branches = entry['one_of']
            if not (_type(branches, 'array')) or not branches: _fail(at + ('one_of',))
            for number, branch in enumerate(branches):
                branch_path = at + ('one_of', number)
                if not (_type(branch, 'object')) or set(branch) != {'weight', 'chain'}: _fail(branch_path)
                _positive_number(branch['weight'], branch_path + ('weight',))
                _recipe_document_plan_config_channel_chain(branch['chain'], branch_path + ('chain',), nested=True)
        elif members == {'kind', 'parameters'}: _channel_chain_transform(entry, at)
        else: _fail(at)
        if 'probability' in entry:
            _positive_number(entry['probability'], at + ('probability',))
            if entry['probability'] > 1: _fail(at + ('probability',))

def _channel_chain_transform(entry, path):
    _nonblank_string(entry['kind'], path + ('kind',))
    if not (_type(entry['parameters'], 'object')): _fail(path + ('parameters',))

def _recipe_document_plan_config_channel_zero_run_envelope(value, path=()):
    # What the channel is allowed to deliver as digital silence: the longest run and the most runs in a second.
    if not (_type(value, 'object')): _fail(path)
    if type(value) is dict and any(key not in value for key in ['longest_run_samples', 'runs_per_second']): _fail(path)
    for key, item in (value.items() if type(value) is dict else ()):
        if key == 'longest_run_samples': _positive_integer(item, path + (key,))
        elif key == 'runs_per_second': _positive_integer(item, path + (key,))
        else: _fail(path + (key,))

def _recipe_document_plan_config_excluded_sources(value, path=()):
    # Sources left out of the plan by a recorded decision: the row, the reason and who decided it.
    if not (_type(value, 'array')): _fail(path)
    for index, item in enumerate(value):
        if not (_type(item, 'object')) or set(item) != {'id', 'reason', 'authority'}: _fail(path + (index,))
        for key, text in item.items(): _nonblank_string(text, path + (index, key))

def _recipe_document_plan_config_holdout(value, path=()):
    # The channel ids and source routes held out from training, each named once.
    if not (_type(value, 'object')) or set(value) != {'channels', 'routes'}: _fail(path)
    for key, names in value.items():
        if not (_type(names, 'array')): _fail(path + (key,))
        for index, name in enumerate(names): _nonblank_string(name, path + (key, index))
        if len(set(names)) != len(names): _fail(path + (key,))

def _recipe_document_plan_config_foreground_level(value, path=()):
    # The seed and the distribution of the level every foreground of a mix draws; the renderer validates the distribution.
    if not (_type(value, 'object')) or set(value) != {'seed', 'level_dbfs'}: _fail(path)
    if not _type(value['seed'], 'integer'): _fail(path + ('seed',))
    if not _type(value['level_dbfs'], 'object'): _fail(path + ('level_dbfs',))

def _recipe_document_plan_config_catalog_sample(value, path=()):
    # A rehearsal keeps a seeded part of the catalog: positives and negatives per kind.
    if not (_type(value, 'object')): _fail(path)
    if type(value) is dict and any(key not in value for key in ['negatives_per_kind', 'positives', 'seed']): _fail(path)
    for key, item in (value.items() if type(value) is dict else ()):
        if key == 'negatives_per_kind': _positive_integer(item, path + (key,))
        elif key == 'positives': _positive_integer(item, path + (key,))
        elif key == 'seed':
            if not _type(item, 'integer'): _fail(path + (key,))
        else: _fail(path + (key,))

def _recipe_document_plan_config_expected_counts(value, path=()):
    # The runtime schema allows `null`: no count is expected of this plan.
    if value is None: return
    if not (_type(value, 'object')): _fail(path)
    if type(value) is dict and any(key not in value for key in ['clean', 'mixed', 'negative', 'total']): _fail(path)
    for key, item in (value.items() if type(value) is dict else ()):
        if key == 'clean': _nonnegative_integer(item, path + (key,))
        elif key == 'mixed': _nonnegative_integer(item, path + (key,))
        elif key == 'negative': _nonnegative_integer(item, path + (key,))
        elif key == 'total': _nonnegative_integer(item, path + (key,))
        else: _fail(path + (key,))

def _recipe_document_plan_config_limits(value, path=()):
    if not (_type(value, 'object')): _fail(path)
    if type(value) is dict and any(key not in value for key in ['estimate_multiplier', 'hash_read_bytes', 'inflight', 'metadata_read_bytes', 'metadata_reserve_bytes', 'minimum_free_bytes', 'source_cache_items', 'workers']): _fail(path)
    for key, item in (value.items() if type(value) is dict else ()):
        if key == 'estimate_multiplier': _number(item, path + (key,))
        elif key == 'hash_read_bytes': _nonnegative_integer(item, path + (key,))
        elif key == 'inflight': _nonnegative_integer(item, path + (key,))
        elif key == 'metadata_read_bytes': _nonnegative_integer(item, path + (key,))
        elif key == 'metadata_reserve_bytes': _nonnegative_integer(item, path + (key,))
        elif key == 'minimum_free_bytes': _nonnegative_integer(item, path + (key,))
        elif key == 'source_cache_items': _nonnegative_integer(item, path + (key,))
        elif key == 'workers': _nonnegative_integer(item, path + (key,))
        else: _fail(path + (key,))

def _profiles_sources(value, path=()):
    if not (_type(value, 'array')): _fail(path)
    for index, item in enumerate(value): _profiles_sources_item(item, path + (index,))

def _profiles_sources_item(value, path=()):
    if not (_type(value, 'object')): _fail(path)
    if type(value) is dict and any(key not in value for key in ['path', 'sha256']): _fail(path)
    for key, item in (value.items() if type(value) is dict else ()):
        if key == 'path': _nonblank_string(item, path + (key,))
        elif key == 'sha256': _sha256_digest(item, path + (key,))
        else: _fail(path + (key,))

def _recipe_document_plan_runtime(value, path=()):
    if not (_type(value, 'object')): _fail(path)
    if type(value) is dict and any(key not in value for key in ['packages', 'python', 'schema', 'source_directories']): _fail(path)
    for key, item in (value.items() if type(value) is dict else ()):
        if key == 'packages': _recipe_document_plan_runtime_packages(item, path + (key,))
        elif key == 'python': _nonblank_string(item, path + (key,))
        elif key == 'schema': _nonblank_string(item, path + (key,))
        elif key == 'source_directories': _nonblank_string_list(item, path + (key,))
        else: _fail(path + (key,))

def _recipe_document_plan_runtime_packages(value, path=()):
    if not (_type(value, 'object')): _fail(path)
    if type(value) is dict and any(key not in value for key in ['jsonschema', 'numpy', 'scipy']): _fail(path)
    for key, item in (value.items() if type(value) is dict else ()):
        if key == 'jsonschema': _nonblank_string(item, path + (key,))
        elif key == 'numpy': _nonblank_string(item, path + (key,))
        elif key == 'scipy': _nonblank_string(item, path + (key,))
        elif key == 'soundfile': _nonblank_string(item, path + (key,))
        else: _fail(path + (key,))

def _recipe_document_plan_source_closure(value, path=()):
    if not (_type(value, 'array')): _fail(path)
    for index, item in enumerate(value): _preparation_corrected_float(item, path + (index,))

def _row(value, path=()):
    if not (_type(value, 'object')): _fail(path)
    if type(value) is dict and any(key not in value for key in ['id', 'base_id', 'provider', 'voice', 'role', 'variant', 'background', 'split', 'source', 'canonical', 'target_interval', 'occasion', 'lineage', 'train_admitted', 'status']): _fail(path)
    for key, item in (value.items() if type(value) is dict else ()):
        if key == 'id': _nonblank_string(item, path + (key,))
        elif key == 'base_id': _nonblank_string(item, path + (key,))
        elif key == 'provider': _nonblank_string(item, path + (key,))
        elif key == 'voice': _nonblank_string(item, path + (key,))
        elif key == 'schema': _nonblank_string(item, path + (key,))
        elif key == 'status': _nonblank_string(item, path + (key,))
        elif key == 'role': _row_role(item, path + (key,))
        elif key == 'variant': _row_variant(item, path + (key,))
        elif key == 'background': _row_background(item, path + (key,))
        elif key == 'split': _row_split(item, path + (key,))
        elif key == 'source': _source(item, path + (key,))
        elif key == 'canonical': _row_canonical(item, path + (key,))
        elif key == 'target_interval': _row_target_interval(item, path + (key,))
        elif key == 'occasion': _occasion(item, path + (key,))
        elif key == 'lineage': _nonblank_string_list(item, path + (key,))
        elif key == 'aliases': _nonblank_string_list(item, path + (key,))
        elif key == 'train_admitted': _boolean(item, path + (key,))
        elif key == 'original': _original(item, path + (key,))
        elif key == 'preparation': _preparation(item, path + (key,))
        elif key == 'diagnostics': _diagnostics(item, path + (key,))
        elif key == 'gain': _gain(item, path + (key,))
        elif key == 'suitability': _suitability(item, path + (key,))
        elif key == 'target_absence': _target_absence(item, path + (key,))
        elif key == 'prepared_object': _prepared_object(item, path + (key,))
        elif key == 'foreground_source': _row(item, path + (key,))
        elif key == 'background_source': _row(item, path + (key,))
        elif key == 'target_mapping': _row_target_mapping(item, path + (key,))
        elif key == 'recipe': _recipe(item, path + (key,))
        elif key == 'preparation_result': _row(item, path + (key,))
        elif key == 'mix': _row_mix(item, path + (key,))
        elif key == 'background_id': _nonblank_string(item, path + (key,))
        elif key == 'background_target_dbfs': _row_background_target_dbfs(item, path + (key,))
        elif key == FOREGROUND_TARGET: _row_background_target_dbfs(item, path + (key,))
        elif key == 'placement': _row_placement(item, path + (key,))
        elif key == 'negative_kind': _row_negative_kind(item, path + (key,))
        elif key == 'license': _row_license(item, path + (key,))
        elif key == 'split_group': _nonblank_string(item, path + (key,))
        elif key == 'phrase_absence': _row_phrase_absence(item, path + (key,))
        elif key == 'channel': _row_channel(item, path + (key,))
        elif key == 'text': _row_text(item, path + (key,))
        elif key == 'attributes': _row_attributes(item, path + (key,))
        elif key == 'channel_receipt': _row_channel_receipt(item, path + (key,))
        else: _fail(path + (key,))
    _row_background_role_rule(value, path)
    _row_positive_original_frames_rule(value, path)
    _row_context_rule(value, path)

def _row_channel(value, path=()):
    # The channel a row is rendered for: closed, with the chain only where the channel transforms the row.
    if not (_type(value, 'object')): _fail(path)
    if type(value) is dict and any(key not in value for key in CHANNEL_PLANNED_MEMBERS): _fail(path)
    for key, item in (value.items() if type(value) is dict else ()):
        if key == 'id': _row_channel_id(item, path + (key,))
        elif key == 'rule':
            if not any(_same_json(item, rule) for rule in CHANNEL_RULES): _fail(path + (key,))
        elif key == 'chain': _nonblank_string_list(item, path + (key,))
        elif key == 'parameter_digest': _sha256_digest(item, path + (key,))
        elif key == 'seed': _nonnegative_integer(item, path + (key,))
        elif key == 'family_digest': _sha256_digest(item, path + (key,))
        elif key == 'concrete_chain': _row_channel_concrete_chain(item, path + (key,))
        elif key == CHANNEL_VOICE_SIMULATION: _row_channel_voice_simulation(item, path + (key,))
        elif key == 'zero_runs_added': _nonnegative_integer(item, path + (key,))
        elif key == 'level_after_dbfs': _row_background_target_dbfs(item, path + (key,))
        elif key == 'delivered': _row_channel_delivered(item, path + (key,))
        else: _fail(path + (key,))
    if type(value) is dict:
        # The rendered members come together, and the chain is empty exactly when the row is used as it is.
        if sum(key in value for key in CHANNEL_RENDERED_MEMBERS) not in (0, len(CHANNEL_RENDERED_MEMBERS)): _fail(path)
        if bool(value['chain']) != (value['rule'] == 'transform'): _fail(path + ('chain',))
        # The family members come together, and `chain` names the kinds of the concrete chain.
        if sum(key in value for key in CHANNEL_FAMILY_MEMBERS) not in (0, len(CHANNEL_FAMILY_MEMBERS)): _fail(path)
        if 'concrete_chain' in value and [entry['kind'] for entry in value['concrete_chain']] != value['chain']: _fail(path + ('concrete_chain',))
        # A simulated voice is on a row used as it is: the channel's own chain is empty.
        if CHANNEL_VOICE_SIMULATION in value and value['rule'] != 'as_is': _fail(path + (CHANNEL_VOICE_SIMULATION,))

def _row_channel_voice_simulation(value, path=()):
    # The family member a foreign voice was passed through: closed, with the kinds of its concrete chain in `chain`.
    if not (_type(value, 'object')) or set(value) != set(CHANNEL_VOICE_SIMULATION_MEMBERS): _fail(path)
    _row_channel_id(value['id'], path + ('id',))
    _sha256_digest(value['family_digest'], path + ('family_digest',))
    _nonblank_string_list(value['chain'], path + ('chain',))
    _sha256_digest(value['parameter_digest'], path + ('parameter_digest',))
    _nonnegative_integer(value['seed'], path + ('seed',))
    _row_channel_concrete_chain(value['concrete_chain'], path + ('concrete_chain',))
    if [entry['kind'] for entry in value['concrete_chain']] != value['chain']: _fail(path + ('concrete_chain',))

def _row_channel_concrete_chain(value, path=()):
    # The kinds and parameters applied to one family row, in order.
    if not (_type(value, 'array')) or not value: _fail(path)
    for index, entry in enumerate(value):
        if not (_type(entry, 'object')) or set(entry) != {'kind', 'parameters'}: _fail(path + (index,))
        _channel_chain_transform(entry, path + (index,))

def _row_channel_delivered(value, path=()):
    if not (_type(value, 'object')): _fail(path)
    if type(value) is dict and any(key not in value for key in CHANNEL_DELIVERED_MEMBERS): _fail(path)
    for key, item in (value.items() if type(value) is dict else ()):
        if key in ('longest_zero_run', 'runs_over_limit', 'most_runs_in_second'): _nonnegative_integer(item, path + (key,))
        elif key == 'run_length_histogram': _row_channel_delivered_histogram(item, path + (key,))
        elif key == 'constant_frame_share': _row_channel_delivered_share(item, path + (key,))
        elif key == 'modal_value':
            _integer(item, path + (key,))
            if not -32768 <= item <= 32767: _fail(path + (key,))
        else: _fail(path + (key,))

def _row_channel_delivered_histogram(value, path=()):
    if not (_type(value, 'array')) or len(value) != CHANNEL_DELIVERED_HISTOGRAM_BINS: _fail(path)
    for index, item in enumerate(value): _nonnegative_integer(item, path + (index,))

def _row_channel_delivered_share(value, path=()):
    _number(value, path)
    if not 0 <= value <= 1: _fail(path)

def _row_channel_receipt(value, path=()):
    if not (_type(value, 'object')): _fail(path)
    if type(value) is dict and any(key not in value for key in CHANNEL_RECEIPT_MEMBERS): _fail(path)
    for key, item in (value.items() if type(value) is dict else ()):
        if key == 'input_sha256': _sha256_digest(item, path + (key,))
        elif key == 'transforms': _row_channel_receipt_transforms(item, path + (key,))
        elif key == 'input_attenuation_db':
            _number(item, path + (key,))
            if item > 0: _fail(path + (key,))
        else: _fail(path + (key,))

def _row_channel_receipt_transforms(value, path=()):
    if not (_type(value, 'array')) or not value: _fail(path)
    for index, item in enumerate(value): _row_channel_receipt_transform(item, path + (index,))

def _row_channel_receipt_transform(value, path=()):
    # The facts are closed: a gate reports the samples it held closed, recorded material is named and hashed, a limiter
    # reports the samples it turned down and by how much at most.
    if not (_type(value, 'object')): _fail(path)
    if type(value) is dict and any(key not in value for key in CHANNEL_RECEIPT_TRANSFORM_MEMBERS): _fail(path)
    for key, item in (value.items() if type(value) is dict else ()):
        if key == 'kind': _nonblank_string(item, path + (key,))
        elif key == 'seed': _nonnegative_integer(item, path + (key,))
        elif key == 'closed_samples': _nonnegative_integer(item, path + (key,))
        elif key == 'material_id': _nonblank_string(item, path + (key,))
        elif key == 'material_sha256': _sha256_digest(item, path + (key,))
        elif key == 'limited_samples': _nonnegative_integer(item, path + (key,))
        elif key == 'largest_reduction_db': _nonnegative_number(item, path + (key,))
        else: _fail(path + (key,))
    for facts in (CHANNEL_RECEIPT_MATERIAL_FACTS, CHANNEL_RECEIPT_LIMITER_FACTS):
        if type(value) is dict and sum(key in value for key in facts) not in (0, len(facts)): _fail(path)

def _row_text(value, path=()):
    if not (_type(value, 'object')): _fail(path)
    if type(value) is dict and any(key not in value for key in TEXT_MEMBERS): _fail(path)
    for key, item in (value.items() if type(value) is dict else ()):
        if key == 'id': _nonblank_string(item, path + (key,))
        elif key in ('group', 'family'): _nullable_nonblank_string(item, path + (key,))
        else: _fail(path + (key,))

def _nullable_nonblank_string(value, path=()):
    if value is not None: _nonblank_string(value, path)

def _row_attributes(value, path=()):
    # The attributes of a rendered row: every member is stated, null where the row has no such fact.
    if not (_type(value, 'object')): _fail(path)
    if type(value) is dict and not set(ATTRIBUTE_MEMBERS) <= set(value) <= set(ATTRIBUTE_MEMBERS) | set(ATTRIBUTE_OPTIONAL_MEMBERS): _fail(path)
    for key, item in (value.items() if type(value) is dict else ()):
        if key == 'channel':
            if item is not None: _row_channel_id(item, path + (key,))
        elif key == 'background_level_dbfs':
            if item is not None: _row_background_target_dbfs(item, path + (key,))
        elif key == 'split': _row_split(item, path + (key,))
        elif key == 'voice_family': _row_channel_id(item, path + (key,))
        elif key == 'foreground_span':
            if item is not None: _sample_interval(item, path + (key,))
        elif key == 'privacy':
            if not any(_same_json(item, privacy) for privacy in PRIVACY_CLASSES): _fail(path + (key,))
        else: _nullable_nonblank_string(item, path + (key,))

def _row_channel_id(value, path=()):
    if not (_type(value, 'string')) or re.fullmatch(CHANNEL_ID_PATTERN, value) is None: _fail(path)

def _row_context_rule(value, path=()):
    # A row rendered over a whole recording states the recording and its level together, and with a foreground its placement.
    if type(value) is not dict: return
    if FOREGROUND_TARGET in value and 'foreground_source' not in value: _fail(path + (FOREGROUND_TARGET,))
    if value.get('background') == CLEAN_BACKGROUND:
        _row_clean_context_rule(value, path)
        return
    if 'mix' in value and value['mix'].get('component_gain_policy') == CLEAN_GAIN_POLICY: _fail(path + ('mix',))
    context = sum(key in value for key in ROW_CONTEXT_KEYS)
    if context not in (0, len(ROW_CONTEXT_KEYS)): _fail(path)
    if 'placement' in value and (not context or 'foreground_source' not in value or value.get('variant') not in ('mixed', 'negative')): _fail(path + ('placement',))
    if context and 'foreground_source' in value and 'placement' not in value: _fail(path)

def _row_clean_context_rule(value, path=()):
    # A row of the clean context has no background recording and no level: it holds a foreground and says where it sits.
    if any(key in value for key in (*ROW_CONTEXT_KEYS, 'background_source')): _fail(path)
    if value.get('variant') not in ('mixed', 'negative') or value.get('role') == 'background': _fail(path)
    if 'foreground_source' not in value or 'placement' not in value: _fail(path)
    if 'mix' in value and value['mix'].get('component_gain_policy') != CLEAN_GAIN_POLICY: _fail(path + ('mix',))

def _row_background_target_dbfs(value, path=()):
    _number(value, path)
    if value > 0: _fail(path)

def _row_placement(value, path=()):
    if not (_type(value, 'object')): _fail(path)
    if type(value) is dict and any(key not in value for key in ['context_frames', 'leading_frames', 'trailing_frames']): _fail(path)
    for key, item in (value.items() if type(value) is dict else ()):
        if key == 'context_frames': _nonnegative_integer(item, path + (key,))
        elif key == 'leading_frames': _nonnegative_integer(item, path + (key,))
        elif key == 'trailing_frames': _nonnegative_integer(item, path + (key,))
        else: _fail(path + (key,))
    if type(value) is dict and (value['leading_frames'] < value['context_frames'] or value['trailing_frames'] < value['context_frames']): _fail(path)

def _row_role(value, path=()):
    if not any(_same_json(value, item) for item in ['positive', 'negative', 'background']): _fail(path)

def _row_variant(value, path=()):
    if not any(_same_json(value, item) for item in ['clean', 'mixed', 'negative', 'background']): _fail(path)

def _row_background(value, path=()):
    if not any(_same_json(value, item) for item in [None, *BACKGROUND_KINDS]): _fail(path)

def _row_negative_kind(value, path=()):
    if not any(_same_json(value, item) for item in NEGATIVE_KINDS): _fail(path)

def _row_license(value, path=()):
    if not (_type(value, 'object')): _fail(path)
    if type(value) is dict and any(key not in value for key in ['id', 'attribution']): _fail(path)
    for key, item in (value.items() if type(value) is dict else ()):
        if key == 'id': _nonblank_string(item, path + (key,))
        elif key == 'attribution': _nonblank_string(item, path + (key,))
        elif key == 'url': _nonblank_string(item, path + (key,))
        else: _fail(path + (key,))

def _row_phrase_absence(value, path=()):
    if not (_type(value, 'object')): _fail(path)
    if type(value) is dict and any(key not in value for key in ['method', 'reference']): _fail(path)
    for key, item in (value.items() if type(value) is dict else ()):
        if key == 'method': _row_phrase_absence_method(item, path + (key,))
        elif key == 'reference': _nonblank_string(item, path + (key,))
        else: _fail(path + (key,))

def _row_phrase_absence_method(value, path=()):
    if not any(_same_json(value, item) for item in PHRASE_ABSENCE_METHODS): _fail(path)

def _row_split(value, path=()):
    if not any(_same_json(value, item) for item in ['train', 'development', 'final']): _fail(path)

def _row_canonical(value, path=()):
    if not any(_matches(c, value, path) for c in (_canonical_pcm, _canonical_float)): _fail(path)

def _row_target_interval(value, path=()):
    if not any(_matches(c, value, path) for c in (_target, _null)): _fail(path)

def _row_target_mapping(value, path=()):
    if not (_type(value, 'object')): _fail(path)
    if type(value) is dict and any(key not in value for key in ['foreground_target_interval', 'offset_frames', 'sample_rate_hz']): _fail(path)
    for key, item in (value.items() if type(value) is dict else ()):
        if key == 'foreground_target_interval': _target(item, path + (key,))
        elif key == 'offset_frames': _nonnegative_integer(item, path + (key,))
        elif key == 'sample_rate_hz': _positive_integer(item, path + (key,))
        else: _fail(path + (key,))

def _row_mix(value, path=()):
    if not (_type(value, 'object')): _fail(path)
    # A clean mix has no background component to describe, and always a foreground.
    clean = type(value) is dict and value.get('component_gain_policy') == CLEAN_GAIN_POLICY
    required = ['common_attenuation_db', 'common_scale', 'component_gain_policy', 'sum_peak_before']
    if type(value) is dict and any(key not in value for key in required + ([*MIX_FOREGROUND_KEYS] if clean else ['background_preparation'])): _fail(path)
    if clean and 'background_preparation' in value: _fail(path)
    if type(value) is dict and sum(key in value for key in MIX_FOREGROUND_KEYS) not in (0, len(MIX_FOREGROUND_KEYS)): _fail(path)
    drawn = sum(key in value for key in MIX_DRAWN_LEVEL_KEYS) if type(value) is dict else 0
    if drawn and (drawn != len(MIX_DRAWN_LEVEL_KEYS) or 'foreground_preparation' not in value): _fail(path)
    for key, item in (value.items() if type(value) is dict else ()):
        if key in ('background_gain_db', 'background_level_dbfs', 'background_native_dbfs'): _number(item, path + (key,))
        elif key in MIX_DRAWN_LEVEL_KEYS: _number(item, path + (key,))
        elif key == 'context_zero_run': _nonnegative_integer(item, path + (key,))
        elif key == 'common_attenuation_db': _number(item, path + (key,))
        elif key == 'common_scale': _number(item, path + (key,))
        elif key == 'component_gain_policy': _row_mix_component_gain_policy(item, path + (key,))
        elif key == 'foreground_end_frame': _nonnegative_integer(item, path + (key,))
        elif key == 'foreground_start_frame': _nonnegative_integer(item, path + (key,))
        elif key == 'sum_peak_before': _number(item, path + (key,))
        elif key == 'foreground_preparation': _row(item, path + (key,))
        elif key == 'background_preparation': _row(item, path + (key,))
        else: _fail(path + (key,))
    # The levelled policy records the background's level facts; the earlier one has none.
    if type(value) is dict and (value.get('component_gain_policy') == LEVELLED_GAIN_POLICY) != all(key in value for key in MIX_LEVEL_KEYS): _fail(path)
    if type(value) is dict and value.get('component_gain_policy') != LEVELLED_GAIN_POLICY and any(key in value for key in MIX_LEVEL_KEYS): _fail(path)

def _row_mix_component_gain_policy(value, path=()):
    if not any(_same_json(value, item) for item in COMPONENT_GAIN_POLICIES): _fail(path)

def _row_background_role_rule(value, path=()):
    if _matches(_row_background_role_rule_if, value, path):
        _row_background_role_rule_then(value, path)
    else:
        _row_background_role_rule_else(value, path)

def _row_background_role_rule_if(value, path=()):
    for key, item in (value.items() if type(value) is dict else ()):
        if key == 'role': _row_background_role_rule_if_role(item, path + (key,))

def _row_background_role_rule_if_role(value, path=()):
    if not _same_json(value, 'background'): _fail(path)

def _row_background_role_rule_then(value, path=()):
    for key, item in (value.items() if type(value) is dict else ()):
        if key == 'canonical': _canonical_float(item, path + (key,))

def _row_background_role_rule_else(value, path=()):
    for key, item in (value.items() if type(value) is dict else ()):
        if key == 'canonical': _canonical_pcm(item, path + (key,))

def _row_positive_original_frames_rule(value, path=()):
    if _matches(_row_positive_original_frames_rule_if, value, path):
        _row_positive_original_frames_rule_then(value, path)

def _row_positive_original_frames_rule_if(value, path=()):
    for key, item in (value.items() if type(value) is dict else ()):
        if key == 'role': _row_positive_original_frames_rule_if_role(item, path + (key,))
        elif key == 'provider': _row_positive_original_frames_rule_if_provider(item, path + (key,))

def _row_positive_original_frames_rule_if_role(value, path=()):
    if not _same_json(value, 'positive'): _fail(path)

def _row_positive_original_frames_rule_if_provider(value, path=()):
    if _matches(_row_positive_original_frames_rule_if_provider_matches, value, path): _fail(path)

def _row_positive_original_frames_rule_if_provider_matches(value, path=()):
    if not _same_json(value, 'redmi'): _fail(path)

def _row_positive_original_frames_rule_then(value, path=()):
    for key, item in (value.items() if type(value) is dict else ()):
        if key == 'original': _row_positive_original_frames_rule_then_original(item, path + (key,))

def _row_positive_original_frames_rule_then_original(value, path=()):
    if type(value) is dict and any(key not in value for key in ['frames']): _fail(path)

def _rows(value, path=()):
    if not (_type(value, 'array')): _fail(path)
    for index, item in enumerate(value): _row(item, path + (index,))

def _selection(value, path=()):
    if not (_type(value, 'object')): _fail(path)
    if type(value) is dict and any(key not in value for key in ['schema', 'sources', 'exclude_voices', 'variants', 'backgrounds']): _fail(path)
    for key, item in (value.items() if type(value) is dict else ()):
        if key == 'schema': _selection_schema(item, path + (key,))
        elif key == 'sources': _selection_sources(item, path + (key,))
        elif key == 'exclude_voices': _selection_exclude_voices(item, path + (key,))
        elif key == 'variants': _selection_variants(item, path + (key,))
        elif key == 'backgrounds': _selection_backgrounds(item, path + (key,))
        elif key == 'sampler_groups': _selection_sampler_groups(item, path + (key,))
        elif key == 'splits': _distinct_splits(item, path + (key,))
        else: _fail(path + (key,))

def _selection_schema(value, path=()):
    if not _same_json(value, INTAKE_DOCUMENT_SCHEMAS['selection'][0]): _fail(path)

def _selection_sources(value, path=()):
    if not (_type(value, 'array')): _fail(path)
    for index, item in enumerate(value):
        if any(_same_json(item, earlier) for earlier in value[:index]): _fail(path + (index,))
    for index, item in enumerate(value): _nonblank_string(item, path + (index,))

def _selection_exclude_voices(value, path=()):
    if not (_type(value, 'array')): _fail(path)
    for index, item in enumerate(value):
        if any(_same_json(item, earlier) for earlier in value[:index]): _fail(path + (index,))
    for index, item in enumerate(value): _selection_exclude_voices_item(item, path + (index,))

def _selection_exclude_voices_item(value, path=()):
    if not (_type(value, 'object')): _fail(path)
    if type(value) is dict and any(key not in value for key in ['provider', 'voice']): _fail(path)
    for key, item in (value.items() if type(value) is dict else ()):
        if key == 'provider': _nonblank_string(item, path + (key,))
        elif key == 'voice': _nonempty_string(item, path + (key,))
        else: _fail(path + (key,))

def _nonempty_string(value, path=()):
    if not (_type(value, 'string')): _fail(path)
    if len(value) < 1: _fail(path)

def _selection_variants(value, path=()):
    if not (_type(value, 'array')): _fail(path)
    for index, item in enumerate(value):
        if any(_same_json(item, earlier) for earlier in value[:index]): _fail(path + (index,))
    for index, item in enumerate(value): _selection_variants_item(item, path + (index,))

def _selection_variants_item(value, path=()):
    if not any(_same_json(value, item) for item in ['clean', 'mixed']): _fail(path)

def _selection_backgrounds(value, path=()):
    if not (_type(value, 'array')): _fail(path)
    for index, item in enumerate(value):
        if any(_same_json(item, earlier) for earlier in value[:index]): _fail(path + (index,))
    for index, item in enumerate(value): _selection_backgrounds_item(item, path + (index,))

def _selection_backgrounds_item(value, path=()):
    if not any(_same_json(value, item) for item in BACKGROUND_KINDS): _fail(path)

def _selection_sampler_groups(value, path=()):
    if not (_type(value, 'array')): _fail(path)
    for index, item in enumerate(value): _selection_sampler_groups_item(item, path + (index,))

def _selection_sampler_groups_item(value, path=()):
    if not (_type(value, 'object')): _fail(path)
    if type(value) is dict and any(key not in value for key in ['name', 'sources', 'variants', 'backgrounds', 'relative_weight']): _fail(path)
    for key, item in (value.items() if type(value) is dict else ()):
        if key == 'name': _nonempty_string(item, path + (key,))
        elif key == 'sources': _selection_sources(item, path + (key,))
        elif key == 'variants': _selection_variants(item, path + (key,))
        elif key == 'backgrounds': _selection_backgrounds(item, path + (key,))
        elif key == 'relative_weight': _positive_number(item, path + (key,))
        else: _fail(path + (key,))

def _positive_number(value, path=()):
    if not (_type(value, 'number')): _fail(path)
    if value <= 0: _fail(path)

def _entry(value, path=()):
    if not (_type(value, 'object')): _fail(path)
    if type(value) is dict and any(key not in value for key in ['identities', 'occasions', 'split', 'ancestors', 'provider', 'voice', 'role']): _fail(path)
    for key, item in (value.items() if type(value) is dict else ()):
        if key == 'identities': _nonempty_nonblank_string_list(item, path + (key,))
        elif key == 'occasions': _entry_occasions(item, path + (key,))
        elif key == 'split': _row_split(item, path + (key,))
        elif key == 'ancestors': _nonblank_string_list(item, path + (key,))
        elif key == 'provider': _nonblank_string(item, path + (key,))
        elif key == 'voice': _nonblank_string(item, path + (key,))
        elif key == 'role': _row_role(item, path + (key,))
        elif key == 'record_bindings': _entry_record_bindings(item, path + (key,))
        elif key == 'split_group': _nonblank_string(item, path + (key,))
        elif key == 'privacy': _entry_privacy(item, path + (key,))
        else: _fail(path + (key,))

def _entry_privacy(value, path=()):
    if not any(_same_json(value, privacy) for privacy in PRIVACY_CLASSES): _fail(path)

def _nonempty_nonblank_string_list(value, path=()):
    if not (_type(value, 'array')): _fail(path)
    if len(value) < 1: _fail(path)
    for index, item in enumerate(value): _nonblank_string(item, path + (index,))

def _entry_occasions(value, path=()):
    if not (_type(value, 'array')): _fail(path)
    if len(value) < 1: _fail(path)
    for index, item in enumerate(value): _occasion(item, path + (index,))

def _entry_record_bindings(value, path=()):
    if not (_type(value, 'array')): _fail(path)
    for index, item in enumerate(value):
        if any(_same_json(item, earlier) for earlier in value[:index]): _fail(path + (index,))
    for index, item in enumerate(value): _record_binding(item, path + (index,))

def _entries(value, path=()):
    if not (_type(value, 'array')): _fail(path)
    for index, item in enumerate(value): _entry(item, path + (index,))

def _registry(value, path=()):
    if not (_type(value, 'object')): _fail(path)
    if type(value) is dict and any(key not in value for key in ['schema', 'entries']): _fail(path)
    for key, item in (value.items() if type(value) is dict else ()):
        if key == 'schema': _registry_schema(item, path + (key,))
        elif key == 'entries': _entries(item, path + (key,))
        else: _fail(path + (key,))

def _registry_schema(value, path=()):
    if not _same_json(value, INTAKE_DOCUMENT_SCHEMAS['registry'][0]): _fail(path)

def _authority(value, path=()):
    if not any(_matches(c, value, path) for c in (_authority_digest_map, _authority_file_list)): _fail(path)

def _authority_digest_map(value, path=()):
    if not (_type(value, 'object')): _fail(path)
    if len(value) < 1: _fail(path)
    for key, item in (value.items() if type(value) is dict else ()):
        _sha256_digest(item, path + (key,))

def _authority_file_list(value, path=()):
    if not (_type(value, 'array')): _fail(path)
    if len(value) < 1: _fail(path)
    for index, item in enumerate(value): _authority_file_list_item(item, path + (index,))

def _authority_file_list_item(value, path=()):
    if not (_type(value, 'object')): _fail(path)
    if type(value) is dict and any(key not in value for key in ['path', 'sha256', 'bytes']): _fail(path)
    for key, item in (value.items() if type(value) is dict else ()):
        if key == 'path': _nonblank_string(item, path + (key,))
        elif key == 'sha256': _sha256_digest(item, path + (key,))
        elif key == 'bytes': _positive_integer(item, path + (key,))
        else: _fail(path + (key,))

def _revocation(value, path=()):
    if not (_type(value, 'object')): _fail(path)
    if type(value) is dict and any(key not in value for key in ['base_id', 'identities', 'hashes', 'authority', 'scope']): _fail(path)
    for key, item in (value.items() if type(value) is dict else ()):
        if key == 'base_id': _nonblank_string(item, path + (key,))
        elif key == 'identities': _nonempty_nonblank_string_list(item, path + (key,))
        elif key == 'hashes': _revocation_hashes(item, path + (key,))
        elif key == 'authority': _nonblank_string(item, path + (key,))
        elif key == 'scope': _nonblank_string(item, path + (key,))
        else: _fail(path + (key,))

def _revocation_hashes(value, path=()):
    if not (_type(value, 'array')): _fail(path)
    for index, item in enumerate(value): _sha256_digest(item, path + (index,))

def _selection_policy(value, path=()):
    if not (_type(value, 'object')): _fail(path)
    if type(value) is dict and any(key not in value for key in ['revocations']): _fail(path)
    for key, item in (value.items() if type(value) is dict else ()):
        if key == 'revocations': _selection_policy_revocations(item, path + (key,))
        elif key == 'schema': _selection_policy_schema(item, path + (key,))
        elif key == 'policy_sha256': _sha256_digest(item, path + (key,))
        elif key == 'canonical': _selection_policy_canonical(item, path + (key,))
        elif key == 'roles': _selection_policy_roles(item, path + (key,))
        elif key == 'variants': _selection_policy_variants(item, path + (key,))
        elif key == 'backgrounds': _selection_policy_backgrounds(item, path + (key,))
        elif key == 'split': _selection_policy_split(item, path + (key,))
        elif key == 'status': _selection_policy_status(item, path + (key,))
        elif key == 'train_admitted': _false(item, path + (key,))
        else: _fail(path + (key,))

def _selection_policy_revocations(value, path=()):
    if not (_type(value, 'array')): _fail(path)
    for index, item in enumerate(value): _revocation(item, path + (index,))

def _selection_policy_schema(value, path=()):
    if not _same_json(value, INTAKE_DOCUMENT_SCHEMAS['selection_policy'][0]): _fail(path)

def _selection_policy_canonical(value, path=()):
    if not (_type(value, 'object')): _fail(path)
    if type(value) is dict and any(key not in value for key in ['sample_rate_hz', 'channels', 'sample_width_bytes']): _fail(path)
    for key, item in (value.items() if type(value) is dict else ()):
        if key == 'sample_rate_hz': _canonical_pcm_sample_rate_hz(item, path + (key,))
        elif key == 'channels': _canonical_pcm_channels(item, path + (key,))
        elif key == 'sample_width_bytes': _canonical_pcm_sample_width_bytes(item, path + (key,))
        else: _fail(path + (key,))

def _selection_policy_roles(value, path=()):
    if not _same_json(value, ['positive', 'negative', 'background']): _fail(path)

def _selection_policy_variants(value, path=()):
    if not _same_json(value, ['clean', 'mixed', 'negative', 'background']): _fail(path)

def _selection_policy_backgrounds(value, path=()):
    if not any(_same_json(value, item) for item in (*HISTORICAL_POLICY_BACKGROUNDS, [*BACKGROUND_KINDS, None])): _fail(path)

def _selection_policy_split(value, path=()):
    if not _same_json(value, TRAIN_SPLIT): _fail(path)

def _selection_policy_status(value, path=()):
    if not _same_json(value, PREPARED_STATUS): _fail(path)

def _false(value, path=()):
    if not _same_json(value, False): _fail(path)

def _manifest(value, path=()):
    if not (_type(value, 'object')): _fail(path)
    if type(value) is dict and any(key not in value for key in ['schema', 'items', 'profile', 'recipe', 'authority_bindings', 'selection_policy', 'status', 'train_admitted', 'membership_sha256', 'profile_sha256', 'recipe_sha256', 'authority_sha256', 'selection_policy_sha256', 'manifest_sha256']): _fail(path)
    for key, item in (value.items() if type(value) is dict else ()):
        if key == 'schema': _manifest_schema(item, path + (key,))
        elif key == 'items': _rows(item, path + (key,))
        elif key == 'profile': _selection(item, path + (key,))
        elif key == 'recipe': _recipe_document(item, path + (key,))
        elif key == 'authority_bindings': _authority(item, path + (key,))
        elif key == 'selection_policy': _selection_policy(item, path + (key,))
        elif key == 'status': _nonblank_string(item, path + (key,))
        elif key == 'train_admitted': _boolean(item, path + (key,))
        elif key == 'membership_sha256': _sha256_digest(item, path + (key,))
        elif key == 'profile_sha256': _sha256_digest(item, path + (key,))
        elif key == 'recipe_sha256': _sha256_digest(item, path + (key,))
        elif key == 'authority_sha256': _sha256_digest(item, path + (key,))
        elif key == 'selection_policy_sha256': _sha256_digest(item, path + (key,))
        elif key == 'manifest_sha256': _sha256_digest(item, path + (key,))
        elif key == 'excluded': _manifest_excluded(item, path + (key,))
        elif key == 'counts': _manifest_counts(item, path + (key,))
        elif key == 'sampler': _manifest_sampler(item, path + (key,))
        else: _fail(path + (key,))

def _manifest_schema(value, path=()):
    if not _same_json(value, INTAKE_DOCUMENT_SCHEMAS['manifest'][0]): _fail(path)

def _manifest_excluded(value, path=()):
    if not (_type(value, 'array')): _fail(path)
    for index, item in enumerate(value): _manifest_excluded_item(item, path + (index,))

def _manifest_excluded_item(value, path=()):
    if not (_type(value, 'object')): _fail(path)
    if type(value) is dict and any(key not in value for key in ['id', 'base_id', 'reason']): _fail(path)
    for key, item in (value.items() if type(value) is dict else ()):
        if key == 'id': _nonblank_string(item, path + (key,))
        elif key == 'base_id': _nonblank_string(item, path + (key,))
        elif key == 'reason': _nonblank_string(item, path + (key,))
        else: _fail(path + (key,))

def _manifest_counts(value, path=()):
    if not (_type(value, 'object')): _fail(path)
    if type(value) is dict and any(key not in value for key in ['clean', 'mixed', 'negative', 'total', 'by_source']): _fail(path)
    for key, item in (value.items() if type(value) is dict else ()):
        if key == 'clean': _nonnegative_integer(item, path + (key,))
        elif key == 'mixed': _nonnegative_integer(item, path + (key,))
        elif key == 'negative': _nonnegative_integer(item, path + (key,))
        elif key == 'total': _nonnegative_integer(item, path + (key,))
        elif key == 'by_source': _manifest_counts_by_source(item, path + (key,))
        else: _fail(path + (key,))

def _manifest_counts_by_source(value, path=()):
    if not (_type(value, 'object')): _fail(path)
    for key, item in (value.items() if type(value) is dict else ()):
        _nonnegative_integer(item, path + (key,))

def _manifest_sampler(value, path=()):
    if not (_type(value, 'object')): _fail(path)
    if type(value) is dict and any(key not in value for key in ['status', 'groups', 'train_admitted']): _fail(path)
    for key, item in (value.items() if type(value) is dict else ()):
        if key == 'status': _manifest_sampler_status(item, path + (key,))
        elif key == 'groups': _manifest_sampler_groups(item, path + (key,))
        elif key == 'train_admitted': _false(item, path + (key,))
        else: _fail(path + (key,))

def _manifest_sampler_status(value, path=()):
    if not any(_same_json(value, item) for item in ['unresolved_owner_weights', 'declared_preparation_only']): _fail(path)

def _manifest_sampler_groups(value, path=()):
    if not (_type(value, 'array')): _fail(path)
    for index, item in enumerate(value): _manifest_sampler_groups_item(item, path + (index,))

def _manifest_sampler_groups_item(value, path=()):
    if not (_type(value, 'object')): _fail(path)
    if type(value) is dict and any(key not in value for key in ['name', 'sources', 'variants', 'backgrounds', 'relative_weight', 'item_ids']): _fail(path)
    for key, item in (value.items() if type(value) is dict else ()):
        if key == 'name': _nonempty_string(item, path + (key,))
        elif key == 'sources': _selection_sources(item, path + (key,))
        elif key == 'variants': _selection_variants(item, path + (key,))
        elif key == 'backgrounds': _selection_backgrounds(item, path + (key,))
        elif key == 'relative_weight': _positive_number(item, path + (key,))
        elif key == 'item_ids': _nonblank_string_list(item, path + (key,))
        else: _fail(path + (key,))

def _profiles(value, path=()):
    if not (_type(value, 'object')): _fail(path)
    if type(value) is dict and any(key not in value for key in ['schema', 'profiles', 'frontend', 'models', 'policy']): _fail(path)
    for key, item in (value.items() if type(value) is dict else ()):
        if key == 'schema': _nonblank_string(item, path + (key,))
        elif key == 'profiles': _profiles_profiles(item, path + (key,))
        elif key == 'frontend': _profiles_frontend(item, path + (key,))
        elif key == 'sources': _profiles_sources(item, path + (key,))
        elif key == 'models': _profiles_models(item, path + (key,))
        elif key == 'policy': _profiles_policy(item, path + (key,))
        elif key == 'intake_sources': _profiles_sources(item, path + (key,))
        else: _fail(path + (key,))

def _profiles_profiles(value, path=()):
    if not (_type(value, 'object')): _fail(path)
    if len(value) < 1: _fail(path)
    for key, item in (value.items() if type(value) is dict else ()):
        _bound_profile_selected(item, path + (key,))

def _bound_profile_selected(value, path=()):
    if not (_type(value, 'object')): _fail(path)
    if type(value) is dict and any(key not in value for key in ['input_shape', 'output_shape', 'dtype', 'feature_type', 'positive_history_samples', 'uncertain_history_samples', 'zero_samples_each_side', 'window_bytes', 'train_preparation_enabled']): _fail(path)
    for key, item in (value.items() if type(value) is dict else ()):
        if key == 'input_shape': _bound_profile_selected_input_shape(item, path + (key,))
        elif key == 'output_shape': _sample_interval(item, path + (key,))
        elif key == 'dtype': _nonblank_string(item, path + (key,))
        elif key == 'feature_type': _nonblank_string(item, path + (key,))
        elif key == 'positive_history_samples': _positive_integer(item, path + (key,))
        elif key == 'uncertain_history_samples': _positive_integer(item, path + (key,))
        elif key == 'zero_samples_each_side': _positive_integer(item, path + (key,))
        elif key == 'window_bytes': _positive_integer(item, path + (key,))
        elif key == 'train_preparation_enabled': _boolean(item, path + (key,))
        elif key == 'representation': _bound_profile_selected_representation(item, path + (key,))
        elif key == 'positive_window_cap_samples': _positive_integer(item, path + (key,))
        else: _fail(path + (key,))

def _bound_profile_selected_representation(value, path=()):
    if not any(_same_json(value, item) for item in REPRESENTATIONS): _fail(path)

def _bound_profile_selected_input_shape(value, path=()):
    if not (_type(value, 'array')): _fail(path)
    if len(value) < 3: _fail(path)
    if len(value) > 3: _fail(path)
    for index, item in enumerate(value): _nonnegative_integer(item, path + (index,))

def _profiles_frontend(value, path=()):
    if not (_type(value, 'object')): _fail(path)
    if type(value) is dict and any(key not in value for key in ['sample_rate_hz', 'channels', 'sample_width_bytes', 'hop_samples', 'initial_input_samples', 'steady_input_samples', 'mel_rows', 'mel_columns', 'initial_rows', 'steady_rows', 'mel_divisor', 'mel_offset', 'initial_mel_value', 'embedding_dimensions', 'source_frames', 'conservative_extra_hops']): _fail(path)
    for key, item in (value.items() if type(value) is dict else ()):
        if key == 'sample_rate_hz': _nonnegative_integer(item, path + (key,))
        elif key == 'channels': _nonnegative_integer(item, path + (key,))
        elif key == 'sample_width_bytes': _nonnegative_integer(item, path + (key,))
        elif key == 'hop_samples': _nonnegative_integer(item, path + (key,))
        elif key == 'initial_input_samples': _nonnegative_integer(item, path + (key,))
        elif key == 'steady_input_samples': _nonnegative_integer(item, path + (key,))
        elif key == 'mel_rows': _nonnegative_integer(item, path + (key,))
        elif key == 'mel_columns': _nonnegative_integer(item, path + (key,))
        elif key == 'initial_rows': _nonnegative_integer(item, path + (key,))
        elif key == 'steady_rows': _nonnegative_integer(item, path + (key,))
        elif key == 'mel_divisor': _number(item, path + (key,))
        elif key == 'mel_offset': _number(item, path + (key,))
        elif key == 'initial_mel_value': _number(item, path + (key,))
        elif key == 'embedding_dimensions': _nonnegative_integer(item, path + (key,))
        elif key == 'source_frames': _nonnegative_integer(item, path + (key,))
        elif key == 'conservative_extra_hops': _nonnegative_integer(item, path + (key,))
        else: _fail(path + (key,))

def _profiles_models(value, path=()):
    if not (_type(value, 'object')): _fail(path)
    if type(value) is dict and any(key not in value for key in ['mel', 'embedding']): _fail(path)
    for key, item in (value.items() if type(value) is dict else ()):
        if key == 'mel': _profiles_models_mel(item, path + (key,))
        elif key == 'embedding': _profiles_models_mel(item, path + (key,))
        else: _fail(path + (key,))

def _profiles_models_mel(value, path=()):
    if not (_type(value, 'object')): _fail(path)
    if type(value) is dict and any(key not in value for key in ['sha256']): _fail(path)
    for key, item in (value.items() if type(value) is dict else ()):
        if key == 'sha256': _sha256_digest(item, path + (key,))
        else: _fail(path + (key,))

def _profiles_policy(value, path=()):
    if not (_type(value, 'object')): _fail(path)
    if type(value) is dict and any(key not in value for key in ['backend_kinds', 'frozen_backend_kind', 'providers', 'weak_authorities', 'human_authority', 'max_manifest_items', 'max_source_frames', 'revocations', 'max_metadata_bytes', 'synthetic_backend_kind', 'whole_clip_authority', 'max_feature_payload_bytes', 'extraction_version', 'numerical_budgets']): _fail(path)
    for key, item in (value.items() if type(value) is dict else ()):
        if key == 'backend_kinds': _nonblank_string_list(item, path + (key,))
        elif key == 'frozen_backend_kind': _nonblank_string(item, path + (key,))
        elif key == 'providers': _nonblank_string_list(item, path + (key,))
        elif key == 'weak_authorities': _nonblank_string_list(item, path + (key,))
        elif key == 'human_authority': _nonblank_string(item, path + (key,))
        elif key == 'max_manifest_items': _nonnegative_integer(item, path + (key,))
        elif key == 'max_source_frames': _nonnegative_integer(item, path + (key,))
        elif key == 'revocations': _selection_policy_revocations(item, path + (key,))
        elif key == 'max_metadata_bytes': _nonnegative_integer(item, path + (key,))
        elif key == 'synthetic_backend_kind': _nonblank_string(item, path + (key,))
        elif key == 'whole_clip_authority': _nonblank_string(item, path + (key,))
        elif key == 'max_feature_payload_bytes': _nonnegative_integer(item, path + (key,))
        elif key == 'extraction_version': _nonnegative_integer(item, path + (key,))
        elif key == 'numerical_budgets': _profiles_policy_numerical_budgets(item, path + (key,))
        else: _fail(path + (key,))

def _profiles_policy_numerical_budgets(value, path=()):
    if not (_type(value, 'object')): _fail(path)
    for key, item in (value.items() if type(value) is dict else ()):
        if not (_format(key, 'nonblank')): _fail(path + (key,))
        _profiles_policy_numerical_budgets_item(item, path + (key,))

def _profiles_policy_numerical_budgets_item(value, path=()):
    if not (_type(value, 'object')): _fail(path)
    if type(value) is dict and any(key not in value for key in ['max_abs_embedding_difference']): _fail(path)
    for key, item in (value.items() if type(value) is dict else ()):
        if key == 'max_abs_embedding_difference': _positive_number(item, path + (key,))
        else: _fail(path + (key,))

def _positive_number(value, path=()):
    if not (_type(value, 'number')): _fail(path)
    if not value > 0: _fail(path)

def _bound_profile(value, path=()):
    if not (_type(value, 'object')): _fail(path)
    if type(value) is dict and any(key not in value for key in ['schema', 'identity', 'selected', 'frontend', 'models', 'policy']): _fail(path)
    for key, item in (value.items() if type(value) is dict else ()):
        if key == 'schema': _nonblank_string(item, path + (key,))
        elif key == 'identity': _nonblank_string(item, path + (key,))
        elif key == 'selected': _bound_profile_selected(item, path + (key,))
        elif key == 'frontend': _profiles_frontend(item, path + (key,))
        elif key == 'sources': _profiles_sources(item, path + (key,))
        elif key == 'models': _profiles_models(item, path + (key,))
        elif key == 'intake_sources': _profiles_sources(item, path + (key,))
        elif key == 'policy': _profiles_policy(item, path + (key,))
        else: _fail(path + (key,))

def _envelope(value, path=()):
    if not (_type(value, 'object')): _fail(path)
    if type(value) is dict and any(key not in value for key in ['schema', 'selection', 'source_bindings', 'source_excluded', 'plan_sha256', 'status', 'train_admitted']): _fail(path)
    for key, item in (value.items() if type(value) is dict else ()):
        if key == 'schema': _envelope_schema(item, path + (key,))
        elif key == 'selection': _manifest(item, path + (key,))
        elif key == 'source_bindings': _envelope_source_bindings(item, path + (key,))
        elif key == 'source_excluded': _envelope_source_excluded(item, path + (key,))
        elif key == 'plan_sha256': _sha256_digest(item, path + (key,))
        elif key == 'status': _selection_policy_status(item, path + (key,))
        elif key == 'train_admitted': _false(item, path + (key,))
        else: _fail(path + (key,))

def _envelope_schema(value, path=()):
    if not _same_json(value, INTAKE_DOCUMENT_SCHEMAS['envelope'][0]): _fail(path)

def _envelope_source_bindings(value, path=()):
    if not (_type(value, 'object')): _fail(path)
    if type(value) is dict and any(key not in value for key in ['authority', 'code', 'selection_profile', 'source_config', 'sources']): _fail(path)
    for key, item in (value.items() if type(value) is dict else ()):
        if key == 'authority': _recipe_document_plan_source_closure(item, path + (key,))
        elif key == 'code': _recipe_document_plan_source_closure(item, path + (key,))
        elif key == 'input_profile': _preparation_corrected_float(item, path + (key,))
        elif key == 'selection_profile': _preparation_corrected_float(item, path + (key,))
        elif key == 'source_config': _preparation_corrected_float(item, path + (key,))
        elif key == 'sources': _recipe_document_plan_source_closure(item, path + (key,))
        else: _fail(path + (key,))

def _envelope_source_excluded(value, path=()):
    if not (_type(value, 'array')): _fail(path)
    for index, item in enumerate(value): _envelope_source_excluded_item(item, path + (index,))

def _envelope_source_excluded_item(value, path=()):
    if not (_type(value, 'object')): _fail(path)
    if type(value) is dict and any(key not in value for key in ['aliases', 'background', 'base_id', 'content_authority', 'gain', 'id', 'lineage', 'occasion', 'original', 'provider', 'reason', 'renderable', 'role', 'schema', 'source', 'split', 'status', 'train_admitted', 'variant', 'voice']): _fail(path)
    for key, item in (value.items() if type(value) is dict else ()):
        if key == 'aliases': _nonblank_string_list(item, path + (key,))
        elif key == 'background': _null(item, path + (key,))
        elif key == 'base_id': _nonblank_string(item, path + (key,))
        elif key == 'content_authority': _envelope_source_excluded_item_content_authority(item, path + (key,))
        elif key == 'gain': _envelope_source_excluded_item_gain(item, path + (key,))
        elif key == 'id': _nonblank_string(item, path + (key,))
        elif key == 'lineage': _nonblank_string_list(item, path + (key,))
        elif key == 'occasion': _occasion(item, path + (key,))
        elif key == 'original': _envelope_source_excluded_item_original(item, path + (key,))
        elif key == 'provider': _nonblank_string(item, path + (key,))
        elif key == 'reason': _nonblank_string(item, path + (key,))
        elif key == 'renderable': _false(item, path + (key,))
        elif key == 'role': _nonblank_string(item, path + (key,))
        elif key == 'schema': _nonblank_string(item, path + (key,))
        elif key == 'source': _preparation_corrected_float(item, path + (key,))
        elif key == 'split': _nonblank_string(item, path + (key,))
        elif key == 'status': _envelope_source_excluded_item_status(item, path + (key,))
        elif key == 'train_admitted': _false(item, path + (key,))
        elif key == 'variant': _nonblank_string(item, path + (key,))
        elif key == 'voice': _nonblank_string(item, path + (key,))
        else: _fail(path + (key,))

def _envelope_source_excluded_item_content_authority(value, path=()):
    if not (_type(value, 'object')): _fail(path)
    if type(value) is dict and any(key not in value for key in ['decision', 'draft_samples', 'fingerprint', 'full_phrase_confirmed', 'key', 'listened_entirely', 'note']): _fail(path)
    for key, item in (value.items() if type(value) is dict else ()):
        if key == 'decision': _nonblank_string(item, path + (key,))
        elif key == 'draft_samples': _sample_interval(item, path + (key,))
        elif key == 'fingerprint': _sha256_digest(item, path + (key,))
        elif key == 'full_phrase_confirmed': _boolean(item, path + (key,))
        elif key == 'key': _nonblank_string(item, path + (key,))
        elif key == 'listened_entirely': _boolean(item, path + (key,))
        elif key == 'note': _envelope_source_excluded_item_content_authority_note(item, path + (key,))
        else: _fail(path + (key,))

def _envelope_source_excluded_item_content_authority_note(value, path=()):
    if not (_type(value, 'string')): _fail(path)

def _envelope_source_excluded_item_gain(value, path=()):
    if not (_type(value, 'object')): _fail(path)
    if type(value) is dict and any(key not in value for key in ['additional_gain_db', 'already_applied', 'locked_gain_db']): _fail(path)
    for key, item in (value.items() if type(value) is dict else ()):
        if key == 'additional_gain_db': _number(item, path + (key,))
        elif key == 'already_applied': _boolean(item, path + (key,))
        elif key == 'locked_gain_db': _number(item, path + (key,))
        else: _fail(path + (key,))

def _envelope_source_excluded_item_original(value, path=()):
    if not (_type(value, 'object')): _fail(path)
    if type(value) is dict and any(key not in value for key in ['acceptance', 'ancestry', 'channels', 'duration_seconds', 'frames', 'path', 'pcm_sha256', 'playback', 'rate', 'sha256']): _fail(path)
    for key, item in (value.items() if type(value) is dict else ()):
        if key == 'acceptance': _nonblank_string(item, path + (key,))
        elif key == 'ancestry': _original_ancestry(item, path + (key,))
        elif key == 'channels': _nonnegative_integer(item, path + (key,))
        elif key == 'duration_seconds': _number(item, path + (key,))
        elif key == 'frames': _nonnegative_integer(item, path + (key,))
        elif key == 'path': _nonblank_string(item, path + (key,))
        elif key == 'pcm_sha256': _sha256_digest(item, path + (key,))
        elif key == 'playback': _original_playback(item, path + (key,))
        elif key == 'rate': _nonnegative_integer(item, path + (key,))
        elif key == 'route': _nonblank_string(item, path + (key,))
        elif key == 'sha256': _sha256_digest(item, path + (key,))
        else: _fail(path + (key,))

def _envelope_source_excluded_item_status(value, path=()):
    if not _same_json(value, 'content_rejected'): _fail(path)

def _original_reference(value, path=()):
    if not (_type(value, 'object')): _fail(path)
    if type(value) is dict and any(key not in value for key in ['id', 'sha256']): _fail(path)
    for key, item in (value.items() if type(value) is dict else ()):
        if key == 'id': _nonblank_string(item, path + (key,))
        elif key == 'sha256': _sha256_digest(item, path + (key,))
        else: _fail(path + (key,))

def _record_binding(value, path=()):
    if not (_type(value, 'object')): _fail(path)
    if type(value) is dict and any(key not in value for key in ['id', 'sha256', 'kind', 'originals']): _fail(path)
    for key, item in (value.items() if type(value) is dict else ()):
        if key == 'id': _nonblank_string(item, path + (key,))
        elif key == 'sha256': _sha256_digest(item, path + (key,))
        elif key == 'kind': _record_binding_kind(item, path + (key,))
        elif key == 'originals': _record_binding_originals(item, path + (key,))
        else: _fail(path + (key,))

def _record_binding_kind(value, path=()):
    if not any(_same_json(value, item) for item in ['original', 'derived']): _fail(path)

def _record_binding_originals(value, path=()):
    if not (_type(value, 'array')): _fail(path)
    for index, item in enumerate(value):
        if any(_same_json(item, earlier) for earlier in value[:index]): _fail(path + (index,))
    for index, item in enumerate(value): _original_reference(item, path + (index,))

def _original_record_authority(value, path=()):
    if sum(_matches(c, value, path) for c in (_original_record_authority_rows, _original_record_authority_catalog)) != 1: _fail(path)

def _original_record_authority_rows(value, path=()):
    if not (_type(value, 'object')): _fail(path)
    if type(value) is dict and any(key not in value for key in ['schema', 'rows']): _fail(path)
    for key, item in (value.items() if type(value) is dict else ()):
        if key == 'schema': _original_record_authority_rows_schema(item, path + (key,))
        elif key == 'rows': _rows(item, path + (key,))
        else: _fail(path + (key,))

def _original_record_authority_rows_schema(value, path=()):
    if not _same_json(value, INTAKE_DOCUMENT_SCHEMAS['original_record_authority'][0]): _fail(path)

def _original_record_authority_catalog(value, path=()):
    if not (_type(value, 'object')): _fail(path)
    if type(value) is dict and any(key not in value for key in ['schema', 'catalog_binding', 'directed_bindings', 'rows', 'status', 'unknown_identities']): _fail(path)
    for key, item in (value.items() if type(value) is dict else ()):
        if key == 'schema': _original_record_authority_catalog_schema(item, path + (key,))
        elif key == 'catalog_binding': _original_record_authority_catalog_catalog_binding(item, path + (key,))
        elif key == 'directed_bindings': _original_record_authority_catalog_directed_bindings(item, path + (key,))
        elif key == 'rows': _rows(item, path + (key,))
        elif key == 'status': _nonblank_string(item, path + (key,))
        elif key == 'unknown_identities': _nonblank_string(item, path + (key,))
        else: _fail(path + (key,))

def _original_record_authority_catalog_schema(value, path=()):
    if not _same_json(value, INTAKE_DOCUMENT_SCHEMAS['original_record_authority'][1]): _fail(path)

def _original_record_authority_catalog_catalog_binding(value, path=()):
    if not (_type(value, 'object')): _fail(path)
    if type(value) is dict and any(key not in value for key in ['path', 'sha256']): _fail(path)
    for key, item in (value.items() if type(value) is dict else ()):
        if key == 'path': _nonblank_string(item, path + (key,))
        elif key == 'sha256': _sha256_digest(item, path + (key,))
        else: _fail(path + (key,))

def _original_record_authority_catalog_directed_bindings(value, path=()):
    if not (_type(value, 'array')): _fail(path)
    for index, item in enumerate(value): _original_record_authority_catalog_directed_bindings_item(item, path + (index,))

def _original_record_authority_catalog_directed_bindings_item(value, path=()):
    if not (_type(value, 'object')): _fail(path)
    if type(value) is dict and any(key not in value for key in ['id', 'identities', 'ancestors', 'non_content_group_custody', 'occasion_custody', 'source_catalog_row_sha256']): _fail(path)
    for key, item in (value.items() if type(value) is dict else ()):
        if key == 'id': _nonblank_string(item, path + (key,))
        elif key == 'identities': _nonblank_string_list(item, path + (key,))
        elif key == 'ancestors': _nonblank_string_list(item, path + (key,))
        elif key == 'non_content_group_custody': _nonblank_string_list(item, path + (key,))
        elif key == 'occasion_custody': _occasion(item, path + (key,))
        elif key == 'source_catalog_row_sha256': _sha256_digest(item, path + (key,))
        else: _fail(path + (key,))

def _derived_record_receipts(value, path=()):
    if not (_type(value, 'object')): _fail(path)
    if type(value) is dict and any(key not in value for key in ['schema', 'records']): _fail(path)
    for key, item in (value.items() if type(value) is dict else ()):
        if key == 'schema': _derived_record_receipts_schema(item, path + (key,))
        elif key == 'records': _derived_record_receipts_records(item, path + (key,))
        else: _fail(path + (key,))

def _derived_record_receipts_schema(value, path=()):
    if not _same_json(value, INTAKE_DOCUMENT_SCHEMAS['derived_record_receipts'][0]): _fail(path)

def _derived_record_receipts_records(value, path=()):
    if not (_type(value, 'array')): _fail(path)
    for index, item in enumerate(value): _derived_record_receipts_records_item(item, path + (index,))

def _derived_record_receipts_records_item(value, path=()):
    if not (_type(value, 'object')): _fail(path)
    if type(value) is dict and any(key not in value for key in ['row', 'originals']): _fail(path)
    for key, item in (value.items() if type(value) is dict else ()):
        if key == 'row': _row(item, path + (key,))
        elif key == 'originals': _derived_record_receipts_records_item_originals(item, path + (key,))
        else: _fail(path + (key,))

def _derived_record_receipts_records_item_originals(value, path=()):
    if not (_type(value, 'array')): _fail(path)
    if len(value) < 1: _fail(path)
    for index, item in enumerate(value):
        if any(_same_json(item, earlier) for earlier in value[:index]): _fail(path + (index,))
    for index, item in enumerate(value): _original_reference(item, path + (index,))

def validate_hash(value):
    _sha256_digest(value, ())

def validate_interval(value):
    _sample_interval(value, ())

def validate_occasion(value):
    _occasion(value, ())

def validate_original(value):
    _original(value, ())

def validate_preparation(value):
    _preparation(value, ())

def validate_diagnostics(value):
    _diagnostics(value, ())

def validate_gain(value):
    _gain(value, ())

def validate_suitability(value):
    _suitability(value, ())

def validate_target_absence(value):
    _target_absence(value, ())

def validate_source(value):
    _source(value, ())

def validate_prepared_object(value):
    _prepared_object(value, ())

def validate_canonical_pcm(value):
    _canonical_pcm(value, ())

def validate_canonical_float(value):
    _canonical_float(value, ())

def validate_target(value):
    _target(value, ())

def validate_recipe(value):
    _recipe(value, ())

def validate_recipe_document(value):
    _recipe_document(value, ())

def validate_row(value):
    _row(value, ())

def validate_rows(value):
    _rows(value, ())

def validate_selection(value):
    _selection(value, ())

def validate_entry(value):
    _entry(value, ())

def validate_entries(value):
    _entries(value, ())

def validate_registry(value):
    _registry(value, ())

def validate_authority(value):
    _authority(value, ())

def validate_revocation(value):
    _revocation(value, ())

def validate_selection_policy(value):
    _selection_policy(value, ())

def validate_manifest(value):
    _manifest(value, ())

def validate_profiles(value):
    _profiles(value, ())

def validate_bound_profile(value):
    _bound_profile(value, ())

def validate_envelope(value):
    _envelope(value, ())

def validate_original_reference(value):
    _original_reference(value, ())

def validate_record_binding(value):
    _record_binding(value, ())

def validate_original_record_authority(value):
    _original_record_authority(value, ())

def validate_derived_record_receipts(value):
    _derived_record_receipts(value, ())

VALIDATORS = {
    'hash': validate_hash,
    'interval': validate_interval,
    'occasion': validate_occasion,
    'original': validate_original,
    'preparation': validate_preparation,
    'diagnostics': validate_diagnostics,
    'gain': validate_gain,
    'suitability': validate_suitability,
    'target_absence': validate_target_absence,
    'source': validate_source,
    'prepared_object': validate_prepared_object,
    'canonical_pcm': validate_canonical_pcm,
    'canonical_float': validate_canonical_float,
    'target': validate_target,
    'recipe': validate_recipe,
    'recipe_document': validate_recipe_document,
    'row': validate_row,
    'rows': validate_rows,
    'selection': validate_selection,
    'entry': validate_entry,
    'entries': validate_entries,
    'registry': validate_registry,
    'authority': validate_authority,
    'revocation': validate_revocation,
    'selection_policy': validate_selection_policy,
    'manifest': validate_manifest,
    'profiles': validate_profiles,
    'bound_profile': validate_bound_profile,
    'envelope': validate_envelope,
    'original_reference': validate_original_reference,
    'record_binding': validate_record_binding,
    'original_record_authority': validate_original_record_authority,
    'derived_record_receipts': validate_derived_record_receipts,
}

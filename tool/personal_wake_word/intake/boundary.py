"""Typed metadata validation has no path effects."""

from copy import deepcopy

from ..prepared_runtime.contract import ContractError
from ..prepared_runtime.prepared_contract import reject_nonfinite
from ..document_kinds import canonical_intake_schema
from .typed_metadata import VALIDATORS, _Invalid


def validate_document(value, document_type):
    from .profile import IntakeError

    try:
        reject_nonfinite(value)
        candidate = deepcopy(value)
        def normalize(node):
            if type(node) is dict:
                if "schema" in node:
                    node["schema"] = canonical_intake_schema(node["schema"])
                for item in node.values():
                    normalize(item)
            elif type(node) is list:
                for item in node:
                    normalize(item)
        normalize(candidate)
        VALIDATORS[document_type](candidate)
    except ContractError as error:
        raise IntakeError("metadata_nonfinite:" + document_type) from error
    except (_Invalid, KeyError) as error:
        # Field paths aid diagnostics without disclosing source values or paths.
        location = ".".join(str(part) for part in error.path) if isinstance(error, _Invalid) else ""
        raise IntakeError("metadata_schema:" + document_type + ":" + location) from None

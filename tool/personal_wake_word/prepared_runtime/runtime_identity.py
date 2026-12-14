"""Attribute the executing Keras classes before consulting package inventory."""
import importlib
from importlib import metadata
from pathlib import Path
import sys

from .contract import ContractError
from .document_schema import KERAS_FRONTEND_IDENTITY

# The Keras layouts the trainer accepts. The running Layer and Model classes select one of them, so no
# environment or configuration does; an unlisted layout fails closed.
KERAS_FRONTEND_LAYOUTS = (
    {"owner_module": "tf_keras", "class_module_prefix": "tf_keras.", "distribution": "tf-keras"},
    {"owner_module": "keras", "class_module_prefix": "keras.", "distribution": "keras"},
)
# Reported separately as inventory; it never selects or identifies the executing frontend.
STANDALONE_KERAS_DISTRIBUTION = "keras"


def frontend_identity(frontend):
    """Report actual API/class origins and matching distribution, or fail closed.

    No environment flag or coinstalled package selects the owner. Importing the
    owner only after resolving both executing classes also checks object identity.
    """
    try:
        layer = frontend.layers.Layer
        model = frontend.Model
        layouts = [row for row in KERAS_FRONTEND_LAYOUTS
                   if layer.__module__.startswith(row["class_module_prefix"])
                   and model.__module__.startswith(row["class_module_prefix"])]
        if len(layouts) != 1:
            raise ContractError("keras_frontend_owner")
        layout = layouts[0]
        owner = importlib.import_module(layout["owner_module"])
        if owner.layers.Layer is not layer or owner.Model is not model:
            raise ContractError("keras_frontend_class_identity")
        package_root = Path(owner.__file__).parent
        origins = {"api_file": frontend.__file__, "owner_file": owner.__file__,
                   "layer_file": sys.modules[layer.__module__].__file__,
                   "model_file": sys.modules[model.__module__].__file__}
        if any(not isinstance(value, str) or not value or not Path(value).is_absolute()
               or not Path(value).is_relative_to(package_root) for value in origins.values()):
            raise ContractError("keras_frontend_origin")
        effective_version = metadata.version(layout["distribution"])
        if not isinstance(effective_version, str) or not effective_version.strip():
            raise ContractError("keras_frontend_version")
        # Every exposed version must agree with the distribution owning the
        # executing classes; a facade's forged scalar cannot override ownership.
        for module in (frontend, owner):
            for attribute in ("__version__", "version"):
                version = getattr(module, attribute, None)
                if callable(version):
                    version = version()
                if version is not None and version != effective_version:
                    raise ContractError("keras_frontend_version")
        try:
            standalone = metadata.version(STANDALONE_KERAS_DISTRIBUTION)
        except metadata.PackageNotFoundError:
            standalone = None
        return {"keras": effective_version,
                "keras_frontend": {**KERAS_FRONTEND_IDENTITY.fields(),
                                   "owner_module": layout["owner_module"],
                                   "distribution": layout["distribution"],
                                   "effective_version": effective_version,
                                   "layer_module": layer.__module__, "model_module": model.__module__,
                                   "owner_layer_is_effective": True, "owner_model_is_effective": True,
                                   **origins},
                "installed_distributions": {STANDALONE_KERAS_DISTRIBUTION: standalone}}
    except ContractError:
        raise
    except (AttributeError, ImportError, KeyError, TypeError, ValueError) as error:
        raise ContractError("keras_frontend_identity_unresolved") from error

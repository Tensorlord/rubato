"""Read-only JSON containers for cached metadata documents."""

from copy import deepcopy


class ReadOnlyDict(dict):
    """A dict-compatible JSON view whose contents cannot be changed."""

    def _readonly(self, *args, **kwargs):
        raise TypeError("metadata view is read-only")

    __delitem__ = __setitem__ = clear = pop = popitem = setdefault = update = _readonly
    __ior__ = _readonly

    def __deepcopy__(self, memo):
        return {deepcopy(key, memo): deepcopy(value, memo) for key, value in self.items()}


class ReadOnlyList(list):
    """A list-compatible JSON view whose contents cannot be changed."""

    def _readonly(self, *args, **kwargs):
        raise TypeError("metadata view is read-only")

    __delitem__ = __setitem__ = __iadd__ = __imul__ = append = clear = extend = insert = pop = remove = reverse = sort = (
        _readonly)

    def __deepcopy__(self, memo):
        return [deepcopy(value, memo) for value in self]


def freeze_document(value):
    if isinstance(value, dict):
        return ReadOnlyDict({key: freeze_document(child) for key, child in value.items()})
    if isinstance(value, list):
        return ReadOnlyList(freeze_document(child) for child in value)
    return value

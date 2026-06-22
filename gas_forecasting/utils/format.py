"""Utility functions for namespace formatting."""
import argparse
from typing import Any, Dict, List


def dict2namespace(d: Dict[str, Any]) -> argparse.Namespace:
    """Recursively convert a nested dictionary into an ``argparse.Namespace``.

    This function walks through all values in the input dictionary and converts
    every nested dictionary into a new ``argparse.Namespace`` object. Lists are
    also traversed recursively, so dictionaries inside lists are converted as
    well.

    Example:
        ```
        Input:
            {
                "model": {"hidden_dim": 128},
                "layers": [{"name": "encoder"}, {"name": "decoder"}]
            }

        Output:
            Namespace(
                model=Namespace(hidden_dim=128),
                layers=[Namespace(name="encoder"), Namespace(name="decoder")]
            )
        ```

    Args:
        d (Dict[str, Any]): Input dictionary to be converted.

    Returns:
        argparse.Namespace: A namespace object with the same nested structure as
            the input dictionary.
    """
    if not isinstance(d, dict):
        raise TypeError(f"`d` must be a dictionary, but got {type(d)!r}.")

    def _convert(value: Any) -> Any:
        if isinstance(value, dict):
            ns = argparse.Namespace()
            for key, nested_value in value.items():
                setattr(ns, key, _convert(nested_value))
            return ns
        if isinstance(value, list):
            return [_convert(item) for item in value]
        return value

    return _convert(d)


def namespace2dict(ns: argparse.Namespace | Dict[str, Any] | List[Any]) -> Dict[str, Any] | List[Any] | Any:
    """Recursively convert a namespace-like object into standard Python containers."""
    if isinstance(ns, argparse.Namespace):
        return {key: namespace2dict(value) for key, value in vars(ns).items()}
    if isinstance(ns, dict):
        return {key: namespace2dict(value) for key, value in ns.items()}
    if isinstance(ns, list):
        return [namespace2dict(item) for item in ns]
    return ns


def get_namespace_value(namespace: argparse.Namespace, keys: List[str]) -> Any:
    """Retrieve a nested value from a namespace using a sequence of attribute keys.

    Args:
        namespace (argparse.Namespace): Root namespace object.
        keys (list): Ordered list of attribute names describing the path.

    Returns:
        out: The value stored at the target path.
    """
    if not isinstance(namespace, argparse.Namespace):
        raise TypeError(f"`namespace` must be an argparse.Namespace, but got {type(namespace)!r}.")
    if not isinstance(keys, list) or not all(isinstance(key, str) for key in keys):
        raise TypeError("`keys` must be a list of strings.")
    if not keys:
        raise ValueError("`keys` must not be empty.")

    value: Any = namespace
    for key in keys:
        value = getattr(value, key)
    return value


def set_namespace_value(namespace: argparse.Namespace, key: str, value: Any) -> argparse.Namespace:
    """Set a nested attribute in a namespace **in place** using a dot-separated path.

    The function traverses the namespace according to the dot-separated key and
    updates the final attribute in place.

    Example:
        If ``key == "model.hidden_dim"``, then this function performs the
        equivalent of ``namespace.model.hidden_dim = value``.

    Args:
        namespace (argparse.Namespace): Root namespace object to modify.
        key (str): Dot-separated attribute path, such as ``"model.hidden_dim"``.
        value (Any): Value to assign to the target attribute.

    Returns:
        out (argparse.Namespace): The original root namespace after in-place update.
    """
    if not isinstance(namespace, argparse.Namespace):
        raise TypeError(f"`namespace` must be an argparse.Namespace, but got {type(namespace)!r}.")
    if not isinstance(key, str):
        raise TypeError(f"`key` must be a string, but got {type(key)!r}.")
    if not key or not key.strip():
        raise ValueError("`key` must be a non-empty dot-separated string.")

    keys = key.split(".")
    for part in keys:
        if not part:
            raise ValueError(f"`key` is invalid: {key!r}.")

    root = namespace
    current = namespace

    for part in keys[:-1]:
        current = getattr(current, part)

    setattr(current, keys[-1], value)
    return root

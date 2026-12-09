"""Unit tests for ``varagity.registry.Registry``, the shape every pluggable family shares."""

import pytest

from varagity.registry import Registry


class Widget:
    """A stand-in implementation; counts its instances."""

    instances = 0

    def __init__(self) -> None:
        Widget.instances += 1


class TestRegister:
    def test_files_one_instance_and_returns_the_class_unchanged(self) -> None:
        registry: Registry[Widget] = Registry("widget")
        before = Widget.instances

        decorated = registry.register("plain")(Widget)

        assert decorated is Widget
        assert Widget.instances == before + 1
        assert isinstance(registry["plain"], Widget)
        assert list(registry) == ["plain"]

    def test_a_registry_is_a_dict(self) -> None:
        registry: Registry[Widget] = Registry("widget")
        registry["direct"] = Widget()

        assert isinstance(registry, dict)
        assert registry.lookup("direct") is registry["direct"]
        del registry["direct"]
        assert registry == {}


class TestLookup:
    def test_returns_the_registered_instance(self) -> None:
        registry: Registry[Widget] = Registry("widget")
        registry.register("plain")(Widget)

        assert registry.lookup("plain") is registry["plain"]

    def test_an_unknown_name_raises_keyerror_naming_the_kind_and_the_names(self) -> None:
        registry: Registry[Widget] = Registry("widget")
        registry.register("plain")(Widget)
        registry.register("fancy")(Widget)

        with pytest.raises(KeyError) as excinfo:
            registry.lookup("missing")

        assert excinfo.value.args[0] == "Unknown widget 'missing'. Available: ['plain', 'fancy']"

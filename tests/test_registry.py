"""Entries that fail their schema are never loaded."""

import shutil
from pathlib import Path

import pytest

from sales_agent.registry import REGISTRY_DIR, RegistryError, load_registry


def copy_registry(tmp_path: Path) -> Path:
    root = tmp_path / "registry"
    shutil.copytree(REGISTRY_DIR, root)
    return root


def test_the_real_registry_loads_with_two_products_and_five_agents() -> None:
    registry = load_registry()
    assert registry.errors == []
    assert set(registry.products) == {"delivery-harness", "check-strength-audit"}
    assert set(registry.agents) == {"lead", "research", "outreach", "conversation", "pilot"}
    assert len(registry.owner.rules) >= 10


def test_a_product_that_fails_its_schema_is_skipped_and_reported(tmp_path: Path) -> None:
    root = copy_registry(tmp_path)
    (root / "products" / "broken.yaml").write_text("id: broken\nname: No claims\n", encoding="utf-8")
    registry = load_registry(root)
    assert "broken" not in registry.products
    assert any("broken.yaml" in error for error in registry.errors)


def test_a_new_product_is_a_new_file(tmp_path: Path) -> None:
    root = copy_registry(tmp_path)
    text = (root / "products" / "check-strength-audit.yaml").read_text(encoding="utf-8")
    (root / "products" / "new.yaml").write_text(
        text.replace("id: check-strength-audit", "id: new-product"), encoding="utf-8"
    )
    assert "new-product" in load_registry(root).products


def test_an_invalid_owner_stops_the_agent(tmp_path: Path) -> None:
    root = copy_registry(tmp_path)
    (root / "owner.yaml").write_text("name: x\n", encoding="utf-8")
    with pytest.raises(RegistryError):
        load_registry(root)

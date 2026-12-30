import os
from importlib.resources import files
from pathlib import Path
import pytest
from smart_data_hub import property2dataframe
from smart_data_hub.property2dataframe import combine_rock_site_property


def test_default_files_are_not_source_data():
    property_df = combine_rock_site_property()
    assert not (property_df["site"] == "default").any()


def test_default_files_are_not_source_data_through_a_symlink(tmp_path, monkeypatch):
    property_df = combine_rock_site_property()

    # reach the package through a symlinked folder, e.g. a linked home folder on a cluster
    linked_package = tmp_path / "linked_package"
    try:
        linked_package.symlink_to(Path(os.fspath(files("smart_data_hub"))), target_is_directory=True)
    except OSError:
        pytest.skip("symlinks cannot be created here")
    monkeypatch.setattr(property2dataframe, "files", lambda _package: linked_package)

    linked_property_df = combine_rock_site_property()
    assert not (linked_property_df["site"] == "default").any()
    assert sorted(linked_property_df["ID"].dropna()) == sorted(property_df["ID"].dropna())

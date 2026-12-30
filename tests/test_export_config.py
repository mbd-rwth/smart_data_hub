import sys
import pytest
import yaml
from smart_data_hub.export_data import build_site_config
from smart_data_hub.export_data import check_merge_unit_depth
from smart_data_hub.export_data import check_merge_unit_rock_prop
from smart_data_hub.export_data import check_tag_dict
from smart_data_hub.export_data import default_depth_for_merged_rock_units
from smart_data_hub.export_data import default_merge_rock_unit
from smart_data_hub.export_data import get_site_rock_layers
from smart_data_hub.export_data import main
from smart_data_hub.property2dataframe import combine_rock_site_property

SITES = ["DE_South_Claystone", "DE_North_Claystone", "DE_Rocksalt", "DE_Crystalline"]


def write_config(tmp_path, config):
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    return path


def cli_argv(config_path, tmp_path):
    return [
        "export_data",
        "--config",
        str(config_path),
        "--path_to_save_rock_yaml",
        str(tmp_path / "rock"),
        "--path_to_save_site_yaml",
        str(tmp_path / "site"),
        "--path_to_save_site_geometry",
        str(tmp_path / "geometry"),
    ]


@pytest.fixture(scope="module")
def south_claystone_df():
    property_df = combine_rock_site_property()
    return property_df.loc[property_df["site"] == "DE_South_Claystone"]


@pytest.mark.parametrize("site_name", SITES)
def test_default_settings_are_valid(site_name):
    check_merge_unit_rock_prop(default_merge_rock_unit()[site_name], get_site_rock_layers()[site_name], site_name)
    check_merge_unit_depth(default_depth_for_merged_rock_units()[site_name])


@pytest.mark.parametrize(
    ("depth_data", "message"),
    [
        ({"value": 580, "value_min": 560, "value_max": 570, "sampling_function": "generate_uniform"}, "must lie between"),
        ({"value": -85, "value_min": -60, "value_max": -110, "sampling_function": "generate_uniform"}, "must be smaller"),
        ({"value": 0, "value_std": 0, "sampling_function": "generate_norm"}, "must be positive"),
        ({"value": 0, "value_min": -10, "value_max": 10}, "no sampling_function"),
        ({"value": 0, "sampling_function": "generate_norm"}, "cannot be used"),  # value_std is missing
    ],
)
def test_invalid_depth_settings_are_rejected(depth_data, message):
    with pytest.raises(ValueError, match=message):
        check_merge_unit_depth({"Quaternary_top": depth_data})


def test_unknown_rock_layer_is_rejected():
    site_name = "DE_South_Claystone"
    with pytest.raises(ValueError, match="Opalinus_Clayy"):
        check_merge_unit_rock_prop({"Host_rock": ["Opalinus_Clayy"]}, get_site_rock_layers()[site_name], site_name)


def test_unknown_site_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="Unknown site_name"):
        build_site_config(write_config(tmp_path, {"site_name": "DE_Nowhere"}), "rock", "site", "geometry")


def test_config_settings_replace_the_defaults(tmp_path):
    merge_unit_rock_prop = {"Host_rock": ["Opalinus_Clay"]}
    merge_unit_depth = {
        "Host_rock_top": {"value": -100, "value_min": -110, "value_max": -90, "sampling_function": "generate_uniform"},
    }
    config_path = write_config(
        tmp_path,
        {
            "site_name": "DE_South_Claystone",
            "merge_unit_rock_prop": merge_unit_rock_prop,
            "merge_unit_depth": merge_unit_depth,
        },
    )
    site_config = build_site_config(config_path, "rock", "site", "geometry")
    assert site_config["merge_unit_rock_prop"] == merge_unit_rock_prop
    assert site_config["merge_unit_depth"] == merge_unit_depth


def test_cli_reports_config_errors(tmp_path, monkeypatch):
    missing = tmp_path / "missing.yaml"
    monkeypatch.setattr(sys, "argv", cli_argv(missing, tmp_path))
    with pytest.raises(SystemExit, match="Config file not found"):
        main()


@pytest.mark.parametrize(
    ("tag_dict", "message"),
    [
        ({"simplified_lithology": ["Mudstne"]}, r"unknown tag name\(s\) Mudstne \("),
        ({"simplified_lithology": ["mudstone"]}, r"unknown tag name\(s\) mudstone \("),  # tag names are case-sensitive
        ({"agency": ["BGR", "BRG"]}, r"unknown tag name\(s\) BRG \("),
        ({"ID": ["not-an-id"]}, r"unknown tag name\(s\) not-an-id$"),
        ({"lithology": ["Mudstone"]}, "unknown tag type"),
        ({"simplified_lithology": "Mudstone"}, "must be a list"),
        ({"simplified_lithology": []}, "must be a list"),
        (["Mudstone"], "must map each tag type"),
    ],
)
def test_invalid_tag_dict_is_rejected(tag_dict, message, south_claystone_df):
    with pytest.raises(ValueError, match=message):
        check_tag_dict(tag_dict, south_claystone_df, "DE_South_Claystone")


def test_known_tags_are_accepted(south_claystone_df):
    data_id = south_claystone_df["ID"].dropna().iloc[0]
    check_tag_dict(
        {"simplified_lithology": ["Mudstone"], "agency": ["BGR", "Others"], "ID": [data_id]},
        south_claystone_df,
        "DE_South_Claystone",
    )


def test_tag_dict_from_the_config_is_used(tmp_path):
    tag_dict = {"simplified_lithology": ["Mudstone"]}
    config_path = write_config(tmp_path, {"site_name": "DE_South_Claystone", "tag_dict": tag_dict})
    assert build_site_config(config_path, "rock", "site", "geometry")["tag_dict"] == tag_dict


def test_cli_stops_at_a_misspelled_tag(tmp_path, monkeypatch):
    config_path = write_config(
        tmp_path,
        {"site_name": "DE_South_Claystone", "tag_dict": {"simplified_lithology": ["Mudstne"]}},
    )
    monkeypatch.setattr(sys, "argv", cli_argv(config_path, tmp_path))
    with pytest.raises(SystemExit, match="Invalid tag_dict for site DE_South_Claystone"):
        main()
    # nothing is exported
    assert not (tmp_path / "rock").exists()

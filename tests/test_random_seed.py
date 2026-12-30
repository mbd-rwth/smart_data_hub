import re
import uuid
from importlib.resources import files
import pytest
import yaml
from smart_data_hub.add_default import add_default_df
from smart_data_hub.add_default import load_rock_property
from smart_data_hub.dataframe2yaml import export2yaml
from smart_data_hub.export_data import export_site_depth_yaml
from smart_data_hub.generate_id import get_entry_str
from smart_data_hub.generate_id import remove_random_state
from smart_data_hub.generate_id import sdh_namespace
from smart_data_hub.generate_id import seed_from_id
from smart_data_hub.merge_method import merge_property_value

ROCK_PROPERTY_DIR = files("smart_data_hub") / "dataset" / "rock_property"


def written_seed(sampled_data):
    return int(re.search(r"random_state=(\d+)\)$", sampled_data).group(1))


def check_seeds(yaml_data):
    """Check that each entry is sampled with the seed of its ID and that its ID matches its content."""
    seeds = []
    for property_name, entries in yaml_data.items():
        for entry in entries:
            sampled_data = entry["probability_distribution"]["sampled_data"]
            if not isinstance(sampled_data, str):
                continue
            assert written_seed(sampled_data) == seed_from_id(entry["tag"]["ID"])
            assert str(uuid.uuid5(sdh_namespace(), get_entry_str(entry, property_name))) == entry["tag"]["ID"]
            seeds.append(written_seed(sampled_data))
    return seeds


def test_seed_is_the_last_8_hex_digits_of_the_id():
    # a fixed number: the seed of an ID must be the same on every computer
    assert seed_from_id("f835ae38-b365-5ee0-8746-1bcd3299c967") == 0x3299C967 == 848939367


@pytest.mark.parametrize(
    "sampled_data",
    [
        "scipy.stats.uniform(loc=1, scale=2).rvs(size=10, random_state=5)",
        "scipy.stats.uniform(loc=1, scale=2).rvs(random_state=5, size=10)",
        "scipy.stats.uniform(loc=1, scale=2).rvs(size=10,  random_state = 123456)",
    ],
)
def test_id_does_not_depend_on_the_seed(sampled_data):
    assert remove_random_state(sampled_data) == "scipy.stats.uniform(loc=1, scale=2).rvs(size=10)"
    entry = {"type": "scalar", "source": "merged", "value": 2.0, "sampled_data": sampled_data}
    entry_without_seed = {**entry, "sampled_data": remove_random_state(sampled_data)}
    assert get_entry_str(entry, "density") == get_entry_str(entry_without_seed, "density")


def test_merged_entries_are_sampled_with_their_own_seed(tmp_path):
    property_df = load_rock_property([ROCK_PROPERTY_DIR / "DE_South_Claystone" / "Opalinus_Clay.yaml"])
    export2yaml(merge_property_value(add_default_df(property_df, ["Mudstone"])), tmp_path / "Host_rock.yaml")

    seeds = check_seeds(yaml.safe_load((tmp_path / "Host_rock.yaml").read_text()))

    assert len(seeds) == 8
    assert len(set(seeds)) == len(seeds)


def test_default_entries_are_sampled_with_their_own_seed():
    seeds = []
    for path in (ROCK_PROPERTY_DIR / "default").iterdir():
        if path.name.endswith(".yaml"):
            seeds += check_seeds(yaml.safe_load(path.read_text()))

    assert len(seeds) == 56
    assert len(set(seeds)) == len(seeds)


def test_each_interface_depth_is_sampled_with_its_own_seed(tmp_path):
    merge_unit_depth = {
        "Top": {"value": 570, "value_min": 560, "value_max": 580, "sampling_function": "generate_uniform"},
        "Bottom": {"value": 470, "value_min": 460, "value_max": 480, "sampling_function": "generate_uniform"},
    }
    export_site_depth_yaml(merge_unit_depth, tmp_path)

    seeds = check_seeds(yaml.safe_load((tmp_path / "rock_interface.yaml").read_text()))

    assert len(seeds) == 2
    assert len(set(seeds)) == len(seeds)

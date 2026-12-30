"""Script to read a site configuration YAML file.

Usage:
    python read_site_config.py --config path/to/site_config.yaml \
        --path_to_save_rock_yaml output/DE_South_Claystone/rock_data \
        --path_to_save_site_yaml output/DE_South_Claystone/site_data \
        --path_to_save_site_geometry output/DE_South_Claystone/geometry
"""

import argparse
import os
import sys
from importlib.resources import files
from pathlib import Path
import pandas as pd
import yaml
import numpy as np
import uuid
import scipy
from smart_data_hub.add_default import add_default_df
from smart_data_hub.data_tagging import available_tags_types
from smart_data_hub.data_tagging import filter_tagged_data
from smart_data_hub.data_tagging import get_tag_names
from smart_data_hub.data_tagging import get_tagged_data_mask
from smart_data_hub.dataframe2yaml import export2yaml
from smart_data_hub.merge_method import merge_property_value
from smart_data_hub.merge_method import (
    generate_lognorm,
    generate_norm,
    generate_PERT,
    generate_truncnorm,
    generate_uniform,
)
from smart_data_hub.merge_method import format_number_adaptive
from smart_data_hub.load_path import get_path_in_dir
from smart_data_hub.property2dataframe import combine_rock_site_property
from smart_data_hub.property2dataframe import load_site_property
from smart_data_hub.generate_id import sdh_namespace
from smart_data_hub.generate_id import get_entry_str
from smart_data_hub.generate_id import seed_from_id
from smart_data_hub.dataframe2yaml import convert_to_flow_sequence


def default_merge_rock_unit():
    """The default method for merging site units.

    Returns:
        dict: default merged units
    """
    return {
        "DE_South_Claystone": {
            "Quaternary": ["Quaternary"],
            "Tertiary": ["Tertiary"],
            "Jurassic_Upper": ["Jurassic_Upper"],
            "Jurassic_Middle": [
                "Jurassic_Middle_sequence1",
                "Jurassic_Middle_sequence2",
            ],
            "Host_rock": ["Opalinus_Clay"],
            "Jurassic_Lower": ["Jurassic_Lower_sequence1", "Jurassic_Lower_sequence2"],
            "Keuper": ["Keuper_sequence1", "Keuper_sequence2", "Keuper_sequence3"],
            "Muschelkalk": [
                "Muschelkalk_Upper",
                "Muschelkalk_Middle",
                "Muschelkalk_Lower",
            ],
            "basement": ["Muschelkalk_Lower"],
        },
        "DE_North_Claystone": {
            "Quaternary": ["Quaternary"],
            "Albian": ["Albian"],
            "Aptian": ["Aptian"],
            "Host_rock": ["Barremian", "Hauterivian"],
            "Valanginian_Wealden": ["Valanginian", "Wealden"],
            "Jurassic_Upper": ["Jurassic_Upper"],
            "Jurassic_Middle": ["Jurassic_Middle"],
            "Jurassic_Lower": ["Jurassic_Lower"],
            "Keuper": ["Keuper"],
            "Buntsandstein_Muschelkalk": ["Buntsandstein_Muschelkalk", "Buntsandstein"],
            "Zechstein": ["Zechstein"],
            "basement": ["Zechstein"],
        },
        "DE_Rocksalt": {
            "Quaternary": ["Quaternary"],
            "Tertiary": ["Tertiary"],
            "Buntsandstein": ["Buntsandstein"],
            "Host_rock": [
                "Aller",
                "Leine_Anhydritmittelsalz",
                "Leine_Potash",
                "Leine_Rocksalt",
                "Leine_Hauptanhydrit",
                "Strassfurt_Potash",
                "Strassfurt_Rocksalt",
                "Stassfurt_Anhydrite_Carbonate",
            ],
            "Rotliegend": ["Rotliegend"],
            "basement": ["Rotliegend"],
        },
        "DE_Crystalline": {
            "Quaternary": ["Quaternary"],
            "Muschelkalk": ["Muschelkalk"],
            "Buntsandstein": ["Buntsandstein"],
            "Zechstein": [
                "Zechstein_Rocksalt",
                "Zechstein_Potash",
                "Zechstein_Anhydrite",
            ],
            "Host_rock": ["Granite"],
            "basement": ["Granite"],
        },
    }


def default_depth_for_merged_rock_units():
    """Create a dictionary for default depth of merged units.

    Returns:
        dict: default depth of merged units.
    """
    return {
        "DE_South_Claystone": {
            "Quaternary_top": {
                "value": 570,
                "value_min": 560,
                "value_max": 580,
                "sampling_function": "generate_uniform",
            },
            "Quaternary_bottom": {
                "value": 515,
                "value_min": 505,
                "value_max": 525,
                "sampling_function": "generate_uniform",
            },
            "Tertiary_bottom": {
                "value": 475,
                "value_min": 465,
                "value_max": 485,
                "sampling_function": "generate_uniform",
            },
            "Jurassic_Upper_bottom": {
                "value": 0.0,
                "value_min": -10.0,
                "value_max": 10.0,
                "sampling_function": "generate_uniform",
            },
            "Jurassic_Middle_bottom": {
                "value": -85.0,
                "value_min": -110.0,
                "value_max": -60.0,
                "sampling_function": "generate_uniform",
            },
            "Host_rock_bottom": {
                "value": -260.0,
                "value_min": -285.0,
                "value_max": -235.0,
                "sampling_function": "generate_uniform",
            },
            "Jurassic_Lower_bottom": {
                "value": -400.0,
                "value_min": -425.0,
                "value_max": -375.0,
                "sampling_function": "generate_uniform",
            },
            "Keuper_bottom": {
                "value": -575.0,
                "value_min": -600.0,
                "value_max": -550.0,
                "sampling_function": "generate_uniform",
            },
            "Muschelkalk_bottom": {
                "value": -800.0,
                "value_min": -825.0,
                "value_max": -775.0,
                "sampling_function": "generate_uniform",
            },
            "basement_bottom": {
                "value": -1000.0,
                "value_min": -1025.0,
                "value_max": -975.0,
                "sampling_function": "generate_uniform",
            },
        },
        "DE_North_Claystone": {
            "Quaternary_top": {
                "value": 0.0,
                "value_min": -10.0,
                "value_max": 10.0,
                "sampling_function": "generate_uniform",
            },
            "Quaternary_bottom": {
                "value": -50.0,
                "value_min": -60.0,
                "value_max": -40.0,
                "sampling_function": "generate_uniform",
            },
            "Albian_bottom": {
                "value": -100.0,
                "value_min": -110.0,
                "value_max": -90.0,
                "sampling_function": "generate_uniform",
            },
            "Aptian_bottom": {
                "value": -400.0,
                "value_min": -415.0,
                "value_max": -385.0,
                "sampling_function": "generate_uniform",
            },
            "Host_rock_bottom": {
                "value": -525.0,
                "value_min": -540.0,
                "value_max": -510.0,
                "sampling_function": "generate_uniform",
            },
            "Valanginian_Wealden_bottom": {
                "value": -650.0,
                "value_min": -675.0,
                "value_max": -625.0,
                "sampling_function": "generate_uniform",
            },
            "Jurassic_Upper_bottom": {
                "value": -800.0,
                "value_min": -825.0,
                "value_max": -775.0,
                "sampling_function": "generate_uniform",
            },
            "Jurassic_Middle_bottom": {
                "value": -900.0,
                "value_min": -925.0,
                "value_max": -875.0,
                "sampling_function": "generate_uniform",
            },
            "Jurassic_Lower_bottom": {
                "value": -1000.0,
                "value_min": -1025.0,
                "value_max": -975.0,
                "sampling_function": "generate_uniform",
            },
            "Keuper_bottom": {
                "value": -1100.0,
                "value_min": -1125.0,
                "value_max": -1075.0,
                "sampling_function": "generate_uniform",
            },
            "Buntsandstein_Muschelkalk_bottom": {
                "value": -1500.0,
                "value_min": -1525.0,
                "value_max": -1475.0,
                "sampling_function": "generate_uniform",
            },
            "Zechstein_bottom": {
                "value": -1600.0,
                "value_min": -1625.0,
                "value_max": -1575.0,
                "sampling_function": "generate_uniform",
            },
            "basement_bottom": {
                "value": -1800.0,
                "value_min": -1900.0,
                "value_max": -1700.0,
                "sampling_function": "generate_uniform",
            },
        },
        "DE_Rocksalt": {
            "Quaternary_top": {
                "value": 0.0,
                "value_min": -10.0,
                "value_max": 10.0,
                "sampling_function": "generate_uniform",
            },
            "Quaternary_bottom": {
                "value": -50.0,
                "value_min": -60.0,
                "value_max": -40.0,
                "sampling_function": "generate_uniform",
            },
            "Tertiary_bottom": {
                "value": -220.0,
                "value_min": -245.0,
                "value_max": -195.0,
                "sampling_function": "generate_uniform",
            },
            "Buntsandstein_bottom": {
                "value": -1215.0,
                "value_min": -1240.0,
                "value_max": -1190.0,
                "sampling_function": "generate_uniform",
            },
            "Host_rock_bottom": {
                "value": -1390.0,
                "value_min": -1415.0,
                "value_max": -1365.0,
                "sampling_function": "generate_uniform",
            },
            "Rotliegend_bottom": {
                "value": -1500.0,
                "value_min": -1525.0,
                "value_max": -1475.0,
                "sampling_function": "generate_uniform",
            },
            "basement_bottom": {
                "value": -1800.0,
                "value_min": -1900.0,
                "value_max": -1700.0,
                "sampling_function": "generate_uniform",
            },
        },
        "DE_Crystalline": {
            "Quaternary_top": {
                "value": 0.0,
                "value_min": -10.0,
                "value_max": 10.0,
                "sampling_function": "generate_uniform",
            },
            "Quaternary_bottom": {
                "value": -50.0,
                "value_min": -60.0,
                "value_max": -40.0,
                "sampling_function": "generate_uniform",
            },
            "Muschelkalk_bottom": {
                "value": -100.0,
                "value_min": -110.0,
                "value_max": -90.0,
                "sampling_function": "generate_uniform",
            },
            "Buntsandstein_bottom": {
                "value": -400.0,
                "value_min": -415.0,
                "value_max": -385.0,
                "sampling_function": "generate_uniform",
            },
            "Zechstein_bottom": {
                "value": -1000.0,
                "value_min": -1025.0,
                "value_max": -975.0,
                "sampling_function": "generate_uniform",
            },
            "Host_rock_bottom": {
                "value": -1175.0,
                "value_min": -1200.0,
                "value_max": -1150.0,
                "sampling_function": "generate_uniform",
            },
            "basement_bottom": {
                "value": -1800.0,
                "value_min": -1900.0,
                "value_max": -1700.0,
                "sampling_function": "generate_uniform",
            },
        },
    }


def export_site_merged_rock_units_yaml(
    site_name,
    merge_unit_rock_prop,
    tag_dict,
    sampling_functions_by_property,
    path_to_save_rock_yaml,
) -> None:
    """Export merged rock-unit property data for a site to YAML files.

    Args:
        site_name (str): Name of the site.
        merge_unit_rock_prop (dict[str, list[str]]): Mapping of merged unit to the rock layers that should be combined.
        tag_dict (dict[str, list[str]]): Tag filters applied to the site data.
        sampling_functions_by_property (dict[str, callable]): Mapping of property
            names to desired sampling functions.
        path_to_save_rock_yaml (str): The path to save the output YAML files.
    """
    # get all rock properties for all sites
    df1 = combine_rock_site_property()
    # filter the data for the specific site

    df2 = df1.loc[df1["site"] == site_name]
    for merge_unit, rock_layers in merge_unit_rock_prop.items():
        # merge rock layers
        df3 = df2[df2["rock_layer"].isin(rock_layers)]
        df4 = df3.copy()
        if tag_dict is not None:
            # filter the data based on tags
            df4 = filter_tagged_data(df3, tag_dict)
        # add default data based on the litholgies for the merged rock unit
        lithologies = list(
            {
                lith
                for liths_ls in df3["layer_simplified_lithology"]
                for lith in liths_ls
            }
        )
        df5 = add_default_df(df4, lithologies)
        # merge the rock property data for the merged unit
        df6 = merge_property_value(
            df5,
            source_type="merged",
            sampling_functions_by_property=sampling_functions_by_property,
        )

        export2yaml(df6, f"{path_to_save_rock_yaml}/{merge_unit}.yaml")


def export_site_merged_yaml(
    site_name, merge_unit_rock_prop, path_to_save_site_yaml
) -> None:
    """Build and export a merged YAML file describing a geological site's layers.

    Args:
        site_name (str): Name of the site.
        merge_unit_rock_prop (dict[str, list[str]]): Mapping of merged unit to the rock layers that should be combined.
        path_to_save_site_yaml (str): Directory path where the resulting YAML file will be saved.
    """
    # get all rock properties for all sites
    df1 = combine_rock_site_property()

    sub = df1[df1["name"] == site_name]
    if sub.empty:
        sub = df1[df1["site"] == site_name]

    site_name = sub["name"].iloc[0] if not sub.empty else site_name
    site_description = sub["site_description"].iloc[0] if not sub.empty else ""

    yaml_dict = {"name": site_name, "description": site_description}

    for sub_key, layer_list in merge_unit_rock_prop.items():
        sources, lithologies = [], []
        for layer in layer_list:
            rows = sub[sub["rock_layer"] == layer]
            if rows.empty:
                continue
            src = rows["layer_source"].iloc[0]
            if pd.notna(src) and src not in sources:
                sources.append(src)
            for l in rows["layer_simplified_lithology"].iloc[0]:
                if l not in lithologies:
                    lithologies.append(l)

        yaml_dict[sub_key] = {
            "source": sources[0] if len(sources) == 1 else sources,
            "simplified_lithology": lithologies,
        }

    with open(f"{path_to_save_site_yaml}/{site_name}.yaml", "w") as f:
        yaml.dump(yaml_dict, f, sort_keys=False, default_flow_style=None)


DISTRIBUTION_NAMES = {
    "generate_uniform": "uniform",
    "generate_norm": "normal",
    "generate_truncnorm": "truncated normal",
    "generate_lognorm": "log-normal",
    "generate_PERT": "PERT",
}


def export_site_depth_yaml(merge_unit_depth, path_to_save_site_geometry) -> None:
    """Export a YAML file describing the depths of a geological site's layers.

    Args:
        merge_unit_depth (dict[str, float]): Mapping of merged unit to the depth.
        path_to_save_site_geometry (str): Directory path where the resulting YAML file will be saved.
    """

    all_sampled_depth_date = {}
    for rock_interface, depth_data in merge_unit_depth.items():
        sampling_function = eval(depth_data["sampling_function"])
        sampling_dist_str = sampling_function(as_string=True, **depth_data)
        # the random_state is added once the ID is made, because it is derived from the ID
        samples_string = sampling_dist_str + ".rvs(size=1000000)"

        sampling_dist = sampling_function(as_string=False, **depth_data)
        dist_min, dist_max = sampling_dist.support()

        sampled_depth_date = {}
        sampled_depth_date["source"] = "merged"
        sampled_depth_date["type"] = "scalar"
        sampled_depth_date["value"] = format_number_adaptive(
            depth_data.get("value", sampling_dist.mean())
        )
        sampled_depth_date["value_min"] = format_number_adaptive(
            depth_data.get("value_min", dist_min)
        )
        sampled_depth_date["value_max"] = format_number_adaptive(
            depth_data.get("value_max", dist_max)
        )
        sampled_depth_date["value_std"] = format_number_adaptive(
            depth_data.get("value_std", sampling_dist.std())
        )
        sampled_depth_date["probability_distribution"] = {}
        sampled_depth_date["probability_distribution"]["sample_size"] = int(1000000)
        sampled_depth_date["probability_distribution"]["sampled_data"] = samples_string
        sampled_depth_date["unit_str"] = "m"
        sampled_depth_date["unit_base"] = convert_to_flow_sequence(
            [0, 1, 0, 0, 0, 0, 0]
        )
        distribution_name = DISTRIBUTION_NAMES.get(
            depth_data["sampling_function"], depth_data["sampling_function"]
        )
        sampled_depth_date["description"] = (
            f"A {distribution_name} distribution fitted from the given data values."
        )
        sampled_depth_date["tag"] = {"ID": None}

        SDH_NAMESPACE = sdh_namespace()
        sampled_depth_date["tag"]["ID"] = str(
            uuid.uuid5(SDH_NAMESPACE, get_entry_str(sampled_depth_date, rock_interface))
        )
        # sample each interface with its own seed, so the depths of different interfaces are independent
        seed = seed_from_id(sampled_depth_date["tag"]["ID"])
        sampled_depth_date["probability_distribution"]["sampled_data"] = (
            f"{sampling_dist_str}.rvs(size=1000000, random_state={seed})"
        )

        all_sampled_depth_date[rock_interface] = [sampled_depth_date]

    with open(
        os.path.join(path_to_save_site_geometry, "rock_interface.yaml"), "w"
    ) as f:
        yaml.safe_dump(all_sampled_depth_date, f, sort_keys=False)


REQUIRED_FIELDS = [
    "site_name",
]


def parse_args():

    parser = argparse.ArgumentParser(
        description="Read a site configuration YAML file.",
    )

    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to the site configuration YAML file.",
    )
    parser.add_argument(
        "--path_to_save_rock_yaml",
        type=str,
        required=True,
        help="Output directory for the merged rock property YAML files.",
    )
    parser.add_argument(
        "--path_to_save_site_yaml",
        type=str,
        required=True,
        help="Output directory for the generated site YAML file (a summary of rock unit lithologies).",
    )
    parser.add_argument(
        "--path_to_save_site_geometry",
        type=str,
        required=True,
        help="Output directory for the generated site geometry file.",
    )

    return parser.parse_args()


def load_site_yaml_config(config_path):
    """Load a YAML configuration file.

    Args:
        config_path (str): Path to the input YAML configuration file

    Raises:
        FileNotFoundError: not found message.
        ValueError: empty config file message.

    Returns:
        dict: configuration dictionary.
    """
    config_path = Path(config_path)
    if not config_path.exists():
        msg = f"Config file not found: {config_path}"
        raise FileNotFoundError(msg)

    with open(config_path, encoding="utf-8") as f:
        config = yaml.safe_load(f)

    if config is None:
        msg = f"Config file is empty: {config_path}"
        raise ValueError(msg)

    return config


def validate_config(config) -> None:
    """Validate that all required fields are present in the config.

    Args:
        config (dict): configuration dictionary

    Raises:
        ValueError: missing required field message.
    """
    if not isinstance(config, dict):
        msg = "The config file must contain key: value settings, e.g. 'site_name: DE_South_Claystone'"
        raise ValueError(msg)
    missing = [field for field in REQUIRED_FIELDS if field not in config]
    if missing:
        msg = f"Missing required config field(s): {missing}"
        raise ValueError(msg)


def get_site_rock_layers():
    """Get the rock layers of every site in the dataset.

    Returns:
        dict[str, list[str]]: rock layer names for each site name.
    """
    site_path = files("smart_data_hub") / "dataset" / "site"
    yaml_site_paths = [path for path in get_path_in_dir(site_path) if path.endswith(".yaml")]
    site_df = load_site_property(yaml_site_paths)
    return {site: list(layers) for site, layers in site_df.groupby("site", sort=False)["rock_layer"]}


def check_merge_unit_rock_prop(merge_unit_rock_prop, site_rock_layers, site_name) -> None:
    """Check that every merged unit lists rock layers that exist for the site.

    Args:
        merge_unit_rock_prop (dict[str, list[str]]): Mapping of merged unit to the rock layers that should be combined.
        site_rock_layers (list[str]): rock layers of the site.
        site_name (str): Name of the site.

    Raises:
        ValueError: a merged unit is not a list, or names rock layers that the site does not have.
    """
    if not isinstance(merge_unit_rock_prop, dict):
        msg = "merge_unit_rock_prop must map each merged unit to a list of rock layers"
        raise ValueError(msg)
    problems = []
    for merge_unit, rock_layers in merge_unit_rock_prop.items():
        if not isinstance(rock_layers, list):
            problems.append(f"{merge_unit}: must be a list of rock layers")
            continue
        unknown = [rock_layer for rock_layer in rock_layers if rock_layer not in site_rock_layers]
        if unknown:
            problems.append(f"{merge_unit}: unknown rock layer(s) {', '.join(map(str, unknown))}")
    if problems:
        msg = (
            f"Invalid merge_unit_rock_prop for site {site_name}:\n  "
            + "\n  ".join(problems)
            + f"\nRock layers of this site: {', '.join(site_rock_layers)}"
        )
        raise ValueError(msg)


def check_tag_dict(tag_dict, site_property_df, site_name) -> None:
    """Check that every tag name in tag_dict matches some rock property data of the site.

    Args:
        tag_dict (dict[str, list[str]] | None): Tag filters applied to the site data.
        site_property_df (pd.DataFrame): rock property data of the site.
        site_name (str): Name of the site.

    Raises:
        ValueError: tag_dict is not a mapping, or names tag types or tag names that no data of the site has.
    """
    if tag_dict is None:
        return
    if not isinstance(tag_dict, dict):
        msg = "tag_dict must map each tag type to a list of tag names"
        raise ValueError(msg)
    problems = []
    for tag_type, tag_names in tag_dict.items():
        if tag_type not in site_property_df.columns:
            problems.append(f"{tag_type}: unknown tag type, use e.g. {', '.join(available_tags_types)}")
            continue
        if not isinstance(tag_names, list) or not tag_names:
            problems.append(f"{tag_type}: must be a list of at least one tag name")
            continue
        unknown = [
            tag_name
            for tag_name in tag_names
            if not get_tagged_data_mask(site_property_df, tag_type, [tag_name]).any()
        ]
        if unknown:
            known = ""
            if tag_type in available_tags_types:
                known = f" (tag names of this site: {', '.join(sorted(get_tag_names(site_property_df[tag_type])))})"
            problems.append(f"{tag_type}: unknown tag name(s) {', '.join(map(str, unknown))}{known}")
    if problems:
        msg = f"Invalid tag_dict for site {site_name}:\n  " + "\n  ".join(problems)
        raise ValueError(msg)


def check_merge_unit_depth(merge_unit_depth) -> None:
    """Check the depth settings of every rock interface before anything is exported.

    Each interface needs a sampling function, value_min < value_max, value_min < value < value_max
    and a positive value_std (where these are given), and the sampling function must give a
    distribution with a finite mean and standard deviation.

    Args:
        merge_unit_depth (dict[str, dict]): Mapping of rock interface to its depth settings.

    Raises:
        ValueError: lists every interface whose settings are invalid.
    """
    if not isinstance(merge_unit_depth, dict):
        msg = "merge_unit_depth must map each rock interface to its depth settings"
        raise ValueError(msg)
    problems = []
    for rock_interface, depth_data in merge_unit_depth.items():
        if not isinstance(depth_data, dict) or "sampling_function" not in depth_data:
            problems.append(f"{rock_interface}: no sampling_function given")
            continue
        value = depth_data.get("value")
        value_min = depth_data.get("value_min")
        value_max = depth_data.get("value_max")
        value_std = depth_data.get("value_std")
        if value_min is not None and value_max is not None and not value_min < value_max:
            problems.append(f"{rock_interface}: value_min ({value_min}) must be smaller than value_max ({value_max})")
        elif value is not None and (
            (value_min is not None and not value_min < value) or (value_max is not None and not value < value_max)
        ):
            problems.append(
                f"{rock_interface}: value ({value}) must lie between "
                f"value_min ({value_min}) and value_max ({value_max})",
            )
        elif value_std is not None and not value_std > 0:
            problems.append(f"{rock_interface}: value_std ({value_std}) must be positive")
        else:
            sampling_function_name = depth_data["sampling_function"]
            try:
                sampling_dist = eval(sampling_function_name)(as_string=False, **depth_data)
                finite = np.isfinite(sampling_dist.mean()) and np.isfinite(sampling_dist.std())
            except (NameError, SyntaxError, TypeError, ValueError, ArithmeticError) as e:
                problems.append(f"{rock_interface}: {sampling_function_name} cannot be used with these settings ({e})")
            else:
                if not finite:
                    problems.append(
                        f"{rock_interface}: {sampling_function_name} gives no finite mean and standard deviation",
                    )
    if problems:
        msg = "Invalid merge_unit_depth:\n  " + "\n  ".join(problems)
        raise ValueError(msg)


def build_site_config(
    config_path,
    path_to_save_rock_yaml,
    path_to_save_site_yaml,
    path_to_save_site_geometry,
):
    """Load and validate, a site configuration file. Save rock, site, geometry data with output paths given via CLI.

    Args:
        config_path (str): path to the configuration file.
        path_to_save_rock_yaml (str): output directory for the merged rock property YAML files.
        path_to_save_site_yaml (str): output directory for the generated site YAML file.
        path_to_save_site_geometry (str): output directory for the generated site geometry file.

    Returns:
        dict: configuration dictionary with output paths given via CLI.
    """
    raw_config = load_site_yaml_config(config_path)
    validate_config(raw_config)

    site_name = raw_config["site_name"]
    site_rock_layers = get_site_rock_layers()
    if site_name not in site_rock_layers:
        msg = f"Unknown site_name '{site_name}'. Available sites: {', '.join(sorted(site_rock_layers))}"
        raise ValueError(msg)

    # use the built-in defaults only for settings the config does not give
    merge_unit_rock_prop = raw_config.get("merge_unit_rock_prop")
    if merge_unit_rock_prop is None:
        merge_unit_rock_prop = default_merge_rock_unit().get(site_name)
    merge_unit_depth = raw_config.get("merge_unit_depth")
    if merge_unit_depth is None:
        merge_unit_depth = default_depth_for_merged_rock_units().get(site_name)
    for setting, value in [("merge_unit_rock_prop", merge_unit_rock_prop), ("merge_unit_depth", merge_unit_depth)]:
        if value is None:
            msg = f"There is no default {setting} for site {site_name}; add {setting} to the config file"
            raise ValueError(msg)
    check_merge_unit_rock_prop(merge_unit_rock_prop, site_rock_layers[site_name], site_name)
    check_merge_unit_depth(merge_unit_depth)
    tag_dict = raw_config.get("tag_dict")
    if tag_dict is not None:
        property_df = combine_rock_site_property()
        check_tag_dict(tag_dict, property_df.loc[property_df["site"] == site_name], site_name)

    sampling_functions_by_property_dict = raw_config.get(
        "sampling_functions_by_property"
    )

    if sampling_functions_by_property_dict is not None:
        sampling_functions_by_property = {
            prop: eval(func)
            for prop, func in raw_config["sampling_functions_by_property"].items()
        }
    else:
        sampling_functions_by_property = None

    return {
        "site_name": raw_config["site_name"],
        "tag_dict": tag_dict,
        "sampling_functions_by_property": sampling_functions_by_property,
        "merge_unit_rock_prop": merge_unit_rock_prop,
        "merge_unit_depth": merge_unit_depth,
        "path_to_save_rock_yaml": path_to_save_rock_yaml,
        "path_to_save_site_yaml": path_to_save_site_yaml,
        "path_to_save_site_geometry": path_to_save_site_geometry,
    }


def main() -> None:
    args = parse_args()
    try:
        site_config = build_site_config(
            args.config,
            args.path_to_save_rock_yaml,
            args.path_to_save_site_yaml,
            args.path_to_save_site_geometry,
        )
    except (FileNotFoundError, ValueError) as e:
        sys.exit(f"Error: {e}")

    for path_key in [
        "path_to_save_rock_yaml",
        "path_to_save_site_yaml",
        "path_to_save_site_geometry",
    ]:
        Path(site_config[path_key]).mkdir(parents=True, exist_ok=True)

    site_name = site_config["site_name"]
    tag_dict = site_config["tag_dict"]
    sampling_functions_by_property = site_config["sampling_functions_by_property"]
    merge_unit_rock_prop = site_config["merge_unit_rock_prop"]
    merge_unit_depth = site_config["merge_unit_depth"]

    path_to_save_rock_yaml = site_config["path_to_save_rock_yaml"]
    path_to_save_site_yaml = site_config["path_to_save_site_yaml"]
    path_to_save_site_geometry = site_config["path_to_save_site_geometry"]

    export_site_merged_rock_units_yaml(
        site_name,
        merge_unit_rock_prop,
        tag_dict,
        sampling_functions_by_property,
        path_to_save_rock_yaml,
    )
    export_site_merged_yaml(site_name, merge_unit_rock_prop, path_to_save_site_yaml)
    export_site_depth_yaml(merge_unit_depth, path_to_save_site_geometry)


if __name__ == "__main__":
    main()

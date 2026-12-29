import pandas as pd
import pytest
from smart_data_hub.SmartGUI import create_stratigraphic_table
from smart_data_hub.SmartGUI import filter_table_df
from smart_data_hub.SmartGUI import hex_colors
from smart_data_hub.SmartGUI import split_filter_part


@pytest.mark.parametrize(
    ("filter_part", "expected"),
    [
        ('{description} scontains "claystone formation"', ("description", "contains", "claystone formation")),
        ('{description} scontains "Middle Barremian"', ("description", "contains", "Middle Barremian")),
        ("{description} contains Middle", ("description", "contains", "Middle")),
        ("{value} scontains 2100", ("value", "contains", "2100")),
        ("{agency} s= BGR", ("agency", "eq", "BGR")),
        ("{agency} != BGR", ("agency", "ne", "BGR")),
        ("{value} s>= 1000", ("value", "ge", 1000.0)),
        ("{value} lt 5", ("value", "lt", 5.0)),
        ("{description} is blank", (None, None, None)),
    ],
)
def test_split_filter_part(filter_part, expected):
    assert tuple(split_filter_part(filter_part)) == expected


@pytest.fixture
def table_df():
    # cells as the GUI holds them after str2list: tag and unit columns are lists
    return pd.DataFrame(
        {
            "property": ["density", "porosity", "density", "thermal_conductivity"],
            "value": [2100.0, 0.12, "scipy.stats.norm(2400, 50)", None],
            "agency": [["BGR"], ["BGR", "GRS"], ["BfS/BGE"], None],
            "unit_base": [[-3, 1, 0, 0, 0, 0, 0], None, [-3, 1, 0, 0, 0, 0, 0], [1, 1, -3, 0, -1, 0, 0]],
            "description": ["Middle Barremian claystone", "sandstone in Allertal zone", "claystone formation", None],
        },
    )


@pytest.mark.parametrize(
    ("query", "expected_rows"),
    [
        ('{description} scontains "claystone formation"', [2]),
        ('{description} scontains "sandstone in Allertal zone"', [1]),
        ("{value} scontains 2100", [0]),
        ("{unit_base} scontains -3", [0, 2, 3]),
        ("{unit_base} scontains m", []),
        ("{agency} scontains BGE", [2]),
        ("{agency} s= BGR", [0]),
        ("{agency} s!= BGR", [1, 2, 3]),
        ("{value} s> 1000", [0]),
        ("{location} scontains Germany", []),  # a column the table does not have, e.g. after Merge Data
        ("{agency} scontains BGR && {property} scontains density", [0]),
    ],
)
def test_filter_table_df(table_df, query, expected_rows):
    assert list(filter_table_df(query, table_df).index) == expected_rows


def test_layer_outside_the_chart_gets_its_parent_colour():
    strata = [["Phanerozoic", "Cenozoic", "Quaternary"], ["Phanerozoic", "Cenozoic", "Tertiary"]]
    _, colors = create_stratigraphic_table(strata, ["", ""])
    assert colors["Phanerozoic-Cenozoic-Tertiary"] == hex_colors["Phanerozoic-Cenozoic"]

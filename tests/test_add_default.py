from importlib.resources import files
import pandas as pd
from smart_data_hub.add_default import add_default_df
from smart_data_hub.add_default import find_missing_properties
from smart_data_hub.add_default import load_rock_property


def test_add_default():

    property_df = load_rock_property(
        [files("smart_data_hub") / "dataset" / "rock_property" / "DE_South_Claystone" / "Muschelkalk_Middle.yaml"],
    )
    lithologies = ["Rocksalt", "Mudstone"]
    add_default_property_df = add_default_df(property_df, lithologies)

    # check if there are still missing properties
    missing = add_default_property_df.loc[add_default_property_df["ID"].isna()]
    assert missing.empty, f"add_default_df did not fill all missing IDs. Rows with missing ID:\n{missing}"


def rock_property_df(site, layers):
    return load_rock_property(
        [files("smart_data_hub") / "dataset" / "rock_property" / site / f"{layer}.yaml" for layer in layers],
    )


def test_add_default_keeps_measurements_next_to_an_empty_entry():
    # Zechstein.yaml has two measured hydraulic_conductivity entries; add an empty entry next to them
    property_df = rock_property_df("DE_North_Claystone", ["Zechstein"])
    measured_ids = set(property_df["ID"].dropna())
    empty_entry = {"site": "DE_North_Claystone", "rock_layer": "Zechstein", "property": "hydraulic_conductivity", "ID": None}
    property_df = pd.concat([property_df, pd.DataFrame([empty_entry])], ignore_index=True)

    add_default_property_df = add_default_df(property_df, ["Rocksalt"])

    assert measured_ids <= set(add_default_property_df["ID"])
    assert add_default_property_df["ID"].notna().all()  # the empty entry is gone
    # hydraulic conductivity was measured, so no default permeability is added
    assert "intrinsic_permeability" not in set(add_default_property_df["property"])


def test_add_default_keeps_measurements_of_the_other_layers_in_a_merged_unit():
    # Muschelkalk_Middle has only an empty hydraulic_conductivity entry; Lower and Upper have measurements
    layers = ["Muschelkalk_Lower", "Muschelkalk_Middle", "Muschelkalk_Upper"]
    property_df = rock_property_df("DE_South_Claystone", layers)
    measured = property_df.loc[property_df["ID"].notna() & (property_df["property"] == "hydraulic_conductivity")]
    assert len(measured) > 0

    add_default_property_df = add_default_df(property_df, ["Mudstone", "Rocksalt"])

    assert set(measured["ID"]) <= set(add_default_property_df["ID"])
    assert "intrinsic_permeability" not in find_missing_properties(property_df)

    # on its own, Muschelkalk_Middle has no hydraulic conductivity data and gets the default permeability
    assert "intrinsic_permeability" in find_missing_properties(rock_property_df("DE_South_Claystone", ["Muschelkalk_Middle"]))

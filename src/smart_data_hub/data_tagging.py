import pandas as pd

# The tag types in the tag field of a rock property entry
available_tags_types = ["agency", "location", "simplified_lithology"]


def split_tag_entry(entry) -> list:
    """Split a tag entry into its tag names at commas and slashes, e.g. "BGR/BGE" into ["BGR", "BGE"].

    Args:
        entry (str, int, float): a tag entry; entries can be numbers, e.g. in "unit_base".

    Returns:
        list: the tag names in the entry.
    """
    return [part.strip() for part in str(entry).replace("/", ",").split(",")]


def get_tag_names(tag_column) -> set:
    """Get all tag names used in a tag column.

    Args:
        tag_column (pd.Series): a tag column, e.g. "simplified_lithology", with a list of tag entries (or None) per row.

    Returns:
        set: the tag names, as string_in_strings matches them.
    """
    return {
        name
        for entries in tag_column
        if isinstance(entries, list)
        for entry in entries
        if entry is not None
        for name in split_tag_entry(entry)
    }


def string_in_strings(target, strings) -> bool:
    """Check if 'target' exists in 'strings'.

    Args:
        target (str): string to search for.
        strings (list, str, None): list or string containing multiple entries

    Returns:
        bool: True if target is found in the strings, False otherwise.
    """
    if strings is None:
        return False
    if isinstance(strings, str):
        return target in strings
    if isinstance(
        strings,
        list,
    ):  # for columns "simplified_lithology", "location", "agency", "unit_base",or "variable_unit_base"
        for entry in strings:
            if entry is None:
                continue
            if target in split_tag_entry(entry):
                return True

        return False
    return False


def get_tagged_data_mask(property_df, tag_type, tag_names):
    """Get masks for multiple tag names in a specific tag type.

    Args:
        property_df (pd.DataFrame): Input DataFrame.
        tag_type (str): Specific tag type. It can be "agency", "location", or "simplified_lithology".
        tag_names (list): List of tag names.

    Returns:
        pd.Series: A Boolean series indicating which data entries have the specified tags.
    """
    combined_tag_mask = pd.Series(False, index=property_df.index)
    for tag_name in tag_names:
        tagged_data_mask = property_df.apply(
            lambda row: string_in_strings(tag_name, row[tag_type]),
            axis=1,
        )
        combined_tag_mask |= tagged_data_mask

    return combined_tag_mask


def filter_tagged_data(property_df, tag_dict):
    """Filter the DataFrame based on multiple tag criteria.

    Args:
        property_df (pd.DataFrame): Input DataFrame.
        tag_dict (dict): Dictionary where keys are tag types ("agency", "location", "simplified_lithology")
                         and values are lists of tag names.

    Returns:
        pd.DataFrame: Filtered DataFrame containing only rows that match all specified tag criteria.
    """
    tag_type_masks = pd.Series(True, index=property_df.index)
    for key, value in tag_dict.items():
        tag_type_mask = get_tagged_data_mask(property_df, key, value)
        tag_type_masks &= tag_type_mask
    return property_df[tag_type_masks]

import numpy as np
import pandas as pd
from scipy import stats
from smart_data_hub.hydraulic2intrinic import hydraulic2intrinic
from smart_data_hub.merge_method import properties_for_log_scale
from smart_data_hub.property2dataframe import combine_rock_site_property


def value_best_mask(input_pd_df):
    """Filter data in the input DataFrame that contains the best estimate value.

    Args:
        input_pd_df (pd.DataFrame): Input DataFrame.

    Returns:
        pd.Series: A Boolean series indicating which data contains the best estimate value.
    """
    return input_pd_df["value"].notna()


def value_range_mask(input_pd_df):
    """Filter data in the input DataFrame that is given by a range.

    Args:
        input_pd_df (pd.DataFrame): Input DataFrame.

    Returns:
        pd.Series: A Boolean series indicating which data is given by a range.
    """
    return (
        input_pd_df["value"].isna()
        & input_pd_df["value_min"].notna()
        & input_pd_df["value_max"].notna()
        & input_pd_df["value_std"].isna()
        & input_pd_df["sampled_data"].isna()
    )


def property_CV():
    """Calculate the spread of each property that is assumed for a dataset given by a single value.

    Each dataset contributes its best estimate value, or the middle of its range. Only values within one standard
    deviation of the mean are used.

    Returns:
        tuple: Two dictionaries, in the following order: (dict_property_cv, dict_property_log10_std)
            dict_property_cv: The coefficient of variation (CV) for each property: the standard deviation divided by
                the mean.
            dict_property_log10_std: The standard deviation of the log10 values (in orders of magnitude) for each
                property in properties_for_log_scale. It uses the log10 values and the middle of the log10 range.
    """
    merged_df = combine_rock_site_property()

    # take only the scalar type values
    merged_df = merged_df.loc[merged_df["type"] == "scalar"]

    # convert hydraulic conductivity to intrinic permeability
    merged_df = hydraulic2intrinic(merged_df)

    is_best_mask = value_best_mask(merged_df)
    merged_df_best = merged_df[is_best_mask].copy()
    merged_df_best["log10_value"] = np.log10(merged_df_best["value"].astype(float).where(lambda v: v > 0))

    is_range_mask = value_range_mask(merged_df)
    merged_df_uniform = merged_df[is_range_mask].copy()
    merged_df_uniform["value"] = (merged_df_uniform["value_min"] + merged_df_uniform["value_max"]) / 2.0
    # the middle of the range on a log10 scale
    merged_df_uniform["log10_value"] = (
        np.log10(merged_df_uniform["value_min"].astype(float).where(lambda v: v > 0))
        + np.log10(merged_df_uniform["value_max"].astype(float))
    ) / 2.0

    # merge the best estimate and half range values
    merged_df = pd.concat([merged_df_best, merged_df_uniform], ignore_index=True)

    properties = list(set(merged_df["property"]))
    dict_property_cv = {}
    for property in properties:
        property_mask = merged_df["property"] == property
        property_df = merged_df[property_mask].copy()
        # take data within one standard deviation of the mean
        property_df = property_df[np.abs(stats.zscore(list(property_df["value"]))) < 1].copy()

        combined_values = property_df["value"]

        mean_values = combined_values.mean()
        std_values = combined_values.std()

        dict_property_cv.update({property: std_values / mean_values})

    dict_property_log10_std = {}
    for property in properties_for_log_scale:
        log10_values = merged_df.loc[merged_df["property"] == property, "log10_value"].dropna()
        # take data within one standard deviation of the mean of the log10 values
        log10_values = log10_values[np.abs(stats.zscore(log10_values.to_numpy())) < 1]
        dict_property_log10_std.update({property: log10_values.std()})

    return dict_property_cv, dict_property_log10_std

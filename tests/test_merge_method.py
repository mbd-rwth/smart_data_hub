import uuid
import numpy as np
import pandas as pd
import pytest
import scipy.constants as sc
import scipy.stats  # used by eval of sampled_data strings
from scipy.stats import truncnorm
from smart_data_hub.merge_method import dict_property_cv
from smart_data_hub.merge_method import dict_property_log10_std
from smart_data_hub.merge_method import format_number_adaptive
from smart_data_hub.merge_method import generate_lognorm
from smart_data_hub.merge_method import generate_PERT
from smart_data_hub.merge_method import generate_samples
from smart_data_hub.merge_method import generate_truncnorm
from smart_data_hub.merge_method import generate_uniform
from smart_data_hub.merge_method import get_sample_statistics
from smart_data_hub.merge_method import hydraulic2intrinic
from smart_data_hub.merge_method import merge_property_value
from smart_data_hub.merge_method import preserve_value_type
from smart_data_hub.merge_method import value_empty_mask
from smart_data_hub.merge_method import value_invalid_mask
from smart_data_hub.merge_method import value_lognorm_mask
from smart_data_hub.merge_method import value_pdf_mask
from smart_data_hub.merge_method import value_PERT_mask
from smart_data_hub.merge_method import value_truncnorm_mask
from smart_data_hub.merge_method import value_uniform_mask

SAMPLE_SIZE = 10000000
RANDOM_STATE = 21
# tolerance for the mean and standard deviation of log10 values
LOG10_TOLERANCE = 0.01


@pytest.fixture
def velocity_parameters():
    return {
        "value": 2500.0,
        "value_std": 100.0,
        "value_min": 1200.0,
        "value_max": 4000.0,
        "tolerance": 10.0,
    }


@pytest.fixture
def porosity_parameters():
    return {
        "value": 0.35,
        "value_std": 0.10,
        "value_min": 0.05,
        "value_max": 1.00,
        "tolerance": 0.01,
    }


@pytest.fixture
def hydraulic_conductivity_parameters():
    return {
        "value": 1e-7,
        "value_std": 1e-11,
        "value_min": 1e-8,
        "value_max": 1e-6,
        "tolerance": 1e-8,
    }


@pytest.fixture
def intrinsic_permeability_parameters():
    return {"value": 1e-14}


@pytest.fixture
def test_masks_df():
    # test parameter settings
    # parameters for velocity
    value = 2500
    value_std = 100
    value_min = 1200
    value_max = 4000
    sampled_data = (
        f"scipy.stats.norm(loc={value}, scale={value_std}).rvs(size={SAMPLE_SIZE}, random_state={RANDOM_STATE})"
    )
    # parameters for porosity
    value_rho = 0.35
    value_std_rho = 0.1
    value_min_rho = 0.05
    # parameters for hydraulic conductivity
    value_hc = 1e-7
    value_std_hc = 1e-11
    value_min_hc = 1e-8
    value_max_hc = 1e-6

    sampled_data_hc = (
        f"scipy.stats.norm(loc={value_hc}, scale={value_std_hc}).rvs(size={SAMPLE_SIZE}, random_state={RANDOM_STATE})"
    )
    type_scalar = "scalar"
    type_expression = "expression"
    type_dict = "dictionary"
    expression_string = "6.1/(1+0.0045*(x-273.15))"
    dictionary_string = {280: 1e-11, 290: 1e-9}
    # parameters for intrinsic permeability
    value_ip = 1e-14

    # create test pandas DataFrame
    test_masks = [
        [
            value,
            value_min,
            value_max,
            value_std,
            sampled_data,
            "s_wave_velocity",
            "is_pdf_df",
            SAMPLE_SIZE,
            type_scalar,
        ],
        [
            None,
            None,
            None,
            None,
            sampled_data,
            "s_wave_velocity",
            "is_pdf_df",
            SAMPLE_SIZE,
            type_scalar,
        ],
        [
            value,
            value_min,
            value_max,
            value_std,
            None,
            "s_wave_velocity",
            "is_truncnorm_df",
            SAMPLE_SIZE,
            type_scalar,
        ],
        [
            value,
            value_min,
            value_max,
            None,
            None,
            "s_wave_velocity",
            "is_PERT_df",
            SAMPLE_SIZE,
            type_scalar,
        ],
        [
            value,
            None,
            value_max,
            value_std,
            None,
            "s_wave_velocity",
            "is_lognorm_df",
            SAMPLE_SIZE,
            type_scalar,
        ],
        [
            value,
            value_min,
            None,
            value_std,
            None,
            "s_wave_velocity",
            "is_lognorm_df",
            SAMPLE_SIZE,
            type_scalar,
        ],
        [
            None,
            value_min,
            value_max,
            value_std,
            None,
            "s_wave_velocity",
            "is_invalid_df",
            SAMPLE_SIZE,
            type_scalar,
        ],
        [
            value,
            value_min,
            None,
            None,
            None,
            "s_wave_velocity",
            "is_lognorm_df",
            SAMPLE_SIZE,
            type_scalar,
        ],
        [
            value,
            None,
            value_max,
            None,
            None,
            "s_wave_velocity",
            "is_lognorm_df",
            SAMPLE_SIZE,
            type_scalar,
        ],
        [
            value,
            None,
            None,
            value_std,
            None,
            "s_wave_velocity",
            "is_lognorm_df",
            SAMPLE_SIZE,
            type_scalar,
        ],
        [
            None,
            value_min,
            value_max,
            None,
            None,
            "s_wave_velocity",
            "is_uniform_df",
            SAMPLE_SIZE,
            type_scalar,
        ],
        [
            None,
            value_min,
            value_max,
            None,
            None,
            "s_wave_velocity",
            "is_uniform_df",
            SAMPLE_SIZE,
            type_scalar,
        ],
        [
            None,
            value_min,
            None,
            value_std,
            None,
            "s_wave_velocity",
            "is_invalid_df",
            SAMPLE_SIZE,
            type_scalar,
        ],
        [
            None,
            None,
            value_max,
            value_std,
            None,
            "s_wave_velocity",
            "is_invalid_df",
            SAMPLE_SIZE,
            type_scalar,
        ],
        [
            value,
            None,
            None,
            None,
            None,
            "s_wave_velocity",
            "is_lognorm_df",
            SAMPLE_SIZE,
            type_scalar,
        ],
        [
            None,
            value_min,
            None,
            None,
            None,
            "s_wave_velocity",
            "is_invalid_df",
            SAMPLE_SIZE,
            type_scalar,
        ],
        [
            None,
            None,
            value_max,
            None,
            None,
            "s_wave_velocity",
            "is_invalid_df",
            SAMPLE_SIZE,
            type_scalar,
        ],
        [
            None,
            None,
            None,
            value_std,
            None,
            "s_wave_velocity",
            "is_invalid_df",
            SAMPLE_SIZE,
            type_scalar,
        ],
        [
            1000,
            1200,
            1400,
            value_std,
            None,
            "s_wave_velocity",
            "is_invalid_df",
            SAMPLE_SIZE,
            type_scalar,
        ],
        [
            1000,
            700,
            800,
            value_std,
            None,
            "s_wave_velocity",
            "is_invalid_df",
            SAMPLE_SIZE,
            type_scalar,
        ],
        [
            None,
            1400,
            800,
            None,
            None,
            "s_wave_velocity",
            "is_invalid_df",
            SAMPLE_SIZE,
            type_scalar,
        ],
        [
            None,
            None,
            None,
            None,
            None,
            "s_wave_velocity",
            "empty",
            SAMPLE_SIZE,
            type_scalar,
        ],
        [
            value_rho,
            value_min_rho,
            None,
            value_std_rho,
            None,
            "porosity",
            "is_truncnorm_df",
            SAMPLE_SIZE,
            type_scalar,
        ],
        [
            value_rho,
            value_min_rho,
            None,
            None,
            None,
            "porosity",
            "is_PERT_df",
            SAMPLE_SIZE,
            type_scalar,
        ],
        [
            value_rho,
            None,
            None,
            None,
            None,
            "porosity",
            "is_lognorm_df",
            SAMPLE_SIZE,
            type_scalar,
        ],
        [
            value_rho,
            value_min_rho,
            None,
            value_std_rho,
            None,
            "porosity",
            "is_truncnorm_df",
            SAMPLE_SIZE,
            type_scalar,
        ],
        [
            value_rho,
            value_min_rho,
            None,
            None,
            None,
            "porosity",
            "is_PERT_df",
            SAMPLE_SIZE,
            type_scalar,
        ],
        [
            value_rho,
            None,
            None,
            None,
            None,
            "porosity",
            "is_lognorm_df",
            SAMPLE_SIZE,
            type_scalar,
        ],
        [
            value_rho,
            value_min_rho,
            None,
            value_std_rho,
            None,
            "porosity",
            "is_truncnorm_df",
            SAMPLE_SIZE,
            type_scalar,
        ],
        [
            value_rho,
            value_min_rho,
            None,
            None,
            None,
            "porosity",
            "is_PERT_df",
            SAMPLE_SIZE,
            type_scalar,
        ],
        [
            value_rho,
            None,
            None,
            None,
            None,
            "porosity",
            "is_lognorm_df",
            SAMPLE_SIZE,
            type_scalar,
        ],
        [
            value_rho,
            value_min_rho,
            None,
            value_std_rho,
            None,
            "porosity",
            "is_truncnorm_df",
            SAMPLE_SIZE,
            type_scalar,
        ],
        [
            value_rho,
            value_min_rho,
            None,
            None,
            None,
            "porosity",
            "is_PERT_df",
            SAMPLE_SIZE,
            type_scalar,
        ],
        [
            value_hc,
            value_min_hc,
            value_max_hc,
            value_std_hc,
            sampled_data_hc,
            "hydraulic_conductivity",
            "is_pdf_df",
            SAMPLE_SIZE,
            type_scalar,
        ],
        [
            value_hc,
            value_min_hc,
            value_max_hc,
            value_std_hc,
            None,
            "hydraulic_conductivity",
            "is_truncnorm_df",
            SAMPLE_SIZE,
            type_scalar,
        ],
        [
            value_hc,
            None,
            None,
            value_std_hc,
            None,
            "hydraulic_conductivity",
            "is_lognorm_df",
            SAMPLE_SIZE,
            type_scalar,
        ],
        [
            value_hc,
            value_min_hc,
            value_max_hc,
            None,
            None,
            "hydraulic_conductivity",
            "is_PERT_df",
            SAMPLE_SIZE,
            type_scalar,
        ],
        [
            None,
            value_min_hc,
            value_max_hc,
            None,
            None,
            "hydraulic_conductivity",
            "is_uniform_df",
            SAMPLE_SIZE,
            type_scalar,
        ],
        [
            value_ip,
            None,
            None,
            None,
            None,
            "intrinsic_permeability",
            "is_lognorm_df",
            SAMPLE_SIZE,
            type_scalar,
        ],
        [
            value_hc,
            value_min_hc,
            value_max_hc,
            value_std_hc,
            sampled_data_hc,
            "hydraulic_conductivity",
            "is_pdf_df",
            SAMPLE_SIZE,
            type_scalar,
        ],
        [
            value_hc,
            value_min_hc,
            value_max_hc,
            value_std_hc,
            None,
            "hydraulic_conductivity",
            "is_truncnorm_df",
            SAMPLE_SIZE,
            type_scalar,
        ],
        [
            value_hc,
            None,
            None,
            value_std_hc,
            None,
            "hydraulic_conductivity",
            "is_lognorm_df",
            SAMPLE_SIZE,
            type_scalar,
        ],
        [
            value_hc,
            value_min_hc,
            value_max_hc,
            None,
            None,
            "hydraulic_conductivity",
            "is_PERT_df",
            SAMPLE_SIZE,
            type_scalar,
        ],
        [
            None,
            value_min_hc,
            value_max_hc,
            None,
            None,
            "hydraulic_conductivity",
            "is_uniform_df",
            SAMPLE_SIZE,
            type_scalar,
        ],
        [
            value_ip,
            None,
            None,
            None,
            None,
            "intrinsic_permeability",
            "is_lognorm_df",
            SAMPLE_SIZE,
            type_scalar,
        ],
        [
            expression_string,
            None,
            None,
            None,
            None,
            "hydraulic_conductivity",
            "no_pdf",
            None,
            type_expression,
        ],
        [
            dictionary_string,
            None,
            None,
            None,
            None,
            "hydraulic_conductivity",
            "no_pdf",
            None,
            type_dict,
        ],
    ]

    # Create the DataFrame
    test_masks_df = pd.DataFrame(
        test_masks,
        columns=[
            "value",
            "value_min",
            "value_max",
            "value_std",
            "sampled_data",
            "property",
            "assumed_pdf",
            "sample_size",
            "type",
        ],
    )
    test_masks_df["ID"] = [str(uuid.uuid4()) for _ in range(len(test_masks_df))]
    test_masks_df = test_masks_df.replace({np.nan: None})

    test_masks_df[["value", "value_min", "value_max", "value_std"]] = test_masks_df[
        ["value", "value_min", "value_max", "value_std"]
    ].map(preserve_value_type)
    # Keep the sample_size as integer
    test_masks_df["sample_size"] = pd.to_numeric(
        test_masks_df["sample_size"],
        errors="coerce",
    ).astype("Int64")
    # Convert list to numpy array
    test_masks_df["sampled_data"] = test_masks_df["sampled_data"].map(
        lambda sampled_data: (
            np.array(sampled_data, dtype=np.float64) if isinstance(sampled_data, list) else sampled_data
        ),
    )
    # Replace np.nan with None
    return test_masks_df.replace({np.nan: None})


@pytest.mark.parametrize(
    ("mask_function", "expected_pdf"),
    [
        (value_empty_mask, "empty"),
        (value_invalid_mask, "is_invalid_df"),
        (value_pdf_mask, "is_pdf_df"),
        (value_uniform_mask, "is_uniform_df"),
        (value_truncnorm_mask, "is_truncnorm_df"),
        (value_lognorm_mask, "is_lognorm_df"),
        (value_PERT_mask, "is_PERT_df"),
    ],
)
def test_value_masks_classify_expected_rows(
    test_masks_df,
    mask_function,
    expected_pdf,
):
    mask = mask_function(test_masks_df)
    actual_pdfs = set(test_masks_df.loc[mask, "assumed_pdf"])

    assert actual_pdfs == {expected_pdf}


def test_generate_truncnorm_respects_bounds(velocity_parameters):
    p = velocity_parameters

    samples = generate_truncnorm(
        p["value"],
        p["value_std"],
        p["value_min"],
        p["value_max"],
    ).rvs(size=SAMPLE_SIZE, random_state=RANDOM_STATE)

    assert samples.min() >= p["value_min"]
    assert samples.max() <= p["value_max"]
    assert samples.mean() == pytest.approx(p["value"], abs=p["tolerance"])
    assert samples.std() == pytest.approx(p["value_std"], abs=p["tolerance"])


def test_generate_uniform_statistics(velocity_parameters):
    p = velocity_parameters

    samples = generate_uniform(
        p["value_min"],
        p["value_max"],
    ).rvs(size=SAMPLE_SIZE, random_state=RANDOM_STATE)

    expected_mean = (p["value_min"] + p["value_max"]) / 2
    expected_std = np.sqrt((p["value_max"] - p["value_min"]) ** 2 / 12)

    assert samples.min() >= p["value_min"]
    assert samples.max() <= p["value_max"]
    assert samples.mean() == pytest.approx(expected_mean, abs=p["tolerance"])
    assert samples.std() == pytest.approx(expected_std, abs=p["tolerance"])


def test_generate_pert_statistics(velocity_parameters):
    p = velocity_parameters

    samples = generate_PERT(
        p["value"],
        p["value_min"],
        p["value_max"],
    ).rvs(size=SAMPLE_SIZE, random_state=RANDOM_STATE)

    expected_mean = (p["value_min"] + 4 * p["value"] + p["value_max"]) / 6
    expected_std = np.sqrt(
        (p["value"] - p["value_min"]) * (p["value_max"] - p["value"]) / 7,
    )

    assert samples.min() >= p["value_min"]
    assert samples.max() <= p["value_max"]
    assert samples.mean() == pytest.approx(expected_mean, abs=p["tolerance"])
    assert samples.std() == pytest.approx(expected_std, abs=p["tolerance"])


def test_generate_lognorm_statistics(velocity_parameters):
    p = velocity_parameters

    samples = generate_lognorm(p["value"], p["value_std"], p["value_min"]).rvs(
        size=SAMPLE_SIZE,
        random_state=RANDOM_STATE,
    )

    expected_mean = p["value"]
    expected_std = p["value_std"]

    assert samples.min() >= p["value_min"]
    assert samples.mean() == pytest.approx(expected_mean, abs=p["tolerance"])
    assert samples.std() == pytest.approx(expected_std, abs=p["tolerance"])


def samples_statistics(samples):
    return (
        format_number_adaptive(np.mean(samples)),
        format_number_adaptive(np.std(samples)),
        format_number_adaptive(np.min(samples)),
        format_number_adaptive(np.max(samples)),
    )


def test_generate_samples(
    test_masks_df,
    velocity_parameters,
    hydraulic_conductivity_parameters,
    porosity_parameters,
    intrinsic_permeability_parameters,
):

    value = velocity_parameters["value"]
    value_std = velocity_parameters["value_std"]
    value_min = velocity_parameters["value_min"]
    value_max = velocity_parameters["value_max"]
    tol = velocity_parameters["tolerance"]

    value_rho = porosity_parameters["value"]
    value_std_rho = porosity_parameters["value_std"]
    value_min_rho = porosity_parameters["value_min"]
    value_max_rho = porosity_parameters["value_max"]
    tol_rho = porosity_parameters["tolerance"]

    value_hc = hydraulic_conductivity_parameters["value"]
    value_std_hc = hydraulic_conductivity_parameters["value_std"]
    value_min_hc = hydraulic_conductivity_parameters["value_min"]
    value_max_hc = hydraulic_conductivity_parameters["value_max"]
    tol_hc = hydraulic_conductivity_parameters["tolerance"]

    value_ip = intrinsic_permeability_parameters["value"]

    # create property masks
    porosity_mask = test_masks_df["property"] == "porosity"
    velocity_mask = test_masks_df["property"] == "s_wave_velocity"
    hc_mask = test_masks_df["property"] == "hydraulic_conductivity"
    ip_mask = test_masks_df["property"] == "intrinsic_permeability"
    # test custom sampled data
    is_sampled_data_mask = value_pdf_mask(test_masks_df)
    velocity_sampled_data_df = test_masks_df[is_sampled_data_mask & velocity_mask]
    velocity_sampled_data_df_samples = generate_samples(
        velocity_sampled_data_df,
        next(iter(set(velocity_sampled_data_df["assumed_pdf"]))),
        random_state=RANDOM_STATE,
    )

    assert (
        np.std(velocity_sampled_data_df_samples) < value_std
    )  # samples were filtered within three standard deviation of the mean
    assert abs(np.mean(velocity_sampled_data_df_samples) - value) < tol

    hc_sampled_data_df = test_masks_df[is_sampled_data_mask & hc_mask]
    hc_sampled_data_df_samples = generate_samples(
        hc_sampled_data_df,
        next(iter(set(hc_sampled_data_df["assumed_pdf"]))),
        random_state=RANDOM_STATE,
    )

    assert (
        np.std(hc_sampled_data_df_samples) < value_std_hc
    )  # samples were filtered within three standard deviation of the mean
    assert abs(np.mean(hc_sampled_data_df_samples) - value_hc) < tol_hc
    # test samples from uniform distribution
    is_uniform_mask = value_uniform_mask(test_masks_df)
    velocity_uniform_df = test_masks_df[is_uniform_mask & velocity_mask]
    velocity_uniform_df_samples = generate_samples(
        velocity_uniform_df,
        next(iter(set(velocity_uniform_df["assumed_pdf"]))),
        random_state=RANDOM_STATE,
    )

    assert np.min(velocity_uniform_df_samples) >= value_min
    assert np.max(velocity_uniform_df_samples) <= value_max
    assert abs(np.mean(velocity_uniform_df_samples) - (value_min + value_max) / 2) < tol
    assert (
        abs(
            np.std(velocity_uniform_df_samples) - np.sqrt((value_max - value_min) ** 2 / 12),
        )
        < tol
    )

    hc_uniform_df = test_masks_df[is_uniform_mask & hc_mask]
    hc_uniform_df_samples = generate_samples(
        hc_uniform_df,
        next(iter(set(hc_uniform_df["assumed_pdf"]))),
        random_state=RANDOM_STATE,
    )

    assert np.min(hc_uniform_df_samples) >= value_min_hc
    assert np.max(hc_uniform_df_samples) <= value_max_hc
    assert abs(np.mean(hc_uniform_df_samples) - (value_min_hc + value_max_hc) / 2) < tol_hc
    assert (
        abs(
            np.std(hc_uniform_df_samples) - np.sqrt((value_max_hc - value_min_hc) ** 2 / 12),
        )
        < tol_hc
    )
    # test samples from truncated normal distribution
    is_truncnorm_mask = value_truncnorm_mask(test_masks_df)
    velocity_truncnorm_df = test_masks_df[is_truncnorm_mask & velocity_mask]
    velocity_truncnorm_df_samples = generate_samples(
        velocity_truncnorm_df,
        next(iter(set(velocity_truncnorm_df["assumed_pdf"]))),
        random_state=RANDOM_STATE,
    )

    assert np.min(velocity_truncnorm_df_samples) >= value_min
    assert np.max(velocity_truncnorm_df_samples) <= value_max
    assert (
        np.std(velocity_truncnorm_df_samples) < value_std
    )  # samples were filtered within three standard deviation of the mean
    assert abs(np.mean(velocity_truncnorm_df_samples) - value) < tol

    porosity_truncnorm_df = test_masks_df[is_truncnorm_mask & porosity_mask]
    porosity_truncnorm_df_samples = generate_samples(
        porosity_truncnorm_df,
        next(iter(set(porosity_truncnorm_df["assumed_pdf"]))),
        random_state=RANDOM_STATE,
    )

    assert np.min(porosity_truncnorm_df_samples) >= value_min_rho
    assert np.max(porosity_truncnorm_df_samples) <= value_max_rho
    assert (
        np.std(porosity_truncnorm_df_samples) < value_std_rho
    )  # samples were filtered within three standard deviation of the mean
    assert abs(np.mean(porosity_truncnorm_df_samples) - value_rho) < tol_rho

    hc_truncnorm_df = test_masks_df[is_truncnorm_mask & hc_mask]
    hc_truncnorm_df_samples = generate_samples(
        hc_truncnorm_df,
        next(iter(set(hc_truncnorm_df["assumed_pdf"]))),
        random_state=RANDOM_STATE,
    )

    assert np.min(hc_truncnorm_df_samples) >= value_min_hc
    assert np.max(hc_truncnorm_df_samples) <= value_max_hc
    assert (
        np.std(hc_truncnorm_df_samples) < value_std_hc
    )  # samples were filtered within three standard deviation of the mean
    assert abs(np.mean(hc_truncnorm_df_samples) - value_hc) < tol_hc

    # test samples from lognormal distribution
    is_lognorm_mask = value_lognorm_mask(test_masks_df)
    velocity_lognorm_df = test_masks_df[is_lognorm_mask & velocity_mask]
    velocity_lognorm_df_samples = generate_samples(
        velocity_lognorm_df,
        next(iter(set(velocity_lognorm_df["assumed_pdf"]))),
        random_state=RANDOM_STATE,
    )

    assert np.min(velocity_lognorm_df_samples) >= 0.0
    assert (
        np.std(velocity_lognorm_df_samples)
        < value * 0.13030  # multiple with the coefficient of variation (CV) for S-wave velocity
    )  # samples were filtered within three standard deviation of the mean
    assert abs(np.mean(velocity_lognorm_df_samples) - value) < tol

    porosity_lognorm_df = test_masks_df[is_lognorm_mask & porosity_mask]
    porosity_lognorm_df_samples = generate_samples(
        porosity_lognorm_df,
        next(iter(set(porosity_lognorm_df["assumed_pdf"]))),
        random_state=RANDOM_STATE,
    )

    assert np.min(porosity_lognorm_df_samples) >= 0.0
    assert (
        np.std(porosity_lognorm_df_samples)
        < value_rho * dict_property_cv["porosity"]  # multiple with the coefficient of variation (CV) for porosity
    )  # samples were filtered within three standard deviation of the mean
    assert abs(np.mean(porosity_lognorm_df_samples) - value_rho) < tol_rho

    ip_lognorm_df = test_masks_df[is_lognorm_mask & ip_mask]
    ip_lognorm_df_samples = generate_samples(
        ip_lognorm_df,
        next(iter(set(ip_lognorm_df["assumed_pdf"]))),
        random_state=RANDOM_STATE,
    )

    assert np.min(ip_lognorm_df_samples) > 0.0
    # a single value of intrinsic permeability is the median: the log10 values are normally distributed around its
    # log10 value, with the standard deviation in dict_property_log10_std
    ip_lognorm_log10_samples = np.log10(ip_lognorm_df_samples)
    assert abs(np.median(ip_lognorm_log10_samples) - np.log10(value_ip)) < LOG10_TOLERANCE
    # samples were filtered within three standard deviation of the mean of the log10 values
    ip_log10_std = dict_property_log10_std["intrinsic_permeability"] * truncnorm(-3, 3).std()
    assert abs(np.std(ip_lognorm_log10_samples) - ip_log10_std) < LOG10_TOLERANCE

    hc_lognorm_df = test_masks_df[is_lognorm_mask & hc_mask]
    hc_lognorm_df_samples = generate_samples(
        hc_lognorm_df,
        next(iter(set(hc_lognorm_df["assumed_pdf"]))),
        random_state=RANDOM_STATE,
    )

    assert np.min(hc_lognorm_df_samples) >= 0.0
    assert (
        np.std(hc_lognorm_df_samples)
        < value_std_hc  # multiple with the coefficient of variation (CV) for S-wave velocity
    )  # samples were filtered within three standard deviation of the mean
    assert abs(np.mean(hc_lognorm_df_samples) - value_hc) < value_std_hc

    # test samples from PERT distribution
    is_PERT_mask = value_PERT_mask(test_masks_df)
    velocity_PERT_df = test_masks_df[is_PERT_mask & velocity_mask]
    velocity_PERT_df_samples = generate_samples(
        velocity_PERT_df,
        next(iter(set(velocity_PERT_df["assumed_pdf"]))),
        random_state=RANDOM_STATE,
    )

    assert np.min(velocity_PERT_df_samples) >= value_min
    assert np.max(velocity_PERT_df_samples) <= value_max
    assert abs(np.mean(velocity_PERT_df_samples) - (value_min + 4 * value + value_max) / 6) < tol
    assert (
        abs(
            np.std(velocity_PERT_df_samples) - np.sqrt((value - value_min) * (value_max - value) / 7),
        )
        < tol
    )

    porosity_PERT_df = test_masks_df[is_PERT_mask & porosity_mask]
    porosity_PERT_df_samples = generate_samples(
        porosity_PERT_df,
        next(iter(set(porosity_PERT_df["assumed_pdf"]))),
        random_state=RANDOM_STATE,
    )

    assert np.min(porosity_PERT_df_samples) >= value_min_rho
    assert np.max(porosity_PERT_df_samples) <= value_max_rho
    assert (
        abs(
            np.mean(porosity_PERT_df_samples) - (value_min_rho + 4 * value_rho + value_max_rho) / 6,
        )
        < tol_rho
    )
    assert (
        abs(
            np.std(porosity_PERT_df_samples) - np.sqrt((value_rho - value_min_rho) * (value_max_rho - value_rho) / 7),
        )
        < tol_rho
    )

    hc_PERT_df = test_masks_df[is_PERT_mask & hc_mask]
    hc_PERT_df_samples = generate_samples(
        hc_PERT_df,
        next(iter(set(hc_PERT_df["assumed_pdf"]))),
        random_state=RANDOM_STATE,
    )

    assert np.min(hc_PERT_df_samples) >= value_min_hc
    assert np.max(hc_PERT_df_samples) <= value_max_hc
    assert abs(
        np.mean(hc_PERT_df_samples) - (value_min_hc + 4 * value_hc + value_max_hc) / 6,
    ) < np.std(hc_PERT_df_samples)
    assert abs(
        np.std(hc_PERT_df_samples) - np.sqrt((value_hc - value_min_hc) * (value_max_hc - value_hc) / 7),
    ) < np.std(hc_PERT_df_samples)

    # compare the statistics from get_sample_statistics and previously generated samples
    assert np.allclose(
        np.array(get_sample_statistics(velocity_sampled_data_df)),
        np.array(samples_statistics(velocity_sampled_data_df_samples)),
    )
    assert np.allclose(
        np.array(get_sample_statistics(velocity_uniform_df)),
        np.array(samples_statistics(velocity_uniform_df_samples)),
    )
    assert np.allclose(
        np.array(get_sample_statistics(velocity_truncnorm_df)),
        np.array(samples_statistics(velocity_truncnorm_df_samples)),
    )
    assert np.allclose(
        np.array(get_sample_statistics(velocity_lognorm_df)),
        np.array(samples_statistics(velocity_lognorm_df_samples)),
    )
    assert np.allclose(
        np.array(get_sample_statistics(velocity_PERT_df)),
        np.array(samples_statistics(velocity_PERT_df_samples)),
    )
    assert np.allclose(
        np.array(get_sample_statistics(porosity_truncnorm_df)),
        np.array(samples_statistics(porosity_truncnorm_df_samples)),
    )
    assert np.allclose(
        np.array(get_sample_statistics(porosity_PERT_df)),
        np.array(samples_statistics(porosity_PERT_df_samples)),
    )
    assert np.allclose(
        np.array(get_sample_statistics(porosity_lognorm_df)),
        np.array(samples_statistics(porosity_lognorm_df_samples)),
    )

    assert np.allclose(
        np.array(get_sample_statistics(hc_sampled_data_df)),
        np.array(samples_statistics(hc_sampled_data_df_samples)),
    )
    assert np.allclose(
        np.array(get_sample_statistics(hc_uniform_df)),
        np.array(samples_statistics(hc_uniform_df_samples)),
    )
    assert np.allclose(
        np.array(get_sample_statistics(hc_truncnorm_df)),
        np.array(samples_statistics(hc_truncnorm_df_samples)),
    )
    assert np.allclose(
        np.array(get_sample_statistics(hc_lognorm_df)),
        np.array(samples_statistics(hc_lognorm_df_samples)),
    )
    assert np.allclose(
        np.array(get_sample_statistics(hc_PERT_df)),
        np.array(samples_statistics(hc_PERT_df_samples)),
    )

    assert np.allclose(
        np.array(get_sample_statistics(ip_lognorm_df)),
        np.array(samples_statistics(ip_lognorm_df_samples)),
    )


def select_case_samples(df, property_name, assumed_pdf):
    selected = df.loc[(df["property"] == property_name) & (df["assumed_pdf"] == assumed_pdf)].copy()

    assert not selected.empty, f"No test input found for property={property_name!r}, assumed_pdf={assumed_pdf!r}"

    samples = generate_samples(
        selected,
        next(iter(set(selected["assumed_pdf"]))),
        random_state=RANDOM_STATE,
    )

    return selected, samples


def test_merge_property_value(test_masks_df):
    # --- Test function : merge_property_value --- #
    # compare the statistics from merge_property_value and previously generated samples
    # test the custom sampled data
    velocity_sampled_data_df, velocity_sampled_data_df_samples = select_case_samples(
        df=test_masks_df,
        property_name="s_wave_velocity",
        assumed_pdf="is_pdf_df",
    )
    merged_velocity_sampled_data_df = merge_property_value(velocity_sampled_data_df)
    assert np.allclose(
        merged_velocity_sampled_data_df[["value", "value_std", "value_min", "value_max"]].values[0],
        np.array(samples_statistics(velocity_sampled_data_df_samples)),
    )
    # test conversion from hydraulic conductivity to intrinsic permeability
    water_vis = 0.001
    water_density = 1000
    gravitational_acceleration = sc.g
    convert_ratio = water_vis / (water_density * gravitational_acceleration)
    hc_sampled_data_df, hc_sampled_data_df_samples = select_case_samples(
        df=test_masks_df,
        property_name="hydraulic_conductivity",
        assumed_pdf="is_pdf_df",
    )
    merged_hc_sampled_data_df = merge_property_value(hc_sampled_data_df)
    assert np.allclose(
        merged_hc_sampled_data_df[["value", "value_std", "value_min", "value_max"]].values[0],
        samples_statistics(hc_sampled_data_df_samples * convert_ratio),
    )

    hc_truncnorm_df, hc_truncnorm_df_samples = select_case_samples(
        df=test_masks_df,
        property_name="hydraulic_conductivity",
        assumed_pdf="is_truncnorm_df",
    )
    merged_hc_truncnorm_df = merge_property_value(hc_truncnorm_df)
    assert np.allclose(
        merged_hc_truncnorm_df[["value", "value_std", "value_min", "value_max"]].values[0],
        samples_statistics(hc_truncnorm_df_samples * convert_ratio),
    )

    # test merging with non-scalar types
    hc_mask = test_masks_df["property"] == "hydraulic_conductivity"
    hc_nonscalar_df = test_masks_df.loc[(test_masks_df["type"] != "scalar") & (hc_mask)]
    hc_truncnorm_nonscalar_df = pd.concat(
        [hc_truncnorm_df, hc_nonscalar_df],
        ignore_index=True,
    )

    additional_cols = pd.DataFrame(
        {
            "unit_base": [None, None, None, None],
            "variable_unit_base": [None, None, None, None],
            "agency": [None, None, None, None],
            "location": [None, None, None, None],
            "source": [None, None, None, None],
            "variable_name": [None, None, None, None],
            "variable_unit_str": [None, None, None, None],
            "description": [None, None, None, None],
            "simplified_lithology": [None, None, None, None],
        },
    )
    hc_truncnorm_nonscalar_df = pd.concat(
        [hc_truncnorm_nonscalar_df, additional_cols],
        axis=1,
    )

    merged_hc_truncnorm_nonscalar_df = merge_property_value(hc_truncnorm_nonscalar_df)
    assert merged_hc_truncnorm_nonscalar_df.iloc[0].equals(
        merged_hc_truncnorm_df.iloc[0],
    )

    ip_nonscalar_df = hydraulic2intrinic(hc_nonscalar_df).copy()
    assert (
        ip_nonscalar_df["value"].values.tolist() == merged_hc_truncnorm_nonscalar_df.iloc[1:3]["value"].values.tolist()
    )



def log_scale_df(property_name, rows):
    """Datasets of one property, each given by [value, value_min, value_max]."""
    property_df = pd.DataFrame(rows, columns=["value", "value_min", "value_max"])
    property_df["value_std"] = None
    property_df["sampled_data"] = None
    property_df["sample_size"] = None
    property_df["property"] = property_name
    property_df["type"] = "scalar"
    property_df["ID"] = [str(uuid.uuid4()) for _ in rows]
    return property_df.replace({np.nan: None})


@pytest.mark.parametrize(
    ("property_name", "value", "value_min", "value_max"),
    [("intrinsic_permeability", 3e-17, 1e-17, 1e-16), ("electrical_resistivity", 30.0, 10.0, 100.0)],
)
def test_generate_samples_log_scale(property_name, value, value_min, value_max):
    log10_min, log10_value, log10_max = np.log10([value_min, value, value_max])

    # a range is sampled from a uniform distribution of the log10 values
    uniform_samples = generate_samples(
        log_scale_df(property_name, [[None, value_min, value_max]]),
        "is_uniform_df",
        random_state=RANDOM_STATE,
    )
    assert np.min(uniform_samples) >= value_min
    assert np.max(uniform_samples) <= value_max
    uniform_log10_samples = np.log10(uniform_samples)
    assert abs(np.mean(uniform_log10_samples) - (log10_min + log10_max) / 2) < LOG10_TOLERANCE
    assert abs(np.std(uniform_log10_samples) - (log10_max - log10_min) / np.sqrt(12)) < LOG10_TOLERANCE

    # a value with a range is sampled from a PERT distribution of the log10 values
    PERT_samples = generate_samples(
        log_scale_df(property_name, [[value, value_min, value_max]]),
        "is_PERT_df",
        random_state=RANDOM_STATE,
    )
    assert np.min(PERT_samples) >= value_min
    assert np.max(PERT_samples) <= value_max
    PERT_log10_samples = np.log10(PERT_samples)
    assert abs(np.mean(PERT_log10_samples) - (log10_min + 4 * log10_value + log10_max) / 6) < LOG10_TOLERANCE
    assert (
        abs(np.std(PERT_log10_samples) - np.sqrt((log10_value - log10_min) * (log10_max - log10_value) / 7))
        < LOG10_TOLERANCE
    )


def distribution_of(sampled_data):
    """The distribution of a sampled_data string, without its .rvs(...) call."""
    return eval(sampled_data.split(".rvs(")[0])


def test_merge_log_scale_range():
    value_min, value_max = 10.0, 100.0
    merged = merge_property_value(log_scale_df("electrical_resistivity", [[None, value_min, value_max]])).iloc[0]

    # the merged value is the median of the log-uniform samples, not the middle of the range
    assert merged["value"] == pytest.approx(np.sqrt(value_min * value_max), rel=0.01)
    assert merged["value"] == format_number_adaptive(distribution_of(merged["sampled_data"]).median())


@pytest.mark.parametrize(
    ("property_name", "value"),
    [("intrinsic_permeability", 1e-16), ("electrical_resistivity", 100.0)],
)
def test_merge_log_scale_single_value(property_name, value):
    property_df = log_scale_df(property_name, [[value, None, None]])
    merged = merge_property_value(property_df).iloc[0]
    dist = distribution_of(merged["sampled_data"])

    # a log-normal distribution fitted on a log10 scale, starting at zero
    assert merged["sampled_data"].startswith("scipy.stats.lognorm(")
    assert dist.support()[0] == 0.0
    assert "A lognormal distribution fitted on a log10 scale to 1 dataset with id:" in merged["description"]
    # the single value is the median, with the spread in dict_property_log10_std, cut at three standard deviations
    assert merged["value"] == pytest.approx(value, rel=0.01)
    assert merged["value"] == format_number_adaptive(dist.median())
    log10_std = dict_property_log10_std[property_name] * truncnorm(-3, 3).std()
    assert dist.kwds["s"] == pytest.approx(log10_std * np.log(10), rel=0.01)
    # value_std, value_min and value_max are the statistics of the samples
    assert np.allclose(
        merged[["value_std", "value_min", "value_max"]].to_numpy(dtype=float),
        np.array(get_sample_statistics(property_df)[1:]),
    )


def test_merge_log_scale_with_zero():
    # 0 has no log10 value: a range starting at 0 is sampled on a linear scale, and only positive samples are kept
    for rows in ([[None, 0.0, 1e-15]], [[1e-16, 0.0, 1e-15]], [[1e-16, 0.0, None]]):
        merged = merge_property_value(log_scale_df("intrinsic_permeability", rows)).iloc[0]
        assert merged["value_min"] > 0.0
        assert merged["sampled_data"].startswith("scipy.stats.lognorm(")

    # a value of 0 is left out
    with_zero = merge_property_value(log_scale_df("intrinsic_permeability", [[0.0, None, None], [None, 1e-18, 1e-16]]))
    without_zero = merge_property_value(log_scale_df("intrinsic_permeability", [[None, 1e-18, 1e-16]]))
    assert with_zero["value"].iloc[0] == without_zero["value"].iloc[0]

    with pytest.raises(ValueError, match="have to be positive"):
        merge_property_value(log_scale_df("intrinsic_permeability", [[0.0, None, None]]))


def test_merge_log_scale_with_another_distribution():
    property_df = log_scale_df("intrinsic_permeability", [[1e-18, None, None], [1e-16, None, None]])

    # generate_lognorm means the log-normal distribution fitted on a log10 scale
    merged = merge_property_value(
        property_df,
        sampling_functions_by_property={"intrinsic_permeability": generate_lognorm},
    ).iloc[0]
    assert merged["sampled_data"].startswith("scipy.stats.lognorm(")
    assert "loc=" not in merged["sampled_data"]

    # another distribution is fitted to the mean of the samples, which is the value
    merged = merge_property_value(
        property_df,
        sampling_functions_by_property={"intrinsic_permeability": generate_truncnorm},
    ).iloc[0]
    assert merged["sampled_data"].startswith("scipy.stats.truncnorm(")
    assert "A truncated normal distribution fitted from 2 combined datasets" in merged["description"]
    assert merged["value"] == get_sample_statistics(property_df)[0]

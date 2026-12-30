from smart_data_hub.merge_method import dict_property_cv
from smart_data_hub.merge_method import dict_property_log10_std
from smart_data_hub.recommended_CV import property_CV


def test_stored_cv_matches_the_shipped_data():
    # dict_property_cv is calculated with property_CV() and stored rounded to 5 decimals,
    # so it has to be calculated again whenever the rock property data changes
    calculated = {prop: float(cv) for prop, cv in property_CV()[0].items()}

    assert set(dict_property_cv) == set(calculated)
    out_of_date = {
        prop: {"stored": stored, "calculated": round(calculated[prop], 5)}
        for prop, stored in sorted(dict_property_cv.items())
        if round(calculated[prop], 5) != stored
    }
    assert not out_of_date, (
        "dict_property_cv in merge_method.py does not match the rock property data. "
        f"Calculate it again with recommended_CV.property_CV(): {out_of_date}"
    )


def test_stored_log10_std_matches_the_shipped_data():
    # dict_property_log10_std is calculated with property_CV() and stored rounded to 5 decimals,
    # so it has to be calculated again whenever the rock property data changes
    calculated = {prop: float(log10_std) for prop, log10_std in property_CV()[1].items()}

    assert set(dict_property_log10_std) == set(calculated)
    out_of_date = {
        prop: {"stored": stored, "calculated": round(calculated[prop], 5)}
        for prop, stored in sorted(dict_property_log10_std.items())
        if round(calculated[prop], 5) != stored
    }
    assert not out_of_date, (
        "dict_property_log10_std in merge_method.py does not match the rock property data. "
        f"Calculate it again with recommended_CV.property_CV(): {out_of_date}"
    )

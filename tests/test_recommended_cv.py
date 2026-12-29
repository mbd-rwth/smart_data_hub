from smart_data_hub.merge_method import dict_property_cv
from smart_data_hub.recommended_CV import property_CV


def test_stored_cv_matches_the_shipped_data():
    # dict_property_cv is calculated with property_CV() and stored rounded to 5 decimals,
    # so it has to be calculated again whenever the rock property data changes
    calculated = {prop: float(cv) for prop, cv in property_CV().items()}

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

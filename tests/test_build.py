import pandas as pd

from pipeline.build_categories import align_categories, build_category_map


def test_merges_chunks_and_adds_unknown(tmp_path):
    first, second = tmp_path / "a.parquet", tmp_path / "b.parquet"
    pd.DataFrame({"CARRIER": ["DL", "AA", None]}).to_parquet(first)
    pd.DataFrame({"carrier": ["UA", "AA"]}).to_parquet(second)

    result = build_category_map([first, second], ["carrier"])

    assert list(result["carrier"]) == ["AA", "DL", "UA", "UNKNOWN"]


def test_for_column_absent_from_data(tmp_path):
    path = tmp_path / "a.parquet"
    pd.DataFrame({"other": [1]}).to_parquet(path)
    assert list(build_category_map([path], ["carrier"])["carrier"]) == ["UNKNOWN"]


def test_uses_training_order():
    categories = {"carrier": pd.Index(["AA", "DL", "UA"])}
    df = align_categories(pd.DataFrame({"carrier": ["UA", "AA"]}), categories, ["carrier"])
    assert list(df["carrier"].cat.categories) == ["AA", "DL", "UA"]
    assert list(df["carrier"].cat.codes) == [2, 0]


def test_unseen_value_becomes_missing():
    # current behaviour: unseen values become NaN, not "UNKNOWN"
    categories = {"carrier": pd.Index(["AA", "UNKNOWN"])}
    df = align_categories(pd.DataFrame({"carrier": ["ZZ"]}), categories, ["carrier"])
    assert df["carrier"].isna().all()


def test_numbers_do_not_match_string_categories():
    # the map stores strings, so numeric IDs must be converted before aligning
    categories = {"airline_id": pd.Index(["19805"])}
    df = align_categories(pd.DataFrame({"airline_id": [19805]}), categories, ["airline_id"])
    assert df["airline_id"].isna().all()


def test_ignores_other_columns():
    df = pd.DataFrame({"distance": [100.0], "carrier": ["AA"]})
    result = align_categories(df, {}, ["carrier", "absent"])
    assert result["distance"].dtype == "float64"
    assert result["carrier"].tolist() == ["AA"]
"""CI data validation with Great Expectations: exits 1 on any failed expectation."""
import sys
import great_expectations as gx
import pandas as pd

DATA = sys.argv[1] if len(sys.argv) > 1 else "data/raw.csv"


def main() -> int:
    df = pd.read_csv(DATA)
    context = gx.get_context(mode="ephemeral")
    batch = (
        context.data_sources.add_pandas("pipeline")
        .add_dataframe_asset("raw")
        .add_batch_definition_whole_dataframe("all")
        .get_batch(batch_parameters={"dataframe": df})
    )

    expectations = [
        gx.expectations.ExpectColumnToExist(column="text"),
        gx.expectations.ExpectColumnToExist(column="label"),
        gx.expectations.ExpectColumnValuesToNotBeNull(column="text"),
        gx.expectations.ExpectColumnValuesToNotBeNull(column="label"),
        gx.expectations.ExpectColumnValuesToBeBetween(column="label", min_value=0, max_value=3),
        gx.expectations.ExpectColumnValueLengthsToBeBetween(column="text", min_value=5, max_value=5000),
        gx.expectations.ExpectTableRowCountToBeBetween(min_value=100),
    ]

    failed = []
    for exp in expectations:
        result = batch.validate(exp)
        status = "PASS" if result.success else "FAIL"
        print(f"[{status}] {exp.__class__.__name__}({getattr(exp, 'column', '')})")
        if not result.success:
            failed.append(exp)

    if failed:
        print(f"\n{len(failed)} expectation(s) failed — blocking pipeline.")
        return 1
    print("\nAll data expectations passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

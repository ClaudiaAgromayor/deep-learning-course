"""pandas essentials on a small table built in code."""
import pandas as pd


def main() -> None:
    df = pd.DataFrame(
        {
            "name": ["Ana", "Luis", "Juan", "Marta", "Juan"],
            "country": ["Spain", "Spain", "Mexico", "Chile", "Mexico"],
            "age": [23, 17, 31, 45, 31],
        }
    )
    print(df.shape, list(df.columns))
    print(df.describe())

    print(df[(df["age"] > 18) & (df["country"] == "Spain")])
    print(df[df["country"].isin(["Chile", "Mexico"])])
    print(df.query("age > 18"))

    df = df.drop_duplicates()
    df["name_upper"] = df["name"].str.upper()
    print(df.groupby("country")["age"].agg(["mean", "max"]))
    print(df["country"].value_counts())
    print(df.sort_values("age", ascending=False))

    capitals = pd.DataFrame({"country": ["Spain", "Mexico"], "capital": ["Madrid", "Mexico City"]})
    for how in ["inner", "left", "right", "outer"]:
        print(how, len(pd.merge(df, capitals, on="country", how=how)), "rows")

    print("iloc[1:4]:", len(df.iloc[1:4]), "rows | loc[1:4]:", len(df.loc[1:4]), "rows")


if __name__ == "__main__":
    main()

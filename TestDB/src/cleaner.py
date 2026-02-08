import pandas as pd

def clean_data(data):

    df = pd.DataFrame(data)

    df["price"] = df["price"].str.replace(" tỷ","", regex=False)
    df["price"] = df["price"].str.replace(",", ".", regex=False)

    df["price"] = pd.to_numeric(df["price"], errors="coerce")

    df = df.dropna()

    return df

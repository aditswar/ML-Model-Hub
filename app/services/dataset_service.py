import pandas as pd

def inspect_dataset(file_path: str) -> dict:
    df = pd.read_csv(file_path)
    rows = df.shape[0]
    columns = df.shape[1]

    preview = df.head().to_dict(orient="records")
    
    column_names = df.columns.tolist()

    data_types = df.dtypes.astype(str).to_dict()

    # to cnt missing values
    missing_values = df.isnull().sum().to_dict()

        # Prepare response
    dataset_info = {
        "rows": rows,
        "columns": columns,
        "column_names": column_names,
        "data_types": data_types,
        "missing_values": missing_values,
        "preview": preview # adding ts to check head values
    }

    return dataset_info

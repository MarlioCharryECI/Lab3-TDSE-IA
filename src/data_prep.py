"""Carga, limpieza y partición de los datos de incidentes de RetailGo.

Reglas fijas (ver CONTEXT.md):
- Los 45 duplicados exactos de texto_incidente se eliminan antes de particionar.
- La particion es estratificada por categoria, con random_state=42.
- prioridad, ciudad y canal no se usan como entrada del modelo.
- El conjunto de prueba se separa una sola vez y es compartido por A y B.
"""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

RANDOM_STATE = 42
DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "L3_RetailGo_Lab3_Datos_y_Matriz.xlsx"
OUTPUT_DIR = Path(__file__).resolve().parent.parent / "outputs" / "splits"

# 70% entrenamiento / 15% validacion / 15% prueba, estratificado por categoria.
TEST_SIZE = 0.15
VAL_SIZE = 0.15


def load_and_clean() -> pd.DataFrame:
    df = pd.read_excel(DATA_PATH, sheet_name="incidentes")
    n_before = len(df)
    df = df.drop_duplicates(subset="texto_incidente", keep="first").reset_index(drop=True)
    n_after = len(df)
    print(f"Filas antes de limpiar duplicados: {n_before}")
    print(f"Duplicados exactos eliminados: {n_before - n_after}")
    print(f"Filas despues de limpiar duplicados: {n_after}")
    return df


def make_splits(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train_val, test = train_test_split(
        df,
        test_size=TEST_SIZE,
        stratify=df["categoria"],
        random_state=RANDOM_STATE,
    )
    # VAL_SIZE es proporcion del total; se recalcula como proporcion de train_val.
    val_relative = VAL_SIZE / (1 - TEST_SIZE)
    train, val = train_test_split(
        train_val,
        test_size=val_relative,
        stratify=train_val["categoria"],
        random_state=RANDOM_STATE,
    )
    return (
        train.reset_index(drop=True),
        val.reset_index(drop=True),
        test.reset_index(drop=True),
    )


def main() -> None:
    df = load_and_clean()
    train, val, test = make_splits(df)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    train.to_csv(OUTPUT_DIR / "train.csv", index=False)
    val.to_csv(OUTPUT_DIR / "val.csv", index=False)
    test.to_csv(OUTPUT_DIR / "test.csv", index=False)

    print(f"\nTrain: {len(train)} filas")
    print(train["categoria"].value_counts().sort_index())
    print(f"\nVal: {len(val)} filas")
    print(val["categoria"].value_counts().sort_index())
    print(f"\nTest: {len(test)} filas")
    print(test["categoria"].value_counts().sort_index())


if __name__ == "__main__":
    main()

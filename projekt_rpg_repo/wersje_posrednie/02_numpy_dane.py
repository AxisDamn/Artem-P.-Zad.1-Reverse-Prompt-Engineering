"""Wersja B systemu porównywania postaci RPG: dane w tablicach NumPy."""

import numpy as np

NAZWY = np.array(
    [
        "Wojownik",
        "Mag",
        "Łucznik",
        "Paladyn",
        "Łotrzyk",
        "Berserker",
        "Druid",
        "Strażnik",
    ]
)

# Kolumny: HP, Atak, Obrona, Szybkość
STATYSTYKI = np.array(
    [
        [120, 28, 18, 9],
        [75, 44, 6, 13],
        [95, 34, 10, 17],
        [140, 25, 22, 7],
        [80, 39, 8, 21],
        [110, 42, 7, 12],
        [105, 26, 15, 14],
        [155, 18, 26, 5],
    ],
    dtype=float,
)

KOLUMNY = ("HP", "Atak", "Obrona", "Szybkość")

# Wagi kolumn (HP, Atak, Obrona, Szybkość) - na razie nieużywane w obliczeniach
WAGI = np.array([0.20, 0.40, 0.25, 0.15])

print("=== SIŁA POSTACI ===")

# Ten sam wzór co w wersji A, ale na całych kolumnach naraz
sily = (
    STATYSTYKI[:, 0] * 0.1
    + STATYSTYKI[:, 1] * 2
    + STATYSTYKI[:, 2] * 1.5
    + STATYSTYKI[:, 3]
)

print("\n".join(f"{nazwa}: {sila:.2f}" for nazwa, sila in zip(NAZWY, sily)))

print(f"\nNajsilniejsza postać: {NAZWY[np.argmax(sily)]}")
print(f"Średnia siła: {sily.mean():.2f}")

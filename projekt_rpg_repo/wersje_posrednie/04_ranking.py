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

# Wagi kolumn (HP, Atak, Obrona, Szybkość); sumują się do 1
WAGI = np.array([0.20, 0.40, 0.25, 0.15])


def normalizuj(dane):
    """Normalizacja min-max osobno dla każdej kolumny: (x - min) / (max - min).

    Kolumna o stałej wartości daje same zera. Nie modyfikuje tablicy wejściowej.
    """
    dane = np.asarray(dane, dtype=float)
    minima = np.min(dane, axis=0)
    zakresy = np.ptp(dane, axis=0)
    licznik = dane - minima  # nowa tablica, wejście bez zmian
    wynik = np.zeros_like(licznik)
    np.divide(licznik, zakresy, out=wynik, where=zakresy != 0)
    return wynik


def oblicz_sile(dane):
    """Wektor siły (długość N, wartości w [0, 1]): znormalizowane dane @ WAGI."""
    return normalizuj(dane) @ WAGI


def zbuduj_ranking(sila):
    """Indeksy postaci posortowane malejąco po sile.

    Stabilne sortowanie: przy równej sile zachowana jest oryginalna kolejność.
    """
    return np.argsort(-sila, kind="stable")


def main():
    sily = oblicz_sile(STATYSTYKI)
    ranking = zbuduj_ranking(sily)

    print("=== RANKING POSTACI RPG ===")
    print(
        "\n".join(
            f"{miejsce}. {NAZWY[i]:<12} | siła: {sily[i]:.3f}"
            for miejsce, i in enumerate(ranking, start=1)
        )
    )


if __name__ == "__main__":
    main()

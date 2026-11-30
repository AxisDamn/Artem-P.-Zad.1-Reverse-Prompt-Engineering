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


def okresl_role(dane):
    """Rola każdej postaci (progi włącznie, pierwsza spełniona reguła wygrywa)."""
    hp, atak, obrona, szybkosc = dane.T
    warunki = [
        (atak >= 35) & (szybkosc >= 12),  # pierwszeństwo
        (hp >= 120) & (obrona >= 18),
    ]
    return np.select(warunki, ["Szturmowiec", "Obrońca"], default="Wszechstronny")


def macierz_pojedynkow(sila):
    """Macierz N×N: [i, j] = szansa wygranej postaci i z postacią j."""
    roznice = sila[:, None] - sila[None, :]
    pojedynki = 1.0 / (1.0 + np.exp(-8.0 * roznice))
    np.fill_diagonal(pojedynki, 0.5)
    return pojedynki


def oblicz_srednie_szanse(pojedynki):
    """Średnia szansa wygranej z pozostałymi N-1 rywalami (bez przekątnej)."""
    n = pojedynki.shape[0]
    return (pojedynki.sum(axis=1) - np.diag(pojedynki)) / (n - 1)


def main():
    sily = oblicz_sile(STATYSTYKI)
    role = okresl_role(STATYSTYKI)
    szanse = oblicz_srednie_szanse(macierz_pojedynkow(sily))
    ranking = zbuduj_ranking(sily)

    print("=== RANKING POSTACI RPG ===")
    print(
        "\n".join(
            f"{miejsce}. {NAZWY[i]:<12} | {role[i]:<13} | siła: {sily[i]:.3f} "
            f"| średnia szansa: {szanse[i]:.1%}"
            for miejsce, i in enumerate(ranking, start=1)
        )
    )

    print("\n=== POSTACIE SPEŁNIAJĄCE WYMAGANIA ===")
    maska = (
        (STATYSTYKI[:, 0] >= 100)
        & (STATYSTYKI[:, 3] >= 10)
        & (sily >= 0.45)
    )
    print(", ".join(NAZWY[maska]) if maska.any() else "Brak")

    print("\n=== STATYSTYKI GRUPY ===")
    print(
        "\n".join(
            f"{etykieta:<10}: min={np.min(kol):.1f}, "
            f"średnia={np.mean(kol):.1f}, max={np.max(kol):.1f}"
            for etykieta, kol in zip(KOLUMNY, STATYSTYKI.T)
        )
    )


if __name__ == "__main__":
    main()

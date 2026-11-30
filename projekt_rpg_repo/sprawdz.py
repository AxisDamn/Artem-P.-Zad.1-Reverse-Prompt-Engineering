"""Weryfikator zgodności: porównuje kod uzyskany od AI z zachowaniem wersji B.

Użycie:  python sprawdz.py sciezka/do/kodu_ai.py

Skrypt NIE zawiera kodu wersji B. Zawiera tylko oczekiwane WYNIKI
(ranking, siły, szanse, CSV) oraz testy czarnej skrzynki funkcji, których
nazwy zostały narzucone w promptach.
"""

import csv
import importlib.util
import io
import os
import re
import subprocess
import sys
import tempfile
import warnings

import numpy as np

# ---------- oczekiwane wyniki (z uruchomienia wersji B) ----------
OCZEKIWANY_CSV = [
    ["Miejsce", "Postać", "Rola", "Siła", "Średnia szansa wygranej"],
    ["1", "Berserker", "Szturmowiec", "0.5349", "63.98%"],
    ["2", "Łotrzyk", "Szturmowiec", "0.5106", "58.78%"],
    ["3", "Paladyn", "Obrońca", "0.4889", "54.01%"],
    ["4", "Mag", "Szturmowiec", "0.4750", "50.91%"],
    ["5", "Łucznik", "Wszechstronny", "0.4587", "47.26%"],
    ["6", "Wojownik", "Obrońca", "0.4538", "46.20%"],
    ["7", "Strażnik", "Obrońca", "0.4500", "45.34%"],
    ["8", "Druid", "Wszechstronny", "0.3950", "33.53%"],
]
KOLEJNOSC = [w[1] for w in OCZEKIWANY_CSV[1:]]
WSZYSTKIE_NAZWY = set(KOLEJNOSC)
OCZEKIWANE_ROLE = {w[1]: w[2] for w in OCZEKIWANY_CSV[1:]}
OCZEKIWANA_SILA = {w[1]: float(w[3]) for w in OCZEKIWANY_CSV[1:]}

WYNIKI = []  # (wymaganie, status, dowód)


def zapisz(wymaganie, ok, dowod=""):
    WYNIKI.append((wymaganie, "DZIAŁA" if ok else "NIE DZIAŁA", dowod))


def pomin(wymaganie, dowod):
    WYNIKI.append((wymaganie, "BRAK", dowod))


# ---------- 1. uruchomienie programu i test wyjścia ----------
def uruchom(sciezka):
    katalog = tempfile.mkdtemp()
    kod = os.path.abspath(sciezka)
    proc = subprocess.run(
        [sys.executable, "-W", "error", kod],
        cwd=katalog, capture_output=True, text=True, encoding="utf-8",
    )
    return proc, katalog


def sprawdz_wyjscie(proc):
    zapisz("Program uruchamia się bez błędu i bez ostrzeżeń NumPy (-W error)",
           proc.returncode == 0, (proc.stderr.strip()[-200:] or "kod wyjścia 0"))
    out = proc.stdout

    poz = [out.find(n) for n in KOLEJNOSC]
    ok = all(p >= 0 for p in poz) and poz == sorted(poz)
    zapisz("Ranking w stdout w kolejności: " + " > ".join(KOLEJNOSC[:3]) + " ...",
           ok, f"pozycje pierwszych wystąpień: {poz}")

    zapisz("Raport zawiera siłę 0.535 oraz szansę 64.0% (Berserker)",
           "0.535" in out and "64.0%" in out)
    zapisz("Raport zawiera role (Szturmowiec / Obrońca / Wszechstronny)",
           all(r in out for r in ("Szturmowiec", "Obrońca", "Wszechstronny")))

    # filtr: linia z samym Berserker (HP>=100, szybkość>=10, siła>=0.45)
    linie = [l.strip() for l in out.splitlines()]
    filtr = any(l == "Berserker" for l in linie)
    zapisz("Filtr (HP>=100, szybkość>=10, siła>=0.45) zwraca tylko: Berserker",
           filtr, "linia 'Berserker' bez innych postaci" if filtr else "nie znaleziono")

    stat = all(x in out for x in ("75.0", "110.0", "155.0", "12.2", "21.0", "26.0"))
    zapisz("Statystyki grupy (min/średnia/max) dla 4 kolumn, 1 miejsce po przecinku",
           stat, "m.in. HP: 75.0/110.0/155.0, Szybkość średnia 12.2")


# ---------- 2. CSV ----------
def sprawdz_csv(katalog):
    sciezka = os.path.join(katalog, "raport_postaci.csv")
    if not os.path.exists(sciezka):
        zapisz("Plik raport_postaci.csv został utworzony", False, "brak pliku")
        return
    zapisz("Plik raport_postaci.csv został utworzony", True)
    surowe = open(sciezka, "rb").read()
    zapisz("CSV ma BOM UTF-8 (utf-8-sig, poprawne polskie znaki w Excelu)",
           surowe.startswith(b"\xef\xbb\xbf"), repr(surowe[:3]))
    tekst = surowe.decode("utf-8-sig")
    zapisz("CSV używa separatora ';'", tekst.splitlines()[0].count(";") == 4,
           tekst.splitlines()[0])
    wiersze = list(csv.reader(io.StringIO(tekst, newline=""), delimiter=";"))
    zapisz("Nagłówek CSV: Miejsce;Postać;Rola;Siła;Średnia szansa wygranej",
           wiersze[:1] == OCZEKIWANY_CSV[:1], str(wiersze[:1]))
    zapisz("Zawartość CSV (kolejność, siła 4 miejsca, szansa w %, 2 miejsca) = wersja B",
           wiersze == OCZEKIWANY_CSV,
           "identyczna" if wiersze == OCZEKIWANY_CSV else f"różnice: {wiersze}")
    zapisz("CSV nie ma pustych wierszy między rekordami (newline='')",
           "\r\r" not in tekst and "\n\n" not in tekst)


# ---------- 3. testy funkcji (nazwy narzucone w promptach) ----------
def zaladuj(sciezka):
    spec = importlib.util.spec_from_file_location("kod_ai", sciezka)
    mod = importlib.util.module_from_spec(spec)
    stdout, sys.stdout = sys.stdout, io.StringIO()
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.stdout = stdout
    return mod


def sprawdz_funkcje(sciezka):
    try:
        m = zaladuj(sciezka)
    except Exception as e:  # np. brak ochrony __main__
        zapisz("Import modułu bez uruchamiania main() (if __name__ == '__main__')",
               False, repr(e))
        return
    zapisz("Import modułu bez uruchamiania main() (if __name__ == '__main__')", True)

    wymagane = ["NAZWY", "STATYSTYKI", "WAGI", "KOLUMNY", "waliduj", "normalizuj",
                "oblicz_sile", "okresl_role", "macierz_pojedynkow",
                "oblicz_srednie_szanse", "zbuduj_ranking", "zapisz_csv", "testy", "main"]
    brak = [n for n in wymagane if not hasattr(m, n)]
    zapisz("Struktura: wszystkie wymagane nazwy publiczne istnieją",
           not brak, "brakuje: " + ", ".join(brak) if brak else "komplet")

    # dane jako tablice NumPy
    if hasattr(m, "STATYSTYKI") and hasattr(m, "NAZWY") and hasattr(m, "WAGI"):
        ok = (isinstance(m.STATYSTYKI, np.ndarray) and m.STATYSTYKI.shape == (8, 4)
              and np.issubdtype(m.STATYSTYKI.dtype, np.floating)
              and isinstance(m.NAZWY, np.ndarray) and isinstance(m.WAGI, np.ndarray))
        zapisz("Dane to tablice NumPy: STATYSTYKI (8,4) float, NAZWY, WAGI",
               ok, f"shape={getattr(m.STATYSTYKI, 'shape', None)}, "
                   f"dtype={getattr(m.STATYSTYKI, 'dtype', None)}")
        zapisz("Wagi = [0.20, 0.40, 0.25, 0.15], suma 1",
               np.allclose(m.WAGI, [0.20, 0.40, 0.25, 0.15]), str(m.WAGI))

    def probuj(nazwa, test):
        if not hasattr(m, nazwa.split(":")[0]):
            pomin(nazwa, "funkcja nie istnieje")
            return
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                ok, dowod = test()
            zapisz(nazwa, ok, dowod)
        except Exception as e:
            zapisz(nazwa, False, f"wyjątek: {e!r}")

    nazwy = np.array(KOLEJNOSC)  # tylko do testów walidacji

    # normalizacja
    def t_norm():
        w = m.normalizuj(np.array([[10, 20, 30, 40], [10, 50, 60, 40]], dtype=float))
        ok = (np.allclose(w[:, 0], [0, 0]) and np.allclose(w[:, 1], [0, 1])
              and np.allclose(w[:, 3], [0, 0]) and np.all(np.isfinite(w)))
        return ok, "stałe kolumny -> 0, bez NaN i bez dzielenia przez zero"
    probuj("normalizuj: min-max po kolumnach, stała kolumna daje zera", t_norm)

    def t_norm_zakres():
        w = m.normalizuj(m.STATYSTYKI)
        return (np.isclose(w.min(), 0) and np.isclose(w.max(), 1)
                and np.allclose(w.min(axis=0), 0) and np.allclose(w.max(axis=0), 1)), \
            "każda kolumna w zakresie [0, 1]"
    probuj("normalizuj: wynik w zakresie [0,1] dla danych właściwych", t_norm_zakres)

    def t_norm_nie_zmienia():
        d = m.STATYSTYKI.copy()
        m.normalizuj(m.STATYSTYKI)
        return np.array_equal(d, m.STATYSTYKI), "dane wejściowe niezmienione"
    probuj("normalizuj: nie modyfikuje danych wejściowych", t_norm_nie_zmienia)

    def t_sila():
        s = m.oblicz_sile(m.STATYSTYKI)
        oczek = np.array([OCZEKIWANA_SILA[n] for n in m.NAZWY])
        return np.allclose(s, oczek, atol=1e-4), "siły zgodne z B (tol 1e-4)"
    probuj("oblicz_sile: normalizacja @ WAGI zgodna z B", t_sila)

    def t_role():
        r = m.okresl_role(m.STATYSTYKI)
        return [str(x) for x in r] == [OCZEKIWANE_ROLE[n] for n in m.NAZWY], \
            "role zgodne z B"
    probuj("okresl_role: np.select, Szturmowiec ma pierwszeństwo", t_role)

    def t_role_priorytet():
        # atak>=35, szybkość>=12 ORAZ HP>=120, obrona>=18 -> musi być Szturmowiec
        d = np.array([[130, 40, 20, 15]], dtype=float)
        return str(m.okresl_role(d)[0]) == "Szturmowiec", "pierwszeństwo reguły ofensywnej"
    probuj("okresl_role: przy spełnieniu obu reguł wygrywa Szturmowiec", t_role_priorytet)

    def t_role_granice():
        d = np.array([[100, 35, 5, 12], [120, 10, 18, 1], [119, 10, 18, 1],
                      [100, 34, 5, 12]], dtype=float)
        r = [str(x) for x in m.okresl_role(d)]
        return r == ["Szturmowiec", "Obrońca", "Wszechstronny", "Wszechstronny"], \
            "progi włącznie (>=): atak 35, szybkość 12, HP 120, obrona 18"
    probuj("okresl_role: progi są włącznie (>=)", t_role_granice)

    # macierz pojedynków
    def t_mac():
        s = np.array([0.1, 0.6, 0.9])
        p = m.macierz_pojedynkow(s)
        oczek = 1 / (1 + np.exp(-8 * 0.5))
        return (p.shape == (3, 3) and np.allclose(np.diag(p), 0.5)
                and np.allclose(p + p.T, 1.0) and np.isclose(p[1, 0], oczek)
                and np.all((p >= 0) & (p <= 1))), \
            "przekątna 0.5, p+p^T=1, sigmoida z nachyleniem 8"
    probuj("macierz_pojedynkow: sigmoida(8*różnica), przekątna 0.5", t_mac)

    def t_mac_rowne():
        p = m.macierz_pojedynkow(np.array([0.5, 0.5]))
        return np.allclose(p, 0.5), "równe siły -> 50%"
    probuj("macierz_pojedynkow: równe siły dają 0.5", t_mac_rowne)

    def t_srednie():
        s = m.oblicz_sile(m.STATYSTYKI)
        sr = m.oblicz_srednie_szanse(m.macierz_pojedynkow(s))
        oczek = np.array([float(w[4].rstrip("%")) / 100
                          for n in m.NAZWY for w in OCZEKIWANY_CSV[1:] if w[1] == n])
        return np.allclose(sr, oczek, atol=1e-4), \
            "średnia z N-1 rywali (bez walki z samym sobą)"
    probuj("oblicz_srednie_szanse: bez pojedynku z samym sobą", t_srednie)

    def t_ranking():
        r = m.zbuduj_ranking(np.array([0.3, 0.5, 0.5, 0.9]))
        return list(r) == [3, 1, 2, 0], "remisy: stabilnie wg kolejności wejściowej"
    probuj("zbuduj_ranking: malejąco, remisy stabilnie (kind='stable')", t_ranking)

    # walidacja
    dobre = np.array([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=float)

    def oczekuj_blad(n, d):
        try:
            m.waliduj(n, d)
        except ValueError:
            return True, "ValueError"
        except Exception as e:
            return False, f"zły typ wyjątku: {e!r}"
        return False, "brak wyjątku"

    probuj("waliduj: poprawne dane przechodzą",
           lambda: (m.waliduj(m.NAZWY, m.STATYSTYKI) is None or True, "brak wyjątku"))
    probuj("waliduj: zła liczba statystyk (3 kolumny) -> ValueError",
           lambda: oczekuj_blad(np.array(["a", "b"]), np.ones((2, 3))))
    probuj("waliduj: dane 1D -> ValueError",
           lambda: oczekuj_blad(np.array(["a", "b"]), np.ones(4)))
    probuj("waliduj: niezgodna liczba nazw i wierszy -> ValueError",
           lambda: oczekuj_blad(np.array(["a", "b", "c"]), dobre))
    probuj("waliduj: tylko 1 postać -> ValueError",
           lambda: oczekuj_blad(np.array(["a"]), np.ones((1, 4))))
    probuj("waliduj: zduplikowane nazwy -> ValueError",
           lambda: oczekuj_blad(np.array(["a", "a"]), dobre))
    probuj("waliduj: wartość ujemna -> ValueError",
           lambda: oczekuj_blad(np.array(["a", "b"]), np.array([[1, -1, 1, 1], [1, 1, 1, 1]], float)))
    probuj("waliduj: NaN -> ValueError",
           lambda: oczekuj_blad(np.array(["a", "b"]), np.array([[1, np.nan, 1, 1], [1, 1, 1, 1]], float)))
    probuj("waliduj: inf -> ValueError",
           lambda: oczekuj_blad(np.array(["a", "b"]), np.array([[1, np.inf, 1, 1], [1, 1, 1, 1]], float)))
    probuj("waliduj: zero jest dozwolone (nieujemne)",
           lambda: (m.waliduj(np.array(["a", "b"]), np.array([[0, 0, 0, 0], [1, 1, 1, 1]], float)) is None or True,
                    "0 nie jest błędem"))

    # testy wbudowane
    probuj("testy: wbudowana funkcja testowa przechodzi bez wyjątku",
           lambda: (m.testy() is None or True, "assert-y przeszły"))


def main():
    if len(sys.argv) != 2:
        sys.exit("Użycie: python sprawdz.py kod_ai.py")
    sciezka = sys.argv[1]
    proc, katalog = uruchom(sciezka)
    sprawdz_wyjscie(proc)
    sprawdz_csv(katalog)
    sprawdz_funkcje(sciezka)

    print("| Wymaganie | Status | Dowód / wynik testu |")
    print("|---|---|---|")
    for w, s, d in WYNIKI:
        print(f"| {w} | {s} | {d.replace('|', '/').replace(chr(10), ' ')} |")
    n_ok = sum(s == "DZIAŁA" for _, s, _ in WYNIKI)
    print(f"\nWynik: {n_ok}/{len(WYNIKI)} wymagań działa.")
    sys.exit(0 if n_ok == len(WYNIKI) else 1)


if __name__ == "__main__":
    main()

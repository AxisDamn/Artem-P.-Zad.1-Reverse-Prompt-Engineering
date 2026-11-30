# Prompty: przebudowa systemu porównywania postaci RPG (wersja A → program o zachowaniu wersji B)

## 1. Analiza zmian A → B

| # | Obszar | Wersja A | Wersja B |
|---|--------|----------|----------|
| 1 | Format danych | lista słowników (`"hp"`, `"atak"`, ...) | `NAZWY` (tablica `str`) + `STATYSTYKI` (macierz 8×4, `float`) + `KOLUMNY` |
| 2 | Wynik postaci | sztywna formuła w pętli (`hp*0.1 + atak*2 + obrona*1.5 + szybkosc`), wartości nieskalowane | normalizacja min-max kolumn, potem iloczyn macierzowy z `WAGI` = `[0.20, 0.40, 0.25, 0.15]`; siła ∈ [0, 1] |
| 3 | Wydajność | pętla `for` po słownikach | obliczenia wektorowe (`axis=0`, `@`, broadcasting), brak pętli po postaciach |
| 4 | Stałe kolumny | brak (nie dotyczy) | `np.divide(..., out=zeros, where=rozpiętość != 0)`: stała kolumna daje 0, bez dzielenia przez zero |
| 5 | Ranking | tylko „najsilniejsza postać" (maksimum w pętli) | pełny ranking `np.argsort(-sila, kind="stable")` (remisy: kolejność wejściowa) |
| 6 | Role | brak | `np.select`: Szturmowiec (atak ≥ 35 i szybkość ≥ 12), Obrońca (HP ≥ 120 i obrona ≥ 18), domyślnie Wszechstronny |
| 7 | Filtrowanie | brak | maska logiczna: HP ≥ 100, szybkość ≥ 10, siła ≥ 0.45 |
| 8 | Statystyki grupy | tylko średnia siła | min / średnia / max dla każdej z 4 statystyk |
| 9 | Pojedynki | brak | macierz N×N: sigmoida `1/(1+exp(-8·(siła_i − siła_j)))`, przekątna = 0.5 (broadcasting) |
| 10 | Średnie szanse | brak | średnia szansa wygranej z pozostałych N−1 rywali (bez walki z samym sobą) |
| 11 | Walidacja | brak | `waliduj`: kształt (N, 4), min. 2 postaci, unikatowe nazwy, wartości skończone i nieujemne; `ValueError` |
| 12 | Testy | brak | `testy()` z `assert` / `np.testing.assert_allclose`, uruchamiane w `main()` |
| 13 | Eksport | brak | `raport_postaci.csv`: separator `;`, `utf-8-sig`, `newline=""`, siła 4 miejsca, szansa w % z 2 miejscami |
| 14 | Raport w konsoli | prosta lista „nazwa: siła" | czytelny ranking (miejsce, nazwa, rola, siła, szansa) + sekcje: filtr, statystyki grupy |
| 15 | Struktura | kod płaski, na poziomie modułu | małe funkcje, stałe wielkimi literami, `main()`, `if __name__ == "__main__"` |

Wartości odniesienia (zachowanie B, używane jako kryteria weryfikacji w promptach):
ranking: Berserker 0.535, Łotrzyk 0.511, Paladyn 0.489, Mag 0.475, Łucznik 0.459, Wojownik 0.454, Strażnik 0.450, Druid 0.395.

---

## 2. Przebieg rozmowy z AI

W nowej rozmowie model dostaje **wyłącznie wersję A** (wklejoną w całości w prompcie 1). Prompty wysyłane są po kolei; po każdym należy uruchomić kod i sprawdzić kryteria.

### Prompt 1: dane w tablicach NumPy

> Poniżej jest mój program (wersja A) do porównywania postaci RPG. Będę go przebudowywać etapami; w tym kroku zmień **tylko reprezentację danych**.
>
> [wklej cały kod wersji A]
>
> Wymagania:
> 1. Zastąp listę słowników trzema stałymi na poziomie modułu: `NAZWY` (`np.array` łańcuchów, 8 elementów), `STATYSTYKI` (`np.array` o kształcie (8, 4), `dtype=float`; kolumny w kolejności: HP, atak, obrona, szybkość) oraz `KOLUMNY = ("HP", "Atak", "Obrona", "Szybkość")`.
> 2. Dodaj `WAGI = np.array([0.20, 0.40, 0.25, 0.15])` (wagi kolumn HP, atak, obrona, szybkość).
> 3. Zachowaj dane liczbowe bez zmian, kolejność postaci i polskie nazwy (w tym znaki ł, ż, ó, ś).
> 4. Nie używaj pętli `for` po postaciach do obliczeń na danych.
>
> Kryterium weryfikacji: `STATYSTYKI.shape == (8, 4)`, `STATYSTYKI.dtype == float64`, `NAZWY.shape == (8,)`, `WAGI.sum()` ≈ 1.0. Program ma się uruchamiać.

**Zmiany wprowadzane przez prompt:** #1 (format danych), część #3.

### Prompt 2: normalizacja i ważona siła

> Zmień sposób liczenia siły postaci. Zamiast wzoru `hp*0.1 + atak*2 + obrona*1.5 + szybkosc` zastosuj:
> 1. Funkcję `normalizuj(dane)` wykonującą normalizację min-max **osobno dla każdej kolumny** (`axis=0`): `(x − min) / (max − min)`, całkowicie wektorowo (`np.min`, `np.ptp`, broadcasting), bez pętli.
> 2. Kolumna o stałej wartości (max == min) ma dać same zera. Nie wolno dopuścić do dzielenia przez zero ani do `NaN` / `RuntimeWarning`; użyj `np.divide` z argumentami `out` i `where`. Funkcja nie może modyfikować tablicy wejściowej.
> 3. Funkcję `oblicz_sile(dane)` zwracającą `normalizuj(dane) @ WAGI` (wektor długości N, wartości w [0, 1]).
>
> Kryteria weryfikacji (sprawdź uruchamiając z `python -W error`):
> - `normalizuj(np.array([[10,20,30,40],[10,50,60,40]], dtype=float))`: kolumny 0 i 3 to `[0, 0]`, kolumna 1 to `[0, 1]`.
> - Siły dla moich danych: Berserker ≈ 0.535, Łotrzyk ≈ 0.511, Druid ≈ 0.395.

**Zmiany:** #2 (nowy wynik), #3 (wektoryzacja), #4 (stałe kolumny).

### Prompt 3: ranking

> Zastąp wyszukiwanie „najsilniejszej postaci" w pętli pełnym rankingiem.
> 1. Funkcja `zbuduj_ranking(sila)` zwraca indeksy postaci posortowane **malejąco** po sile, używając `np.argsort(-sila, kind="stable")`, tak aby przy równej sile zachowana była oryginalna kolejność postaci.
> 2. Wypisz nagłówek `=== RANKING POSTACI RPG ===` i dla każdego miejsca linię w formacie `1. Berserker    | siła: 0.535` (nazwa dopełniona do 12 znaków, siła z 3 miejscami po przecinku).
> 3. Usuń zmienne `najlepsza_nazwa`, `najlepsza_sila`, `suma` i pętlę akumulującą.
> 4. Cały kod uruchamiaj w funkcji `main()` wywoływanej przez `if __name__ == "__main__":`.
>
> Kryterium: kolejność w rankingu to Berserker, Łotrzyk, Paladyn, Mag, Łucznik, Wojownik, Strażnik, Druid. `zbuduj_ranking(np.array([0.3, 0.5, 0.5, 0.9]))` daje `[3, 1, 2, 0]`.

**Zmiany:** #5 (ranking), część #14 i #15.

### Prompt 4: role, filtrowanie, statystyki grupy

> Dodaj trzy funkcje/bloki, wszystkie wektorowe (bez pętli po postaciach):
> 1. `okresl_role(dane)` zwraca tablicę ról przez `np.select`. Reguła 1 (pierwszeństwo): `Szturmowiec` gdy atak ≥ 35 **i** szybkość ≥ 12. Reguła 2: `Obrońca` gdy HP ≥ 120 **i** obrona ≥ 18. Domyślnie `Wszechstronny`. Progi są włącznie (≥); gdy spełnione obie reguły, wygrywa Szturmowiec.
> 2. Sekcja `=== POSTACIE SPEŁNIAJĄCE WYMAGANIA ===`: maska logiczna (operatory `&`, nie `and`) dla HP ≥ 100, szybkość ≥ 10 oraz siła ≥ 0.45; wypisz nazwy rozdzielone przecinkami przez indeksowanie maską, a gdy nikt nie spełnia, wypisz `Brak`.
> 3. Sekcja `=== STATYSTYKI GRUPY ===`: dla każdej kolumny z `KOLUMNY` wypisz w jednej linii `HP        : min=75.0, średnia=110.0, max=155.0` (etykieta dopełniona do 10 znaków, 1 miejsce po przecinku; użyj `np.min`, `np.mean`, `np.max`).
> 4. Rozszerz linię rankingu o rolę: `1. Berserker    | Szturmowiec   | siła: 0.535` (rola dopełniona do 13 znaków).
>
> Kryteria: role: Berserker, Łotrzyk, Mag to Szturmowiec; Paladyn, Wojownik, Strażnik to Obrońca; Łucznik i Druid to Wszechstronny. Filtr zwraca tylko Berserker. Statystyki: Atak min=18.0, średnia=32.0, max=44.0; Szybkość średnia=12.2.

**Zmiany:** #6, #7, #8, część #14.

### Prompt 5: macierz pojedynków i średnie szanse

> Dodaj symulację pojedynków opartą wyłącznie na sile postaci:
> 1. `macierz_pojedynkow(sila)` zwraca macierz N×N, gdzie element `[i, j]` to szansa wygranej postaci i z postacią j: `1 / (1 + exp(−8 · (siła_i − siła_j)))`. Różnice policz przez broadcasting (`sila[:, None] - sila[None, :]`), bez pętli. Przekątna ma być jawnie ustawiona na 0.5 (`np.fill_diagonal`).
> 2. `oblicz_srednie_szanse(pojedynki)` zwraca średnią szansę wygranej każdej postaci z **pozostałymi N−1 rywalami**. Pojedynek postaci z samą sobą nie może wchodzić do średniej (wskazówka: odejmij wkład przekątnej 0.5 od sumy wiersza i podziel przez N−1).
> 3. Dodaj średnią szansę do linii rankingu: `| siła: 0.535 | średnia szansa: 64.0%` (jedno miejsce po przecinku, format procentowy).
>
> Kryteria: `macierz_pojedynkow(np.array([0.1, 0.6, 0.9]))` ma przekątną 0.5, `p + p.T == 1` w całej macierzy, a `p[1, 0] ≈ 0.982`. Średnie szanse: Berserker 64.0%, Łotrzyk 58.8%, Druid 33.5%.

**Zmiany:** #9, #10, część #14.

### Prompt 6: walidacja i testy wbudowane

> Dodaj kontrolę poprawności danych i automatyczne testy.
> 1. `waliduj(nazwy, dane)` rzuca `ValueError` z komunikatem po polsku, gdy: (a) `dane` nie jest macierzą 2D o kształcie `(len(nazwy), 4)`, (b) jest mniej niż 2 postaci, (c) nazwy nie są unikatowe, (d) w danych jest wartość ujemna, `NaN` lub `inf`. Zero jest wartością dozwoloną. Użyj `np.isfinite` i funkcji wektorowych.
> 2. `testy()` zawierające `assert` / `np.testing.assert_allclose`: (a) test `normalizuj` na danych z kolumnami stałymi (wynik zer, brak `NaN`), (b) macierz pojedynków dla `np.array([0.1, 0.6, 0.9])`: przekątna 0.5 i `p + p.T ≈ 1`.
> 3. W `main()` najpierw wywołaj `waliduj(NAZWY, STATYSTYKI)`, potem `testy()`, a dopiero potem obliczenia.
>
> Kryteria: wywołania `waliduj` dla (i) 3 kolumn, (ii) 1 postaci, (iii) powtórzonej nazwy, (iv) wartości −1, (v) `np.nan`, (vi) `np.inf` kończą się `ValueError`; dla danych z programu nie ma wyjątku.

**Zmiany:** #11, #12.

### Prompt 7: eksport CSV

> Dodaj eksport raportu do pliku `raport_postaci.csv`:
> 1. Funkcja `zapisz_csv(sciezka, nazwy, role, sila, srednie_szanse, ranking)` używa modułu `csv`; plik otwierany z `encoding="utf-8-sig"` i `newline=""`; separator `;`.
> 2. Nagłówek: `Miejsce;Postać;Rola;Siła;Średnia szansa wygranej`.
> 3. Wiersze w kolejności rankingu; siła z 4 miejscami po przecinku (`0.5349`), szansa jako procent z 2 miejscami (`63.98%`).
> 4. Na końcu `main()` wywołaj zapis i wypisz `Zapisano: raport_postaci.csv`.
>
> Kryteria: plik zaczyna się bajtami BOM `EF BB BF`; pierwszy wiersz danych to `1;Berserker;Szturmowiec;0.5349;63.98%`, ostatni `8;Druid;Wszechstronny;0.3950;33.53%`; w pliku jest 9 linii bez pustych wierszy; po otwarciu w Excelu polskie znaki są poprawne.

**Zmiany:** #13.

### Prompt 8: audyt końcowy i porządki

> Przejrzyj cały program i uporządkuj go, nie zmieniając wyników:
> 1. W kodzie nie może zostać żadna pętla po postaciach służąca do obliczeń (dozwolone są pętle tylko w wypisywaniu raportu i zapisie CSV).
> 2. Dodaj docstring modułu, stałe wielkimi literami, nazwy funkcji dokładnie: `waliduj`, `normalizuj`, `oblicz_sile`, `okresl_role`, `macierz_pojedynkow`, `oblicz_srednie_szanse`, `zbuduj_ranking`, `zapisz_csv`, `testy`, `main`.
> 3. Uruchom program poleceniem `python -W error` i potwierdź brak ostrzeżeń.
> 4. Wypisz tabelę: wymaganie → spełnione / niespełnione, na podstawie przeglądu kodu.
>
> Kryterium: wynik i plik CSV bez zmian względem poprzedniego kroku.

**Zmiany:** #3 (domknięcie wektoryzacji), #15.

---

## 3. Gotowe prompty korygujące (użyj ich tylko, gdy rzeczywiście wystąpi dany błąd)

Korekty w sprawozdaniu muszą opisywać to, co się naprawdę stało. Poniżej szablony na typowe usterki; jeśli żadna nie wystąpi, wykonaj testy brzegowe ze skryptu `sprawdz.py` i opisz poprawki do nich.

| Objaw | Prompt korygujący |
|-------|-------------------|
| `RuntimeWarning: invalid value encountered in divide` | „Przy kolumnie o stałej wartości normalizacja zgłasza ostrzeżenie. Popraw `normalizuj`, aby użyć `np.divide(..., out=np.zeros_like(...), where=rozpietosc != 0)`; wynik ma zawierać zera, a `python -W error` ma przejść." |
| Średnia szansa liczona jako `mean(axis=1)` (zawyżona przez 0.5 z przekątnej) | „Średnia szansa nie może uwzględniać pojedynku z samym sobą. Dla Berserkera ma wyjść 64.0%, dla Druida 33.5%. Popraw obliczenie: (suma wiersza − 0.5) / (N − 1)." |
| Brak BOM lub zły separator w CSV | „Plik CSV ma być zapisany z `encoding='utf-8-sig'`, `newline=''` i `delimiter=';'`. Sprawdź pierwsze 3 bajty pliku (`EF BB BF`)." |
| Role: `Obrońca` nadpisuje `Szturmowca` | „W `np.select` kolejność warunków ma znaczenie. Szturmowiec ma pierwszeństwo. Napraw i dodaj test dla postaci [130, 40, 20, 15]." |
| `waliduj` nie wyłapuje `NaN` lub ujemnych | „`waliduj` musi rzucać `ValueError` dla `np.nan`, `np.inf` i wartości ujemnych. Użyj `np.isfinite` i `dane < 0`." |
| Model użył pętli lub `.apply`/`pandas` | „Zrezygnuj z pętli i z pandas. Obliczenia mają korzystać wyłącznie z NumPy (`axis`, `@`, broadcasting)." |
| `argsort` bez `kind="stable"` | „Dodaj `kind='stable'` i test, że `[0.3, 0.5, 0.5, 0.9]` daje ranking `[3, 1, 2, 0]`." |

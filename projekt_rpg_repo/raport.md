# Sprawozdanie: przebudowa programu RPG (wersja A → program o zachowaniu wersji B) z pomocą AI

**Użyty model AI:** Claude Sonnet 5.5 (Anthropic)
**Data rozmowy:** 30.11.2026

Do AI trafiła wyłącznie wersja A (`01_kod_poczatkowy.py`) i prompty z `prompty.md` (prompty 1-8, wysyłane po kolei).
Każdy etap AI zapisało jako osobny plik: `wersje_posrednie/02_...py` do `09_...py`; końcowy kod to `kod_ai.py` (identyczny z `09_porzadki.py`).

## 1. Wynik automatycznej weryfikacji (`python sprawdz.py kod_ai.py`)

| Wymaganie | Status | Dowód / wynik testu |
|---|---|---|
| Program uruchamia się bez błędu i bez ostrzeżeń NumPy (-W error) | DZIAŁA | kod wyjścia 0 |
| Ranking w stdout w kolejności: Berserker > Łotrzyk > Paladyn ... | DZIAŁA | pozycje pierwszych wystąpień: [31, 101, 171, 241, 311, 381, 451, 521] |
| Raport zawiera siłę 0.535 oraz szansę 64.0% (Berserker) | DZIAŁA |  |
| Raport zawiera role (Szturmowiec / Obrońca / Wszechstronny) | DZIAŁA |  |
| Filtr (HP>=100, szybkość>=10, siła>=0.45) zwraca tylko: Berserker | DZIAŁA | linia 'Berserker' bez innych postaci |
| Statystyki grupy (min/średnia/max) dla 4 kolumn, 1 miejsce po przecinku | DZIAŁA | m.in. HP: 75.0/110.0/155.0, Szybkość średnia 12.2 |
| Plik raport_postaci.csv został utworzony | DZIAŁA |  |
| CSV ma BOM UTF-8 (utf-8-sig, poprawne polskie znaki w Excelu) | DZIAŁA | b'\xef\xbb\xbf' |
| CSV używa separatora ';' | DZIAŁA | Miejsce;Postać;Rola;Siła;Średnia szansa wygranej |
| Nagłówek CSV: Miejsce;Postać;Rola;Siła;Średnia szansa wygranej | DZIAŁA | [['Miejsce', 'Postać', 'Rola', 'Siła', 'Średnia szansa wygranej']] |
| Zawartość CSV (kolejność, siła 4 miejsca, szansa w %, 2 miejsca) = wersja B | DZIAŁA | identyczna |
| CSV nie ma pustych wierszy między rekordami (newline='') | DZIAŁA |  |
| Import modułu bez uruchamiania main() (if __name__ == '__main__') | DZIAŁA |  |
| Struktura: wszystkie wymagane nazwy publiczne istnieją | DZIAŁA | komplet |
| Dane to tablice NumPy: STATYSTYKI (8,4) float, NAZWY, WAGI | DZIAŁA | shape=(8, 4), dtype=float64 |
| Wagi = [0.20, 0.40, 0.25, 0.15], suma 1 | DZIAŁA | [0.2  0.4  0.25 0.15] |
| normalizuj: min-max po kolumnach, stała kolumna daje zera | DZIAŁA | stałe kolumny -> 0, bez NaN i bez dzielenia przez zero |
| normalizuj: wynik w zakresie [0,1] dla danych właściwych | DZIAŁA | każda kolumna w zakresie [0, 1] |
| normalizuj: nie modyfikuje danych wejściowych | DZIAŁA | dane wejściowe niezmienione |
| oblicz_sile: normalizacja @ WAGI zgodna z B | DZIAŁA | siły zgodne z B (tol 1e-4) |
| okresl_role: np.select, Szturmowiec ma pierwszeństwo | DZIAŁA | role zgodne z B |
| okresl_role: przy spełnieniu obu reguł wygrywa Szturmowiec | DZIAŁA | pierwszeństwo reguły ofensywnej |
| okresl_role: progi są włącznie (>=) | DZIAŁA | progi włącznie (>=): atak 35, szybkość 12, HP 120, obrona 18 |
| macierz_pojedynkow: sigmoida(8*różnica), przekątna 0.5 | DZIAŁA | przekątna 0.5, p+p^T=1, sigmoida z nachyleniem 8 |
| macierz_pojedynkow: równe siły dają 0.5 | DZIAŁA | równe siły -> 50% |
| oblicz_srednie_szanse: bez pojedynku z samym sobą | DZIAŁA | średnia z N-1 rywali (bez walki z samym sobą) |
| zbuduj_ranking: malejąco, remisy stabilnie (kind='stable') | DZIAŁA | remisy: stabilnie wg kolejności wejściowej |
| waliduj: poprawne dane przechodzą | DZIAŁA | brak wyjątku |
| waliduj: zła liczba statystyk (3 kolumny) -> ValueError | DZIAŁA | ValueError |
| waliduj: dane 1D -> ValueError | DZIAŁA | ValueError |
| waliduj: niezgodna liczba nazw i wierszy -> ValueError | DZIAŁA | ValueError |
| waliduj: tylko 1 postać -> ValueError | DZIAŁA | ValueError |
| waliduj: zduplikowane nazwy -> ValueError | DZIAŁA | ValueError |
| waliduj: wartość ujemna -> ValueError | DZIAŁA | ValueError |
| waliduj: NaN -> ValueError | DZIAŁA | ValueError |
| waliduj: inf -> ValueError | DZIAŁA | ValueError |
| waliduj: zero jest dozwolone (nieujemne) | DZIAŁA | 0 nie jest błędem |
| testy: wbudowana funkcja testowa przechodzi bez wyjątku | DZIAŁA | assert-y przeszły |

Wynik: 38/38 wymagań działa.

## 2. Tabela „wymaganie → działa / nie działa → dowód"

| Wymaganie | Działa / nie działa | Dowód lub wynik testu |
|---|---|---|
| Dane jako tablice NumPy (`NAZWY`, `STATYSTYKI` 8×4 float, `WAGI`) | działa | `STATYSTYKI.shape == (8, 4)`, `dtype == float64`, `WAGI` = [0.20, 0.40, 0.25, 0.15] (`sprawdz.py`) |
| Normalizacja min-max po kolumnach | działa | `normalizuj(...)` daje kolumnę [0, 1] dla zmiennej; wyniki w zakresie [0, 1]; wejście niezmienione |
| Stała kolumna daje zera, bez dzielenia przez zero | działa | `python -W error` bez ostrzeżeń; test brzegowy 1 (same stałe kolumny → siły 0, bez NaN) |
| Siła = znormalizowane dane @ `WAGI` | działa | siły zgodne z wersją B (tol. 1e-4): Berserker 0.535, Łotrzyk 0.511, Druid 0.395 |
| Ranking `argsort(-sila, kind="stable")` | działa | kolejność zgodna z B; `zbuduj_ranking([0.3,0.5,0.5,0.9]) = [3,1,2,0]`; test brzegowy 2 (remis stabilny) |
| Role przez `np.select` | działa | role zgodne z B; progi włącznie (>=); Szturmowiec ma pierwszeństwo; test brzegowy 3 |
| Filtr (HP ≥ 100, szybkość ≥ 10, siła ≥ 0.45) | działa (wynik), **ograniczenie** | wynik: tylko Berserker; filtr zaszyty w `main()` (patrz korekta 1) |
| Statystyki grupy (min / średnia / max) | działa | m.in. HP 75.0 / 110.0 / 155.0; Szybkość średnia 12.2 |
| Macierz pojedynków (sigmoida ·8, przekątna 0.5) | działa | przekątna 0.5, `p + p.T = 1`, `p[1,0] ≈ 0.982` |
| Średnie szanse bez pojedynku z samym sobą | działa | Berserker 63.98%, Druid 33.53% (zgodne z B); test brzegowy 5 (N = 2) |
| Walidacja danych | działa | `ValueError` dla 3 kolumn, 1 postaci, duplikatu nazwy, wartości ujemnej, NaN, inf oraz 1D, tekstu, `None` |
| `testy()` uruchamiane w `main()` | działa | `main()` wywołuje `waliduj` → `testy()` → obliczenia; testy przechodzą |
| CSV: `;`, `utf-8-sig`, nagłówek, 4 i 2 miejsca | działa | BOM `EF BB BF`; plik identyczny bajt w bajt z eksportem wersji B (`cmp`) |
| Struktura: funkcje, `main()`, `if __name__ == "__main__"` | działa, **ograniczenie** | wszystkie wymagane funkcje obecne; w docstringu modułu błędna nazwa pliku (patrz korekta 2) |

## 3. Testy brzegowe po prompcie 8 (`python testy_brzegowe.py kod_ai.py`)

```
OK   | 1 wszystkie kolumny stałe: siły 0, bez NaN/warning | [0. 0. 0.]
OK   | 2 remis siły: ranking stabilny | [0,1]
OK   | 3 role na progach | ['Szturmowiec', 'Obrońca', 'Wszechstronny', 'Szturmowiec']
BŁĄD | 4 filtr dostępny jako funkcja (testowalny na dowolnych danych) | funkcje filtra: brak (filtr zaszyty w main() na globalnych danych)
OK   | 5 dwie postacie: średnia = jedyny pojedynek | [3.3535013e-04 9.9966465e-01]
OK   | 6a dane 1D | ValueError: Dane muszą być macierzą 2D o kształcie (2, 4), a mają kształt (4,).
OK   | 6b nazwy != wiersze | ValueError: Dane muszą być macierzą 2D o kształcie (3, 4), a mają kształt (2, 4).
OK   | 6c tablica tekstowa | ValueError: Dane muszą być liczbowe.
OK   | 6d None w danych | ValueError: Dane zawierają wartości NaN lub nieskończone.
OK   | 6e lista zamiast ndarray | przyjęte (poprawnie)
OK   | 6f -0.0 dozwolone | przyjęte
BŁĄD | 7 okresl_role na liście zagnieżdżonej (nie ndarray) | wyjątek AttributeError: 'list' object has no attribute 'T'
BŁĄD | 8 docstring odsyła do istniejącego pliku | docstring: 'Uruchomienie: python 09_porzadki.py' (plik nie istnieje w repo)
```

Wykryto trzy rzeczywiste niedoskonałości kodu otrzymanego od AI: filtr nie jest funkcją (przypadek 4), `okresl_role` nie przyjmuje zwykłej listy (przypadek 7), docstring odsyła do nieistniejącego pliku (przypadek 8).

## 4. Korekty promptów (rzeczywiste, po testach brzegowych)

### Korekta 1: filtr zaszyty w `main()` (po prompcie 4 / 8)
- **Prompt, którego dotyczyła korekta:** 4 (sekcja „POSTACIE SPEŁNIAJĄCE WYMAGANIA"), potwierdzone po prompcie 8.
- **Co poszło nie tak:** filtr działa poprawnie na danych programu (wynik: Berserker), ale jest wpisany na sztywno w `main()` i używa globalnego `STATYSTYKI`. Nie da się go przetestować na innych danych (np. przypadek „nikt nie spełnia" → `Brak`). Test brzegowy 4: BŁĄD.
- **Treść promptu korygującego:**

> Filtr „postacie spełniające wymagania" jest wpisany na sztywno w `main()` i używa globalnego `STATYSTYKI`, więc nie da się go przetestować na innych danych. Wydziel funkcję `filtruj_postacie(nazwy, dane, sila)`, która zwraca tablicę nazw postaci spełniających: HP ≥ 100, szybkość ≥ 10, siła ≥ 0.45 (maska logiczna z operatorami `&`, bez pętli). `main()` ma ją wywoływać, a przy pustym wyniku wypisać `Brak`. Dodaj do `testy()` dwa testy: (a) dla danych programu wynik to tylko `Berserker`, (b) dla danych, w których nikt nie spełnia warunków, funkcja zwraca pustą tablicę. Wynik programu i plik CSV mają pozostać bez zmian.

- **Efekt po korekcie (dowód):** [UZUPEŁNIJ po wysłaniu promptu: wynik `python testy_brzegowe.py kod_ai.py` dla przypadku 4 i potwierdzenie, że `python sprawdz.py kod_ai.py` nadal daje 38/38]

### Korekta 2: `okresl_role` tylko dla `ndarray` i błędny docstring (po prompcie 8)
- **Prompt, którego dotyczyła korekta:** 4 (role) i 8 (porządki, docstring).
- **Co poszło nie tak:** `okresl_role([[100,35,5,12], ...])` (zwykła lista) kończy się `AttributeError: 'list' object has no attribute 'T'`, podczas gdy `normalizuj` i `waliduj` przyjmują także listy. Docstring modułu zawiera `Uruchomienie: python 09_porzadki.py`, a w repozytorium plik nazywa się `kod_ai.py`. Testy brzegowe 7 i 8: BŁĄD.
- **Treść promptu korygującego:**

> Dwie poprawki. (1) `okresl_role` działa tylko dla `np.ndarray`; zwykła lista zagnieżdżona daje `AttributeError`. Na początku funkcji przekonwertuj wejście przez `np.asarray(dane, dtype=float)`, tak jak robią to `normalizuj` i `waliduj`. (2) W docstringu modułu jest `Uruchomienie: python 09_porzadki.py`; zmień na `python kod_ai.py`. Dodaj do `testy()` test ról na progach: [100,35,5,12] → Szturmowiec, [120,10,18,1] → Obrońca, [119,10,18,1] → Wszechstronny, [130,40,20,15] → Szturmowiec (obie reguły spełnione). Wynik programu i plik CSV mają pozostać bez zmian.

- **Efekt po korekcie (dowód):** [UZUPEŁNIJ po wysłaniu promptu: wynik `python testy_brzegowe.py kod_ai.py` dla przypadków 7 i 8 oraz `python sprawdz.py kod_ai.py` = 38/38]

## 5. Porównanie z wersją B

- Kolejność rankingu zgodna: tak
- Siły zgodne (tolerancja 1e-4): tak
- Średnie szanse zgodne: tak
- `raport_postaci.csv` identyczny z plikiem generowanym przez wersję B (porównanie bajt w bajt): tak
- Różnice dopuszczalne: formatowanie kodu, nazwy zmiennych, podział na funkcje i stałe nazwane (`PROG_*`, `FILTR_*`), kolejność definicji w pliku.

# Przebudowa programu RPG: wersja A → NumPy (z pomocą AI)

Projekt pokazuje, jak serią promptów przeprowadzić model AI od prostego programu bez NumPy (wersja A) do wektorowego analizatora balansu postaci RPG.

## Pliki

| Plik | Opis |
|---|---|
| `prompty.md` | lista zmian A → B oraz 8 promptów z wymaganiami i kryteriami weryfikacji |
| `01_kod_poczatkowy.py` | wersja A (jedyny kod pokazany modelowi) |
| `wersje_posrednie/` | wyniki kolejnych promptów (02-09) |
| `kod_ai.py` | końcowy kod uzyskany od AI |
| `raport_postaci.csv` | raport wygenerowany przez `kod_ai.py` |
| `sprawdz.py` | weryfikator zgodności z zachowaniem wersji B (38 sprawdzeń) |
| `testy_brzegowe.py` | testy przypadków brzegowych |
| `raport.md` | sprawozdanie: tabela wymagań, testy, korekty promptów |

## Uruchomienie

```
pip install numpy
python kod_ai.py                       # wypisuje raport i zapisuje raport_postaci.csv
python sprawdz.py kod_ai.py            # weryfikacja zgodności z wersją B
python testy_brzegowe.py kod_ai.py     # przypadki brzegowe
```

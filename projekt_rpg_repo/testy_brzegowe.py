"""Testy brzegowe dla kodu uzyskanego od AI.

Użycie: python testy_brzegowe.py kod_ai.py
"""
import sys, warnings, importlib.util, io, inspect
import numpy as np
warnings.simplefilter("error")
spec = importlib.util.spec_from_file_location("k", sys.argv[1] if len(sys.argv) > 1 else "kod_ai.py")
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)

def t(nazwa, f):
    try:
        ok, info = f()
        print(f"{'OK  ' if ok else 'BŁĄD'} | {nazwa} | {info}")
    except Exception as e:
        print(f"BŁĄD | {nazwa} | wyjątek {type(e).__name__}: {e}")

# 1 wszystkie kolumny stałe
d = np.full((3,4), 7.0)
t("1 wszystkie kolumny stałe: siły 0, bez NaN/warning",
  lambda: (np.allclose(m.oblicz_sile(d), 0) and list(m.zbuduj_ranking(m.oblicz_sile(d)))==[0,1,2], str(m.oblicz_sile(d))))
# 2 remis
t("2 remis siły: ranking stabilny",
  lambda: (list(m.zbuduj_ranking(np.array([0.5,0.5])))==[0,1], "[0,1]"))
# 3 progi ról
dd = np.array([[100,35,5,12],[120,10,18,1],[119,10,18,1],[130,40,20,15]], float)
t("3 role na progach", lambda: (list(m.okresl_role(dd))==["Szturmowiec","Obrońca","Wszechstronny","Szturmowiec"], str([str(x) for x in m.okresl_role(dd)])))
# 4 filtr jako funkcja
fn = [n for n,o in inspect.getmembers(m, inspect.isfunction) if "filtr" in n.lower()]
t("4 filtr dostępny jako funkcja (testowalny na dowolnych danych)", lambda: (bool(fn), f"funkcje filtra: {fn or 'brak (filtr zaszyty w main() na globalnych danych)'}"))
# 5 dwie postacie
def t5():
    s = m.oblicz_sile(np.array([[1,2,3,4],[2,3,4,5]],float))
    p = m.macierz_pojedynkow(s); sr = m.oblicz_srednie_szanse(p)
    return (np.allclose(sr, [p[0,1], p[1,0]]), str(sr))
t("5 dwie postacie: średnia = jedyny pojedynek", t5)
# 6 walidacja
def bl(n, d):
    def f():
        try: m.waliduj(n, d)
        except ValueError as e: return True, f"ValueError: {e}"
        except Exception as e: return False, f"zły wyjątek {type(e).__name__}"
        return False, "brak wyjątku"
    return f
ok4 = np.ones((2,4))
t("6a dane 1D", bl(np.array(["a","b"]), np.ones(4)))
t("6b nazwy != wiersze", bl(np.array(["a","b","c"]), ok4))
t("6c tablica tekstowa", bl(np.array(["a","b"]), np.array([["x","y","z","w"],["x","y","z","w"]])))
t("6d None w danych", bl(np.array(["a","b"]), np.array([[1,None,1,1],[1,1,1,1]], dtype=object)))
t("6e lista zamiast ndarray", bl(["a","b"], [[1,2,3,4],[5,6,7,8]]) if False else (lambda: (m.waliduj(["a","b"], [[1,2,3,4],[5,6,7,8]]) is None, "przyjęte (poprawnie)")))
t("6f -0.0 dozwolone", lambda: (m.waliduj(np.array(["a","b"]), np.array([[-0.0,0,0,0],[1,1,1,1]])) is None, "przyjęte"))
t("7 okresl_role na liście zagnieżdżonej (nie ndarray)", lambda: (list(m.okresl_role([[100,35,5,12],[1,1,1,1]]))==["Szturmowiec","Wszechstronny"], "przyjęte"))
t("8 docstring odsyła do istniejącego pliku", lambda: ("09_porzadki.py" not in m.__doc__, "docstring: 'Uruchomienie: python 09_porzadki.py' (plik nie istnieje w repo)" if "09_porzadki.py" in m.__doc__ else "OK"))

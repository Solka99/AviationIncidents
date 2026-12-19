# Przewodnik aktualizacji prezentacji (Google Slides)

Dokument zawiera listę zmian rekomendowanych w prezentacji Google Slides (na podstawie inspekcji `final_report/materials/slides.pdf`), tak aby prezentacja była w 100% spójna z finalnym raportem (`final_report/report.pdf`) i aktualnym kodem.

Dla 6 slajdów wymagających nowych wykresów przygotowano gotowe obrazy PNG wysokiej rozdzielczości (240 DPI) do bezpośredniej podmiany 1:1 w katalogu:
`final_report/materials/slide_updates/`

---

## Szybkie zestawienie zmian

| Slajd | Priorytet | Problem w aktualnym `slides.pdf` | Co poprawić w Google Slides | Gotowy plik PNG do podmiany |
| :---: | :---: | :--- | :--- | :--- |
| **6** | Wysoki | Pokazuje nieaktualny podział 26 klas (`18,290 / 4,573`), sprzeczny ze Slajdem 4 (usunięcie `Unknown/Other`). | Zaktualizować liczby na kanoniczny podział 25 klas (`21,651` łącznie: `17,320` train / `4,331` test). | *(tylko edycja tekstu)* |
| **10** | Wysoki | Wykres 2D LSA wciąż wyświetla usuniętą klasę `Unknown/Other`. | Podmienić wykres na nową projekcję 25-klasową (z klasą `Medical Event`). | `slide10_lsa_2d_projection.png` |
| **13** | Wysoki | Stara macierz 5x5 (brak `R6`), skala `60.0` nachodzi na napis `Multi-Layer Perceptron`, goły napis `F1`. | Podmienić wykres na pełną macierz 6x5 z `R6`, poprawnymi wymiarami i podpisem `Macro F1 (%)`. | `slide13_matrix_6x5_heatmaps.png` |
| **14** | Wysoki | Macierz pomyłek Top 8 pokazuje słabszy model `MLP na R4` (`53.83% Macro F1`) zamiast zwycięzcy macierzy. | Podmienić wykres i tytuł na `LinearSVC on R6 DistilBERT Vectors (69.91% Acc / 60.21% Macro F1)`. | `slide14_cm_top8_r6_svc.png` |
| **15** | Wysoki | Macierz 25x25 pokazuje `MLP na R4` (0% recall na kilku rzadkich klasach) i nie jest posortowana po liczebności. | Podmienić wykres na posortowaną macierz 25x25 dla `LinearSVC on R6`. | `slide15_cm_all25_r6_svc.png` |
| **16** | Średni | Brak znaków `%` przy metrykach (`68.3`, `57.4`) i brak wyniku 5-fold Cross-Fit DistilBERT. | Dopisać `%` oraz dodać wynik 5-fold Cross-Fit (`70.61% Acc / 58.94% Macro F1`). | *(tylko edycja tekstu)* |
| **17** | Średni | Brak `%` (`67.58`, `58.62`), nieścisłe sformułowanie o 40,000 sprawach "that were dropped before". | Dopisać `%` i doprecyzować źródło 40k narracji (pula 78,843 narracji non-test: train + historyczne/odfiltrowane). | *(tylko edycja tekstu)* |
| **20** | Niski | Zakres zgodności `64-88%` (dokładnie `64.2-88.6%`, czyli `64-89%`); grafika samolotu nachodzi na logo. | Poprawić na `64-89%` i odsunąć/usunąć grafikę samolotu od logo AGH. | *(tylko drobna edycja)* |
| **21** | Średni | Brak wyników `E7` i bezwyciekowego `E7*` oraz doprecyzowania mechanizmu `E6` (smoothed hard-label proxy). | Dodać wiersz `E7*` (`71.78% Acc / 62.31% Macro F1`, OOF `alpha=0.30`) i krótką adnotację o `E6`. | *(tylko edycja tekstu/tabeli)* |
| **22** | Wysoki | Brak `R6+M3`, `Cross-Fit DistilBERT`, `E7`, `E7*`; `LinearSVC` ma `67.63%` zamiast `67.61%`. | Podmienić cały wykres słupkowy na kompletną progresję 20 konfiguracji. | `slide22_model_progression_20.png` |
| **23** | Wysoki | Ciasne obrócone etykiety na dole i brak wyników finalnej hybrydy `E7*` oraz testów McNemara. | Podmienić wykres na 2-panelowe zestawienie progresji i parowych testów McNemara dla `E7*`. | `slide23_hybrid_gains.png` |

---

## Szczegółowe instrukcje slajd po slajdzie

### Slajd 6 (Target Variable & Train/Test Split)
- **Dlaczego zmienić:** Slajd 4 deklaruje usunięcie `Unknown/Other` (`1,212` rekordów), ale Slajd 6 wciąż prezentuje wcześniejszy podział z `26` klasami (`22,863` łącznie -> `18,290` train / `4,573` test).
- **Zmiana w tekście:**
  - Liczba klas: **`25`** (po usunięciu `Unknown/Other`).
  - Łączna liczba przypadków: **`21,651`** (`2008-2026`).
  - Podział stratyfikowany 80/20 (`random_state=42`): **`17,320` train / `4,331` test**.
  - Zakres niezbalansowania: **`120:1`** (`3,972` dla `Loss of Control (Inflight)` vs `33` dla `Medical Event`).

### Slajd 10 (LSA 2D Semantic Projection)
- **Dlaczego zmienić:** Legenda na obecnym wykresie nadal zawiera klasę `Unknown/Other`.
- **Akcja:** Podmienić obraz na `final_report/materials/slide_updates/slide10_lsa_2d_projection.png` (ta sama projekcja na kanonicznym zbiorze treningowym 25 klas z `Medical Event` zamiast `Unknown/Other`).

### Slajd 13 (Comparative Matrix Results)
- **Dlaczego zmienić:** Pokazuje tylko starą macierz 5x5 bez `R6` (wektory DistilBERT), podpis skali `60.0` nachodzi na etykietę `Multi-Layer Perceptron`, a tytuł zawiera niejednoznaczne `F1` zamiast `Macro F1 (%)`.
- **Akcja:**
  - Podmienić obraz na `final_report/materials/slide_updates/slide13_matrix_6x5_heatmaps.png`.
  - Zaktualizować opis/podsumowanie na slajdzie: najlepsza konfiguracja w pełnej macierzy 6x5 to **`R6 (DistilBERT 768d) + M3 (LinearSVC)` z `69.91% Accuracy` i `60.21% Macro F1`**, a najsilniejszy szybki baseline klasyczny to **`R2 (Word TF-IDF 10k) + M3 (LinearSVC)` z `67.61% Accuracy` i `58.85% Macro F1`**.

### Slajd 14 (Confusion Matrix - Top 8 Classes)
- **Dlaczego zmienić:** Obecna macierz dotyczy `MLP na R4_LSA_Dense` (`53.83% Macro F1`), który nie jest najlepszym modelem macierzy.
- **Akcja:**
  - Podmienić obraz na `final_report/materials/slide_updates/slide14_cm_top8_r6_svc.png`.
  - Zaktualizować tytuł / opis na `LinearSVC on R6 DistilBERT Vectors (69.91% Acc, 60.21% Macro F1)`.
  - Uwaga: wartości na wykresie są normalizowane wierszowo względem wszystkich 25 klas (więc np. `CFIT` ma prawdziwy recall `45.2%`, spójny ze Slajdem 15 i raportem, bez sztucznego zawyżania przez wycięcie pozostałych 17 kolumn).

### Slajd 15 (Confusion Matrix - All 25 Classes)
- **Dlaczego zmienić:** Obecna macierz pochodzi ze słabszego modelu `MLP na R4` i ma kolejność utrudniającą szybką ocenę wpływu liczebności klas.
- **Akcja:**
  - Podmienić obraz na `final_report/materials/slide_updates/slide15_cm_all25_r6_svc.png` (25 klas posortowanych malejąco po liczebności, z wyraźnie zaznaczonym `0` na przekątnej dla `Abrupt Maneuver` i `100%` dla `Birdstrike` / `Wildlife Encounter`).

### Slajd 16 (DistilBERT Fine-Tuning)
- **Zmiany w tekście:**
  - Dopisać znaki `%` przy wynikach bazowego modelu: **`68.28% Accuracy`**, **`57.39% Macro F1`** (zamiast `68.3` / `57.4`).
  - Dodać punkt o **5-Fold Cross-Fit DistilBERT** (`kaggle/distilbert_crossfit/run.ipynb`): na zbiorze testowym (uśrednione prawdopodobieństwa z 5 foldów) osiąga **`70.61% Accuracy`**, **`58.94% Macro F1`** i **`70.44% Weighted F1`**, a dodatkowo dostarcza bezwyciekowe 768-wymiarowe wektory `R6` dla macierzy 6x5.

### Slajd 17 (Domain-Adaptive Pretraining - DAPT)
- **Zmiany w tekście:**
  - Dopisać znaki `%`: **`67.58% Accuracy`**, **`58.62% Macro F1`** (`66.85% Weighted F1`).
  - Poprawić opis źródła danych: zamiast "40,000 cases that were dropped before" wpisać **"40,000 narratives sampled from 78,843 non-test NTSB reports (training split + unlabeled/historical records, strictly excluding all 4,331 test cases)"**.
  - Potwierdzić liczbę epok MLM: **`3` epoki MLM** (`max_length=256`, `lr=5e-5`).

### Slajd 20 (Ensemble Diversity / Agreement)
- **Zmiana w tekście:** Zaokrąglić górny zakres zgodności z `64-88%` na **`64-89%`** (dokładny przedział to `64.2%-88.6%`).
- **Kosmetyka:** Odsunąć lub usunąć grafikę samolotu nachodzącą na logo AGH / pasek kolorów.

### Slajd 21 (Ensemble Results Table: E1-E7*)
- **Zmiany w tabeli / punktach:**
  - Dopisać krótką uwagę przy `E6` (`70.93% Acc / 61.44% Macro F1`): `6/7 E3 + 1/7 Base DistilBERT (smoothed hard-label proxy, p_top=0.90)`.
  - Dodać 2 finalne wiersze hybrydowe z pełnym softmaxem 5-fold Cross-Fit DistilBERT:
    - **`E7 (Equal 1/7 Weight)`:** `70.86% Accuracy` | `61.35% Macro F1` | `70.28% Weighted F1`
    - **`E7* (OOF-Tuned, 0.70 E3 + 0.30 CF)`:** **`71.78% Accuracy`** | **`62.31% Macro F1`** | **`71.30% Weighted F1`** *(waga `alpha=0.30` dobrana bezwyciekowo na OOF przez minimum log-loss `1.0678` i maksimum Weighted F1)*.

### Slajd 22 (Full Model Progression)
- **Dlaczego zmienić:** Brakuje `Matrix Best: LinearSVC (R6 BERT Vecs)`, `DistilBERT (5-Fold Cross-Fit)`, `E7` i `E7*`, a bazowy `LinearSVC` ma `67.63%` zamiast `67.61%`.
- **Akcja:** Podmienić obraz na `final_report/materials/slide_updates/slide22_model_progression_20.png`.

### Slajd 23 (Hybrid Ensemble Gains & Significance)
- **Dlaczego zmienić:** Na obecnym wykresie etykiety na osi X są ciasno obrócone, a wyniki kończą się na `E6` (`61.44% Macro F1`) bez testów istotności dla finalnego `E7*`.
- **Akcja:**
  - Podmienić obraz na `final_report/materials/slide_updates/slide23_hybrid_gains.png`.
  - Ewentualnie zaktualizować puentujący wniosek na slajdzie: **`E7*` osiąga `62.31% Macro F1` (+3.47 pp vs bazowy `LinearSVC`, `p < 0.0001`) oraz `71.78% Accuracy` (+4.18 pp, Net +181 uratowanych przypadków) i istotnie przewyższa `E3` (`p < 0.0001`), `Cross-Fit DistilBERT` (`p = 0.0079`) oraz `E6` (`p = 0.0139`).**

---

## Uwaga estetyczna (opcjonalna, ale polecana)
Na slajdach **6, 8, 9, 20, 21 i 22** umieszczone są ilustracje samolotów (clip-art) z białym prostokątnym tłem lub znakami wodnymi, które miejscami nachodzą na logo AGH albo ramki wykresów. Usunięcie ich lub zastąpienie przezroczystymi ikonami PNG wyraźnie poprawi odbiór wizualny całej prezentacji.

---

## Jak przepakować końcowy plik ZIP po edycji Google Slides

1. W Google Slides wybierz **File -> Download -> PDF Document (.pdf)**.
2. Zapisz pobrany plik jako `final_report/materials/slides.pdf` (nadpisując starą wersję).
3. Uruchom skrypt pakujący z katalogu głównego repozytorium:
   ```powershell
   .\deliverables\package_deliverables.ps1
   ```
4. Skrypt automatycznie odświeży `deliverables/adm-solarz-wozniak-wrona.zip` z nowym `slides.pdf`, aktualnym `report.pdf` oraz czystym `repo.zip` (wygenerowanym przez `git archive`).

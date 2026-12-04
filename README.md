# trsent — explainable Turkish sentiment analysis

[![CI](https://github.com/yusuftopal-eng/tr-sentiment/actions/workflows/ci.yml/badge.svg)](https://github.com/yusuftopal-eng/tr-sentiment/actions/workflows/ci.yml)
[![Demo](https://img.shields.io/badge/demo-GitHub%20Pages-2563eb)](https://yusuftopal-eng.github.io/tr-sentiment/)
![Python 3.13](https://img.shields.io/badge/python-3.13-3776AB)
![Runtime deps](https://img.shields.io/badge/runtime%20dependencies-0-brightgreen)

A Turkish sentiment classifier for product reviews that is **small, fast and explainable**: every prediction comes
with the words that drove it. Trained on ~200k real customer reviews, evaluated on products it has never seen, and
exported to a 2.9 MB JSON file that runs in **plain Python (no dependencies)** and **in the browser**, with a test
that proves both give identical scores.

**[Live demo →](https://yusuftopal-eng.github.io/tr-sentiment/)** — runs entirely in your browser; nothing is sent anywhere.

![Demo](docs/demo-light.png)

<details><summary>Dark mode</summary>

![Demo in dark mode](docs/demo-dark.png)
</details>

```console
$ trsent predict --explain "Ürün güzel ama kargo çok geç geldi" "Hiç beğenmedim, param çöpe gitti"
+ positive p=0.708  Ürün güzel ama kargo çok geç geldi
      +2.188  guzel
      -2.093  gec
      -0.698  cok
      +0.557  ama
      -0.363  kargo
- negative p=0.001  Hiç beğenmedim, param çöpe gitti
      -3.598  begenmedim
      -2.966  cope
      -1.657  hic
      -0.502  gitti
      -0.175  param
```

## Results

Test set: **39,205 reviews of products that appear in neither training nor validation** (the split is by product, so a
product's name, taste or smell cannot leak from training into the score).

| | Accuracy | Macro-F1 | Negative F1 | Negative precision / recall | ROC-AUC |
|---|---|---|---|---|---|
| Majority class ("always positive") | 92.5% | 0.48 | 0.00 | – | 0.50 |
| **trsent** (threshold tuned on validation) | **96.1%** | **0.860** | **0.741** | 0.744 / 0.737 | **0.970** |
| trsent at threshold 0.5 | 95.5% | 0.855 | 0.735 | 0.662 / 0.827 | 0.970 |

Accuracy is a poor guide here — 92.5% of reviews are positive — so the model is selected on **macro-F1** and the
report focuses on the negative class, which is the one a seller or support team would act on. The decision threshold
is a product choice: 0.26 balances precision and recall of negatives; 0.5 catches more complaints at the cost of
more false alarms. Full numbers, confusion matrices and every grid-search run are in
[`reports/metrics.json`](reports/metrics.json).

### What was tried (validation macro-F1)

| Features | Best size | Best C | Macro-F1 |
|---|---|---|---|
| Word unigrams | 18.6k | 4 | 0.820 |
| **Word unigrams + bigrams** | 79.5k | 16 | **0.855** |
| Words + character 3–5-grams | 100k | 16 | 0.845 |

Bigrams matter in Turkish because negation is often a separate word: *iyi* is positive, *iyi değil* is strongly
negative, and only the bigram knows. Character n-grams were expected to help with suffixes (*beğen-me-dim*) and
typos, but **did not improve** results at any size tried, so the simpler model shipped — the ablation stays in the code.

### Where it goes wrong

The most confident "mistakes" on the test set are mostly **wrong star ratings, not wrong predictions**:
"*Yanlış ürün gönderildi … şaka gibi*" (wrong product sent) with 5 stars, "*Çok güzel bir ürün*" with 1 star.
Star ratings are noisy labels; the true error rate is lower than the table says. These examples are listed in the
report so anyone can check.

Outside its domain the model is weaker. A small probe of 36 sentences written for this repository (restaurants,
films, apps, hotels, services — [`examples/ood_probe.tsv`](examples/ood_probe.tsv),
`uv run python scripts/ood_probe.py`) scores **26/36 (72%)**. Typical failures: complaints without "negative" words
("*Son güncellemeden beri sürekli çöküyor*" — keeps crashing since the update), sarcasm, and counterfactuals
("*Çok güzel olurdu, keşke çalışsaydı*"). A bag-of-words model cannot read those; a fine-tuned transformer such as
BERTurk would, at about 150 times the size (~440 MB).

## How it works

```
text ──► normalise ──► tokens ──► features ──► TF-IDF ──► logistic regression ──► P(positive)
          │                        │                                │
          lowercase (I→ı, İ→i)     w:guzel                          z = b + Σ xᵢ·wᵢ
          fold ç ğ ı ö ş ü         b:iyi degil                      └─► per-word contributions
          çoooook → cok, 250 → 0   (c:begen …)
          drop URLs; keep 👍 ! ?
```

- **Normalisation for real Turkish text.** Python's `lower()` turns `I` into `i`; Turkish needs `ı`. Letters are
  folded to ASCII because many reviews are typed without Turkish characters — *çok güzel* and *cok guzel* become the
  same features. Elongations collapse (Turkish has double letters like *saat*, never triples). Emoji are tokens:
  👍 is one of the strongest positive features.
- **Data hygiene.** 3-star reviews are dropped (mixed by nature). Reviews are de-duplicated after normalisation —
  "harika" appears thousands of times and would otherwise dominate training and leak into the test set — and texts
  that appear with both labels are removed. Train/validation/test are split **by product**: 70/10/20.
- **Model.** Sublinear TF-IDF, class-balanced logistic regression (liblinear). Grid over feature families,
  vocabulary size and regularisation on validation; threshold tuned on validation; the test set is scored once.
- **Explanations.** The model is linear, so the logit is exactly the intercept plus one term per feature. Each term is
  credited to the word(s) it came from (a bigram gives half to each word), and the per-word scores add up to the
  logit — a test checks that.
- **One artifact, three runtimes.** Training exports `src/trsent/model.json` (feature → idf, weight). The
  [stdlib runtime](src/trsent/model.py), the [HTTP API](src/trsent/api.py) and the [browser](web/trsent.js) all
  load it. Training refuses to export if the JSON runtime disagrees with scikit-learn by more than 1e-4 (actual:
  3e-6), and a test runs the JavaScript port in Node to check it matches Python to 1e-9 on tricky inputs (emoji,
  ligatures, `İ`/`I`, URLs, empty text).

## Usage

```bash
pip install git+https://github.com/yusuftopal-eng/tr-sentiment   # runtime only, no dependencies
trsent predict "Kargo hızlıydı, ürün orijinal"                   # or pipe one text per line
trsent predict --json < yorumlar.txt                            # JSON lines with top words
```

```python
from trsent.model import Model

model = Model.load()
p = model.predict("Tadı iyi değil, bir daha almam")
p.label, round(p.positive_probability, 3), p.top_tokens(3)
# ('negative', 0.001, [('degil', -3.05), ('almam', -2.48), ('bir', -1.95)])
```

**API + demo** (`uv sync --extra api`, then `trsent serve`, or `docker build -t trsent . && docker run -p 8000:8000 trsent`):

| Endpoint | |
|---|---|
| `POST /predict` `{"text": "..."}` | label, probability, `confident` flag, score per token |
| `POST /predict/batch` `{"texts": [...]}` | up to 100 texts |
| `GET /health` | model configuration and threshold |
| `GET /` | the browser demo; `/docs` for OpenAPI |

**Reproduce the model** (`uv sync --all-extras`):

```bash
make data    # downloads the dataset (40 MB), verifies its SHA-256
make train   # grid search + evaluation, ~5 minutes on a laptop CPU; writes model.json and reports/metrics.json
make test    # 28 tests; the parity test needs Node.js
```

## Project layout

```
src/trsent/
  text.py      normalisation, tokens, features — the input specification
  data.py      download + checksum, labels, de-duplication, product-level split
  train.py     grid search, threshold tuning, evaluation, export (scikit-learn)
  model.py     dependency-free inference and explanations
  api.py       FastAPI service, serves the demo
  cli.py       trsent predict | download | train | serve
  model.json   the trained model
web/           browser demo; trsent.js is the JavaScript port of text.py + model.py
reports/       metrics.json: every run, test metrics, confusion matrices, most confident errors
examples/      out-of-domain probe sentences
```

## Data and licenses

- Code: MIT.
- Training data: [Vitamins and Supplements Customer Reviews](https://github.com/turkish-nlp-suite/Vitamins-Supplements-Reviews)
  by Duygu Altinok, Turkish NLP Suite — **CC BY-SA 4.0**. It is downloaded, not redistributed. Paper:
  Altinok, *A Diverse Set of Freely Available Linguistic Resources for Turkish*, ACL 2023.
- The trained weights (`src/trsent/model.json`) and the review excerpts in `reports/` derive from that dataset and
  are shared under **CC BY-SA 4.0**.

## Türkçe özet

Türkçe ürün yorumları için açıklanabilir bir duygu analizi modeli. ~200 bin gerçek müşteri yorumuyla eğitildi ve
eğitimde hiç görmediği ürünlerin 39 bin yorumunda test edildi: doğruluk %96,1, macro-F1 0,860, olumsuz sınıf F1 0,741.
Her tahminde kararı hangi kelimelerin verdiği gösteriliyor (doğrusal model olduğu için katkılar tam olarak toplanıyor).
Türkçeye özgü ön işleme var: I/İ dönüşümü, Türkçe karakterleri katlama ("cok guzel" = "çok güzel"), uzatmaları
kısaltma ("çoooook"), emojiler. Olumsuzluk çoğu zaman ayrı bir kelime olduğu için ("iyi değil") iki kelimelik
özellikler belirgin fark yaratıyor; karakter n-gram'ları denendi ama iyileştirmedi. Model 2,9 MB'lık bir JSON
dosyası; bağımlılıksız Python'da, API'de ve tarayıcıda aynı skoru verdiği testlerle doğrulanıyor. Zayıf yanları
dürüstçe raporlanıyor: başka alanlardaki 36 cümlelik küçük bir denemede %72, ironi ve "keşke çalışsaydı" gibi
yapıları anlamıyor.

## License

MIT for the code; CC BY-SA 4.0 for the model weights and data excerpts (see above).

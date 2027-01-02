"""
The classic public datasets of the DSCoEP Python and NLP lectures. Nothing is copied here and nothing is downloaded.

1. Files that are already in this repo: see FILES. A slide reads one by its bare name, pd.read_csv('titanic.csv'), and
   test_slide_listings.py puts the file beside the listing. A figure script uses path('titanic.csv').
2. Data that comes with an installed package:
     sklearn.datasets      load_iris, load_wine, load_breast_cancer, load_diabetes, load_digits
     plotly.data           tips, iris, gapminder, stocks, wind
     statsmodels.datasets  sunspots, co2, longley, engel (statsmodels.datasets.<name>.load_pandas().data)
3. NLTK corpora and spaCy models that are installed on the author's machine: names, movie_reviews, twitter_samples,
   stopwords, wordnet, treebank, brown, gutenberg; en_core_web_sm, en_core_web_md. Students install these once.

Do not use fetch_* of scikit-learn, sns.load_dataset or scipy.datasets: they download.
"""
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1]

# file name on the slide: (place under Code/, what it is good for)
FILES = {
    "titanic.csv": ("ml/data", "passengers: missing Age and Cabin, mixed column types, groups, survived or not"),
    "chipotle.tsv": ("ml/data", "restaurant orders: prices stored as text ('$2.39 '), repeated rows, NULL values"),
    "ozone.csv": ("ml/data", "New York air quality, 1973: missing readings, month and day columns"),
    "horse.csv": ("ml/data", "horse colic cases: many missing values in numbers and in categories"),
    "ufo.csv": ("ml/data", "UFO reports: dates as text, missing categories"),
    "Advertising.csv": ("ml/data", "TV, radio and newspaper budgets against sales: simple regression"),
    "diabetes.csv": ("ml/data", "Pima Indians diabetes with a header row: unequal classes, zeros that mean missing"),
    "bikeshare.csv": ("ml/data", "hourly bicycle rentals with weather: dates, groups, regression"),
    "morley.csv": ("ml/data", "Michelson's speed of light runs: spread and outliers in repeated measurements"),
    "Faults.NNA": ("mlcoep/datasets/session08_featureselection", "steel plate faults: no header, tab separated"),
    "sms.tsv": ("ml/data", "SMS Spam Collection: label and message, tab separated, no header; unequal classes"),
    "Restaurant_Reviews.tsv": ("ml/data", "restaurant reviews, liked or not: short texts for sentiment"),
}


def path(name):
    """Full path of a dataset file, by the name used on the slides."""
    return CODE_DIR / FILES[name][0] / name


if __name__ == "__main__":
    for file_name, (folder, use) in FILES.items():
        print(f"{file_name:24} {path(file_name).stat().st_size / 1000:7.0f} kB  {use}")

"""Writes the pipeline as Python source, then runs that same source.

There is no second, hidden implementation. `build_source()` produces the text
shown in the app and written to train.py, and `load_source()` executes it. If
the displayed code were wrong, the reported score would be wrong with it.
"""

from __future__ import annotations

from pprint import pformat
from typing import Any

MODELS: dict[str, tuple[str, str]] = {
    "logistic": ("sklearn.linear_model", "LogisticRegression"),
    "ridge": ("sklearn.linear_model", "Ridge"),
    "elastic_net": ("sklearn.linear_model", "ElasticNet"),
    "knn_classifier": ("sklearn.neighbors", "KNeighborsClassifier"),
    "knn_regressor": ("sklearn.neighbors", "KNeighborsRegressor"),
    "random_forest_classifier": ("sklearn.ensemble", "RandomForestClassifier"),
    "random_forest_regressor": ("sklearn.ensemble", "RandomForestRegressor"),
    "extra_trees_classifier": ("sklearn.ensemble", "ExtraTreesClassifier"),
    "extra_trees_regressor": ("sklearn.ensemble", "ExtraTreesRegressor"),
    "hist_gradient_boosting_classifier": ("sklearn.ensemble", "HistGradientBoostingClassifier"),
    "hist_gradient_boosting_regressor": ("sklearn.ensemble", "HistGradientBoostingRegressor"),
    "xgboost_classifier": ("xgboost", "XGBClassifier"),
    "xgboost_regressor": ("xgboost", "XGBRegressor"),
    "lightgbm_classifier": ("lightgbm", "LGBMClassifier"),
    "lightgbm_regressor": ("lightgbm", "LGBMRegressor"),
}

HELPERS = '''
def to_number(series):
    """Turn '$1,200', '45%' and '(300)' into numbers."""
    text = series.astype("string").str.strip()
    negative = text.str.match(r"^\\(.*\\)$", na=False).to_numpy(dtype=bool)
    text = text.str.replace(r"[$€£¥₹,%()\\s]", "", regex=True)
    number = pd.to_numeric(text, errors="coerce").astype("float64")
    return number.where(~negative, -number)
'''
DIVIDE = '''
def safe_divide(a, b):
    """Divide, leaving a gap (later imputed) wherever the denominator is zero."""
    result = pd.Series(a / b)
    return result.replace([np.inf, -np.inf], np.nan)
'''


def _call(class_name: str, params: dict[str, Any]) -> str:
    inner = ", ".join(f"{k}={v!r}" for k, v in params.items())
    line = f"{class_name}({inner})"
    if len(line) <= 88:
        return line
    return f"{class_name}(\n" + "".join(f"        {k}={v!r},\n" for k, v in params.items()) + "    )"


def _listing(name: str, values: Any) -> str:
    text = pformat(values, width=96, compact=True, sort_dicts=False)
    return f"{name} = {text}"


def prepare_source(recipe: dict) -> str:
    """Source of the constants and `prepare(df)`: raw table in, model inputs out."""
    parts = [_listing("TARGET", recipe["target"])]
    for key in ("numeric", "categorical", "high_cardinality", "text"):
        parts.append(_listing(key.upper(), recipe[key]))
    body: list[str] = ["    df = df.copy()"]
    needs_number, needs_divide = False, False

    for column in recipe["normalise"]:
        body += [
            f"    # {column}: merge spelling variants of the same value",
            f"    df[{column!r}] = df[{column!r}].astype('string').str.strip().str.lower()",
        ]
    if recipe["to_number"]:
        needs_number = True
        body += [
            "    # Numbers that were stored as text",
            f"    for column in {recipe['to_number']!r}:",
            "        df[column] = to_number(df[column])",
        ]
    if recipe["placeholder"]:
        body += [
            "    # Codes that mean 'unknown' or 'not applicable' become gaps",
            f"    for column, code in {recipe['placeholder']!r}.items():",
            "        df[column] = df[column].mask(df[column] == code)",
        ]
    if recipe["boolean"]:
        body += [
            "    # True/False become 1/0, and gaps stay gaps",
            f"    for column in {recipe['boolean']!r}:",
            "        df[column] = df[column].map({True: 1.0, False: 0.0, 'True': 1.0, 'False': 0.0}).astype('float64')",
        ]
    for column, start in recipe["dates"].items():
        body += [
            f"    # {column}: split the date into parts a model can use",
            f"    date = pd.to_datetime(df[{column!r}], errors='coerce', format='mixed')",
            f"    df[{column + '_month'!r}] = date.dt.month.astype('float64')",
            f"    df[{column + '_weekday'!r}] = date.dt.dayofweek.astype('float64')",
            f"    df[{column + '_days'!r}] = (date - pd.Timestamp({start!r})).dt.total_seconds() / 86400",
        ]
    if recipe["features"]:
        body.append("    # Engineered features")
        for feature in recipe["features"]:
            needs_divide = needs_divide or "safe_divide" in feature["code"]
            body.append(f"    df[{feature['name']!r}] = {feature['code']}")
    if recipe["clip"]:
        body += [
            "    # Limits measured on the training rows, so extreme values cannot dominate",
            f"    limits = {pformat(recipe['clip'], width=88, sort_dicts=False).replace(chr(10), chr(10) + '    ' * 4)}",
            "    for column, (low, high) in limits.items():",
            "        df[column] = df[column].astype('float64').clip(low, high)",
        ]
    if recipe["log"]:
        body += [
            "    # Long right tails, compressed",
            f"    for column in {recipe['log']!r}:",
            "        df[column] = np.log1p(df[column].clip(lower=0))",
        ]
    texts = recipe["categorical"] + recipe["high_cardinality"]
    if texts:
        body += [
            "    # Categories become text, and gaps become a category of their own",
            "    for column in CATEGORICAL + HIGH_CARDINALITY:",
            "        df[column] = df[column].astype('object').where(df[column].notna(), 'missing').astype(str)",
        ]
    if recipe["text"]:
        body += ["    for column in TEXT:", "        df[column] = df[column].fillna('').astype(str)"]
    body += [
        "    df[NUMERIC] = df[NUMERIC].astype('float64')" if recipe["numeric"] else "",
        "    return df[NUMERIC + CATEGORICAL + HIGH_CARDINALITY + TEXT]",
    ]
    source = "\n".join(parts) + "\n"
    if needs_number:
        source += "\n" + HELPERS
    if needs_divide:
        source += "\n" + DIVIDE
    source += "\n\ndef prepare(df):\n" + '    """Clean the raw table and build every model input."""\n'
    return source + "\n".join(line for line in body if line) + "\n"


def preprocessor_source(recipe: dict) -> str:
    steps, imports = [], {"from sklearn.compose import ColumnTransformer", "from sklearn.pipeline import make_pipeline"}
    if recipe["numeric"]:
        imports |= {"from sklearn.impute import SimpleImputer", "from sklearn.preprocessing import StandardScaler"}
        steps.append(
            "        ('numeric', make_pipeline(SimpleImputer(strategy='median', add_indicator=True), "
            "StandardScaler()), NUMERIC),"
        )
    if recipe["categorical"]:
        imports.add("from sklearn.preprocessing import OneHotEncoder")
        steps.append(
            "        ('categorical', OneHotEncoder(handle_unknown='infrequent_if_exist', min_frequency=5, "
            "sparse_output=False), CATEGORICAL),"
        )
    if recipe["high_cardinality"]:
        imports.add("from sklearn.preprocessing import TargetEncoder")
        kind = {"binary": "binary", "multiclass": "multiclass", "regression": "continuous"}[recipe["task"]]
        steps.append(
            f"        ('high_cardinality', TargetEncoder(target_type={kind!r}, random_state=SEED), HIGH_CARDINALITY),"
        )
    for column in recipe["text"]:
        imports |= {
            "from sklearn.feature_extraction.text import TfidfVectorizer",
            "from sklearn.decomposition import TruncatedSVD",
        }
        steps.append(
            f"        ({'text_' + column!r}, make_pipeline(TfidfVectorizer(max_features=2000, min_df=2, "
            f"ngram_range=(1, 2)), TruncatedSVD(20, random_state=SEED)), {column!r}),"
        )
    return (
        "\n".join(sorted(imports)) + "\n\n\ndef make_preprocessor():\n"
        '    """Learned steps. They are fitted inside each training fold, never on held-out rows."""\n'
        "    return ColumnTransformer([\n" + "\n".join(steps) + "\n    ])\n"
    )


def model_source(spec: dict, task: str, log_target: bool = False) -> str:
    """Source of `make_model()`. `spec` is one model, or a weighted blend of several."""
    members = spec["members"]
    imports = sorted({f"from {MODELS[m['key']][0]} import {MODELS[m['key']][1]}" for m in members})
    body: list[str] = []
    if len(members) == 1:
        body.append(f"    model = {_call(MODELS[members[0]['key']][1], members[0]['params'])}")
    else:
        kind = "VotingRegressor" if task == "regression" else "VotingClassifier"
        imports.append(f"from sklearn.ensemble import {kind}")
        extra = "" if task == "regression" else ", voting='soft'"
        body.append(f"    model = {kind}([")
        for index, member in enumerate(members):
            body.append(
                f"        ({member['key'] + '_' + str(index + 1)!r}, "
                f"{_call(MODELS[member['key']][1], member['params'])}),"
            )
        body.append(f"    ], weights={[m['weight'] for m in members]}{extra})")
    if log_target:
        imports.append("from sklearn.compose import TransformedTargetRegressor")
        body.append("    # The target has a long tail, so the model learns its logarithm")
        body.append("    model = TransformedTargetRegressor(model, func=np.log1p, inverse_func=np.expm1)")
    body.append("    return model")
    return "\n".join(sorted(set(imports))) + "\n\n\ndef make_model():\n" + "\n".join(body) + "\n"


def header(title: str = "") -> str:
    return (f'"""{title}"""\n' if title else "") + "import numpy as np\nimport pandas as pd\n\nSEED = 42\n"


def pipeline_source(recipe: dict) -> str:
    return "\n".join([header(), prepare_source(recipe), "", preprocessor_source(recipe)])


def load_source(source: str) -> dict[str, Any]:
    """Run generated source and return its names.

    The text is assembled from our own templates. Everything that comes from the
    user (column names, category values) is embedded with repr(), so it can only
    ever be a string literal.
    """
    namespace: dict[str, Any] = {"__name__": "generated_pipeline"}
    exec(compile(source, "<generated pipeline>", "exec"), namespace)  # noqa: S102
    return namespace

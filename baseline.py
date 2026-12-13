"""Baseline: LightGBM LambdaRank для ранжирования объявлений (метрика NDCG@10).

Запуск (файлы лежат в папке data):
    pip install numpy pandas lightgbm
    python baseline.py --data data
    python pack_submission.py submission.csv --candidates data/test.csv.gz --output submission-top10.txt

Ключи:  --no-user  без пользовательских признаков (для сравнения),  --no-text  без текстовых.
"""
import argparse
import re
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

KEY = ["search_id", "item_id"]
CATEGORICAL = ["category"]
STAT_KEYS = [["item_id"], ["location_id"], ["category"], ["query"], ["query", "item_id"]]


def ndcg10(df, score):
    """Метрика как в условии: при равных score выше меньший item_id."""
    d = df[["search_id", "item_id", "target"]].assign(score=np.asarray(score, dtype=float))

    def dcg(frame):
        pos = frame.groupby("search_id", sort=False).cumcount()
        gain = np.where(pos < 10, frame["target"] / np.log2(pos + 2), 0.0)
        return pd.Series(gain, index=frame.index).groupby(frame["search_id"]).sum()

    real = dcg(d.sort_values(["search_id", "score", "item_id"], ascending=[True, False, True]))
    ideal = dcg(d.sort_values(["search_id", "target"], ascending=[True, False]))
    ideal = ideal[ideal > 0]
    return float((real.loc[ideal.index] / ideal).mean())


def words(text):
    return set(re.findall(r"[a-zа-я0-9]+", text.lower().replace("ё", "е").replace("[скрыто]", " ")))


def trigrams(ws):
    return {w[i:i + 3] for w in ws for i in range(max(len(w) - 2, 1))}


def text_features(df):
    """Совпадение запроса и заголовка. Триграммы частично заменяют стемминг."""
    rows = []
    for q, t in zip(df["query"].fillna(""), df["title"].fillna("")):
        qw, tw = words(q), words(t)
        qg, tg = trigrams(qw), trigrams(tw)
        rows.append((
            len(qw), len(tw),
            len(qw & tw) / len(qw) if qw else np.nan,
            len(qg & tg) / len(qg) if qg else np.nan,
            len(qg & tg) / len(qg | tg) if qg | tg else np.nan,
        ))
    names = ["q_words", "t_words", "word_cover", "gram_cover", "gram_jaccard"]
    return pd.DataFrame(rows, columns=names, index=df.index)


def static_features(df, use_text):
    """Признаки без target. Считаются по train+test вместе."""
    out = df.copy()
    if use_text and {"query", "title"} <= set(out.columns):
        out = out.join(text_features(out))
    out["log_price"] = np.log1p(out["price"].clip(lower=0))

    groups = out.groupby("search_id", sort=False)
    out["group_size"] = groups["item_id"].transform("size")
    relative = ["pctr", "log_price", "item_age_days", "gram_cover", "word_cover",
                "user_item_views_7d", "user_logcat_views_7d"]
    for col in [c for c in relative if c in out.columns]:
        g = groups[col]
        mean, std = g.transform("mean"), g.transform("std")
        out[f"{col}_rank"] = g.rank(pct=True)
        out[f"{col}_diff"] = out[col] - mean
        out[f"{col}_z"] = (out[col] - mean) / (std + 1e-9)
        out[f"{col}_to_max"] = out[col] - g.transform("max")
    out["pctr_share"] = out["pctr"] / (groups["pctr"].transform("sum") + 1e-9)

    out["item_shows"] = out.groupby("item_id")["item_id"].transform("size")
    out["item_shows_day"] = out.groupby(["item_id", "day"])["item_id"].transform("size")
    out["item_price_change"] = out["price"] / (out.groupby("item_id")["price"].transform("median") + 1)
    cat_day = out.groupby(["category", "day"])["log_price"].transform("median")
    out["price_vs_category"] = out["log_price"] - cat_day
    if "query" in out.columns:
        out["query_shows"] = out.groupby("query", dropna=False)["search_id"].transform("size")

    for col in CATEGORICAL:
        out[col] = pd.factorize(out[col])[0]
    return out


def history_stats(history, rows, keys, alpha=20.0):
    """Сглаженные доли открытий/контактов по ключу, только из history."""
    h = history[keys].copy()
    h["n"] = 1.0
    h["click"] = (history["target"] > 0).astype(float)
    h["contact"] = (history["target"] == 3).astype(float)
    h["pctr"] = history["pctr"].astype(float)
    agg = h.groupby(keys)[["n", "click", "contact", "pctr"]].sum().reset_index()
    m = rows[keys].merge(agg, on=keys, how="left")
    m.index = rows.index
    n = m["n"].fillna(0)
    name = "_".join(keys)
    res = pd.DataFrame(index=rows.index)
    res[f"{name}_hist_n"] = n
    for col in ["click", "contact"]:
        prior = (history["target"] > 0 if col == "click" else history["target"] == 3).mean()
        res[f"{name}_{col}_rate"] = (m[col].fillna(0) + alpha * prior) / (n + alpha)
    res[f"{name}_click_vs_pctr"] = (m["click"].fillna(0) + alpha * 0.1) / (m["pctr"].fillna(0) + alpha * 0.1)
    return res


def add_history(labeled, rows, keys_list, by_day):
    """by_day=True: для каждого дня только прошлые дни (обучение).
    by_day=False: вся история labeled (валидация и test)."""
    parts = [rows]
    for keys in keys_list:
        if not by_day:
            parts.append(history_stats(labeled, rows, keys))
            continue
        chunks = []
        for day, chunk in rows.groupby("day"):
            past = labeled[labeled["day"] < day]
            if len(past):
                chunks.append(history_stats(past, chunk, keys))
        if chunks:
            parts.append(pd.concat(chunks).reindex(rows.index))
    return pd.concat(parts, axis=1)


def feature_list(df, no_user):
    drop = {"search_id", "item_id", "target", "query", "title", "day", "is_test", "location_id"}
    cols = [c for c in df.columns if c not in drop]
    if no_user:
        cols = [c for c in cols if not c.startswith(("user_", "price_vs_user"))]
    return cols


def to_dataset(df, cols, reference=None):
    df = df.sort_values(KEY)
    return lgb.Dataset(
        df[cols], label=df["target"], group=df.groupby("search_id", sort=False).size().to_numpy(),
        categorical_feature=[c for c in CATEGORICAL if c in cols], reference=reference,
        free_raw_data=False,
    )


PARAMS = dict(
    objective="lambdarank", metric="ndcg", eval_at=[10],
    label_gain=[0, 1, 2, 3],  # линейный gain, как в метрике (по умолчанию было бы 0,1,3,7)
    lambdarank_truncation_level=20,
    learning_rate=0.03, num_leaves=63, min_data_in_leaf=200,
    feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=5.0,
    verbosity=-1,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("."))
    ap.add_argument("--no-user", action="store_true")
    ap.add_argument("--no-text", action="store_true")
    args = ap.parse_args()

    types = {"search_id": "string", "item_id": "string", "query": "string", "title": "string"}
    train = pd.read_csv(args.data / "train.csv.gz", dtype=types)
    test = pd.read_csv(args.data / "test.csv.gz", dtype=types)

    full = pd.concat([train.assign(is_test=0), test.assign(is_test=1)], ignore_index=True)
    full = static_features(full, not args.no_text)
    tr = full[full.is_test == 0].copy()
    te = full[full.is_test == 1].drop(columns="target").copy()
    tr["target"] = tr["target"].astype(int)

    days = np.sort(tr["day"].unique())
    test_days = test["day"].nunique()
    n_valid = min(max(test_days, 1), len(days) // 3)
    cut = days[-n_valid]
    print(f"train: {len(tr):,} строк, {tr.search_id.nunique():,} выдач, дни {days[0]}..{days[-1]}")
    print(f"test:  {len(te):,} строк, {te.search_id.nunique():,} выдач, дни {te.day.min()}..{te.day.max()}")
    print(f"валидация: дни >= {cut}")

    keys_list = [k for k in STAT_KEYS if set(k) <= set(tr.columns)]
    past = tr[tr.day < cut]
    fit = add_history(past, past, keys_list, by_day=True)
    valid = add_history(past, tr[tr.day >= cut], keys_list, by_day=False)
    # первый день не имеет истории и в обучении только мешает
    fit = fit[fit.day > days[0]]

    cols = feature_list(fit, args.no_user)
    valid = valid.reindex(columns=fit.columns)
    print("\nОриентиры на валидации:")
    print(f"  порядок по item_id : {ndcg10(valid, np.zeros(len(valid))):.5f}")
    print(f"  только pctr        : {ndcg10(valid, valid.pctr.fillna(0)):.5f}")

    print("(ndcg@10 в логе LightGBM выше настоящего: выдачи без действий он считает за 1)")
    dfit = to_dataset(fit, cols)
    dvalid = to_dataset(valid, cols, reference=dfit)
    model = lgb.train(
        dict(PARAMS, seed=0), dfit, num_boost_round=5000, valid_sets=[dvalid],
        callbacks=[lgb.early_stopping(200), lgb.log_evaluation(100)],
    )
    pred = model.predict(valid[cols], num_iteration=model.best_iteration)
    print(f"\n  LambdaRank         : {ndcg10(valid, pred):.5f}  (деревьев: {model.best_iteration})")
    imp = pd.Series(model.feature_importance("gain"), index=cols).sort_values(ascending=False)
    print("\nТоп-20 признаков:\n" + (imp / imp.sum()).head(20).round(4).to_string())

    # Финальное обучение на всём train, усреднение по трём seed
    final = add_history(tr, tr, keys_list, by_day=True)
    final = final[final.day > days[0]].reindex(columns=fit.columns)
    test_x = add_history(tr, te, keys_list, by_day=False)
    dfinal = to_dataset(final, cols)
    rounds = int(model.best_iteration * 1.1) + 1
    score = np.zeros(len(test_x))
    for seed in range(3):
        m = lgb.train(dict(PARAMS, seed=seed), dfinal, num_boost_round=rounds)
        score += m.predict(test_x[cols]) / 3

    sub = test_x[KEY].assign(score=score)
    sample_path = args.data / "sample_submission.csv"
    if sample_path.exists():
        sample = pd.read_csv(sample_path, dtype=types, usecols=KEY)
        sub = sample.merge(sub, on=KEY, how="left", validate="one_to_one")
    assert np.isfinite(sub.score).all() and len(sub) == len(test)
    sub.to_csv("submission.csv", index=False)
    print("\nГотово: submission.csv")


if __name__ == "__main__":
    main()

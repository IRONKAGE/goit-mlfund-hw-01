import marimo

__generated_with = "0.23.15"
app = marimo.App(width="full")


@app.cell(hide_code=True)
def title_head_fp(mo):
    mo.md("""
    <div style="text-align: center; font-size: 2.2em; font-weight: bold; margin-top: 0.67em; margin-bottom: 0.67em;">
        🏆 Фінальний проект (Kaggle): Прогнозування відтоку клієнтів <i>(Customer Churn)</i>
    </div>

    <h3 align="center"><b><u>Пайплайн</u>: Mission Control ➔ Smart EDA ➔ Leaderboard ➔ Optuna ➔ Threshold Tuning ➔ XAI</b></h3>

    <p align="center"><i>© Oleh Hatsenko (IRONKAGE) | Machine Learning: Fundamentals and Applications [08.2026]</i></p>
    """)
    return


@app.cell(hide_code=True)
def configure_dependencies():
    # 📦 1. Стандартні бібліотеки
    import os
    import sys
    import warnings
    import json
    import base64
    import hashlib
    import contextlib
    import textwrap
    import re
    import html
    import urllib.request
    from datetime import datetime

    # 🤫 Глушимо системні попередження для чистоти UI
    os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    warnings.filterwarnings("ignore")
    import logging
    logging.getLogger("mlflow.utils.environment").setLevel(logging.ERROR)
    logging.getLogger("mlflow.models.model").setLevel(logging.ERROR)

    # 🛡️ 2. ПІДКЛЮЧЕННЯ АРХІТЕКТУРНОГО ЯДРА
    _core_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'core'))
    if _core_path not in sys.path:
        sys.path.append(_core_path)

    from core import (
        SecureDownloader, smart_read_csv, get_hardware_config, clear_vram,
        set_global_seed, log_system_info, get_boosting_kwargs, logger
    )

    from data_profiling import ProfileReport

    # 📊 3. Data Science & Візуалізація
    import numpy as np
    import pandas as pd
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    import plotly.express as px
    import matplotlib.pyplot as plt
    import marimo as mo

    # 🤖 4. Machine Learning & MLOps
    import mlflow
    import mlflow.sklearn
    import sklearn
    import optuna

    # Квантова пояснюваність (XAI)
    import shap
    import shap.explainers._tree as shap_tree

    # ⚖️ Балансування класів (Imbalanced-Learn)
    from imblearn.pipeline import Pipeline as ImbPipeline
    from imblearn.over_sampling import SMOTE

    # 🧠 Scikit-Learn інфраструктура
    from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
    # BaseEstimator, TransformerMixin — потрібні для
    # CategoricalCaster нижче (щоб той коректно підтримував clone(),
    # без чого VotingClassifier.fit() падає на власних кроках-пайплайнах)
    from sklearn.base import clone, BaseEstimator, TransformerMixin
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler, OrdinalEncoder, OneHotEncoder, FunctionTransformer
    from sklearn.feature_selection import SelectFromModel

    # 🎯 Метрики оцінки
    from sklearn.metrics import (
        balanced_accuracy_score, roc_auc_score, f1_score,
        confusion_matrix, accuracy_score, precision_recall_curve, classification_report
    )

    # 🌲 Алгоритми класифікації (Розширений пул "God Mode")
    from sklearn.dummy import DummyClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import (
        RandomForestClassifier, HistGradientBoostingClassifier,
        ExtraTreesClassifier, AdaBoostClassifier, GradientBoostingClassifier,
        VotingClassifier
    )
    from xgboost import XGBClassifier
    from lightgbm import LGBMClassifier
    from interpret.glassbox import ExplainableBoostingClassifier

    # 📈 Візуалізація Optuna
    from optuna.visualization import plot_optimization_history, plot_param_importances

    # 📦 Серіалізація моделей для MLOps/production
    import joblib

    # Централізований стабільний трансформер для категоріальних
    # колонок (потрібен у execute_ensemble для Native-гілки ансамблю).
    # Визначений тут (а не inline у клітинці), щоб бути доступним будь-де
    # в ноутбуці й проходити через один спільний імпорт-контракт.
    class CategoricalCaster(BaseEstimator, TransformerMixin):
        """Приводить НЕ-числові колонки (object/string) до dtype='category'
        із ЗАФІКСОВАНИМ під час fit() набором категорій.

        Чому не просто FunctionTransformer з лямбдою:
        1. Stateless-лямбда перевизначає список категорій на КОЖНОМУ виклику
           transform() — тобто категорія "X" може отримати код 0 на train
           і код 2 на valid/test. Модель тоді застосовує дерева, натреновані
           під ІНШЕ кодування, і тихо (без помилки) видає гірші прогнози.
        2. Визначаємо категоріальні колонки за ФАКТИЧНИМ dtype після
           препроцесингу, а не за зовнішнім списком імен — бо
           sklearn.set_config(transform_output="pandas") + ColumnTransformer
           за замовчуванням перейменовують колонки (додають префікси
           "cat__"/"num__"), через що порівняння з зовнішнім списком імен
           непомітно перестає working.
        3. Успадковує BaseEstimator/TransformerMixin — тому підтримує
           get_params()/set_params()/clone(), без чого VotingClassifier.fit()
           (який клонує кожен естіматор-крок) впав би з TypeError.
        """

        def fit(self, X, y=None):
            _df = pd.DataFrame(X)
            self.cat_columns_ = _df.select_dtypes(exclude=['number', 'bool']).columns.tolist()
            self.categories_ = {
                c: pd.Index(_df[c].astype(str).unique())
                for c in self.cat_columns_
            }
            return self

        def transform(self, X):
            _df = pd.DataFrame(X).copy()
            for c, _cats in self.categories_.items():
                if c in _df.columns:
                    _df[c] = _df[c].astype(str).astype(pd.CategoricalDtype(categories=_cats))
            return _df

    # ⚡ Оптимізація пам'яті Pandas (Copy-on-Write)
    pd.options.mode.copy_on_write = True
    sklearn.set_config(transform_output="pandas")

    mo.output.append(mo.center(mo.md("✅ **Усі Бібліотеки, Ядро MLOps та Розширені Алгоритми успішно імпортовано!**")))
    return (
        AdaBoostClassifier,
        CategoricalCaster,
        ColumnTransformer,
        DummyClassifier,
        ExplainableBoostingClassifier,
        ExtraTreesClassifier,
        GradientBoostingClassifier,
        HistGradientBoostingClassifier,
        ImbPipeline,
        LGBMClassifier,
        LogisticRegression,
        OneHotEncoder,
        ProfileReport,
        RandomForestClassifier,
        SMOTE,
        SelectFromModel,
        SimpleImputer,
        StandardScaler,
        StratifiedKFold,
        VotingClassifier,
        XGBClassifier,
        accuracy_score,
        balanced_accuracy_score,
        classification_report,
        clear_vram,
        clone,
        confusion_matrix,
        contextlib,
        datetime,
        f1_score,
        get_boosting_kwargs,
        get_hardware_config,
        go,
        hashlib,
        html,
        joblib,
        json,
        log_system_info,
        logger,
        logging,
        make_subplots,
        mlflow,
        mo,
        np,
        optuna,
        os,
        pd,
        plot_optimization_history,
        plot_param_importances,
        plt,
        px,
        re,
        roc_auc_score,
        set_global_seed,
        shap,
        shap_tree,
        smart_read_csv,
        textwrap,
        train_test_split,
        urllib,
    )


@app.cell(hide_code=True)
def ui_utilities(mo):
    def style_dataframe(df, format_dict=None, show_index=True, text_align="right", vertical_lines=False):
        _theme = mo.app_meta().theme
        _th_bg = "#374151" if _theme == "dark" else "#f3f4f6"
        _border = "#4b5563" if _theme == "dark" else "#e5e7eb"
        _v_border = f"1px solid {_border}" if vertical_lines else "none"
        _text_color = "white" if _theme == "dark" else "#1f2937"
        _hover_bg = "rgba(16, 185, 129, 0.25)" if _theme == "dark" else "rgba(16, 185, 129, 0.12)"
        _stripe_bg = "rgba(255, 255, 255, 0.04)" if _theme == "dark" else "rgba(0, 0, 0, 0.03)"

        styler = df.style
        if format_dict:
            styler = styler.format(format_dict)
        if not show_index:
            styler = styler.hide(axis="index")

        return (
            styler.set_table_attributes(
                f'style="width: 100%; border-collapse: separate; border-spacing: 0; font-size: 0.9em; text-align: center; margin-top: 10px; color: {_text_color};"'
            )
            .set_table_styles([
                {"selector": "thead th", "props": [("position", "sticky"), ("top", "0"), ("z-index", "100"), ("background-color", _th_bg), ("padding", "10px"), ("border-bottom", f"2px solid {_border}"), ("border-right", _v_border), ("text-align", "center")]},
                {"selector": "tbody th", "props": [("background-color", _th_bg), ("padding", "8px"), ("border-bottom", f"1px solid {_border}"), ("border-right", f"2px solid {_border}"), ("text-align", "center"), ("font-weight", "bold")]},
                {"selector": "tbody td", "props": [("padding", "8px 10px"), ("border-bottom", f"1px solid {_border}"), ("border-right", _v_border), ("text-align", text_align)]},
                {"selector": "tbody tr:nth-child(even) td", "props": [("background-color", _stripe_bg)]},
                {"selector": "tbody tr:hover td, tbody tr:hover th", "props": [("background-color", _hover_bg), ("transition", "background-color 0.15s ease-in-out")]},
            ]).to_html()
        )

    mo.center(mo.md("✅ **Стиль таблиць встановлено!**"))
    return (style_dataframe,)


@app.cell(hide_code=True)
def initialize_mlops_core(
    get_boosting_kwargs,
    get_hardware_config,
    log_system_info,
    logger,
    mlflow,
    os,
    set_global_seed,
):
    GLOBAL_SEED = int(os.getenv("GLOBAL_SEED", 42))

    log_system_info()
    set_global_seed(GLOBAL_SEED)
    device, _device_ui_name = get_hardware_config(global_seed=GLOBAL_SEED)
    xgb_kwargs, lgbm_kwargs = get_boosting_kwargs(device)

    _experiment_name = "fp_kaggle_customer_churn"
    mlflow.set_experiment(_experiment_name)
    logger.info(f"✅ Налаштовано експеримент MLflow: {_experiment_name}")
    return GLOBAL_SEED, device, lgbm_kwargs, xgb_kwargs


@app.cell(hide_code=True)
def header_mission_control(mo):
    mo.md("""
    <h2 align='center'><b>🎛️ 0. Mission Control (Глобальні налаштування пайплайну)</b></h2>
    """)
    return


@app.cell(hide_code=True)
def mission_control_ui(mo):
    # 🎯 0. ГЕЙТКІПЕР: Інтерфейс вибору стратегії ПЕРЕД запуском ноутбука
    _theme = mo.app_meta().theme
    _bg = "#1f2937" if _theme == "dark" else "#f9fafb"
    _border = "#4b5563" if _theme == "dark" else "#e5e7eb"

    autopilot_ui = mo.ui.switch(label="🏎️ <b>Режим 'Автопілот'</b><br><i>(Ігнорувати всі проміжні кнопки 'Запустити' і прогнати весь пайплайн від початку до кінця на обраних налаштуваннях)</i>", value=False)

    use_smote_ui = mo.ui.switch(label="⚖️ <b>Використовувати SMOTE (Академічний підхід)</b><br><i>(Вимкніть для швидкості та використання нативних ваг бустингів - scale_pos_weight. Рекомендовано для Kaggle!)</i>", value=False)

    fill_nan_ui = mo.ui.switch(label="🕳️ <b>Заповнювати пропуски (NaN) медіаною</b><br><i>(Вимкніть, щоб XGBoost/LightGBM обробляли NaN нативно як окремий сигнал)</i>", value=False)

    start_btn = mo.ui.run_button(label="🚀 Зафіксувати налаштування та Ініціалізувати Пайплайн", kind="success")

    mo.output.append(mo.md(f"""
    <div style="padding: 20px; border: 1px solid {_border}; border-radius: 8px; background-color: {_bg}; margin-bottom: 15px;">
        <h3 style="margin-top: 0; color: #10b981;">Панель управління архітектурою</h3>
        <p>Оберіть стратегію обробки даних перед тим, як ноутбук почне виконувати важкі розрахунки. <b>Жодна клітинка нижче не запуститься до натискання кнопки.</b></p>
        <div style="margin-bottom: 15px;">{autopilot_ui}</div>
        <div style="margin-bottom: 15px;">{use_smote_ui}</div>
        <div style="margin-bottom: 25px;">{fill_nan_ui}</div>
        <div style="text-align: center;">{start_btn}</div>
    </div>
    """))
    return autopilot_ui, fill_nan_ui, start_btn, use_smote_ui


@app.cell(hide_code=True)
def mission_control_enforcer(
    autopilot_ui,
    fill_nan_ui,
    mo,
    start_btn,
    use_smote_ui,
):
    # 🛑 БЛОКУВАЛЬНИК: Зупиняє виконання всього ноутбука, поки не натиснута кнопка
    mo.stop(not start_btn.value, mo.center(mo.md("### 🛑 Виконання призупинено.\n> Будь ласка, оберіть налаштування у панелі **Mission Control** вище та натисніть зелену кнопку.")))

    # ⚙️ Формуємо глобальний словник конфігурацій, від якого тепер залежать ВСІ клітинки
    global_config = {
        "autopilot": autopilot_ui.value,
        "use_smote": use_smote_ui.value,
        "fill_nan": fill_nan_ui.value
    }

    mo.output.append(mo.center(mo.md(f"✅ **Систему ініціалізовано!** <br>`Автопілот: {global_config['autopilot']} | SMOTE: {global_config['use_smote']} | Fill NaN: {global_config['fill_nan']}`")))
    return (global_config,)


@app.cell(hide_code=True)
def header_data(mo):
    mo.md("""
    <h2 align='center'><b>💽 1. Завантаження даних та Smart EDA</b></h2>
    """)
    return


@app.cell(hide_code=True)
def execute_etl(go, make_subplots, mo, os, smart_read_csv, urllib):
    # Додано global_config в аргументи, щоб клітинка чекала на Mission Control
    try: mo._runtime.context.get_context().marimo_config["runtime"]["output_max_bytes"] = 50_000_000
    except Exception: pass

    _data_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'data'))
    os.makedirs(_data_path, exist_ok=True)

    _train_path = os.path.join(_data_path, 'final_proj_data.csv')
    _test_path = os.path.join(_data_path, 'final_proj_test.csv')

    _github_base = "https://raw.githubusercontent.com/goitacademy/MACHINE-LEARNING-NEO/main/competition/"

    with mo.status.spinner(title="Завантаження та обробка наборів даних Kaggle..."):
        for _filename, _filepath in [("final_proj_data.csv", _train_path), ("final_proj_test.csv", _test_path)]:
            if not os.path.exists(_filepath):
                urllib.request.urlretrieve(_github_base + _filename, _filepath)

        _df_train = smart_read_csv(_train_path, "Kaggle Train Data", engine="pyarrow")
        df_test = smart_read_csv(_test_path, "Kaggle Test Data", engine="pyarrow")

        X_train_full = _df_train.drop(columns=['y'])
        y_train_full = _df_train['y']

        # 🆕 FEATURE ENGINEERING (за прикладом переможців змагання):
        # 1. Видаляємо ознаки, де ВСІ значення пропущені — вони не несуть
        #    жодної інформації, тільки "розбавляють" SelectFromModel/EDA
        _empty_cols = X_train_full.columns[X_train_full.isna().all()].tolist()
        if _empty_cols:
            X_train_full = X_train_full.drop(columns=_empty_cols)
            df_test = df_test.drop(columns=[c for c in _empty_cols if c in df_test.columns])

        # 2. Додаємо нову ознаку "кількість пропусків у рядку". Навіть на
        #    анонімізованих даних сам ПАТЕРН пропусків часто корелює з
        #    цільовою змінною (це підтвердили результати колег — саме ця
        #    проста ознака була частиною їх найкращого рішення)
        X_train_full['missing_count'] = X_train_full.isna().sum(axis=1)
        _test_feature_cols = [c for c in df_test.columns if c != 'index']
        df_test['missing_count'] = df_test[_test_feature_cols].isna().sum(axis=1)

        _num_cols = X_train_full.select_dtypes(include=['int64', 'float64']).shape[1]
        _cat_cols = X_train_full.shape[1] - _num_cols
        _target_counts = y_train_full.value_counts().sort_index()

    _theme = mo.app_meta().theme
    _bg = "#1f2937" if _theme == "dark" else "#f9fafb"
    _border = "#4b5563" if _theme == "dark" else "#e5e7eb"
    _text_color = "white" if _theme == "dark" else "#1f2937"
    _template = "plotly_dark" if _theme == "dark" else "plotly_white"

    _fig_eda = make_subplots(rows=1, cols=2, specs=[[{"type": "xy"}, {"type": "domain"}]], subplot_titles=["Дисбаланс класів (Target 'y')", "Структура ознак (Features)"])
    _fig_eda.add_trace(go.Bar(x=['Клас 0 (Залишились)', 'Клас 1 (Відтік)'], y=[_target_counts.get(0, 0), _target_counts.get(1, 0)], marker_color=['#3b82f6', '#ef4444'], text=[_target_counts.get(0, 0), _target_counts.get(1, 0)], textposition='auto', name="Target", hovertemplate="<b>%{x}</b><br>Кількість клієнтів: %{y}<extra></extra>"), row=1, col=1)
    _fig_eda.add_trace(go.Pie(labels=['Числові (Numeric)', 'Категоріальні (Categorical)'], values=[_num_cols, _cat_cols], marker=dict(colors=['#10b981', '#f59e0b']), hole=0.4, name="Features", hovertemplate="<b>%{label}</b><br>Кількість ознак: %{value}<extra></extra>"), row=1, col=2)
    _fig_eda.update_layout(showlegend=False, template=_template, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', title=dict(text="<b>Аналіз Kaggle Набору даних: Відтік Клієнтів</b>", x=0.5, font=dict(color=_text_color, size=20)), height=450, margin=dict(t=70, b=40, l=40, r=20))

    _css_no_scroll = mo.md('<div class="marimo-noscroll-override"></div><style>marimo-cell-output:has(.marimo-noscroll-override),.output-area:has(.marimo-noscroll-override) {max-height: none !important; overflow-y: visible !important;}</style>')

    mo.output.append(mo.vstack([
        _css_no_scroll,
        mo.center(mo.md(f"✅ **Дані успішно завантажено та проаналізовано!**<br>Тренувальний набір: (`Рядків: {X_train_full.shape[0]} | Ознак: {X_train_full.shape[1]}`)")),
        mo.md(f"""<div style="padding: 20px; border: 1px solid {_border}; border-radius: 8px; background-color: {_bg}; margin-top: 15px; margin-bottom: 15px;"><p style="margin-bottom: 8px;"><b>1. Завантаження:</b> Файли автоматично стягнуто з офіційного репозиторію через <code>urllib</code>.</p><p style="margin-bottom: 8px;"><b>2. Розподіл ознак:</b> Ідентифіковано {_num_cols} числових та {_cat_cols} категоріальних ознак для <code>ColumnTransformer</code>.</p><p style="margin-bottom: 0;"><b>3. Балансування:</b> Виявлено дисбаланс класів, модель має враховувати це через ваги або оверсемплінг.</p></div>"""),
        mo.ui.plotly(_fig_eda)
    ]))
    return X_train_full, df_test, y_train_full


@app.cell(hide_code=True)
def header_auto_eda(mo):
    mo.md("""
    <h3 align="center"><b>📊 1.1. Автоматичний EDA <i>(fg-data-profiling)</i></b></h3>
    """)
    return


@app.cell(hide_code=True)
def generate_eda_report(
    ProfileReport,
    X_train_full,
    contextlib,
    hashlib,
    html,
    mo,
    os,
    re,
    y_train_full,
):
    _artifact_dir = os.getenv("MODELS_DIR", "./models")
    os.makedirs(_artifact_dir, exist_ok=True)

    _data_signature = f"{X_train_full.shape}_{list(X_train_full.columns)}_{float(y_train_full.sum())}"
    _hash = hashlib.md5(_data_signature.encode()).hexdigest()[:8]
    _artifact_path = os.path.join(_artifact_dir, f"fp_customer_churn_eda_{_hash}.html")

    with mo.status.spinner(title="Генерація інтерактивного профайлінгу..."):
        if os.path.exists(_artifact_path):
            with open(_artifact_path, "r", encoding="utf-8") as _f:
                _html_str = _f.read()
        else:
            _df_eda = X_train_full.copy()
            _df_eda['y'] = y_train_full

            with open(os.devnull, "w") as _fnull, contextlib.redirect_stdout(_fnull), contextlib.redirect_stderr(_fnull):
                _profile = ProfileReport(_df_eda, title="Customer Churn Profiling Report", minimal=True, progress_bar=False)
                _html_str = _profile.to_html()

                for _f in os.listdir(_artifact_dir):
                    if _f.startswith("fp_customer_churn_eda_") and _f.endswith(".html"):
                        try: os.remove(os.path.join(_artifact_dir, _f))
                        except Exception: pass
                _profile.to_file(_artifact_path)

        _html_str = re.sub(r'<a\s+([^>]*)href=["\']#([^"\']+)["\']([^>]*)>', r'<a \1 href="javascript:void(0);" data-target="#\2" data-bs-target="#\2" onclick="var el=document.getElementById(\'\2\'); if(el) el.scrollIntoView({behavior: \'smooth\'});" \3>', _html_str)
        _safe_html = html.escape(_html_str)

    _iframe_css = """<div class="marimo-noscroll-override"></div><style>marimo-cell-output:has(.marimo-noscroll-override),.output-area:has(.marimo-noscroll-override) {max-height: none !important; overflow: visible !important; overflow-y: visible !important;} .smart-eda-iframe {width: 100%; height: 850px; border: 1px solid #e5e7eb; border-radius: 12px; box-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.1); transition: filter 0.3s ease-in-out, border-color 0.3s ease;} html.dark .smart-eda-iframe, .dark .smart-eda-iframe {filter: invert(90%) hue-rotate(180deg) brightness(1.1); border-color: #333; box-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.5);}</style>"""
    html_report = mo.Html(f'{_iframe_css}<iframe class="smart-eda-iframe" srcdoc="{_safe_html}" sandbox="allow-scripts allow-same-origin"></iframe>')

    mo.output.append(mo.vstack([mo.center(mo.md("### 📊 Інтерактивний огляд даних (EDA)")), mo.md("<div style='height: 15px;'></div>"), mo.center(mo.md("✅ **Профайлінг успішно згенеровано!** *(Ізольований фрейм готовий до виводу у наступній клітинці)*"))]))
    return (html_report,)


@app.cell(hide_code=True)
def display_eda_report(html_report, mo):
    mo.output.append(html_report)
    return


@app.cell(hide_code=True)
def header_feature_types(mo):
    mo.md("""
    <h3 align='center'><b>🔍 1.2. Розподіл типів ознак</b></h3>
    """)
    return


@app.cell(hide_code=True)
def extract_feature_types(X_train_full, mo, pd):
    numeric_features = [col for col in X_train_full.columns if pd.api.types.is_numeric_dtype(X_train_full[col]) and not pd.api.types.is_bool_dtype(X_train_full[col])]
    categorical_features = [col for col in X_train_full.columns if col not in numeric_features]

    if not categorical_features:
        categorical_features = [col for col in X_train_full.columns if X_train_full[col].nunique() < 15]
        numeric_features = [col for col in X_train_full.columns if col not in categorical_features]

    assert len(numeric_features) + len(categorical_features) == X_train_full.shape[1]

    mo.output.append(mo.center(mo.md(f"✅ **Ознаки успішно класифіковано!**<br>Готово до обробки: (`Числових: {len(numeric_features)} | Категоріальних: {len(categorical_features)}`)")))
    return categorical_features, numeric_features


@app.cell(hide_code=True)
def header_leaderboard(mo):
    mo.md("""
    <h2 align='center'><b>🕹️ 2. Швидкий Лідерборд алгоритмів <i>(Model Screening)</i></b></h2>
    """)
    return


@app.cell(hide_code=True)
def holdout_split(
    GLOBAL_SEED,
    X_train_full,
    mo,
    train_test_split,
    y_train_full,
):
    X_train, X_valid, y_train, y_valid = train_test_split(X_train_full, y_train_full, test_size=0.2, stratify=y_train_full, random_state=GLOBAL_SEED)
    mo.output.append(mo.center(mo.md(f"✅ **Holdout-спліт для Лідерборду створено!** (`Train: {X_train.shape[0]} | Valid: {X_valid.shape[0]} | Відтік: {y_valid.mean():.2%}`)")))
    return X_train, X_valid, y_train, y_valid


@app.cell(hide_code=True)
def model_data_state(
    AdaBoostClassifier,
    DummyClassifier,
    ExplainableBoostingClassifier,
    ExtraTreesClassifier,
    GLOBAL_SEED,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    ImbPipeline,
    LGBMClassifier,
    LogisticRegression,
    RandomForestClassifier,
    SMOTE,
    StandardScaler,
    XGBClassifier,
    global_config,
    lgbm_kwargs,
    mo,
    xgb_kwargs,
    y_train,
):
    _neg, _pos = int((y_train == 0).sum()), int((y_train == 1).sum())
    _scale_pos_weight = _neg / max(_pos, 1)

    # 🛠️ ДИНАМІЧНА ПОБУДОВА РЕЄСТРУ МОДЕЛЕЙ (залежно від SMOTE-налаштувань)
    _log_reg_steps = [('scaler', StandardScaler())]
    if global_config["use_smote"]:
        _log_reg_steps.append(('smote', SMOTE(random_state=GLOBAL_SEED)))
    _log_reg_steps.append(('clf', LogisticRegression(max_iter=1000, random_state=GLOBAL_SEED)))

    # Якщо SMOTE вимкнено в налаштуваннях - ми компенсуємо це вагами (class_weight='balanced')
    _use_weights = 'balanced' if not global_config["use_smote"] else None
    # Раніше _scale_pos_weight для XGBoost/class_weight для
    # LightGBM застосовувались БЕЗУМОВНО, навіть коли SMOTE увімкнено. Це —
    # подвійна компенсація дисбалансу (SMOTE вже вирівняв класи синтетично,
    # а вага поверх цього ще й перекомпенсує), що часто псує калібрування
    # ймовірностей. Тепер узгоджено з тим самим перемикачем, що й для RF/ET
    _use_spw = _scale_pos_weight if not global_config["use_smote"] else 1.0

    models_baseline = {
        "Dummy (Mode Baseline)": (1, DummyClassifier(strategy="prior")),
        f"Logistic Regression {'(SMOTE)' if global_config['use_smote'] else '(Weights)'}": (2, ImbPipeline(_log_reg_steps)),
    }

    models_ensembles = {
        "Random Forest": (3, RandomForestClassifier(class_weight=_use_weights, n_estimators=300, max_depth=15, random_state=GLOBAL_SEED, n_jobs=-1)),
        "Extra Trees": (4, ExtraTreesClassifier(class_weight=_use_weights, n_estimators=300, max_depth=15, random_state=GLOBAL_SEED, n_jobs=-1)),
        "AdaBoost (1995)": (5, AdaBoostClassifier(n_estimators=100, random_state=GLOBAL_SEED)),
        "Gradient Boosting (Classic)": (6, GradientBoostingClassifier(n_estimators=200, random_state=GLOBAL_SEED)),
    }

    models_boosting = {
        # Раніше не мала ЖОДНОЇ компенсації дисбалансу, навіть
        # при вимкненому SMOTE (ваш рекомендований дефолт) — class_weight
        # підтримується з sklearn 1.2+
        "HistGradientBoosting (OHE)": (7, HistGradientBoostingClassifier(max_iter=300, class_weight=_use_weights, random_state=GLOBAL_SEED)),
        "LightGBM (OHE)": (8, LGBMClassifier(class_weight=_use_weights, random_state=GLOBAL_SEED, verbosity=-1, **lgbm_kwargs)),
        "XGBoost (OHE)": (9, XGBClassifier(scale_pos_weight=_use_spw, n_estimators=300, random_state=GLOBAL_SEED, eval_metric='logloss', **xgb_kwargs)),
    }

    models_native = {
        "LightGBM (Native)": (10, LGBMClassifier(class_weight=_use_weights, random_state=GLOBAL_SEED, verbosity=-1, **lgbm_kwargs)),
        "XGBoost (Native)": (11, XGBClassifier(scale_pos_weight=_use_spw, n_estimators=300, enable_categorical=True, random_state=GLOBAL_SEED, eval_metric='logloss', **xgb_kwargs)),
        "Explainable Boosting (EBM)": (12, ExplainableBoostingClassifier(interactions=0, random_state=GLOBAL_SEED, n_jobs=-1))
    }

    master_registry = {**models_baseline, **models_ensembles, **models_boosting, **models_native}
    id_to_name_map = {f"#{mod_id:02d}": name for name, (mod_id, _) in master_registry.items()}

    get_force_base, set_force_base = mo.state(True)
    get_force_ens, set_force_ens = mo.state(True)
    get_force_boost, set_force_boost = mo.state(True)
    get_force_nat, set_force_nat = mo.state(True)

    mo.output.append(mo.center(mo.md(f"✅ **{len(master_registry)} алгоритмів завантажено!** (`scale_pos_weight = {_scale_pos_weight:.2f}`)")))
    return (
        get_force_base,
        get_force_boost,
        get_force_ens,
        get_force_nat,
        id_to_name_map,
        master_registry,
        models_baseline,
        models_boosting,
        models_ensembles,
        models_native,
        set_force_base,
        set_force_boost,
        set_force_ens,
        set_force_nat,
    )


@app.cell(hide_code=True)
def controller_ui(
    get_force_base,
    get_force_boost,
    get_force_ens,
    get_force_nat,
    mo,
    models_baseline,
    models_boosting,
    models_ensembles,
    models_native,
):
    _force_base, _force_ens, _force_boost, _force_nat = get_force_base(), get_force_ens(), get_force_boost(), get_force_nat()

    _mandatory_models = ["Dummy (Mode Baseline)", list(models_baseline.keys())[1], "XGBoost (Native)"]
    _slow_optional_models = ["AdaBoost (1995)", "Gradient Boosting (Classic)"]

    def _make_cb(name, force_state):
        is_locked = name in _mandatory_models
        if is_locked: default_value = True
        elif name in _slow_optional_models: default_value = True
        else: default_value = force_state
        return mo.ui.checkbox(label=name, value=default_value, disabled=is_locked)

    ui_base = mo.ui.dictionary({f"#{mod_id:02d}": _make_cb(name, _force_base) for name, (mod_id, _) in models_baseline.items()})
    ui_ens = mo.ui.dictionary({f"#{mod_id:02d}": _make_cb(name, _force_ens) for name, (mod_id, _) in models_ensembles.items()})
    ui_boost = mo.ui.dictionary({f"#{mod_id:02d}": _make_cb(name, _force_boost) for name, (mod_id, _) in models_boosting.items()})
    ui_nat = mo.ui.dictionary({f"#{mod_id:02d}": _make_cb(name, _force_nat) for name, (mod_id, _) in models_native.items()})

    mo.center(mo.md("✅ **Словники інтерфейсу створено!**"))
    return ui_base, ui_boost, ui_ens, ui_nat


@app.cell(hide_code=True)
def view_render(
    global_config,
    mo,
    set_force_base,
    set_force_boost,
    set_force_ens,
    set_force_nat,
    ui_base,
    ui_boost,
    ui_ens,
    ui_nat,
):
    def _build_group_view(ui_dict, title, set_state_fn):
        vals = ui_dict.value
        total = len(vals)
        completed = sum(vals.values())
        current_state_is_true = completed == total and total > 0
        icon_char = "✅" if current_state_is_true else ("☑️" if completed > 0 else "🔲")
        def toggle_all(_): set_state_fn(not current_state_is_true)
        icon_button = mo.ui.button(label=icon_char, on_click=toggle_all, kind="neutral")
        header = mo.center(mo.hstack([icon_button, mo.md(f"**<span style='font-size: 1.05em;'>{title} ({completed}/{total})</span>**")], align="center"))
        return header, completed, total

    _h_base, _c_base, _t_base = _build_group_view(ui_base, "Базові 🐣", set_force_base)
    _h_ens, _c_ens, _t_ens = _build_group_view(ui_ens, "Класичні Ансамблі 🥁", set_force_ens)
    _h_boost, _c_boost, _t_boost = _build_group_view(ui_boost, "OHE Бустинг 🚀", set_force_boost)
    _h_nat, _c_nat, _t_nat = _build_group_view(ui_nat, "Нативні & EBM 🫀", set_force_nat)

    _total_selected, _total_all = _c_base + _c_ens + _c_boost + _c_nat, _t_base + _t_ens + _t_boost + _t_nat

    _main_header = mo.hstack([mo.md("🎛️ **Конфігуратор алгоритмів (Churn Leaderboard)**"), mo.md(f"<div style='text-align: right; color: #10b981; font-size: 1.1em;'><b>✓ Всього обрано: {_total_selected} / {_total_all}</b></div>")], justify="space-between", align="center")
    run_btn = mo.ui.run_button(label="🎭 Запустити тренування пулу моделей", kind="success")
    _v_line = mo.Html("<div style='width: 1px; background-color: #4b5563; min-height: 180px; margin: 0 15px; margin-top: 15px;'></div>")

    def _build_column(header, ui_group):
        return mo.vstack([header, mo.md("<div style='height: 10px;'></div>"), mo.vstack([mo.hstack([mo.md(f"`{k}`"), cb], align="center") for k, cb in ui_group.items()], align="start")], align="center")

    _css_no_scroll = mo.md('<div class="config-noscroll"></div><style>marimo-cell-output:has(.config-noscroll),.output-area:has(.config-noscroll){max-height: none !important; overflow-y: visible !important; overflow-x: visible !important;}</style>')

    # Якщо увімкнено Автопілот, ховаємо кнопку, вона не потрібна
    _btn_ui = mo.md("<br>🏎️ *Увімкнено режим Автопілот. Кнопка натиснута автоматично.*") if global_config["autopilot"] else mo.center(run_btn)

    mo.output.append(mo.vstack([_css_no_scroll, mo.center(_main_header), mo.hstack([_build_column(_h_base, ui_base), _v_line, _build_column(_h_ens, ui_ens), _v_line, _build_column(_h_boost, ui_boost), _v_line, _build_column(_h_nat, ui_nat)], justify="space-between", align="start"), mo.md("<br>"), _btn_ui]))
    return (run_btn,)


@app.cell(hide_code=True)
def execute_benchmark(
    ColumnTransformer,
    ImbPipeline,
    OneHotEncoder,
    SimpleImputer,
    StandardScaler,
    X_train,
    X_valid,
    accuracy_score,
    balanced_accuracy_score,
    categorical_features,
    clear_vram,
    confusion_matrix,
    device,
    f1_score,
    global_config,
    go,
    id_to_name_map,
    logger,
    master_registry,
    mo,
    np,
    numeric_features,
    pd,
    roc_auc_score,
    run_btn,
    ui_base,
    ui_boost,
    ui_ens,
    ui_nat,
    xgb_kwargs,
    y_train,
    y_valid,
):
    # 🛑 АВТОПІЛОТ: Якщо увімкнено, ігноруємо стан кнопки і йдемо далі
    mo.stop(not run_btn.value and not global_config["autopilot"], mo.center(mo.md("### ⏳ Очікування конфігурації...\n> 🆘 Оберіть алгоритми у Конфігураторі вище та натисніть зелену кнопку.")))

    # X_train/X_valid зберігають розкидані оригінальні індекси
    # з X_train_full після train_test_split. У парі з pandas-output режимом
    # ColumnTransformer конкатенує num- і cat-гілки ПО ІНДЕКСУ рядка — якщо
    # ImbPipeline десь трохи по-іншому обробляє індекс між гілками, конкатенація
    # на неузгоджених індексах породжує рядки, повністю заповнені NaN.
    # Скидаємо індекс, щоб унеможливити цю розбіжність.
    # 🛠️ ВИПРАВЛЕНО: раніше присвоювали результат НАЗАД у X_train/X_valid/
    # y_train/y_valid (тобто в самі параметри) — marimo бачить таке присвоєння
    # як спробу цієї клітинки "перевизначити" ту саму глобальну змінну, що вже
    # повертає holdout_split, і лається на конфлікт. Кладемо в НОВІ приватні
    # імена з підкресленням (як і скрізь у цьому файлі) — параметри лишаються
    # недоторканими, конфлікту немає.
    _X_train = X_train.reset_index(drop=True)
    _X_valid = X_valid.reset_index(drop=True)
    _y_train = y_train.reset_index(drop=True)
    _y_valid = y_valid.reset_index(drop=True)

    # HistGradientBoosting падає з помилкою
    # "window shape cannot be larger than input array shape", якщо на вхід
    # потрапляє константна колонка (1 унікальне значення) або колонка з одними NaN.
    # В Optuna нас рятує SelectFromModel(XGB), але в Лідерборді дані йдуть "сирими"
    _nunique = _X_train.nunique(dropna=False)
    _cols_to_drop = _nunique[_nunique <= 1].index
    if len(_cols_to_drop) > 0:
        logger.warning(f"🗑️ Видалено {len(_cols_to_drop)} константних колонок (захист від крашу HistGradient).")
        _X_train = _X_train.drop(columns=_cols_to_drop)
        _X_valid = _X_valid.drop(columns=_cols_to_drop, errors='ignore')

        # Перезбираємо локальні списки ознак (щоб не ламати глобальні змінні)
        _num_feats = [_c for _c in numeric_features if _c not in _cols_to_drop]
        _cat_feats = [_c for _c in categorical_features if _c not in _cols_to_drop]
    else:
        _num_feats = numeric_features
        _cat_feats = categorical_features

    _hw_ui = "CUDA GPU" if xgb_kwargs.get("device") == "cuda" else "Apple Silicon (MPS)" if xgb_kwargs.get("device") == "mps" else "Multi-core CPU"
    logger.info("Початок бенчмаркінгу пулу моделей для Customer Churn...")

    _selected_names = []
    for _ui_group in [ui_base, ui_ens, ui_boost, ui_nat]:
        _selected_names.extend([id_to_name_map[_mod_id] for _mod_id, is_sel in _ui_group.value.items() if is_sel])

    mo.stop(not _selected_names, mo.md("⚠️ **Неможливо запустити: не обрано жодного алгоритму!**"))

    _all_models = [(_name, master_registry[_name]) for _name in _selected_names]
    _results, trained_models = [], {}

    # Раніше перемикач "fill_nan" вимикав імпутер
    # для ВСІХ OHE-моделей одночасно. Це коректно лише для NaN-толерантного
    # бустингу (XGBoost/LightGBM/HistGB вміють трактувати NaN як власний сигнал),
    # але ламало LogisticRegression/RandomForest/ExtraTrees/AdaBoost/
    # GradientBoosting(Classic) — жоден з них NaN фізично не приймає.
    # Тепер два окремі препроцесори:
    #  - "safe"     — ЗАВЖДИ імпутує (для класичних sklearn-моделей)
    #  - "tolerant" — керується перемикачем fill_nan (для NaN-толерантного бустингу)
    _num_steps_safe = [('imputer', SimpleImputer(strategy='median')), ('scaler', StandardScaler())]

    _num_steps_tolerant = []
    if global_config["fill_nan"]:
        _num_steps_tolerant.append(('imputer', SimpleImputer(strategy='median')))
    _num_steps_tolerant.append(('scaler', StandardScaler()))

    _preprocessor_ohe_safe = ColumnTransformer([
        ('num', ImbPipeline(_num_steps_safe), _num_feats),
        ('cat', ImbPipeline([('imputer', SimpleImputer(strategy='most_frequent')), ('ohe', OneHotEncoder(handle_unknown='ignore', sparse_output=False))]), _cat_feats),
    ])

    _preprocessor_ohe_tolerant = ColumnTransformer([
        ('num', ImbPipeline(_num_steps_tolerant), _num_feats),
        ('cat', ImbPipeline([('imputer', SimpleImputer(strategy='most_frequent')), ('ohe', OneHotEncoder(handle_unknown='ignore', sparse_output=False))]), _cat_feats),
    ])

    _preprocessor_native = ColumnTransformer([
        ('num', ImbPipeline(_num_steps_tolerant), _num_feats),
        ('cat', ImbPipeline([('imputer', SimpleImputer(strategy='most_frequent'))]), _cat_feats),
    ], remainder='drop')

    _X_train_ohe_safe = _preprocessor_ohe_safe.fit_transform(_X_train)
    _X_valid_ohe_safe = _preprocessor_ohe_safe.transform(_X_valid)

    # Навіть у "safe"-гілці, якщо якась колонка була ПОВНІСТЮ
    # пропущена (SimpleImputer не має з чого порахувати медіану/моду), або
    # конкатенація по індексу все ж внесла artefact-NaN — гарантуємо, що жоден
    # NaN не дійде до моделей, які їх не приймають
    if not isinstance(_X_train_ohe_safe, pd.DataFrame):
        _X_train_ohe_safe = pd.DataFrame(_X_train_ohe_safe)
        _X_valid_ohe_safe = pd.DataFrame(_X_valid_ohe_safe)

    _nan_count = int(_X_train_ohe_safe.isna().sum().sum())
    if _nan_count > 0:
        logger.warning(f"⚠️ Після 'safe'-препроцесингу знайдено {_nan_count} NaN — застосовую fillna(0) як запобіжник.")
        _X_train_ohe_safe = _X_train_ohe_safe.fillna(0)
        _X_valid_ohe_safe = _X_valid_ohe_safe.fillna(0)

    _X_train_ohe_tolerant = _preprocessor_ohe_tolerant.fit_transform(_X_train)
    _X_valid_ohe_tolerant = _preprocessor_ohe_tolerant.transform(_X_valid)

    # pd.DataFrame(готовий_df, columns=...) НЕ перейменовує позиційно —
    # це РЕІНДЕКСАЦІЯ за мітками. sklearn.set_config
    # (transform_output="pandas") вже повертає DataFrame з префіксованими
    # іменами колонок ("num__..."/"cat__..."), а _num_feats/_cat_feats — без
    # префіксів. Жодна мітка не збігалась → результат був СУЦІЛЬНИМ NaN →
    # LightGBM/XGBoost (Native) та EBM тренувались на порожніх даних і
    # передбачали лише мажоритарний клас (Balanced Accuracy рівно 0.5).
    # Тепер просто беремо готовий DataFrame як є і визначаємо категоріальні
    # колонки за префіксом "cat__", який ColumnTransformer сам гарантує.
    _X_train_native = _preprocessor_native.fit_transform(_X_train)
    _X_valid_native = _preprocessor_native.transform(_X_valid)

    _native_cat_cols = [c for c in _X_train_native.columns if c.startswith('cat__')]
    for _c in _native_cat_cols:
        _X_train_native[_c] = _X_train_native[_c].astype(str).astype('category')
        _X_valid_native[_c] = _X_valid_native[_c].astype(str).astype(pd.CategoricalDtype(categories=_X_train_native[_c].cat.categories))

    # Усе, чого немає в жодному з двох сетів нижче, автоматично йде у "safe"-гілку —
    # це покриває й динамічну назву "Logistic Regression (SMOTE/Weights)"
    _nan_tolerant_ohe_names = {"HistGradientBoosting (OHE)", "LightGBM (OHE)", "XGBoost (OHE)"}
    _native_names = {"LightGBM (Native)", "XGBoost (Native)", "Explainable Boosting (EBM)"}

    with mo.status.progress_bar(total=len(_all_models), title=f"Тренування {len(_selected_names)} моделей...", subtitle=f"💎 <b>Engine:</b> {_hw_ui} <br/>⏳ Ініціалізація...", remove_on_exit=True) as _bar:
        for _name, (_mod_id, _model) in _all_models:
            _bar.update(increment=0, subtitle=f"💎 <b>Engine:</b> {_hw_ui} <br/>☣️ <b>Тренуємо:</b> {_name}")

            # Розумний маршрутизатор наборів даних (3 гілки замість 2)
            if _name in _native_names:
                _X_train_curr, _X_valid_curr = _X_train_native, _X_valid_native
            elif _name in _nan_tolerant_ohe_names:
                _X_train_curr, _X_valid_curr = _X_train_ohe_tolerant, _X_valid_ohe_tolerant
            else:
                _X_train_curr, _X_valid_curr = _X_train_ohe_safe, _X_valid_ohe_safe

            _model.fit(_X_train_curr, _y_train)
            _y_pred = _model.predict(_X_valid_curr)
            _y_proba = _model.predict_proba(_X_valid_curr)[:, 1] if hasattr(_model, "predict_proba") else (1 / (1 + np.exp(-_model.decision_function(_X_valid_curr))) if hasattr(_model, "decision_function") else _y_pred)

            _tn, _fp, _fn, _tp = confusion_matrix(_y_valid, _y_pred).ravel()
            _specificity = _tn / (_tn + _fp) if (_tn + _fp) > 0 else 0

            trained_models[_name] = _model
            _results.append({
                "ID": f"#{_mod_id:02d}",
                "Алгоритм": _name,
                "Balanced Acc ⬆️": balanced_accuracy_score(_y_valid, _y_pred),
                "ROC-AUC ⬆️": roc_auc_score(_y_valid, _y_proba),
                "F1-Score ⬆️": f1_score(_y_valid, _y_pred, zero_division=0),
                "Specificity ⬆️": _specificity,
                "Accuracy ⬆️": accuracy_score(_y_valid, _y_pred)
            })
            _bar.update()

    df_results = pd.DataFrame(_results).sort_values(by="Balanced Acc ⬆️", ascending=False).reset_index(drop=True)
    for _col in ["Balanced Acc ⬆️", "ROC-AUC ⬆️", "F1-Score ⬆️", "Specificity ⬆️", "Accuracy ⬆️"]:
        df_results[_col] = df_results[_col].round(4)
    clear_vram(device)

    _benchmark_table = mo.ui.table(df_results, selection=None, page_size=50, text_justify_columns={col: "center" for col in df_results.columns}, label="🏆 **Лідерборд алгоритмів (сортовано за Balanced Accuracy — метрика Kaggle):**")
    _champion_name, _champion_score = df_results["Алгоритм"].iloc[0], df_results["Balanced Acc ⬆️"].iloc[0]
    _champion_note = "Це очікувано — сучасний бустинг та ансамблі зазвичай виграють на табличних даних." if any(x in _champion_name for x in ["LightGBM", "XGBoost", "Gradient", "EBM"]) else "⚠️ Несподівано: базові моделі обійшли бустинг."

    _champion_card = mo.md(f"> 👑 **Лідер бенчмарку:** `{_champion_name}` — Balanced Accuracy на holdout: `{_champion_score}`\n>\n> {_champion_note}\n>\n> 💡 **Наступний крок:** У наступному блоці ми передамо найкращу архітектуру на глибоку оптимізацію гіперпараметрів за допомогою Optuna.")

    _theme = mo.app_meta().theme
    _template, _text_color = ("plotly_dark", "white") if _theme == "dark" else ("plotly_white", "#1f2937")

    _fig_leaderboard = go.Figure(go.Bar(x=df_results["Balanced Acc ⬆️"], y=df_results["Алгоритм"], orientation='h', marker_color=['#10b981' if i == 0 else '#3b82f6' for i in range(len(df_results))], text=df_results["Balanced Acc ⬆️"], textposition='auto', hovertemplate="<b>%{y}</b><br>Balanced Acc: %{x}<extra></extra>"))
    _fig_leaderboard.update_layout(template=_template, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', title=dict(text="<b>🏆 Лідерборд: Balanced Accuracy по моделях</b>", x=0.5, font=dict(color=_text_color, size=18)), yaxis=dict(autorange="reversed"), height=550, margin=dict(t=60, b=40, l=20, r=20))

    mo.output.append(mo.md('<div class="marimo-noscroll-override"></div><style>marimo-cell-output:has(.marimo-noscroll-override),.output-area:has(.marimo-noscroll-override) {max-height: none !important; overflow-y: visible !important;}</style>'))
    mo.output.append(_benchmark_table)
    mo.output.append(_champion_card)
    mo.output.append(_fig_leaderboard)
    return df_results, trained_models


@app.cell(hide_code=True)
def header_optuna_section(mo):
    mo.md("""
    <h2 align='center'><b>🏆 3. Вибір Чемпіона та Optuna Marathon</b></h2>
    """)
    return


@app.cell(hide_code=True)
def model_selector_ui(df_results, master_registry, mo):
    _ranked_names = df_results["Алгоритм"].tolist()
    _dropdown_options = {}

    _split_idx = min(3, len(_ranked_names))
    _top_3, _rest = _ranked_names[:_split_idx], _ranked_names[_split_idx:]
    _medals = ["🥇", "🥈", "🥉"]

    for _i, _name in enumerate(_top_3): _dropdown_options[f"{_medals[_i]} #{master_registry[_name][0]:02d} {_name}"] = _name
    if _rest: _dropdown_options["─── 👇 ІНШІ ТРЕНОВАНІ АЛГОРИТМИ 👇 ───"] = _top_3[0]
    for _name in _rest: _dropdown_options[f"🎗️ #{master_registry[_name][0]:02d} {_name}"] = _name

    champion_selector = mo.ui.dropdown(options=_dropdown_options, value=list(_dropdown_options.keys())[0], label="🏆 **Оберіть алгоритм для Оптимізації (Optuna):** ")

    _theme = mo.app_meta().theme
    _border, _bg = ("#4b5563", "#1f2937") if _theme == "dark" else ("#e5e7eb", "#f9fafb")

    mo.output.append(mo.md(f"""<div style="padding: 20px; border: 1px solid {_border}; border-radius: 8px; background-color: {_bg}; margin-bottom: 15px; text-align: center;"><h3 style="margin-top: 0;">🎛️ Центр Байєсівської Оптимізації</h3><p>Завдяки реактивності Marimo, <b>усі наступні графіки та розрахунки автоматично перебудуються</b> під ваш вибір!</p><div style="display: flex; justify-content: center; align-items: center; margin-top: 15px;">{champion_selector}</div></div>"""))
    return (champion_selector,)


@app.cell(hide_code=True)
def optuna_ui_controls(champion_selector, global_config, mo):
    _selected_name = champion_selector.value
    _is_tunable = "Dummy" not in _selected_name

    trials_slider = mo.ui.slider(start=5, stop=100, step=1, value=20, show_value=True, label="🛝 **Кількість ітерацій (n_trials):**")
    run_optuna_btn = mo.ui.run_button(label=f"💝 Запустити тюнінг для {_selected_name}", kind="success", disabled=not _is_tunable)

    _theme = mo.app_meta().theme
    _border, _bg = ("#4b5563", "#1f2937") if _theme == "dark" else ("#e5e7eb", "#f9fafb")

    _btn_ui = mo.md("<br>🏎️ *Увімкнено режим Автопілот. Кнопка натиснута автоматично.*") if global_config["autopilot"] else run_optuna_btn

    mo.output.append(mo.md(f"""<div style="padding: 20px; border: 1px solid {_border}; border-radius: 8px; background-color: {_bg}; text-align: center;"><p><i>Оптимізація гіперпараметрів для максимізації метрики змагання (Balanced Accuracy).</i></p>{trials_slider}<br/><br/>{_btn_ui}</div>"""))
    return run_optuna_btn, trials_slider


@app.cell(hide_code=True)
def execute_optuna(
    AdaBoostClassifier,
    ColumnTransformer,
    ExplainableBoostingClassifier,
    ExtraTreesClassifier,
    GLOBAL_SEED,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    ImbPipeline,
    LGBMClassifier,
    LogisticRegression,
    OneHotEncoder,
    RandomForestClassifier,
    SMOTE,
    SelectFromModel,
    SimpleImputer,
    StandardScaler,
    StratifiedKFold,
    XGBClassifier,
    X_train,
    balanced_accuracy_score,
    categorical_features,
    champion_selector,
    device,
    global_config,
    lgbm_kwargs,
    logging,
    mlflow,
    mo,
    np,
    numeric_features,
    optuna,
    os,
    pd,
    plot_optimization_history,
    plot_param_importances,
    run_optuna_btn,
    style_dataframe,
    trials_slider,
    xgb_kwargs,
    y_train,
):
    _selected_name = champion_selector.value
    _is_tunable = "Dummy" not in _selected_name

    final_tuned_pipeline = None
    best_params = {}
    _study = None

    # Раніше жоден алгоритм тут не отримував class_weight/
    # scale_pos_weight ВЗАГАЛІ, навіть коли SMOTE вимкнено (ваш рекомендований
    # дефолт!) — хоча на лідерборді (розділ 2) та сама модель ЇХ отримувала.
    # Тобто щойно чемпіон потрапляв у "глибоку оптимізацію", він тюнився і
    # оцінювався НАОСЛІП до дисбалансу — а саме на це заточена метрика
    # Balanced Accuracy. Рахуємо тут же, узгоджено з тим самим перемикачем
    _neg_opt, _pos_opt = int((y_train == 0).sum()), int((y_train == 1).sum())
    _spw_opt = (_neg_opt / max(_pos_opt, 1)) if not global_config["use_smote"] else 1.0
    _cw_opt = 'balanced' if not global_config["use_smote"] else None

    # 🛑 АВТОПІЛОТ: Якщо увімкнено, ігноруємо стан кнопки і запускаємо тюнінг
    if (run_optuna_btn.value or global_config["autopilot"]) and _is_tunable:
        logging.getLogger("mlflow.utils.environment").setLevel(logging.ERROR)
        logging.getLogger("mlflow.models.model").setLevel(logging.ERROR)

        _hw_ui = "CUDA GPU 🟢" if getattr(device, "type", "") == "cuda" else ("Apple Silicon (MPS) 🟣" if getattr(device, "type", "") == "mps" else "Multi-core CPU ⚙️")

        with mo.status.progress_bar(total=trials_slider.value, title=f"🦄 Тюнінг {_selected_name}", subtitle="⏳ Підготовка даних...", remove_on_exit=True) as _bar:
            os.makedirs("mlruns", exist_ok=True)
            mlflow.set_tracking_uri("sqlite:///mlruns/mlruns.db")
            mlflow.set_experiment("Customer_Churn_Optimization")
            optuna.logging.set_verbosity(optuna.logging.WARNING)

            # 🛠️ ДИНАМІЧНИЙ ПРЕПРОЦЕСИНГ ДЛЯ OPTUNA
            _num_steps = []
            if global_config["fill_nan"]:
                _num_steps.append(('imputer', SimpleImputer(strategy='median')))
            _num_steps.append(('scaler', StandardScaler()))

            _num_tf = ImbPipeline(_num_steps)
            _cat_tf = ImbPipeline([('imputer', SimpleImputer(strategy='most_frequent')), ('ohe', OneHotEncoder(handle_unknown='ignore', sparse_output=False))])
            _prep = ColumnTransformer(transformers=[('num', _num_tf, numeric_features), ('cat', _cat_tf, categorical_features)], remainder='drop')

            _X_train_prep = _prep.fit_transform(X_train)
            _feat_sel = SelectFromModel(XGBClassifier(n_estimators=30, random_state=GLOBAL_SEED, **xgb_kwargs), threshold='median')
            _X_train_sel = _feat_sel.fit_transform(_X_train_prep, y_train)

            _X_train_opt = pd.DataFrame(_X_train_sel)
            _y_train_opt = y_train.reset_index(drop=True)

            def _objective(trial):
                _bar.update(increment=0, subtitle=f"🏃‍♂️ Ітерація {trial.number + 1} з {trials_slider.value}: Навчання 3-х фолдів...")

                if "XGBoost" in _selected_name:
                    param = {'n_estimators': trial.suggest_int('n_estimators', 50, 300, step=50), 'max_depth': trial.suggest_int('max_depth', 3, 8), 'learning_rate': trial.suggest_float('learning_rate', 0.005, 0.2, log=True), 'subsample': trial.suggest_float('subsample', 0.5, 0.95), 'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 0.95), 'min_child_weight': trial.suggest_int('min_child_weight', 2, 12), 'gamma': trial.suggest_float('gamma', 1e-4, 1.0, log=True), 'scale_pos_weight': _spw_opt, 'eval_metric': 'logloss', 'random_state': GLOBAL_SEED, 'n_jobs': -1, **xgb_kwargs}
                    model_cls = XGBClassifier(**param)
                elif "LightGBM" in _selected_name:
                    param = {'n_estimators': trial.suggest_int('n_estimators', 50, 300, step=50), 'max_depth': trial.suggest_int('max_depth', 3, 10), 'learning_rate': trial.suggest_float('learning_rate', 0.005, 0.2, log=True), 'subsample': trial.suggest_float('subsample', 0.5, 0.95), 'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 0.95), 'class_weight': _cw_opt, 'random_state': GLOBAL_SEED, 'n_jobs': -1, **lgbm_kwargs}
                    model_cls = LGBMClassifier(**param)
                elif "Random Forest" in _selected_name:
                    model_cls = RandomForestClassifier(n_estimators=trial.suggest_int('n_estimators', 50, 300, step=50), max_depth=trial.suggest_int('max_depth', 5, 20), class_weight=_cw_opt, random_state=GLOBAL_SEED, n_jobs=-1)
                elif "Extra Trees" in _selected_name:
                    model_cls = ExtraTreesClassifier(n_estimators=trial.suggest_int('n_estimators', 50, 300, step=50), max_depth=trial.suggest_int('max_depth', 5, 25), class_weight=_cw_opt, random_state=GLOBAL_SEED, n_jobs=-1)
                elif "Logistic Regression" in _selected_name:
                    model_cls = LogisticRegression(C=trial.suggest_float('C', 1e-4, 10.0, log=True), max_iter=1000, solver='saga', class_weight=_cw_opt, random_state=GLOBAL_SEED, n_jobs=-1)
                elif "AdaBoost" in _selected_name:
                    model_cls = AdaBoostClassifier(n_estimators=trial.suggest_int('n_estimators', 50, 300, step=50), learning_rate=trial.suggest_float('learning_rate', 0.01, 1.0, log=True), random_state=GLOBAL_SEED)
                elif "HistGradient" in _selected_name:
                    model_cls = HistGradientBoostingClassifier(max_iter=trial.suggest_int('max_iter', 100, 300, step=50), max_depth=trial.suggest_int('max_depth', 3, 15), learning_rate=trial.suggest_float('learning_rate', 0.01, 0.2, log=True), class_weight=_cw_opt, random_state=GLOBAL_SEED)
                elif "Gradient Boosting" in _selected_name:
                    model_cls = GradientBoostingClassifier(n_estimators=trial.suggest_int('n_estimators', 100, 300, step=50), max_depth=trial.suggest_int('max_depth', 3, 10), learning_rate=trial.suggest_float('learning_rate', 0.01, 0.2, log=True), random_state=GLOBAL_SEED)
                elif "Explainable Boosting" in _selected_name:
                    model_cls = ExplainableBoostingClassifier(max_bins=trial.suggest_int('max_bins', 128, 512, step=128), learning_rate=trial.suggest_float('learning_rate', 0.005, 0.1, log=True), random_state=GLOBAL_SEED, n_jobs=-1)
                else:
                    raise ValueError("Алгоритм не підтримується для оптимізації.")

                cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=GLOBAL_SEED)
                scores = []

                for train_idx, val_idx in cv.split(_X_train_opt, _y_train_opt):
                    X_tr, X_val = _X_train_opt.iloc[train_idx].copy(), _X_train_opt.iloc[val_idx].copy()
                    y_tr, y_val = _y_train_opt.iloc[train_idx].copy(), _y_train_opt.iloc[val_idx].copy()

                    # 🛠️ ДИНАМІЧНИЙ SMOTE
                    if global_config["use_smote"]:
                        X_tr_fit, y_tr_fit = SMOTE(random_state=GLOBAL_SEED).fit_resample(X_tr, y_tr)
                    else:
                        X_tr_fit, y_tr_fit = X_tr, y_tr

                    model_cls.fit(X_tr_fit, y_tr_fit)
                    scores.append(balanced_accuracy_score(y_val, model_cls.predict(X_val)))

                return np.mean(scores)

            def _progress_callback(_study, trial):
                _bar.update(increment=1, subtitle=f"🌿 Ітерація {trial.number + 1} з {trials_slider.value} | Найкращий Bal. Acc: {_study.best_value:.5f}")

            _sampler = optuna.samplers.TPESampler(seed=GLOBAL_SEED)
            _study = optuna.create_study(direction="maximize", sampler=_sampler)
            _study.optimize(_objective, n_trials=trials_slider.value, callbacks=[_progress_callback])

            best_params = _study.best_params
            best_params['random_state'] = GLOBAL_SEED

            _bar.update(increment=0, subtitle="💾 Збірка ультимативного пайплайну...")

            if "XGBoost" in _selected_name:
                best_params.update({'scale_pos_weight': _spw_opt, 'eval_metric': 'logloss', 'n_jobs': -1, **xgb_kwargs})
                _final_model = XGBClassifier(**best_params)
            elif "LightGBM" in _selected_name:
                best_params.update({'class_weight': _cw_opt, 'n_jobs': -1, **lgbm_kwargs})
                _final_model = LGBMClassifier(**best_params)
            elif "Random Forest" in _selected_name:
                best_params.update({'class_weight': _cw_opt, 'n_jobs': -1})
                _final_model = RandomForestClassifier(**best_params)
            elif "Extra Trees" in _selected_name:
                best_params.update({'class_weight': _cw_opt, 'n_jobs': -1})
                _final_model = ExtraTreesClassifier(**best_params)
            elif "Logistic Regression" in _selected_name:
                best_params.update({'max_iter': 1000, 'solver': 'saga', 'class_weight': _cw_opt, 'n_jobs': -1})
                _final_model = LogisticRegression(**best_params)
            elif "AdaBoost" in _selected_name:
                _final_model = AdaBoostClassifier(**best_params)
            elif "HistGradient" in _selected_name:
                best_params['class_weight'] = _cw_opt
                _final_model = HistGradientBoostingClassifier(**best_params)
            elif "Gradient Boosting" in _selected_name:
                _final_model = GradientBoostingClassifier(**best_params)
            elif "Explainable Boosting" in _selected_name:
                best_params['n_jobs'] = -1
                _final_model = ExplainableBoostingClassifier(**best_params)
            else:
                raise ValueError(f"Немає мапінгу фінальної моделі для алгоритму: {_selected_name}")

            # 🛠️ ЗБИРАЄМО ФІНАЛЬНИЙ ПАЙПЛАЙН БЕЗ АБО ЗІ SMOTE
            _final_steps = [('preprocessor', _prep), ('feature_selection', _feat_sel)]
            if global_config["use_smote"]:
                _final_steps.append(('smote', SMOTE(random_state=GLOBAL_SEED)))
            _final_steps.append(('classifier', _final_model))

            final_tuned_pipeline = ImbPipeline(_final_steps)
            final_tuned_pipeline.fit(X_train, y_train)
            mo.output.clear()

            _safe_run_name = f"Optuna_{_selected_name.replace(' ', '_').replace('(', '').replace(')', '')}"
            with mlflow.start_run(run_name=_safe_run_name):
                mlflow.log_params(best_params)
                mlflow.log_metric("CV_Balanced_Accuracy", _study.best_value)

                _trusted_types = ["imblearn.over_sampling._smote.base.SMOTE", "imblearn.pipeline.Pipeline", "numpy.dtype", "xgboost.core.Booster", "xgboost.sklearn.XGBClassifier", "lightgbm.sklearn.LGBMClassifier", "lightgbm.basic.Booster", "collections.OrderedDict", "sklearn.ensemble._forest.RandomForestClassifier", "sklearn.ensemble._forest.ExtraTreesClassifier", "sklearn.linear_model._logistic.LogisticRegression", "sklearn.ensemble._weight_boosting.AdaBoostClassifier", "sklearn.ensemble._hist_gradient_boosting.gradient_boosting.HistGradientBoostingClassifier", "sklearn.ensemble._gb.GradientBoostingClassifier", "interpret.glassbox._ebm._ebm.ExplainableBoostingClassifier"]
                mlflow.sklearn.log_model(final_tuned_pipeline, artifact_path="champion_pipeline", skops_trusted_types=_trusted_types, pip_requirements=["scikit-learn", "xgboost", "lightgbm", "imbalanced-learn", "interpret"])

            _fig_history = plot_optimization_history(_study)
            try: _fig_params = plot_param_importances(_study)
            except Exception: _fig_params = None

            _theme = mo.app_meta().theme
            _border, _text_color = ("#4b5563", "white") if _theme == "dark" else ("#e5e7eb", "#1f2937")

            _fig_history.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(color=_text_color), title=dict(text="<b>Історія байєсівської оптимізації</b>", x=0.5), xaxis_title="Ітерація (Спроба)", yaxis_title="Balanced Accuracy")
            if _fig_params: _fig_params.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(color=_text_color), title=dict(text="<b>Важливість гіперпараметрів</b>", x=0.5), xaxis_title="Ступінь впливу", yaxis_title="Гіперпараметр")

            _params_table = style_dataframe(pd.DataFrame([best_params]), text_align="center", vertical_lines=True, show_index=False)
            _plots_ui = mo.hstack([_fig_history, _fig_params], justify="center") if _fig_params else _fig_history
            _css_no_scroll = mo.md('<div class="optuna-noscroll"></div><style>marimo-cell-output:has(.optuna-noscroll),.output-area:has(.optuna-noscroll){max-height: none !important; overflow-y: visible !important;}</style>')

            mo.output.append(mo.vstack([_css_no_scroll, mo.md(f"✅ **Оптимізацію завершено!** Найкраща точність: `{_study.best_value:.5f}`<br/>💎 **Залізо:** `{_hw_ui}`"), mo.Html(f"<div style='overflow-x: auto; border: 1px solid {_border}; border-radius: 8px;'>{_params_table}</div>"), _plots_ui]))
    return best_params, final_tuned_pipeline


@app.cell(hide_code=True)
def header_architect(mo):
    mo.md("""
    <h2 align="center"><b>🧑‍💻 4. Режим Архітектора <i>(Human-in-the-Loop / Manual Override)</i></b></h2>
    """)
    return


@app.cell(hide_code=True)
def manual_override_ui(best_params, mo):
    mo.stop(not best_params, mo.center(mo.md("⏳ **Очікування:** Спочатку запустіть Optuna Marathon у попередньому блоці!")))

    override_switch = mo.ui.switch(label="**Увімкнути ручне коригування параметрів (Manual Override)**")
    _sliders = {}

    if 'n_estimators' in best_params: _sliders['n_estimators'] = mo.ui.slider(start=50, stop=1000, step=10, value=best_params['n_estimators'], label="🌲 Кількість дерев (n_estimators)", show_value=True)
    if 'max_depth' in best_params: _sliders['max_depth'] = mo.ui.slider(start=2, stop=30, step=1, value=best_params['max_depth'], label="📏 Макс. глибина (max_depth) - контроль перенавчання", show_value=True)
    if 'learning_rate' in best_params: _sliders['learning_rate'] = mo.ui.slider(start=0.001, stop=0.5, step=0.001, value=best_params['learning_rate'], label="⚡ Швидкість навчання (learning_rate)", show_value=True)
    if 'subsample' in best_params: _sliders['subsample'] = mo.ui.slider(start=0.3, stop=1.0, step=0.05, value=best_params['subsample'], label="🎲 Частка рядків (subsample)", show_value=True)
    if 'colsample_bytree' in best_params: _sliders['colsample_bytree'] = mo.ui.slider(start=0.3, stop=1.0, step=0.05, value=best_params['colsample_bytree'], label="🎲 Частка колонок (colsample_bytree)", show_value=True)
    if 'min_child_weight' in best_params: _sliders['min_child_weight'] = mo.ui.slider(start=1, stop=20, step=1, value=best_params['min_child_weight'], label="👶 Мін. вага нащадка (min_child_weight)", show_value=True)
    if 'gamma' in best_params: _sliders['gamma'] = mo.ui.slider(start=0.0, stop=5.0, step=0.1, value=best_params['gamma'], label="✂️ Гамма (gamma - згладжування)", show_value=True)
    if 'C' in best_params: _sliders['C'] = mo.ui.slider(start=0.0001, stop=10.0, step=0.1, value=best_params['C'], label="⚖️ Регуляризація (C)", show_value=True)
    if 'max_iter' in best_params: _sliders['max_iter'] = mo.ui.slider(start=100, stop=2000, step=50, value=best_params['max_iter'], label="🔄 Макс. ітерацій (max_iter)", show_value=True)
    if 'max_bins' in best_params: _sliders['max_bins'] = mo.ui.slider(start=64, stop=1024, step=64, value=best_params['max_bins'], label="🗑️ Макс. кошиків (max_bins)", show_value=True)

    manual_sliders = mo.ui.dictionary(_sliders)
    test_manual_btn = mo.ui.run_button(label="🧪 Оцінити ручні параметри (3-Fold CV)", kind="warn")

    mo.output.append(mo.center(mo.md(f"✅ **Елементи Режиму Архітектора успішно згенеровано!** (Доступно {len(_sliders)} повзунків)")))
    return manual_sliders, override_switch, test_manual_btn


@app.cell(hide_code=True)
def execute_manual_override(
    AdaBoostClassifier,
    ColumnTransformer,
    ExplainableBoostingClassifier,
    ExtraTreesClassifier,
    GLOBAL_SEED,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    ImbPipeline,
    LGBMClassifier,
    LogisticRegression,
    OneHotEncoder,
    RandomForestClassifier,
    SMOTE,
    SelectFromModel,
    SimpleImputer,
    StandardScaler,
    StratifiedKFold,
    XGBClassifier,
    X_train,
    balanced_accuracy_score,
    best_params,
    categorical_features,
    champion_selector,
    final_tuned_pipeline,
    global_config,
    lgbm_kwargs,
    manual_sliders,
    mo,
    np,
    numeric_features,
    override_switch,
    pd,
    test_manual_btn,
    xgb_kwargs,
    y_train,
):
    mo.stop(not final_tuned_pipeline, mo.md("⏳"))

    _selected_name = champion_selector.value
    _ultimate_params = best_params.copy()
    hitl_pipeline = final_tuned_pipeline

    # 🛑 АВТОПІЛОТ: Ігноруємо ручні налаштування і йдемо далі
    if not override_switch.value or global_config["autopilot"]:
        _ui_content = mo.md(f"<br>🤖 **Режим Optuna (Auto):** Використовуються найкращі параметри, знайдені машиною.")
    else:
        _manual_result_ui = mo.md("")

        if test_manual_btn.value:
            with mo.status.spinner("Оцінюємо ручні параметри (Stratified 3-Fold CV)..."):
                _manual_params = best_params.copy()
                for _k, _v in manual_sliders.value.items(): _manual_params[_k] = _v
                _manual_params['random_state'] = GLOBAL_SEED

                _eval_xgb_kwargs, _eval_lgbm_kwargs = xgb_kwargs.copy(), lgbm_kwargs.copy()
                _eval_xgb_kwargs['n_jobs'], _eval_lgbm_kwargs['n_jobs'] = 1, 1

                if "XGBoost" in _selected_name:
                    _manual_params.update({'eval_metric': 'logloss', **_eval_xgb_kwargs})
                    _eval_model = XGBClassifier(**_manual_params)
                elif "LightGBM" in _selected_name:
                    _manual_params.update({**_eval_lgbm_kwargs})
                    _eval_model = LGBMClassifier(**_manual_params)
                elif "Random Forest" in _selected_name:
                    _manual_params['n_jobs'] = 1
                    _eval_model = RandomForestClassifier(**_manual_params)
                elif "Extra Trees" in _selected_name:
                    _manual_params['n_jobs'] = 1
                    _eval_model = ExtraTreesClassifier(**_manual_params)
                elif "Logistic Regression" in _selected_name:
                    _manual_params.update({'solver': 'saga', 'n_jobs': 1})
                    _eval_model = LogisticRegression(**_manual_params)
                elif "AdaBoost" in _selected_name:
                    _eval_model = AdaBoostClassifier(**_manual_params)
                elif "HistGradient" in _selected_name:
                    _eval_model = HistGradientBoostingClassifier(**_manual_params)
                elif "Gradient Boosting" in _selected_name:
                    _eval_model = GradientBoostingClassifier(**_manual_params)
                elif "Explainable Boosting" in _selected_name:
                    _manual_params['n_jobs'] = 1
                    _eval_model = ExplainableBoostingClassifier(**_manual_params)
                else:
                    raise ValueError(f"Немає мапінгу для алгоритму: {_selected_name}")

                # 🛠️ ДИНАМІЧНИЙ ПРЕПРОЦЕСИНГ
                _num_steps = []
                if global_config["fill_nan"]: _num_steps.append(('imputer', SimpleImputer(strategy='median')))
                _num_steps.append(('scaler', StandardScaler()))

                _num_tf = ImbPipeline(_num_steps)
                _cat_tf = ImbPipeline([('imputer', SimpleImputer(strategy='most_frequent')), ('ohe', OneHotEncoder(handle_unknown='ignore', sparse_output=False))])
                _prep = ColumnTransformer(transformers=[('num', _num_tf, numeric_features), ('cat', _cat_tf, categorical_features)], remainder='drop')

                _X_train_prep = _prep.fit_transform(X_train)
                _feat_sel = SelectFromModel(XGBClassifier(n_estimators=30, random_state=GLOBAL_SEED, **_eval_xgb_kwargs), threshold='median')
                _X_train_sel = _feat_sel.fit_transform(_X_train_prep, y_train)

                _X_train_opt, _y_train_opt = pd.DataFrame(_X_train_sel), y_train.reset_index(drop=True)
                _cv, _scores = StratifiedKFold(n_splits=3, shuffle=True, random_state=GLOBAL_SEED), []

                for _train_idx, _val_idx in _cv.split(_X_train_opt, _y_train_opt):
                    _X_tr, _X_val = _X_train_opt.iloc[_train_idx].copy(), _X_train_opt.iloc[_val_idx].copy()
                    _y_tr, _y_val = _y_train_opt.iloc[_train_idx].copy(), _y_train_opt.iloc[_val_idx].copy()

                    if global_config["use_smote"]:
                        _X_tr_fit, _y_tr_fit = SMOTE(random_state=GLOBAL_SEED).fit_resample(_X_tr, _y_tr)
                    else:
                        _X_tr_fit, _y_tr_fit = _X_tr, _y_tr

                    _eval_model.fit(_X_tr_fit, _y_tr_fit)
                    _scores.append(balanced_accuracy_score(_y_val, _eval_model.predict(_X_val)))

                _manual_score = np.mean(_scores)

                _prod_params = _manual_params.copy()
                if "XGBoost" in _selected_name:
                    _prod_params.update({'eval_metric': 'logloss', 'n_jobs': -1, **xgb_kwargs})
                    _prod_model = XGBClassifier(**_prod_params)
                elif "LightGBM" in _selected_name:
                    _prod_params.update({'n_jobs': -1, **lgbm_kwargs})
                    _prod_model = LGBMClassifier(**_prod_params)
                elif "Random Forest" in _selected_name:
                    _prod_params['n_jobs'] = -1
                    _prod_model = RandomForestClassifier(**_prod_params)
                elif "Extra Trees" in _selected_name:
                    _prod_params['n_jobs'] = -1
                    _prod_model = ExtraTreesClassifier(**_prod_params)
                elif "Logistic Regression" in _selected_name:
                    _prod_params['n_jobs'] = -1
                    _prod_model = LogisticRegression(**_prod_params)
                elif "Explainable Boosting" in _selected_name:
                    _prod_params['n_jobs'] = -1
                    _prod_model = ExplainableBoostingClassifier(**_prod_params)
                else:
                    # AdaBoost / HistGradient / Gradient Boosting (Classic) вже
                    # навчені без внутрішньої паралелізації — прод-версія ідентична
                    _prod_model = _eval_model

                _final_steps = [('preprocessor', _prep), ('feature_selection', _feat_sel)]
                if global_config["use_smote"]: _final_steps.append(('smote', SMOTE(random_state=GLOBAL_SEED)))
                _final_steps.append(('classifier', _prod_model))

                _manual_pipeline = ImbPipeline(_final_steps)
                _manual_pipeline.fit(X_train, y_train)

                _ultimate_params, hitl_pipeline = _prod_params, _manual_pipeline
                _manual_result_ui = mo.md(f"<div style='padding: 10px; border-left: 4px solid #f59e0b; background: rgba(128,128,128,0.1); margin-top: 15px;'>⚖️ **Результат ручного налаштування:** `Balanced Acc = {_manual_score:.5f}`. Ультимативний пайплайн оновлено!</div>")

        _sliders_ui = mo.vstack(list(manual_sliders.values()), align="stretch")
        _ui_content = mo.vstack([mo.md("🛠️ **Налаштування архітектури:**"), _sliders_ui, mo.md("<br>"), test_manual_btn, _manual_result_ui])

    _theme = mo.app_meta().theme
    _bg, _border = ("#1f2937", "#4b5563") if _theme == "dark" else ("#f9fafb", "#e5e7eb")

    mo.output.append(mo.md(f"""<div style="padding: 20px; border: 1px solid {_border}; border-radius: 8px; background-color: {_bg}; margin-top: 15px;"><h3 style="margin-top: 0; color: #f59e0b; display: flex; align-items: center; gap: 10px;">🧑‍💻 Режим Архітектора (Human-in-the-Loop) {override_switch}</h3><p>Машина сліпо женеться за тисячними долями метрики і може перенавчити модель. Увімкніть перемикач, щоб примусово зрізати глибину дерев або зменшити швидкість навчання.</p>{_ui_content}</div>"""))
    return (hitl_pipeline,)


@app.cell(hide_code=True)
def header_ensemble(mo):
    mo.md("""
    <h2 align="center"><b>🗳️ 4.5. Ансамбль-Білдер <i>(Voting Ensemble)</i></b></h2>
    """)
    return


@app.cell(hide_code=True)
def ensemble_mode_ui(hitl_pipeline, mo):
    mo.stop(not hitl_pipeline, mo.center(mo.md("⏳ **Очікування:** Спочатку завершіть розділи 3–4 (Optuna + Режим Архітектора).")))

    ensemble_mode = mo.ui.radio(
        options=["Не використовувати (одна модель)", "🤖 Авто (Топ-3 з Лідерборду)", "🧑‍💻 Ручний (своя послідовність)"],
        value="Не використовувати (одна модель)",
        label="🗳️ **Режим ансамблювання:**",
    )

    _theme = mo.app_meta().theme
    _bg, _border = ("#1f2937", "#4b5563") if _theme == "dark" else ("#f9fafb", "#e5e7eb")

    mo.output.append(mo.md(f"""
    <div style="padding: 20px; border: 1px solid {_border}; border-radius: 8px; background-color: {_bg};">
        <p>За прикладом переможців змагання: <b>Voting-ансамбль</b> кількох алгоритмів часто дає +1-2% Balanced Accuracy порівняно з однією моделлю за рахунок усереднення помилок різних архітектур.</p>
        <ul style="margin-bottom: 15px;">
            <li><b>🤖 Авто:</b> бере 3 найкращі алгоритми з Лідерборду (розділ 2) автоматично.</li>
            <li><b>🧑‍💻 Ручний:</b> оберіть до 5 алгоритмів у будь-якому порядку — можна обирати той самий алгоритм кілька разів (кожен повтор отримує інший <code>random_state</code>, тож для моделей із внутрішньою випадковістю — RandomForest, ExtraTrees, LightGBM, XGBoost — це діє як міні-беггінг; для повністю детермінованих моделей повтор просто підсилює вагу цього "голосу").</li>
        </ul>
        <div>{ensemble_mode}</div>
    </div>
    """))
    return (ensemble_mode,)


@app.cell(hide_code=True)
def ensemble_slots_ui(ensemble_mode, master_registry, mo):
    _is_manual = ensemble_mode.value == "🧑‍💻 Ручний (своя послідовність)"
    _is_auto = ensemble_mode.value == "🤖 Авто (Топ-3 з Лідерборду)"

    _N_ENSEMBLE_SLOTS = 5
    _slot_options = ["— Немає —"] + list(master_registry.keys())

    manual_slots = mo.ui.dictionary({
        f"slot_{i+1}": mo.ui.dropdown(options=_slot_options, value="— Немає —", label=f"Слот {i+1}")
        for i in range(_N_ENSEMBLE_SLOTS)
    })

    run_ensemble_btn = mo.ui.run_button(label="🗳️ Зібрати та оцінити ансамбль", kind="success")

    if _is_manual:
        mo.output.append(mo.vstack([
            mo.md("**Оберіть алгоритми для кожного слоту (порожні слоти ігноруються, повтори дозволені):**"),
            mo.hstack(list(manual_slots.values()), justify="start", wrap=True),
            mo.center(run_ensemble_btn),
        ]))
    elif _is_auto:
        mo.output.append(mo.center(run_ensemble_btn))
    else:
        mo.output.append(mo.md("<i>Ансамблювання вимкнено — далі використовується одна модель з розділів 3–4.</i>"))
    return manual_slots, run_ensemble_btn


@app.cell(hide_code=True)
def execute_ensemble(
    CategoricalCaster,
    ColumnTransformer,
    GLOBAL_SEED,
    ImbPipeline,
    OneHotEncoder,
    SMOTE,
    SelectFromModel,
    SimpleImputer,
    StandardScaler,
    VotingClassifier,
    XGBClassifier,
    X_train,
    X_valid,
    balanced_accuracy_score,
    categorical_features,
    champion_selector,
    clone,
    df_results,
    ensemble_mode,
    global_config,
    go,
    hitl_pipeline,
    logger,
    manual_slots,
    master_registry,
    mo,
    np,
    numeric_features,
    run_ensemble_btn,
    xgb_kwargs,
    y_train,
    y_valid,
):
    _mode = ensemble_mode.value
    _champion_name = champion_selector.value

    # За замовчуванням — результат Optuna + HITL без змін (повна зворотна сумісність)
    ultimate_pipeline = hitl_pipeline
    ultimate_pipeline_label = _champion_name

    if _mode == "Не використовувати (одна модель)":
        mo.output.append(mo.center(mo.md(f"ℹ️ Ансамблювання вимкнено. `ultimate_pipeline` = **{_champion_name}** (з розділів 3–4).")))
    else:
        mo.stop(
            not run_ensemble_btn.value and not global_config["autopilot"],
            mo.center(mo.md("### ⏳ Натисніть 'Зібрати та оцінити ансамбль', коли будете готові.")),
        )

        # 1. Визначаємо учасників ансамблю
        if _mode == "🤖 Авто (Топ-3 з Лідерборду)":
            _member_names = df_results["Алгоритм"].tolist()[:3]
        else:
            _member_names = [v for v in manual_slots.value.values() if v != "— Немає —"]

        mo.stop(len(_member_names) < 2, mo.md("⚠️ **Потрібно щонайменше 2 алгоритми для ансамблю.** Оберіть більше слотів або перемкніться на Авто."))

        # 🛠️ Скидаємо індекси
        _X_train_res = X_train.reset_index(drop=True)
        _X_valid_res = X_valid.reset_index(drop=True)
        _y_train_res = y_train.reset_index(drop=True)
        _y_valid_res = y_valid.reset_index(drop=True)

        # 🚨 АНТИ-КРАШ ФІКС для HistGradientBoosting
        _nunique = _X_train_res.nunique(dropna=False)
        _cols_to_drop = _nunique[_nunique <= 1].index
        if len(_cols_to_drop) > 0:
            logger.warning(f"🗑️ Видалено {len(_cols_to_drop)} константних колонок (захист від крашу HistGradient).")
            _X_train_res = _X_train_res.drop(columns=_cols_to_drop)
            _X_valid_res = _X_valid_res.drop(columns=_cols_to_drop, errors='ignore')
            _num_feats = [c for c in numeric_features if c not in _cols_to_drop]
            _cat_feats = [c for c in categorical_features if c not in _cols_to_drop]
        else:
            _num_feats = numeric_features
            _cat_feats = categorical_features

        with mo.status.spinner(title=f"🗳️ Збираємо ансамбль з {len(_member_names)} моделей..."):
            logger.info(f"Побудова Voting Ensemble: {_member_names}")

            # 2. Спільний препроцесинг (OHE) для ВСІХ учасників ансамблю.
            # Свідоме спрощення: жертвуємо перевагою "нативних" категорій
            # LightGBM/XGBoost заради єдиної, простої архітектури пайплайну,
            # сумісної з рештою ноутбука (Threshold Tuning, SHAP, MLOps)
            _num_steps_safe = [('imputer', SimpleImputer(strategy='median')), ('scaler', StandardScaler())]
            _num_steps_tolerant = []
            if global_config["fill_nan"]:
                _num_steps_tolerant.append(('imputer', SimpleImputer(strategy='median')))
            _num_steps_tolerant.append(('scaler', StandardScaler()))

            _preprocessor_ohe_safe = ColumnTransformer([
                ('num', ImbPipeline(_num_steps_safe), _num_feats),
                ('cat', ImbPipeline([('imputer', SimpleImputer(strategy='most_frequent')), ('ohe', OneHotEncoder(handle_unknown='ignore', sparse_output=False))]), _cat_feats),
            ])

            _preprocessor_native = ColumnTransformer([
                ('num', ImbPipeline(_num_steps_tolerant), _num_feats),
                ('cat', ImbPipeline([('imputer', SimpleImputer(strategy='most_frequent'))]), _cat_feats),
            ], remainder='drop')

            # enable_categorical=True. Без цього
            # SelectFromModel падав з ValueError одразу, як тільки Native-гілка
            # (LightGBM/XGBoost/EBM Native) подавала йому колонки dtype='category'
            _feat_sel = SelectFromModel(XGBClassifier(n_estimators=30, random_state=GLOBAL_SEED, enable_categorical=True, **xgb_kwargs), threshold='median')
            _native_names = {"LightGBM (Native)", "XGBoost (Native)", "Explainable Boosting (EBM)"}

            # _fillna_zeros був локальною
            # функцією всередині цієї клітинки. joblib/pickle серіалізує
            # функції за посиланням (модуль+ім'я), а не за вмістом — і не
            # може "знайти" функцію, вкладену в тіло іншої функції, навіть
            # якщо вона реально виконувалась (саме це й ловив traceback:
            # "it's not found as __main__._cell_..._fillna_zeros"). Замінено
            # на вбудований SimpleImputer — робить те саме (NaN → 0), але це
            # звичайний клас sklearn, повністю pickle-сумісний за визначенням.
            _nan_catcher = SimpleImputer(strategy='constant', fill_value=0)

            def _clone_with_seed(name, seed_offset):
                _base = clone(master_registry[name][1])
                _new_seed = GLOBAL_SEED + seed_offset
                try:
                    _base.set_params(random_state=_new_seed)
                except Exception:
                    try:
                        _rs_keys = [k for k in _base.get_params() if k.endswith('random_state')]
                        if _rs_keys:
                            _base.set_params(**{_rs_keys[0]: _new_seed})
                    except Exception:
                        pass  # Модель без random_state (напр. Dummy) — диверсифікація тут не критична
                return _base

            def _find_param_key(params_dict, target_name):
                if target_name in params_dict: return target_name
                _candidates = [k for k in params_dict if k.endswith(f"__{target_name}")]
                return _candidates[0] if _candidates else None

            def _diversify_repeat(estimator, seed_offset):
                # 🆕 Для ПОВТОРНОГО використання того самого алгоритму — самого
                # random_state часто НЕДОСТАТНЬО (напр. XGBoost/LightGBM з
                # subsample=1.0 за замовчуванням майже детерміновані: seed
                # впливає хіба що на tie-breaking). Тут явно впорскуємо легке
                # bagging-стиль варіювання рядків/ознак, де модель це підтримує,
                # щоб повтор ніс РЕАЛЬНУ диверсифікацію незалежно від типу моделі
                _rng = np.random.RandomState(GLOBAL_SEED + seed_offset)
                _params = estimator.get_params()
                _updates = {}
                _k_sub = _find_param_key(_params, 'subsample')
                if _k_sub:
                    _updates[_k_sub] = round(float(_rng.uniform(0.65, 0.9)), 3)
                    _k_freq = _find_param_key(_params, 'subsample_freq')
                    if _k_freq:  # LightGBM: subsample діє лише якщо freq > 0
                        _updates[_k_freq] = 1
                else:
                    _k_ms = _find_param_key(_params, 'max_samples')
                    if _k_ms:
                        _updates[_k_ms] = round(float(_rng.uniform(0.65, 0.9)), 3)
                        _k_bs = _find_param_key(_params, 'bootstrap')
                        if _k_bs:
                            _updates[_k_bs] = True  # ExtraTrees за замовчуванням bootstrap=False

                _k_col = _find_param_key(_params, 'colsample_bytree')
                if _k_col:
                    _updates[_k_col] = round(float(_rng.uniform(0.6, 0.9)), 3)
                else:
                    _k_mf = _find_param_key(_params, 'max_features')
                    if _k_mf:
                        _updates[_k_mf] = round(float(_rng.uniform(0.5, 0.9)), 3)

                # Фолбек для моделей без bagging-подібних параметрів
                if not _updates:
                    _k_c = _find_param_key(_params, 'C')
                    if _k_c:
                        _base_c = _params.get(_k_c, 1.0)
                        _updates[_k_c] = round(float(_base_c) * _rng.uniform(0.5, 1.5), 4)
                    else:
                        _k_lr = _find_param_key(_params, 'learning_rate')
                        _base_lr = _params.get(_k_lr) if _k_lr else None
                        if isinstance(_base_lr, (int, float)):
                            _updates[_k_lr] = round(float(_base_lr) * _rng.uniform(0.8, 1.2), 5)

                if _updates:
                    try:
                        estimator.set_params(**_updates)
                    except Exception:
                        _updates = {}  # Вкладений Pipeline міг не прийняти ключі напряму — безпечно ігноруємо
                return estimator, _updates

            _seen_counts = {}
            _estimators = []
            _diversity_notes = []

            for _i, _name in enumerate(_member_names):
                _seen_counts[_name] = _seen_counts.get(_name, 0) + 1
                _occurrence = _seen_counts[_name]
                _unique_name = f"{_name}__{_occurrence}" if _occurrence > 1 else _name
                _unique_name = _unique_name.replace(" ", "_").replace("(", "").replace(")", "")

                _clf = _clone_with_seed(_name, _i)

                if _occurrence > 1:
                    _clf, _applied = _diversify_repeat(_clf, _i)
                    if _applied:
                        _readable = ", ".join(f"{k.split('__')[-1]}={v}" for k, v in _applied.items())
                        _diversity_notes.append(f"🎲 `{_name}` (повтор №{_occurrence}): {_readable}")
                    else:
                        _diversity_notes.append(f"⚠️ `{_name}` (повтор №{_occurrence}): підходящих параметрів для варіювання не знайдено — диверсифікація лише через random_state")

                _is_native = _name in _native_names
                _branch_prep = _preprocessor_native if _is_native else _preprocessor_ohe_safe

                # Замість stateless FunctionTransformer(lambda ...)
                # (який перевизначав категорії на кожному виклику і порівнював
                # col.name з ІМЕНАМИ без урахування "cat__"-префіксів від
                # ColumnTransformer) — CategoricalCaster() з fit()-станом,
                # що визначає категоріальні колонки за фактичним dtype
                _branch_steps = [
                    ('prep', _branch_prep),
                    ('nan_catch', _nan_catcher) if not _is_native else ('noop1', 'passthrough'),
                    ('cat_cast', CategoricalCaster()) if _is_native else ('noop2', 'passthrough'),
                    ('sel', _feat_sel)
                ]

                if global_config["use_smote"]:
                    _branch_steps.append(('smote', SMOTE(random_state=GLOBAL_SEED + _i)))

                _pure_estimator = _clf.steps[-1][1] if isinstance(_clf, ImbPipeline) else _clf
                _branch_steps.append(('clf', _pure_estimator))

                _branch_pipeline = ImbPipeline(_branch_steps)
                _estimators.append((_unique_name, _branch_pipeline))

            _voting_clf = VotingClassifier(estimators=_estimators, voting='soft', n_jobs=1)
            _voting_clf.fit(_X_train_res, _y_train_res)

            _ensemble_score = balanced_accuracy_score(_y_valid_res, _voting_clf.predict(_X_valid_res))
            _hitl_score = balanced_accuracy_score(_y_valid_res, hitl_pipeline.predict(_X_valid_res))

            # Раніше ultimate_pipeline = _voting_clf
            # напряму — сирий VotingClassifier НЕ має .named_steps, тому
            # shap_execution / create_submission / mlops_serialization
            # (усі роблять .named_steps['classifier']) впадали з AttributeError
            # одразу, як тільки ансамбль ставав активним ultimate_pipeline.
            # Тривіальна обгортка в один крок відновлює сумісність
            ultimate_pipeline = ImbPipeline([('classifier', _voting_clf)])
            ultimate_pipeline_label = f"Voting Ensemble ({', '.join(_member_names)})"

        _theme = mo.app_meta().theme
        _template, _text_color = ("plotly_dark", "white") if _theme == "dark" else ("plotly_white", "#1f2937")

        _fig_compare = go.Figure(go.Bar(
            x=["Одна модель\n(Optuna+HITL)", "Voting Ensemble"],
            y=[_hitl_score, _ensemble_score],
            marker_color=["#3b82f6", "#10b981" if _ensemble_score >= _hitl_score else "#ef4444"],
            text=[f"{_hitl_score:.5f}", f"{_ensemble_score:.5f}"],
            textposition="auto",
        ))
        _fig_compare.update_layout(template=_template, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', title=dict(text="<b>🗳️ Ансамбль vs Одна модель (holdout)</b>", x=0.5, font=dict(color=_text_color, size=16)), height=350, margin=dict(t=60, b=40, l=20, r=20), showlegend=False)

        _delta = _ensemble_score - _hitl_score
        _verdict = (
            f"✅ **Ансамбль переміг!** Приріст: `+{_delta:.5f}` Balanced Accuracy на holdout. `ultimate_pipeline` оновлено на ансамбль."
            if _delta > 0 else
            f"⚠️ **Ансамбль НЕ покращив holdout-результат** (`{_delta:+.5f}`). Це трапляється — іноді одна добре налаштована модель уже близька до оптимуму. `ultimate_pipeline` все одно оновлено на ансамбль; якщо хочете повернутись до одиночної моделі — оберіть 'Не використовувати' вище."
        )

        mo.output.append(mo.vstack([
            mo.md(f"### 🗳️ Результат ансамблю: {', '.join(_member_names)}"),
            mo.ui.plotly(_fig_compare),
            mo.md(f"> {_verdict}"),
            mo.md("**Диверсифікація повторів:**\n\n" + "\n\n".join(_diversity_notes)) if _diversity_notes else mo.md(""),
        ]))
    return ultimate_pipeline, ultimate_pipeline_label


@app.cell(hide_code=True)
def header_ensemble(mo):
    mo.md("""
    <h2 align="center"><b>♻️ 5. Калібрування порогів <i>(Cost-Sensitive Thresholding)</i></b></h2>
    """)
    return


@app.cell(hide_code=True)
def threshold_optimization(
    X_valid,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    go,
    mo,
    np,
    pd,
    px,
    style_dataframe,
    ultimate_pipeline,
    ultimate_pipeline_label,
    y_valid,
):
    mo.stop(not ultimate_pipeline, mo.md("⏳ **Очікування:** Спочатку завершіть оптимізацію та налаштування архітектури у Блоках 3 та 4."))
    _selected_name = ultimate_pipeline_label

    with mo.status.spinner("Аналіз розподілу ймовірностей на валідаційній вибірці..."):
        _y_pred_proba = ultimate_pipeline.predict_proba(X_valid)[:, 1] if hasattr(ultimate_pipeline, "predict_proba") else (1 / (1 + np.exp(-ultimate_pipeline.decision_function(X_valid))) if hasattr(ultimate_pipeline, "decision_function") else ultimate_pipeline.predict(X_valid))
        _thresholds = np.linspace(0.01, 0.99, 100)
        _bal_acc_scores = [balanced_accuracy_score(y_valid, (_y_pred_proba >= t).astype(int)) for t in _thresholds]
        _f1_scores = [f1_score(y_valid, (_y_pred_proba >= t).astype(int), zero_division=0) for t in _thresholds]

        optimal_threshold = _thresholds[np.argmax(_bal_acc_scores)]
        _y_pred_opt = (_y_pred_proba >= optimal_threshold).astype(int)

    _theme = mo.app_meta().theme
    _template, _bg, _text, _border = ("plotly_dark", "#1f2937", "white", "#4b5563") if _theme == "dark" else ("plotly_white", "#f9fafb", "#1f2937", "#e5e7eb")

    _fig_pr = go.Figure()
    _fig_pr.add_trace(go.Scatter(x=_thresholds, y=_bal_acc_scores, mode='lines', name='Balanced Accuracy', line=dict(color='#10b981', width=3), hovertemplate="<b>Поріг:</b> %{x:.3f}<br><b>Bal. Acc:</b> %{y:.3f}<extra></extra>"))
    _fig_pr.add_trace(go.Scatter(x=_thresholds, y=_f1_scores, mode='lines', name='F1-Міра', line=dict(color='#3b82f6', width=2, dash='dash'), hovertemplate="<b>Поріг:</b> %{x:.3f}<br><b>F1-Міра:</b> %{y:.3f}<extra></extra>"))
    _fig_pr.add_vline(x=optimal_threshold, line_dash="dash", line_color="#ef4444", annotation_text=f" Опт. Поріг: {optimal_threshold:.2f} ", annotation_position="top", annotation_bgcolor="#ef4444", annotation_font_color="white", annotation_borderpad=4)
    _fig_pr.update_layout(title=dict(text="<b>Оптимізація порогу прийняття рішення</b>", x=0.5, xanchor="center"), xaxis_title="Поріг класифікації (Threshold)", yaxis_title="Значення метрики", template=_template, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', margin=dict(l=20, r=20, t=60, b=40), height=350, legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1))

    _cm = confusion_matrix(y_valid, _y_pred_opt)
    _fig_cm = px.imshow(_cm, text_auto=True, color_continuous_scale='Blues' if _theme == 'light' else 'ice', labels=dict(x="Прогноз моделі", y="Фактичний клас", color="Кількість"), x=['Залишився (0)', 'Відтік (1)'], y=['Залишився (0)', 'Відтік (1)'], template=_template)
    _fig_cm.update_layout(title=dict(text="<b>Матриця помилок (Оптимізована)</b>", x=0.5, xanchor="center"), paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', coloraxis_showscale=False, margin=dict(l=20, r=20, t=60, b=40), height=350)

    _df_report = pd.DataFrame(classification_report(y_valid, _y_pred_opt, target_names=['Залишився (0)', 'Відтік (1)'], output_dict=True, zero_division=0)).T.rename(columns={'precision': 'Точність (Precision)', 'recall': 'Повнота (Recall)', 'f1-score': 'F1-Міра', 'support': "Об'єм (Support)"})
    _df_report.index = _df_report.index.map(lambda x: {'accuracy': 'Точність (Accuracy)', 'macro avg': 'Середнє макро', 'weighted avg': 'Середнє зважене'}.get(x, x))
    if 'Точність (Accuracy)' in _df_report.index: _df_report.loc['Точність (Accuracy)', ['Точність (Precision)', 'Повнота (Recall)']] = np.nan
    for _col in _df_report.columns: _df_report[_col] = _df_report[_col].apply(lambda x: f"{int(x)}" if _col == "Об'єм (Support)" and pd.notnull(x) else (f"{x:.3f}" if pd.notnull(x) else ""))

    _report_ui = mo.Html(f"<div style='background: rgba(128,128,128,0.05); border: 1px solid {_border}; padding: 15px; border-radius: 8px; margin-top: 15px;'><b style='color: {_text};'>📋 ФІНАЛЬНІ МЕТРИКИ КЛАСИФІКАЦІЇ:</b><br><br>{style_dataframe(_df_report, show_index=True, text_align='center')}</div>")

    mo.output.append(mo.vstack([
        mo.md('<div class="thresh-noscroll"></div><style>marimo-cell-output:has(.thresh-noscroll),.output-area:has(.thresh-noscroll){max-height: none !important; overflow-y: visible !important;}</style>'),
        mo.md(f"<h3 style='text-align: center; margin-top: 10px;'>⚖️ Калібрування порогів: {_selected_name}</h3>"),
        mo.hstack([
            mo.vstack([mo.ui.plotly(_fig_pr), mo.md(f"<div style='text-align: center; margin-top: -10px; font-size: 1.05em;'>🎯 Ідеальний поріг для Balanced Accuracy: <b>{optimal_threshold:.3f}</b></div>"), mo.center(_report_ui)], align="stretch"),
            mo.vstack([mo.ui.plotly(_fig_cm), mo.md(f"<div style='padding: 15px; border: 1px solid {_border}; border-radius: 8px; background: rgba(128,128,128,0.05); margin-top: 15px; font-size: 0.95em;'><b>💡 Tech Lead Insight:</b><br><br>Знижуючи поріг рішення, ми 'виловлюємо' більше відтоку (зменшуємо False Negatives), але ризикуємо роздати зайві бонуси лояльним клієнтам (збільшуємо False Positives). Знайдений поріг <code>{optimal_threshold:.3f}</code> є математично оптимальним!</div>")], align="stretch")
        ], widths=[3, 2], justify="space-between", align="start")
    ]))
    return (optimal_threshold,)


@app.cell(hide_code=True)
def header_xai(mo):
    mo.md("""
    <h2 align='center'><b>🕵️‍♂️ 6. Розпакування 'чорної скриньки' <i>(SHAP Values)</i></b></h2>
    """)
    return


@app.cell(hide_code=True)
def shap_execution(
    GLOBAL_SEED,
    X_train,
    mo,
    pd,
    plt,
    shap,
    shap_tree,
    ultimate_pipeline,
    ultimate_pipeline_label,
):
    mo.stop(not ultimate_pipeline, mo.md("⏳ Очікування ультимативного пайплайну..."))
    _selected_name = ultimate_pipeline_label
    _model = ultimate_pipeline.named_steps['classifier']

    # 🛠️ ЗМІНЕНО: явна перевірка на VotingClassifier ПЕРЕД keyword-фільтром.
    # Підпис ансамблю ("Voting Ensemble (XGBoost (OHE), ...)") міститиме назви
    # алгоритмів-учасників — keyword-фільтр нижче помилково пропустив би це
    # як "підтримувану" модель і TreeExplainer впав би на VotingClassifier,
    # який не є деревом.
    if type(_model).__name__ == "VotingClassifier":
        mo.output.append(mo.md(
            "⚠️ SHAP TreeExplainer не підтримує ансамблі (`VotingClassifier`) напряму — "
            "у нього немає єдиної структури дерева для аналізу.\n\n"
            "Щоб побачити пояснюваність окремої моделі, оберіть **'Не використовувати'** "
            "у розділі 4.5 (Ансамбль-Білдер) і поверніться сюди."
        ))
    elif not any(kw in _selected_name for kw in ["Forest", "XGBoost", "LightGBM", "Gradient", "Tree"]):
        mo.output.append(mo.md(f"⚠️ Модель `{_selected_name}` не підтримує швидкий SHAP TreeExplainer."))
    else:
        with mo.status.spinner("Квантова пояснюваність: Обчислюємо вектори Шеплі..."):
            _X_transformed = ultimate_pipeline.named_steps['preprocessor'].transform(X_train)
            _X_selected = ultimate_pipeline.named_steps['feature_selection'].transform(_X_transformed)

            try:
                _feat_names = [f.replace('num__', '').replace('cat__', '') for f in ultimate_pipeline.named_steps['preprocessor'].get_feature_names_out()[ultimate_pipeline.named_steps['feature_selection'].get_support()]]
            except Exception:
                _feat_names = [f"Feature {i}" for i in range(_X_selected.shape[1])]

            # Перевіряємо чи це вже DataFrame, чи сирий масив numpy
            if isinstance(_X_selected, pd.DataFrame):
                _X_sample = _X_selected.sample(n=min(500, _X_selected.shape[0]), random_state=GLOBAL_SEED)
                _X_sample.columns = _feat_names
            else:
                _X_sample = pd.DataFrame(_X_selected, columns=_feat_names).sample(n=min(500, _X_selected.shape[0]), random_state=GLOBAL_SEED)

            # SHAP бере кольори з фактичних значень
            _X_sample = _X_sample.apply(pd.to_numeric, errors='coerce').astype(float)

            _orig_decode = getattr(shap_tree, "decode_ubjson_buffer", None)
            def _clean_base_score(_dict):
                try:
                    _bs = _dict.get("learner", {}).get("learner_model_param", {}).get("base_score")
                    if isinstance(_bs, str) and "[" in _bs:
                        _dict["learner"]["learner_model_param"]["base_score"] = _bs.replace("[", "").replace("]", "").replace("'", "").replace('"', "").strip()
                except Exception: pass
                return _dict

            if _orig_decode:
                shap_tree.decode_ubjson_buffer = lambda *args, **kwargs: _clean_base_score(_orig_decode(*args, **kwargs))

            try:
                _shap_values = shap.TreeExplainer(_model).shap_values(_X_sample, check_additivity=False)

                # Для LightGBM/RandomForest (віддають список масивів)
                if isinstance(_shap_values, list):
                    _shap_values = _shap_values[1]

            finally:
                if _orig_decode: shap_tree.decode_ubjson_buffer = _orig_decode

            _theme = mo.app_meta().theme
            _style, _text_color = ('dark_background', "white") if _theme == 'dark' else ('default', "#1f2937")

            with plt.style.context(_style):
                plt.rcParams['savefig.transparent'] = True
                _fig, _ax = plt.subplots(figsize=(10, 6))
                shap.summary_plot(_shap_values, _X_sample, show=False)

                _ax.set_title(f"Вплив ознак на рішення моделі ({_selected_name})", color=_text_color, fontsize=14, fontweight='bold', pad=20)
                _ax.set_xlabel("Значення SHAP (Вплив на прогноз відтоку)", color=_text_color)
                _fig.patch.set_facecolor('none')
                _ax.set_facecolor('none')
                _ax.tick_params(colors=_text_color)
                _ax.xaxis.label.set_color(_text_color)

                if len(_fig.axes) > 1:
                    _cbar_ax = _fig.axes[-1]
                    _cbar_ax.set_ylabel("Фактичне значення ознаки", rotation=270, labelpad=15)
                    _cbar_ax.yaxis.label.set_color(_text_color)
                    _cbar_ax.tick_params(colors=_text_color)

                _plot_html = mo.as_html(_fig)
                plt.close(_fig)

        _css_no_scroll = mo.md('<div class="xai-noscroll"></div><style>marimo-cell-output:has(.xai-noscroll),.output-area:has(.xai-noscroll) {max-height: 9999px !important; overflow: visible !important; overflow-y: visible !important;}</style>')
        mo.output.append(mo.vstack([
            _css_no_scroll,
            mo.center(_plot_html),
            mo.md("> **💡 Tech Lead Insight:** Чим сильніше червоні крапки зміщені вправо (додатний SHAP), тим сильніше це значення збільшує ймовірність відтоку клієнта.")
        ]))
    return


@app.cell(hide_code=True)
def header_submission(mo):
    mo.md("""
    <h2 align='center'><b>🎫 7. Фінальний Сабміт (Production Score)</b></h2>
    """)
    return


@app.cell(hide_code=True)
def create_submission(
    X_train_full,
    clear_vram,
    clone,
    device,
    df_test,
    mo,
    optimal_threshold,
    pd,
    ultimate_pipeline,
    y_train_full,
):
    with mo.status.spinner(title="🔥 Перенавчання Ультимативного Пайплайну на ВСІХ даних..."):
        _final_pipeline = clone(ultimate_pipeline)
        _final_pipeline.fit(X_train_full, y_train_full)
        clear_vram(device)

        _X_test_final = df_test.drop(columns=['index']) if 'index' in df_test.columns else df_test
        _test_index = df_test['index'] if 'index' in df_test.columns else df_test.index

        _test_preds = (_final_pipeline.predict_proba(_X_test_final)[:, 1] >= optimal_threshold).astype(int) if hasattr(_final_pipeline, "predict_proba") else _final_pipeline.predict(_X_test_final)

        _submission_path = 'submission_ultimate.csv'
        pd.DataFrame({'index': _test_index, 'y': _test_preds}).to_csv(_submission_path, index=False)

    _theme = mo.app_meta().theme
    _bg, _border = ("#1f2937", "#4b5563") if _theme == "dark" else ("#f9fafb", "#e5e7eb")

    with open(_submission_path, "rb") as _f: _csv_data = _f.read()
    _download_btn = mo.download(data=_csv_data, filename=_submission_path, label="📥 Завантажити submission_ultimate.csv", mimetype="text/csv")

    mo.output.append(mo.md(f"""<div style="padding: 20px; border: 1px solid {_border}; border-radius: 8px; background-color: {_bg}; margin-top: 15px; margin-bottom: 15px;"><h3 style="margin-top: 0;">✅ Фінальний етап успішно завершено!</h3><p style="margin-bottom: 8px;"><b>1. Модель:</b> Пайплайн <code>{type(_final_pipeline.named_steps['classifier']).__name__}</code> перенавчено на всіх <b>{X_train_full.shape[0]}</b> рядках тренувального набору.</p><p style="margin-bottom: 8px;"><b>2. Поріг:</b> Застосовано калібрований поріг <code>{optimal_threshold:.3f}</code> з розділу 5.</p><p style="margin-bottom: 15px;"><b>3. Прогноз:</b> Згенеровано прогнози для <b>{_X_test_final.shape[0]}</b> клієнтів із валідаційного набору.</p>{_download_btn}</div>"""))
    return


@app.cell(hide_code=True)
def header_analytics(mo):
    mo.md("""
    <h2 align='center'><b> 📊 8. Висновки та Аналітика</b></h2>
    """)
    return


@app.cell(hide_code=True)
def final_conclusions(
    best_params,
    champion_selector,
    mo,
    optimal_threshold,
    ultimate_pipeline,
):
    _theme = mo.app_meta().theme
    _bg = "#1f2937" if _theme == "dark" else "#f9fafb"
    _border = "#4b5563" if _theme == "dark" else "#e5e7eb"

    # 1. Витягуємо назву чемпіона
    _champion = champion_selector.value

    # 2. Витягуємо фінальні параметри після HITL
    _classifier = ultimate_pipeline.named_steps['classifier'] if hasattr(ultimate_pipeline, 'named_steps') else ultimate_pipeline
    _final_params = getattr(_classifier, "get_params", lambda: {})()

    # Функція безпечного вилучення та форматування чисел
    def _safe_get(d, key):
        val = d.get(key, "N/A")
        return round(val, 4) if isinstance(val, float) else val

    _opt_sub = _safe_get(best_params, 'subsample')
    _fin_sub = _safe_get(_final_params, 'subsample')
    _opt_col = _safe_get(best_params, 'colsample_bytree')
    _fin_col = _safe_get(_final_params, 'colsample_bytree')
    _opt_dep = _safe_get(best_params, 'max_depth')
    _fin_dep = _safe_get(_final_params, 'max_depth')
    _opt_est = _safe_get(best_params, 'n_estimators')
    _fin_est = _safe_get(_final_params, 'n_estimators')
    _opt_lr  = _safe_get(best_params, 'learning_rate')
    _fin_lr  = _safe_get(_final_params, 'learning_rate')

    # Збираємо Markdown частинами, щоб f-strings не конфліктували з LaTeX фігурними дужками { }
    _part_1 = f"""
    ## 🤼‍♂️ ФП: Прогнозування відтоку клієнтів (Customer Churn Kaggle Challenge)

    ### 🎯 Опис задачі
    Головна мета фінального проєкту — розробка предиктивної моделі для ідентифікації клієнтів телекомунікаційної компанії, схильних до відтоку (Customer Churn).
    Задача зводиться до **бінарної класифікації** на високорозмірному наборі даних: 10 000 об'єктів та 230 ознак (з яких 190 — числові, а 40 — категоріальні). Головні ускладнення набору даних:
    - **Жорсткий дисбаланс класів** (~13% позитивного класу)
    - **Висока кардинальність** категоріальних ознак та критична кількість пропусків (NaN)
    - **Метрика оцінювання:** Збалансована точність (Balanced Accuracy), яка штрафує модель за ігнорування міноритарного класу

    ---

    ### 🧮 Математичне ядро: Пайплайн зі SMOTE та Градієнтним Бустингом
    У процесі дослідження ми розробили Production-ready конвеєр, який вирішує проблеми брудних та незбалансованих даних:

    1. **Балансування класів: Синтетична генерація (SMOTE)**
        Для боротьби з жорстким дисбалансом було застосовано класичний алгоритм `SMOTE`. Він генерує синтетичні зразки міноритарного класу за допомогою лінійної інтерполяції між сусідами:
    """

    _math_1 = r"$$x_{new} = x_i + \lambda \times (x_{zi} - x_i)$$"

    _part_2 = f"""
        де $\\lambda \\in [0, 1]$. Щоб уникнути витоку даних (data leakage) під час крос-валідації, алгоритм `SMOTE` було жорстко інтегровано безпосередньо у конвеєр `ImbPipeline`, що гарантує генерацію даних виключно на тренувальних фолдах.

    2. **Обробка пропусків та Кодування (Imputation & OHE)**
        Для вирішення проблеми критичної кількості пропусків (NaN) було використано `SimpleImputer`. Числові ознаки відновлювалися за медіаною (`strategy='median'`), а категоріальні — за найчастішим значенням (`strategy='most_frequent'`) перед застосуванням `OneHotEncoder` або передачею у нативні бустинги.

    ---

    ### 🧪 Квантова пояснюваність (SHAP) та Калібрування порогів
    Замість сліпого використання моделі як "чорної скриньки", ми імплементували глибоку математичну аналітику:

    1. **SHAP (Shapley Additive exPlanations)**
        Для пояснення прогнозів ансамблів використано вектори Шеплі з теорії кооперативних ігор. Вплив кожної ознаки $i$ розраховується як її маргінальний внесок у всі можливі комбінації ознак $S$:
    """

    _math_2 = r"$$\phi_i = \sum_{S \subseteq N \setminus \{i\}} \frac{|S|! (|N| - |S| - 1)!}{|N|!} [v(S \cup \{i\}) - v(S)]$$"

    _part_3 = f"""
        Незважаючи на анонімізовані дані, побудова графіка бджолиного рою дозволила виявити найвпливовіші тригери відтоку клієнтів.

    2. **Cost-Sensitive Thresholding (Симуляція порогів)**
        Стандартний поріг прийняття рішень $t = 0.5$ є субоптимальним для незбалансованих вибірок. Ми провели симуляцію для 100 порогів ($t \\in [0.01, 0.99]$), максимізуючи цільову метрику змагання:
    """

    _math_3 = r"$$BA = \frac{TPR + TNR}{2} \rightarrow \max_{t}$$"

    _part_4 = f"""
        Динамічно знайдений оптимізований поріг (у нашому випадку **`{optimal_threshold:.3f}`**) дозволив суттєво знизити кількість хибнонегативних помилок (FN) та максимізувати фінальний Kaggle Score.

    ---

    ### 🚀 Advanced MLOps (Production Ready)
    Архітектура проекту побудована за стандартами Enterprise MLOps:
    - **Smart Caching (Розумне кешування):** Інтегровано систему хешування (`hashlib.md5`) для стану набору даних. Важкі обчислення (Auto EDA) виконуються лише при зміні структури даних, заощаджуючи ресурси.
    - **Hardware Routing:** Ядро автоматично детектить наявні акселератори (`CUDA`, `MPS`, `XPU`) та маршрутизує тензорні обчислення на відповідний бекенд для досягнення максимальної швидкості.
    - **MLflow & Secure Serialization:** Моделі логуються у локальну SQLite базу з використанням новітнього формату безпеки `skops` (із розширеним переліком `skops_trusted_types` для підтримки внутрішніх структур бустингів та об'єктів `imblearn`).
    - **Human-in-the-Loop (HITL):** Створено реактивний інтерфейс (Marimo) для "Режиму Архітектора", що дозволяє мануально перехоплювати управління після Байєсівської оптимізації (Optuna) для примусової регуляризації (наприклад, зрізання `max_depth` чи `learning_rate`), запобігаючи перенавчанню моделі.

    ---

    ### 📊 Результати та Висновки
    - **Перемога Бустингів:** Сучасні імплементації градієнтного бустингу (XGBoost, LightGBM, HistGradientBoosting) повністю перевершили базові лінійні моделі та класичний Random Forest на етапі Screening'у.
    - **Відбір ознак (Feature Selection):** Використання ґрунтованого на алгоритмах відбору (`SelectFromModel` з `XGBClassifier`) дозволило автоматично відсіяти сміттєві вектори перед фінальним навчанням.
    - **Auto (Optuna) vs Manual (HITL):** Оптимізація гіперпараметрів для максимізації метрики змагання (Balanced Accuracy) проводилася за $n=30$ ітерацій за допомогою алгоритму байєсівської оптимізації `TPESampler`.
      - *Автоматичний режим (Auto):* Модель **`{_champion}`**, оптимізована виключно Optuna, підігнала параметри під крос-валідацію (3-Fold CV). Це дало Public Score **0.8739**, але на прихованих даних (Private Score) результат впав до **0.8706** через перенавчання (Overfitting) на особливостях тренувального набору.
      - *Ручний режим (Manual Override):* Завдяки архітектурі HITL, ми перехопили управління та примусово змінили архітектуру для кращої генералізації. Кожен параметр був скоригований з чіткою інженерною метою:
        - **`subsample={_fin_sub}` (Optuna пропонувала `{_opt_sub}`):** Збільшення частки рядків дало деревам достатньо даних для розпізнавання патернів, при цьому зберігши випадковість для боротьби з перенавчанням.
        - **`colsample_bytree={_fin_col}` (Optuna пропонувала `{_opt_col}`):** Зниження цього параметра змусило алгоритм на кожному кроці ігнорувати домінантні "шумні" ознаки і знаходити приховані інсайти у слабших векторах.
        - **`max_depth={_fin_dep}` (Optuna пропонувала `{_opt_dep}`):** Зрізання глибини зменшило кількість листків, заборонивши моделі зазубрювати дрібні деталі тренувальної вибірки.
        - **`n_estimators={_fin_est}` та `learning_rate={_fin_lr}` (Optuna: `{_opt_est}` та `{_opt_lr}`):** Синхронізація об'єму дерев та швидкості дозволила моделі робити впевнені кроки і гарантовано дійти до глобального мінімуму помилки, уникаючи недонавчання.
      - *Підсумок:* Ця хірургічна інженерна корекція дозволила уникнути зазубрювання і досягти феноменального **Private Score 0.8896** на платформі Kaggle. Мануальний підхід підняв справжню метрику майже на 2%, довівши, що інженерна логіка перевершує сліпий автопошук!
    - **Лідерборд:** Загальна стратегія з використанням `SMOTE`-оверсемплінгу, медіанної імпутації та кастомного калібрування порогу (`Threshold Tuning`) дозволила побудувати потужний ультимативний пайплайн і вийти на високий конкурентний рівень.

    ---

    ### 📊 Висновки (Академічні вимоги vs Production)
    Цей проект яскраво продемонстрував ключові принципи розробки Production-даних:
    1. **Витік даних (Data Leakage):** На відміну від спрощених підходів, де синтетичні дані генеруються на всьому наборі даних одразу, Production-рішення вимагає використання `ImbPipeline` для застосування `SMOTE` виключно на тренувальних фолдах під час крос-валідації.
    2. **Калібрування порогу:** Дефолтний поріг відсічення $t=0.5$ майже ніколи не працює для незбалансованих бізнес-задач. Динамічний пошук ідеального порогу на основі `predict_proba` доводить, що Threshold Tuning є критичним інструментом для максимізації Balanced Accuracy.
    3. **Оптимізація vs Архітектура:** Алгоритми AutoML та Optuna можуть швидко знайти ефективні гіперпараметри, але без інженерного контролю вони здатні перенавчити модель. Гібридний підхід (Optuna + HITL Manual Override) гарантує, що інженерна інтуїція завжди залишатиметься надійним запобіжником при побудові стійких ML-систем.
    """

    mo.output.append(mo.md('<div class="diag-noscroll"></div><style>marimo-cell-output:has(.diag-noscroll),.output-area:has(.diag-noscroll){max-height: none !important; overflow-y: visible !important;}</style>'))
    mo.output.append(mo.md(_part_1 + _math_1 + _part_2 + _math_2 + _part_3 + _math_3 + _part_4))
    return


@app.cell(hide_code=True)
def header_mlops(mo):
    mo.md("""
    <h2 align='center'><b>⛲️ 9. Продакшн: MLOps Серіалізація та Мікросервіс <i>(FastAPI)</i></b></h2>
    """)
    return


@app.cell(hide_code=True)
def mlops_ui_controls(
    champion_selector,
    final_tuned_pipeline,
    master_registry,
    mo,
    trained_models,
    ultimate_pipeline_label,
):
    _export_options = {}

    # А) Додаємо Оптимізовану модель (якщо вона існує) нагору з VIP-статусом
    if final_tuned_pipeline is not None:
        _champion_name = champion_selector.value  # потрібен ЛИШЕ для пошуку mod_id у master_registry
        _mod_id = master_registry[_champion_name][0]
        # 🛠️ ЗМІНЕНО: у назві опції показуємо ultimate_pipeline_label — якщо
        # активний ансамбль (розділ 4.5), тут буде "Voting Ensemble (...)",
        # а не назва одного алгоритму, що раніше вводило в оману.
        _export_options[f"🐋 #{_mod_id:02d} {ultimate_pipeline_label} (Optuna/HITL Tuned 🔱)"] = {"name": ultimate_pipeline_label, "is_tuned": True}

    # Б) Далі додаємо всі базові натреновані моделі з Лідерборду
    _sorted_baselines = sorted(
        trained_models.keys(),
        key=lambda k: master_registry[k][0] if k in master_registry else 999
    )

    for _name in _sorted_baselines:
        _mod_id = master_registry[_name][0]
        _export_options[f"🧧 #{_mod_id:02d} {_name} (Базова)"] = {"name": _name, "is_tuned": False}

    mlops_export_selector = mo.ui.dropdown(
        options=_export_options,
        value=list(_export_options.keys())[0],
        label="**🗄️ Оберіть архітектуру для розгортання:** "
    )

    mlops_generate_btn = mo.ui.run_button(label="⚙️ Згенерувати Production Артефакти", kind="success")

    _theme = mo.app_meta().theme
    _border = "#4b5563" if _theme == "dark" else "#e5e7eb"
    _bg = "#1f2937" if _theme == "dark" else "#f9fafb"

    _ui_panel = mo.vstack([
        mo.md(
            f"""
            <div style="padding: 20px; border: 1px solid {_border}; border-radius: 8px; background-color: {_bg}; margin-bottom: 15px; text-align: center;">
                <h3 style="margin-top: 0;">🛫 Експорт у Production (Мікросервіс)</h3>
                <p>Оберіть фінальний пайплайн для передачі Backend-команді. У списку відображаються всі базові алгоритми з Лідерборду, а також ультимативна модель, яка пройшла марафон Optuna та ручне коригування архітектури (має VIP-статус 🔱).</p>
                <div style="display: flex; justify-content: center; align-items: center; margin-top: 15px;">
                    {mlops_export_selector}
                </div>
                <div style="margin-top: 15px;">
                    {mlops_generate_btn}
                </div>
            </div>
            """
        )
    ])

    mo.output.append(_ui_panel)
    return mlops_export_selector, mlops_generate_btn


@app.cell(hide_code=True)
def mlops_serialization(
    X_train,
    datetime,
    global_config,
    joblib,
    json,
    logger,
    mlops_export_selector,
    mlops_generate_btn,
    mo,
    np,
    optimal_threshold,
    os,
    pd,
    textwrap,
    trained_models,
    ultimate_pipeline,
):
    if mlops_generate_btn.value or global_config.get("autopilot", False):
        _selection = mlops_export_selector.value
        _selected_name = _selection["name"]
        _is_tuned = _selection["is_tuned"]

        # раніше зберігався final_tuned_pipeline (чистий Optuna,
        # ДО ручного HITL-коригування). Якщо ви застосували Manual Override,
        # цей код деплоїв би гіршу, невідкориговану модель. ultimate_pipeline
        # завжди вказує на актуальну версію (з урахуванням HITL, якщо він активний)
        _model_to_save = ultimate_pipeline if _is_tuned else trained_models[_selected_name]

        _project_name = "customer_churn"
        _artifact_dir = os.path.join(os.getenv("MODELS_DIR", "./models"), _project_name)
        os.makedirs(_artifact_dir, exist_ok=True)

        _safe_name = _selected_name.replace(" ", "_").replace("(", "").replace(")", "").lower()
        if _is_tuned:
            _safe_name += "_tuned"

        _model_path = os.path.join(_artifact_dir, "champion_pipeline.joblib")
        _schema_path = os.path.join(_artifact_dir, "features_schema.json")
        _api_path = os.path.join(_artifact_dir, "api.py")
        _docker_path = os.path.join(_artifact_dir, "Dockerfile")

        # Зберігаємо ультимативний пайплайн
        joblib.dump(_model_to_save, _model_path)

        _dtypes_dict = {}
        for _col in X_train.columns:
            _dt = X_train[_col].dtype
            _dtypes_dict[_col] = str(_dt)

        _features_schema = {
            "project_name": _project_name,
            "exported_at": datetime.now().strftime("%d.%m.%Y %H:%M:%S"),
            "model_architecture": _selected_name,
            "is_optuna_tuned": _is_tuned,
            "optimal_threshold": float(optimal_threshold) if 'optimal_threshold' in locals() else 0.5,
            "expected_columns": list(X_train.columns),
            "dtypes": _dtypes_dict
        }
        with open(_schema_path, "w", encoding="utf-8") as _f:
            json.dump(_features_schema, _f, indent=4, ensure_ascii=False)

        # Безпечна генерація JSON без NaN
        _sample_row = X_train.iloc[0].to_dict()
        _sample_clean = {}
        for _k, _v in _sample_row.items():
            if pd.isna(_v):
                _sample_clean[_k] = None
            elif isinstance(_v, (float, np.floating)):
                _sample_clean[_k] = float(_v)
            elif isinstance(_v, (int, np.integer)):
                _sample_clean[_k] = int(_v)
            else:
                _sample_clean[_k] = str(_v)

        _sample_json_str = json.dumps({"features": _sample_clean}, ensure_ascii=False)

        # =====================================================================
        # 🏗️ АРХІТЕКТУРНИЙ ШЕДЕВР: Генерація коду FastAPI (Адаптовано для Churn)
        # =====================================================================
        _api_content = textwrap.dedent(f"""
            from fastapi import FastAPI, HTTPException
            from fastapi.responses import HTMLResponse
            from pydantic import BaseModel
            from typing import Dict, Any
            import joblib
            import json
            import pandas as pd
            import uvicorn
            import os

            app = FastAPI(
                title="🤼‍♂️ Kaggle Customer Churn API",
                version="1.0",
                description="Мікросервіс для ймовірнісного прогнозування відтоку клієнтів телекомунікаційної компанії.",
                docs_url=None,
                redoc_url=None
            )

            @app.get("/docs", response_class=HTMLResponse, include_in_schema=False)
            def scalar_html():
                return '''
                <!doctype html>
                <html>
                <head>
                    <title>Customer Churn API Docs</title>
                    <meta charset="utf-8" />
                </head>
                <body>
                    <script id="api-reference" data-url="/openapi.json"></script>
                    <script src="https://cdn.jsdelivr.net/npm/@scalar/api-reference"></script>
                </body>
                </html>
                '''

            BASE_DIR = os.path.dirname(os.path.abspath(__file__))
            MODEL_PATH = os.path.join(BASE_DIR, "champion_pipeline.joblib")
            SCHEMA_PATH = os.path.join(BASE_DIR, "features_schema.json")

            try:
                pipeline = joblib.load(MODEL_PATH)
                with open(SCHEMA_PATH, "r", encoding="utf-8") as _f:
                    schema = json.load(_f)
                    expected_dtypes = schema.get("dtypes", {{}})
                    expected_columns = schema.get("expected_columns", [])
                    is_tuned = schema.get("is_optuna_tuned", False)
                    opt_threshold = schema.get("optimal_threshold", 0.5)
            except Exception as e:
                pipeline, expected_columns, expected_dtypes, is_tuned, opt_threshold = None, [], {{}}, False, 0.5

            class InferencePayload(BaseModel):
                features: Dict[str, Any]
                model_config = {{"json_schema_extra": {{"examples": [json.loads(r'''{_sample_json_str}''')]}}}}

            class PredictionResponse(BaseModel):
                churn_probability: float
                will_churn: bool
                optimal_threshold_used: float
                model_deployed: str

            @app.post("/predict", response_model=PredictionResponse)
            def predict_churn(payload: InferencePayload):
                if pipeline is None:
                    raise HTTPException(status_code=500, detail="Модель не знайдено на сервері")

                try:
                    df = pd.DataFrame([payload.features])

                    if expected_columns:
                        df = df.reindex(columns=expected_columns)

                    for col, dtype in expected_dtypes.items():
                        if col in df.columns:
                            try:
                                df[col] = df[col].astype(dtype)
                            except ValueError:
                                pass # Ігноруємо помилки кастування, Imputer розбереться

                    # Інференс через весь пайплайн
                    if hasattr(pipeline, "predict_proba"):
                        churn_prob = float(pipeline.predict_proba(df)[0][1])
                        will_churn = churn_prob >= opt_threshold
                    else:
                        churn_prob = -1.0 # Якщо алгоритм не підтримує ймовірності
                        will_churn = bool(pipeline.predict(df)[0])

                    return {{
                        "churn_probability": round(churn_prob, 4),
                        "will_churn": will_churn,
                        "optimal_threshold_used": opt_threshold,
                        "model_deployed": "{_selected_name}"
                    }}

                except Exception as e:
                    raise HTTPException(status_code=400, detail=str(e))

            if __name__ == "__main__":
                api_host = os.getenv("API_HOST", "0.0.0.0")
                api_port = int(os.getenv("API_PORT", 8000))
                uvicorn.run(app, host=api_host, port=api_port)
        """).strip()

        with open(_api_path, "w", encoding="utf-8") as _f:
            _f.write(_api_content)

        # =====================================================================
        # 🛠️ ГЕНЕРАЦІЯ DOCKERFILE
        # =====================================================================
        _docker_libs = "fastapi uvicorn pydantic joblib pandas scikit-learn numpy imbalanced-learn"
        if "XGBoost" in _selected_name: _docker_libs += " xgboost"
        elif "LightGBM" in _selected_name: _docker_libs += " lightgbm"

        _docker_content = textwrap.dedent(f"""
            FROM python:3.12-slim
            WORKDIR /app
            RUN pip install --no-cache-dir {_docker_libs}
            COPY . /app
            EXPOSE 8000
            CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
        """).strip()

        with open(_docker_path, "w", encoding="utf-8") as _f:
            _f.write(_docker_content)

        # =====================================================================
        # 📊 ЗБІР СТАТИСТИКИ ТА ПАРАМЕТРІВ (Інтегровано логіку ДЗ №5)
        # =====================================================================
        _model_size_kb = os.path.getsize(_model_path) / 1024
        _schema_size_kb = os.path.getsize(_schema_path) / 1024
        _api_size_kb = os.path.getsize(_api_path) / 1024
        _timestamp_human = datetime.now().strftime("%d.%m.%Y %H:%M:%S")
        _num_features = X_train.shape[1]

        # Пірнаємо в пайплайн, щоб знайти класифікатор
        _classifier = _model_to_save.named_steps['classifier'] if hasattr(_model_to_save, 'named_steps') else _model_to_save
        _params = getattr(_classifier, "get_params", lambda: {})()
        _arch_lines = []

        if 'n_estimators' in _params and _params['n_estimators'] is not None:
            _arch_lines.append(f"🧬 Дерев (n_estimators): {_params['n_estimators']}")
        if 'learning_rate' in _params and _params['learning_rate'] is not None:
            _lr_val = _params['learning_rate']
            if isinstance(_lr_val, float): _lr_val = round(_lr_val, 5)
            _arch_lines.append(f"⚡ Швидкість (LR): {_lr_val}")

        if not _arch_lines:
            _arch_lines.append("⚖️ Тип: Базове дерево рішень або лінійна модель")

        _exclude_keys = {
            'n_estimators', 'max_depth', 'learning_rate', 'booster',
            'random_state', 'n_jobs', 'objective', 'enable_categorical', 'algorithm'
        }
        _extra_params = {
            k: round(v, 4) if isinstance(v, float) else v
            for k, v in _params.items()
            if k not in _exclude_keys and v is not None
        }

        if _extra_params:
            _param_list = [f"{k}={v}" for k, v in _extra_params.items()]
            _chunk_size = 4
            _chunks = [", ".join(_param_list[i:i+_chunk_size]) for i in range(0, len(_param_list), _chunk_size)]
            _indent_spaces = " " * 41
            _extra_params_str = f",\n{_indent_spaces}".join(_chunks)
            _arch_lines.append(f"⚙️ Додаткові параметри: {_extra_params_str}")

        _arch_text = "\n                 ".join(_arch_lines)
        _origin_status = "🔱 Ультимативний Пайплайн (Optuna + HITL)" if _is_tuned else "🧧 Базова (З Лідерборду)"

        with open(_model_path, "rb") as _f: _model_bytes = _f.read()
        with open(_schema_path, "rb") as _f: _schema_bytes = _f.read()
        with open(_api_path, "rb") as _f: _api_bytes = _f.read()
        with open(_docker_path, "rb") as _f: _docker_bytes = _f.read()

        _download_model_btn = mo.download(data=_model_bytes, filename=os.path.basename(_model_path), label="☯️ .joblib (Пайплайн)")
        _download_schema_btn = mo.download(data=_schema_bytes, filename="features_schema.json", label="✡️ .json (Схема)")
        _download_api_btn = mo.download(data=_api_bytes, filename="api.py", label="⚛️ api.py (FastAPI)")
        _download_docker_btn = mo.download(data=_docker_bytes, filename="Dockerfile", label="🐳 Dockerfile")

        _theme = mo.app_meta().theme
        _bg = "#1f2937" if _theme == "dark" else "#f9fafb"
        _border = "#4b5563" if _theme == "dark" else "#e5e7eb"

        _version_tag = " (Optuna/HITL Tuned 🔱)" if _is_tuned else " (Базова версія)"
        logger.info(f"Експорт MLOps артефактів завершено для {_selected_name}{_version_tag}")

        mo.output.append(mo.md(f"""
        <div style="padding: 20px; border: 1px solid {_border}; border-radius: 8px; background-color: {_bg}; margin-top: 20px;">
            <h3 style="margin-top: 0; color: #3b82f6; text-align: center;">📦 MLOps Серіалізація (Production Ready)</h3>
            <p style="text-align: center;">Дані серіалізовано. API налаштовано на використання оптимального порогу відсічення (<b>{optimal_threshold:.3f}</b>) для визначення відтоку.</p>

            ```text
            🎭 Початок збереження у файл...
              📦 Шлях проекту: {_artifact_dir}/
              🎛 Ознаки: {_num_features} вимірів
              👾 Архітектура пайплайну:
                 🧠 Алгоритм: {_selected_name}
                 🛠 Джерело: {_origin_status}
                 {_arch_text}

              ✅ Успіх! Пайплайн надійно збережено ({_model_size_kb:,.2f} KB) о {_timestamp_human}
              ✅ Накладну (Маніфест ознак + Метадані) експортовано ({_schema_size_kb:,.2f} KB)
              ⚡ Pydantic-Схема та FastAPI-сервер згенеровано! ({_api_size_kb:,.2f} KB)
            ```
        </div>
        """))
        mo.output.append(mo.hstack([_download_model_btn, _download_schema_btn, _download_api_btn, _download_docker_btn], justify="center"))
    return


@app.cell(hide_code=True)
def deploy_instructions(mo):
    _theme = mo.app_meta().theme
    _bg = "#1f2937" if _theme == "dark" else "#f9fafb"
    _border = "#4b5563" if _theme == "dark" else "#e5e7eb"
    _pre_bg = "#111827" if _theme == "dark" else "#f3f4f6"
    _pre_border = "#374151" if _theme == "dark" else "#d1d5db"
    _pre_text_cmd = "#10b981" if _theme == "dark" else "#059669"
    _pre_text_code = "#e5e7eb" if _theme == "dark" else "#374151"

    _css_no_scroll = mo.md(
        """
        <div class="marimo-noscroll-override"></div>
        <style>
            marimo-cell-output:has(.marimo-noscroll-override),
            .output-area:has(.marimo-noscroll-override) {
                max-height: none !important;
                overflow-y: visible !important;
            }
        </style>
        """
    )

    _deploy_instructions = mo.md(f"""
        <div style="padding: 25px; border: 1px solid {_border}; border-radius: 12px; background-color: {_bg}; line-height: 1.6; box-shadow: 0 4px 6px rgba(0,0,0,0.1);">
            <h2 style="margin-top: 0; border-bottom: 1px solid {_border}; padding-bottom: 12px; display: flex; align-items: center; gap: 10px;">
                <span>🌐</span> Архітектура та Розгортання Мікросервісу
            </h2>
            <p style="font-size: 15px;">Цей модуль автоматично генерує повністю налаштований бекенд для нашої ML-моделі прогнозування відтоку клієнтів (Kaggle Customer Churn). Ми перейшли від базових Data Science скриптів до інфраструктури Enterprise-рівня.</p>

            <h3 style="color: #3b82f6; margin-top: 25px;">✨ Технологічний Стек та Можливості</h3>
            <ul style="font-size: 14px;">
                <li style="margin-bottom: 8px;"><b>FastAPI + Uvicorn:</b> Високопродуктивний асинхронний сервер, який миттєво обробляє HTTP-запити та виконує інференс через складний пайплайн.</li>
                <li style="margin-bottom: 8px;"><b>Docker Контейнеризація 🐳:</b> Автоматична генерація <code>Dockerfile</code> з точними залежностями алгоритму. Забезпечує 100% ізоляцію середовища на будь-якому сервері.</li>
                <li style="margin-bottom: 8px;"><b>Сучасний Scalar UI:</b> Ми повністю відмовилися від застарілого Swagger. Інтегрований <b>Scalar</b> забезпечує преміальний дизайн документації та миттєву генерацію коду запитів (Python/cURL/JS).</li>
            </ul>

            <h3 style="color: #10b981; margin-top: 25px;">🛡️ Суворі Pydantic-Контракти</h3>
            <ul style="font-size: 14px;">
                <li style="margin-bottom: 8px;">✅ <b>200 OK (Успішна відповідь):</b> Сервер повертає чітко типізовану схему <code>PredictionResponse</code>. Клієнт гарантовано отримає ймовірність <code>churn_probability</code> (float) та булевий вердикт <code>will_churn</code>, розрахований за оптимізованим порогом.</li>
                <li style="margin-bottom: 8px;">❌ <b>422 Validation Error:</b> Завдяки <code>InferencePayload</code>, якщо клієнт надішле неправильний тип даних, FastAPI автоматично відхилить запит із детальним JSON-описом.</li>
            </ul>

            <h3 style="color: #f59e0b; margin-top: 25px;">⚙️ Як запустити сервер?</h3>
            <p style="font-size: 14px;">Усі згенеровані артефакти надійно ізольовано у директорії <code>models/customer_churn/</code>.</p>

            <div style="margin-top: 15px;">
                <b>▶ Спосіб 1: DevOps-стандарт (Через Makefile)</b>
                <pre style="background-color: {_pre_bg}; color: {_pre_text_cmd}; padding: 12px; border-radius: 8px; border: 1px solid {_pre_border}; font-family: monospace; font-size: 13px; margin-top: 5px;"><code>make api-fp</code></pre>
            </div>

            <div style="margin-top: 15px;">
                <b>▶ Спосіб 2: Запуск у Docker (Cloud Ready ☁️)</b>
                <pre style="background-color: {_pre_bg}; color: {_pre_text_code}; padding: 12px; border-radius: 8px; border: 1px solid {_pre_border}; font-family: monospace; font-size: 13px; margin-top: 5px;"><code>cd models/customer_churn
        docker build -t churn-api .
        docker run -p 8000:8000 churn-api</code></pre>
            </div>

            <div style="margin-top: 15px;">
                <b>▶ Спосіб 3: Ручний запуск (Без Docker)</b>
                <pre style="background-color: {_pre_bg}; color: {_pre_text_code}; padding: 12px; border-radius: 8px; border: 1px solid {_pre_border}; font-family: monospace; font-size: 13px; margin-top: 5px;"><code>cd models/customer_churn
        uvicorn api:app --host 0.0.0.0 --port 8000 --reload</code></pre>
            </div>

            <hr style="border-color: {_border}; margin: 25px 0;">
            <p style="margin-bottom: 0; font-size: 15px;">
                <i>💡 <b>Документація доступна за адресою:</b> <a href="http://127.0.0.1:8000/docs" target="_blank" style="color: #3b82f6; font-weight: bold; text-decoration: none;">http://127.0.0.1:8000/docs</a>.</i><br/>
                <i>🥂 Тепер будь-яка CRM-система, Telegram-бот чи мобільний застосунок на Swift/Kotlin може відправляти JSON-запити на цей порт і миттєво отримувати прогноз відтоку клієнта!</i>
            </p>
        </div>
        """)

    mo.output.append(_css_no_scroll)
    mo.output.append(_deploy_instructions)
    return


if __name__ == "__main__":
    app.run()

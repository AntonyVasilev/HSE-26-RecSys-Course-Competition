import pandas as pd


def get_candidates(user_id, mapping_dict, model, user_item_matrix, n=10):
    """Функция для пролучения списка item_id - кандидатов для указанного пользователя"""
    user_idx = mapping_dict[user_id]
    return model.recommend(userid=user_idx, user_items=user_item_matrix[user_idx], N=n)[0]


def convert_to_item_id(rec_list, mapping_dict):
    """Функция конвертации индекса в item_id"""
    return [mapping_dict[el] for el in rec_list]


# Расчет оконных функций
def calc_rolling_window(
    data: pd.DataFrame,
    window: int,
    col: str,
    lvl: str | list,
    shift: int,
    func: str,
    min_periods: int
) -> pd.DataFrame:
    if isinstance(lvl, str):
        lvl = [lvl]

    df = data.copy()

    new_col_name = f"rolling_{col}_w_{window}_{func}"
    
    def process_group(group):
        # 1. Запоминаем исходные индексы
        orig_index = group.index
        # 2. Устанавливаем время как индекс для корректной работы asfreq
        group_ts = group.set_index("timestamp")
        
        # 3. Считаем окно по календарной сетке
        res = (
            group_ts[col]
            .asfreq("1D")
            .rolling(window=window, closed="left", min_periods=min_periods)
            .agg(func)
            .shift(shift)
        )
        
        # 4. Сопоставляем результат с исходными временными метками группы
        # reindex вернет значения только для тех timestamp, что были в группе
        # Затем устанавливаем исходный индекс строк (orig_index)
        return pd.Series(res.reindex(group_ts.index).values, index=orig_index)

    # Применяем функцию и записываем результат в новый столбец по индексам
    df[new_col_name] = df.groupby(lvl, group_keys=False).apply(process_group)
    
    return df
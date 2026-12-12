"""
Прямая задача внутренней баллистики РДТТ.

Текущая версия содержит только первый расчётный этап:
обоснование формы топливного заряда по приведённой толщине свода.

Структура файла повторяет последовательность шаблона
``direct_problem_empty.ipynb``:

1. импорт библиотек;
2. загрузка характеристик топлива;
3. загрузка конфигурации заряда;
4. расчёт подготовительных параметров;
5. вывод результатов.

Остальные этапы расчёта будут добавляться ниже после завершения
геометрического обоснования.
"""

from pathlib import Path
import argparse
import math
import sys

import numpy as np
import pandas as pd

# В Windows кодировка консоли может отличаться от UTF-8. Переключение
# вывода позволяет отображать русские комментарии и результаты расчёта
# без артефактов при запуске из терминала VS Code.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# Эти библиотеки предусмотрены шаблоном ноутбука и понадобятся
# на следующих этапах: расчёте сопла и интегрировании системы ОДУ.
try:
    from scipy import integrate, interpolate, optimize
except ImportError:  # scipy пока не требуется для текущего этапа
    integrate = None
    interpolate = None
    optimize = None

from ODE_solvers import *


class Propellant:
    """
    Объект с параметрами топлива.

    CSV-файл топлива имеет структуру из тестовой задачи:
    первая строка содержит название топлива, а последующие строки —
    пары «параметр, значение».
    """

    def __init__(self, data):
        for key in data.index:
            setattr(self, key, data[key])

    def u(self, p, T_0):
        """
        Скорость горения топлива, м/с.

        Формула соответствует закону горения из исходных данных:

            u = u_1 (p / p_ref)^nu
                exp[dlnu_dT (T_0 - T_ref)].
        """

        return (
            self.u_1
            * (p / self.p_ref) ** self.nu
            * np.exp(self.dlnu_dT * (T_0 - self.T_ref))
        )


def load_propellant(filename):
    """
    Загрузка характеристик топлива из CSV-файла.

    Такой способ загрузки совпадает с шаблоном:

        pd.read_csv(filename).set_index("propellant").T
    """

    data = pd.read_csv(filename).set_index("propellant").T
    propellant = Propellant(data.iloc[0])

    # Эффективная газовая постоянная смеси продуктов сгорания.
    # В TERRA R_g относится к газовой фазе, поэтому учитывается
    # доля газовой фазы (1 - z).
    propellant.R = propellant.R_g * (1.0 - propellant.z)

    return propellant


def load_config(filename):
    """
    Загрузка конфигурации заряда из CSV-файла.

    Формат полностью совпадает с config star grain.csv:

        key,value
        parameter,value
    """

    data = pd.read_csv(filename)

    if "key" not in data.columns or "value" not in data.columns:
        raise ValueError(
            f"Файл конфигурации {filename} должен содержать "
            "столбцы 'key' и 'value'."
        )

    return data.set_index("key")["value"].to_dict()


def get_float(data, key, default=None):
    """
    Получить числовой параметр из конфигурации.

    Пустые ячейки CSV преобразуются pandas в NaN. Если параметр
    отсутствует или пуст, используется default либо возбуждается ошибка.
    """

    value = data.get(key, default)

    if value is None or pd.isna(value):
        if default is not None:
            return float(default)
        raise ValueError(
            f"Параметр '{key}' отсутствует или не заполнен "
            "в конфигурационном файле."
        )

    return float(value)


def solve_beta(n, tolerance=1e-12, max_iterations=100):
    """
    Определение полу угла выступа звездообразного канала.

    Методичка рекомендует находить beta из уравнения:

        pi / 2 + pi / n - beta - cot(beta) = 0.

    Здесь beta вычисляется методом бисекции. Результат возвращается
    в радианах; для вывода он переводится в градусы.
    """

    def equation(beta):
        return math.pi / 2 + math.pi / n - beta - 1.0 / math.tan(beta)

    left = 1.0e-6
    right = math.pi / 2 - 1.0e-6
    f_left = equation(left)
    f_right = equation(right)

    if f_left * f_right > 0:
        raise ValueError(f"Не удалось найти beta для n={n}.")

    for _ in range(max_iterations):
        middle = (left + right) / 2.0
        f_middle = equation(middle)

        if abs(f_middle) < tolerance:
            return middle

        if f_left * f_middle <= 0:
            right = middle
            f_right = f_middle
        else:
            left = middle
            f_left = f_middle

    return (left + right) / 2.0


def justify_grain_form(propellant, config):
    """
    Расчёт приведённой толщины свода и выбор формы заряда.

    Согласно методичке:

        e_0 = u(p_nom) * t_nom,
        e_bar = 2 * e_0 / D_ks.

    Для текущего варианта p_nom и t_nom пока не вынесены
    в CSV-конфигурацию, поэтому используются значения варианта 33
    из Initial_Parameters.md как временные значения по умолчанию.
    После расширения общей схемы CSV они будут загружаться из файла.
    """

    # Номинальные параметры варианта 33.
    # Значения можно переопределить, добавив p_nom и t_nom в CSV.
    p_nom = get_float(config, "p_nom", default=10.0e6)
    t_nom = get_float(config, "t_nom", default=10.0)

    D_ks = get_float(config, "D_ks")
    u_1 = float(propellant.u_1)
    p_ref = float(propellant.p_ref)
    nu = float(propellant.nu)

    # В методике геометрическая оценка выполняется без температурной
    # поправки к скорости горения.
    u_nom = u_1 * (p_nom / p_ref) ** nu
    e_0 = u_nom * t_nom
    e_bar = 2.0 * e_0 / D_ks

    # Рекомендуемые диапазоны из методички.
    star_min = 0.30
    star_max = 0.45
    slot_min = 0.45
    slot_max = 0.75

    if star_min <= e_bar <= star_max:
        strict_form = "star"
        practical_form = "star"
    elif slot_min < e_bar <= slot_max:
        strict_form = "slot"
        practical_form = "slot"
    elif e_bar < star_min:
        strict_form = None
        # Значение ниже 0.30 находится ближе к звездообразному
        # диапазону, поэтому звезда является ближайшим практическим
        # вариантом, но требует отдельного обоснования.
        practical_form = "star"
    else:
        strict_form = None
        practical_form = None

    # Минимальная толщина свода для попадания в нижнюю границу
    # звездообразного диапазона.
    e_0_star_min = star_min * D_ks / 2.0
    t_nom_star_min = e_0_star_min / u_nom

    # Внутренний диаметр, при котором текущая толщина свода дала бы
    # ровно нижнюю границу звездообразного диапазона.
    D_ks_star_min = 2.0 * e_0 / star_min

    # Рекомендуемые варианты числа выступов звезды.
    beta_candidates = []
    for n in (6, 7, 8, 9):
        beta = solve_beta(n)
        beta_candidates.append(
            {
                "n": n,
                "beta_rad": beta,
                "beta_deg": math.degrees(beta),
            }
        )

    configured_e_0 = config.get("e_0")
    if configured_e_0 is not None and not pd.isna(configured_e_0):
        configured_e_0 = float(configured_e_0)
        e_0_difference = configured_e_0 - e_0
    else:
        e_0_difference = None

    return {
        "p_nom": p_nom,
        "t_nom": t_nom,
        "D_ks": D_ks,
        "u_nom": u_nom,
        "e_0": e_0,
        "e_bar": e_bar,
        "strict_form": strict_form,
        "practical_form": practical_form,
        "e_0_star_min": e_0_star_min,
        "t_nom_star_min": t_nom_star_min,
        "D_ks_star_min": D_ks_star_min,
        "beta_candidates": beta_candidates,
        "configured_e_0_difference": e_0_difference,
    }


def print_geometry_justification(result):
    """
    Вывод результатов геометрического обоснования в консоль.

    Отдельный вывод позволяет запускать этот этап без выполнения
    последующих расчётов.
    """

    print("\n" + "=" * 70)
    print("ОБОСНОВАНИЕ ФОРМЫ ТОПЛИВНОГО ЗАРЯДА")
    print("=" * 70)

    print(f"Номинальное давление:              "
          f"{result['p_nom'] / 1.0e6:.3f} МПа")
    print(f"Номинальная продолжительность:     "
          f"{result['t_nom']:.3f} с")
    print(f"Диаметр камеры D_ks:               "
          f"{result['D_ks'] * 1000.0:.2f} мм")
    print(f"Скорость горения при p_nom:        "
          f"{result['u_nom'] * 1000.0:.3f} мм/с")
    print(f"Расчётная толщина свода e_0:       "
          f"{result['e_0'] * 1000.0:.2f} мм")
    print(f"Приведённая толщина свода e_bar:  "
          f"{result['e_bar']:.4f}")

    configured_difference = result["configured_e_0_difference"]
    if configured_difference is not None:
        print(f"Проверка значения e_0 в конфигурации: "
              f"{configured_difference * 1000.0:+.4f} мм "
              f"относительно расчётного")

    print("\nРекомендуемые диапазоны:")
    print("  звездообразный канал:  ē_0 = 0.30 ... 0.45")
    print("  щелевой канал:         ē_0 = 0.45 ... 0.75")

    if result["strict_form"] is not None:
        print(f"\nФорма по критерию методички: "
              f"{result['strict_form']}")
    else:
        print("\nВНИМАНИЕ: значение находится вне рекомендуемых диапазонов.")
        print(f"Ближайший практический вариант: "
              f"{result['practical_form']}")
        print(f"Для нижней границы звездообразного диапазона необходимо:")
        print(f"  e_0 >= {result['e_0_star_min'] * 1000.0:.2f} мм")
        print(f"  или D_ks <= {result['D_ks_star_min'] * 1000.0:.2f} мм")
        print(f"  или t_nom >= {result['t_nom_star_min']:.3f} с")

    print("\nКандидаты звездообразного канала:")
    print("  n    beta")
    for candidate in result["beta_candidates"]:
        print(f"  {candidate['n']:1d}    "
              f"{candidate['beta_deg']:.2f}°")

    print("=" * 70)


def main(mode="all", propellant_filename=None, config_filename=None):
    """
    Главная функция расчёта.

    mode="geometry" — выполнить только обоснование формы заряда.
    mode="all"      — выполнить обоснование и продолжить расчёт.

    Пока реализован только геометрический блок. При добавлении
    следующих этапов они будут вызываться после print_geometry_justification.
    """

    base_dir = Path(__file__).resolve().parent

    if propellant_filename is None:
        propellant_filename = base_dir / "propellant variant33.csv"
    else:
        propellant_filename = Path(propellant_filename)

    if config_filename is None:
        config_filename = base_dir / "config star grain variant33.csv"
    else:
        config_filename = Path(config_filename)

    propellant = load_propellant(propellant_filename)
    config = load_config(config_filename)

    geometry_result = justify_grain_form(propellant, config)
    print_geometry_justification(geometry_result)

    if mode == "geometry":
        return geometry_result

    # Здесь будут последовательно добавлены:
    # 1. выбор и расчёт геометрии зерна;
    # 2. расчёт площади критического и выходного сечений сопла;
    # 3. расчёт воспламенителя;
    # 4. формирование системы ОДУ;
    # 5. интегрирование для трёх температур T_0;
    # 6. обработка результатов и построение графиков.
    print("\nОстальные этапы пока не реализованы.")

    return geometry_result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Расчёт прямой задачи внутренней баллистики РДТТ."
    )
    parser.add_argument(
        "--geometry",
        action="store_true",
        help="запустить только обоснование формы заряда",
    )
    parser.add_argument(
        "--propellant",
        default=None,
        help="путь к CSV-файлу характеристик топлива",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="путь к CSV-файлу конфигурации заряда",
    )

    args = parser.parse_args()

    main(
        mode="geometry" if args.geometry else "all",
        propellant_filename=args.propellant,
        config_filename=args.config,
    )

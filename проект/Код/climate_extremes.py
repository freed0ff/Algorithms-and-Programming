import csv
import random
import time
from dataclasses import dataclass
from datetime import date, timedelta


@dataclass
class Observation:
    obs_date: date
    day_index: int  # число дней от первой записи в наборе
    value: float


@dataclass
class ClimateEvent:
    event_id: int
    start_date: date
    end_date: date
    duration_days: int
    extreme_days: int
    peak_value: float
    max_excess: float


def quickselect(arr: list[float], k: int) -> float:
    """Находит k-й по величине элемент (0-based) без полной сортировки."""
    if not arr:
        raise ValueError("Пустой массив для quickselect")
    if k < 0 or k >= len(arr):
        raise IndexError("Индекс k вне диапазона")

    work = list(arr)  # не портим исходный список окна
    while True:
        if len(work) == 1:
            return work[0]

        pivot = random.choice(work)
        lows = [x for x in work if x < pivot]
        pivots = [x for x in work if x == pivot]
        highs = [x for x in work if x > pivot]

        if k < len(lows):
            work = lows
        elif k < len(lows) + len(pivots):
            return pivot
        else:
            k -= len(lows) + len(pivots)
            work = highs


class DSU:
    """Система непересекающихся множеств (сжатие путей + объединение по размеру)."""

    def __init__(self, n: int):
        self.parent = list(range(n))
        self.size = [1] * n

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.size[ra] < self.size[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        self.size[ra] += self.size[rb]


def load_csv(filepath: str) -> list[Observation]:
    """Загружает временной ряд из CSV со столбцами date (YYYY-MM-DD) и value."""
    raw: list[tuple[date, float]] = []
    with open(filepath, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                d = date.fromisoformat(row["date"].strip())
                v = float(row["value"].strip().replace(",", "."))
                raw.append((d, v))
            except (KeyError, ValueError):
                continue

    if not raw:
        raise ValueError("Не удалось загрузить ни одной корректной записи из CSV.")

    raw.sort(key=lambda item: item[0])
    start = raw[0][0]
    return [
        Observation(obs_date=d, day_index=(d - start).days, value=v)
        for d, v in raw
    ]


def generate_sample_data(filepath: str, days: int = 120) -> list[Observation]:
    """Создаёт тестовый CSV с искусственными волнами жары для проверки и демонстрации."""
    random.seed(42)
    start = date(2025, 5, 1)
    rows: list[tuple[date, float]] = []

    for i in range(days):
        d = start + timedelta(days=i)
        base = 20.0 + random.uniform(-2.0, 2.0)

        # Волна жары 1 (дни 25..31)
        if 25 <= i <= 31:
            base += 11.0 + random.uniform(0.0, 3.0)
        # Одиночный выброс (день 60)
        elif i == 60:
            base += 14.0
        # Волна жары 2 с 1-дневной передышкой (дни 90..92 и 94..96)
        elif i in (90, 91, 92, 94, 95, 96):
            base += 12.0 + random.uniform(0.0, 2.5)

        rows.append((d, round(base, 2)))

    with open(filepath, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["date", "value"])
        for d, v in rows:
            writer.writerow([d.isoformat(), v])

    return [
        Observation(obs_date=d, day_index=(d - start).days, value=v)
        for d, v in rows
    ]


def detect_extreme_events(
    observations: list[Observation],
    window_days: int = 30,
    quantile: float = 0.90,
    max_gap: int = 2,
    min_extreme_days: int = 2,
) -> tuple[list[ClimateEvent], list[dict], float]:
    """
    Выявляет экстремальные дни (скользящее окно + Quickselect)
    и объединяет их в события (DSU).
    """
    t0 = time.perf_counter()
    extremes: list[dict] = []
    left = 0

    for right, current in enumerate(observations):
        # Сдвигаем левую границу окна
        while current.day_index - observations[left].day_index >= window_days:
            left += 1

        win_values = [observations[i].value for i in range(left, right + 1)]
        k = int(quantile * (len(win_values) - 1))
        threshold = quickselect(win_values, k)

        # Строгое превышение (либо >= если нужно включать границу)
        if len(win_values) >= 3 and current.value > threshold:
            extremes.append({
                "obs": current,
                "threshold": threshold,
                "excess": round(current.value - threshold, 2),
            })

    # Кластеризация экстремальных дней через DSU
    dsu = DSU(len(extremes))
    for i in range(1, len(extremes)):
        prev_day = extremes[i - 1]["obs"].day_index
        curr_day = extremes[i]["obs"].day_index
        if curr_day - prev_day <= max_gap:
            dsu.union(i - 1, i)

    groups: dict[int, list[dict]] = {}
    for i, item in enumerate(extremes):
        root = dsu.find(i)
        groups.setdefault(root, []).append(item)

    events: list[ClimateEvent] = []
    event_id = 1
    for items in groups.values():
        if len(items) < min_extreme_days:
            continue

        start_d = min(x["obs"].obs_date for x in items)
        end_d = max(x["obs"].obs_date for x in items)
        duration = (end_d - start_d).days + 1
        peak_val = max(x["obs"].value for x in items)
        max_exc = max(x["excess"] for x in items)

        events.append(
            ClimateEvent(
                event_id=event_id,
                start_date=start_d,
                end_date=end_d,
                duration_days=duration,
                extreme_days=len(items),
                peak_value=peak_val,
                max_excess=max_exc,
            )
        )
        event_id += 1

    events.sort(key=lambda e: e.start_date)
    elapsed_ms = (time.perf_counter() - t0) * 1000
    return events, extremes, elapsed_ms


def save_events_csv(events: list[ClimateEvent], filepath: str) -> None:
    """Сохраняет таблицу выявленных событий в CSV."""
    with open(filepath, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "event_id",
            "start_date",
            "end_date",
            "duration_days",
            "extreme_days",
            "peak_value",
            "max_excess",
        ])
        for ev in events:
            writer.writerow([
                ev.event_id,
                ev.start_date.isoformat(),
                ev.end_date.isoformat(),
                ev.duration_days,
                ev.extreme_days,
                ev.peak_value,
                ev.max_excess,
            ])


def print_events(events: list[ClimateEvent]) -> None:
    if not events:
        print("\nЭкстремальных событий с заданными параметрами не найдено.")
        return

    print("\nВыявленные экстремальные климатические события:")
    print("-" * 82)
    print(
        f"{'№':<3} | {'Начало':<10} | {'Конец':<10} | {'Длит., дн.':<10} |"
        f" {'Экстр. дн.':<10} | {'Пик':<7} | {'Макс. прев.':<11}"
    )
    print("-" * 82)
    for ev in events:
        print(
            f"{ev.event_id:<3} | {ev.start_date.isoformat():<10} | "
            f"{ev.end_date.isoformat():<10} | {ev.duration_days:<10} | "
            f"{ev.extreme_days:<10} | {ev.peak_value:<7.2f} | {ev.max_excess:<11.2f}"
        )
    print("-" * 82)


def main() -> None:
    observations: list[Observation] = []
    last_events: list[ClimateEvent] = []

    while True:
        print("\n=== ВЫЯВЛЕНИЕ ЭКСТРЕМАЛЬНЫХ КЛИМАТИЧЕСКИХ ЯВЛЕНИЙ ===")
        print("1. Загрузить данные из CSV (столбцы: date, value)")
        print("2. Сгенерировать тестовый набор данных (sample_climate.csv)")
        print("3. Запустить анализ (скользящее окно + Quickselect + DSU)")
        print("4. Сохранить найденные события в CSV")
        print("0. Выход")

        choice = input("Выберите пункт меню: ").strip()

        if choice == "1":
            path = input("Путь к CSV-файлу: ").strip()
            try:
                observations = load_csv(path)
                print(f"Загружено записей: {len(observations)}")
            except Exception as e:
                print(f"Ошибка загрузки: {e}")

        elif choice == "2":
            path = "sample_climate.csv"
            days_str = input("Количество дней (по умолчанию 120): ").strip()
            days = int(days_str) if days_str.isdigit() and int(days_str) > 0 else 120
            observations = generate_sample_data(path, days)
            print(f"Создан файл {path}, записей: {len(observations)}")

        elif choice == "3":
            if not observations:
                print("Сначала загрузите данные (пункт 1 или 2).")
                continue
            try:
                w = int(input("Размер окна в днях (напр. 30): ").strip() or "30")
                q = float(input("Квантиль порога 0..1 (напр. 0.90): ").strip() or "0.90")
                g = int(input("Макс. разрыв для DSU в днях (напр. 2): ").strip() or "2")
                m = int(
                    input("Мин. число экстр. дней в событии (напр. 2): ").strip() or "2"
                )
            except ValueError:
                print("Ошибка: введите корректные числовые параметры.")
                continue

            events, extremes, elapsed_ms = detect_extreme_events(
                observations, window_days=w, quantile=q, max_gap=g, min_extreme_days=m
            )
            last_events = events
            print(f"\nНайдено экстремальных дней: {len(extremes)}")
            print(f"Время выполнения алгоритмов: {elapsed_ms:.3f} мс")
            print_events(events)

        elif choice == "4":
            if not last_events:
                print("Сначала выполните анализ (пункт 3).")
                continue
            out_path = (
                input("Имя файла для сохранения (events_report.csv): ").strip()
                or "events_report.csv"
            )
            save_events_csv(last_events, out_path)
            print(f"Отчёт сохранён в {out_path}")

        elif choice == "0":
            print("Выход из программы.")
            break
        else:
            print("Неверный пункт меню.")


if __name__ == "__main__":
    main()

import sys
import pandas as pd
import matplotlib.pyplot as plt

plt.style.use("seaborn-v0_8-whitegrid")
COLORS = {2: "#2a6fdb", 4: "#2f9e44", 8: "#e8590c", 12: "#9c36b5"}


def load(path):
    """Читает CSV, считает ускорение = время serial / время parallel."""
    df = pd.read_csv(path, sep=";")
    seq = df[df.method == "serial"].set_index("size")["avg_s"]
    par = df[df.method == "parallel"].copy()
    par["speedup"] = par.apply(lambda r: seq[r["size"]] / r.avg_s, axis=1)
    return seq, par


def draw(ax_s, ax_t, path, title):
    seq, par = load(path)
    sizes = sorted(seq.index)

    # Верхний график: ускорение в зависимости от порядка системы
    for thr, color in COLORS.items():
        g = par[par.threads == thr].sort_values("size")
        ax_s.plot(g["size"], g.speedup, "o-", lw=2, ms=6, color=color, label=f"{thr} потоков")
    ax_s.axhline(1.0, ls="--", color="gray", label="Ускорения нет (S = 1)")
    ax_s.set_xscale("log")
    ax_s.set_xticks(sizes)
    ax_s.set_xticklabels([str(s) for s in sizes], rotation=45)
    ax_s.minorticks_off()
    ax_s.set_title(f"{title}: ускорение")
    ax_s.set_ylabel("Ускорение, раз")
    ax_s.set_xlabel("Порядок системы")
    ax_s.legend(fontsize=8, loc="upper left")

    # Нижний график: время последовательной и параллельной версии (12 потоков)
    top = max(COLORS)
    g = par[par.threads == top].sort_values("size")
    ax_t.plot(seq.index, seq.values, "o-", lw=2, ms=6, color="black", label="Последовательный")
    ax_t.plot(g["size"], g.avg_s, "o-", lw=2, ms=6, color=COLORS[top], label=f"Параллельный ({top} потоков)")
    ax_t.set_xscale("log")
    ax_t.set_yscale("log")
    ax_t.set_xticks(sizes)
    ax_t.set_xticklabels([str(s) for s in sizes], rotation=45)
    ax_t.minorticks_off()
    ax_t.set_title(f"{title}: время выполнения")
    ax_t.set_ylabel("Время, с")
    ax_t.set_xlabel("Порядок системы")
    ax_t.legend(fontsize=8, loc="upper left")


if len(sys.argv) != 3:
    sys.exit("Использование: python work04_grafik.py results_debug4.csv results_release4.csv")

fig, axes = plt.subplots(2, 2, figsize=(12, 9))
draw(axes[0, 0], axes[1, 0], sys.argv[1], "Debug")
draw(axes[0, 1], axes[1, 1], sys.argv[2], "Release")
fig.suptitle("Метод Гаусса, OpenMP: зависимость от порядка системы", fontsize=15)
fig.tight_layout()
fig.savefig("speedup4.png", dpi=200)
plt.show()
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def figure_style():
# Apply the report's figure style and return pyplot.
    plt.rcParams.update({
        "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,      # 9 pt titles and labels
        "legend.fontsize": 8,                                           # 8 pt legends
        "xtick.labelsize": 7, "ytick.labelsize": 7,                     # 7 pt ticks (smallest allowed)
        "axes.spines.top": False, "axes.spines.right": False,           # open frame
        "xtick.direction": "out", "ytick.direction": "out",
        "legend.frameon": False,
        "axes.titlelocation": "left", "axes.titleweight": "regular",
        "savefig.dpi": 400, "savefig.bbox": "tight",                    # print quality, no wasted margin
    })
    return plt

def panel_letter(ax, letter, dx=-0.18, dy=1.02):
# Bold panel letter (a, b, ...) just outside the top-left corner of a panel.
    ax.text(dx , dy , letter , transform=ax.transAxes , fontsize=10 , fontweight="bold" , va="bottom" , ha="left")

    
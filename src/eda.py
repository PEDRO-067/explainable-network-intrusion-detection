import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns


def plot_dataset_attack_distribution(df, target_col="attack_cat", save_path="attack_category_distribution.png"):
    sns.set_style("white")
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    attack_counts = df[target_col].value_counts().reset_index()
    attack_counts.columns = ["Attack Category", "Count"]

    fig, ax = plt.subplots(figsize=(11, 6))

    sns.barplot(
        data=attack_counts,
        x="Attack Category",
        y="Count",
        color=sns.color_palette("mako")[2],
        edgecolor="0.3",
        ax=ax,
    )

    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.0f}"))

    ax.set_xlabel("Traffic Category", fontsize=12, fontweight="bold", labelpad=10)
    ax.set_ylabel("Number of Instances", fontsize=12, fontweight="bold", labelpad=10)

    plt.xticks(rotation=30, ha="right")

    for bar in ax.patches:
        height = bar.get_height()

        ax.annotate(
            f"{height:,.0f}",
            (bar.get_x() + bar.get_width() / 2, height),
            ha="center",
            xytext=(0, 12),
            textcoords="offset points",
            fontsize=9,
        )

    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()
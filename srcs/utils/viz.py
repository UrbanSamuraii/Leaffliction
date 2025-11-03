from pathlib import Path
from typing import Dict, List

import matplotlib
import matplotlib.pyplot as plt


def setup_backend(no_show: bool) -> None:
    """Safe backend selection for headless/GUI modes."""
    """
    Configures a safe matplotlib backend.
    - If no_show: use 'Agg' (headless, CI environments)
    - If GUI: tries MacOSX → TkAgg, disables toolbar
    """
    try:
        if no_show:
            matplotlib.use("Agg", force=True)
            return
        if "agg" in matplotlib.get_backend().lower():
            try:
                matplotlib.use("MacOSX", force=True)
            except Exception:
                try:
                    matplotlib.use("TkAgg", force=True)
                except Exception:
                    pass

        try:
            matplotlib.rcParams["toolbar"] = "none"
        except Exception:
            pass

    except Exception:
        pass


def render_distribution(plant: str, counts: Dict[str, int],
                        save_dir: Path | None, show: bool) -> None:
    labels: List[str] = list(counts.keys())
    sizes: List[int] = [counts[k] for k in labels]
    if not labels:
        return

    fig, (ax_pie, ax_bar) = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle(f"{plant} — class distribution", y=0.98)

    ax_pie.pie(sizes, labels=labels, autopct="%1.1f%%", startangle=90)
    ax_pie.axis("equal")

    ax_bar.bar(labels, sizes)
    ax_bar.set_xlabel("Classes (directory names)")
    ax_bar.set_ylabel("Number of images")
    for tick in ax_bar.get_xticklabels():
        tick.set_rotation(45)
        tick.set_ha("right")

    fig.tight_layout()

    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        out_path = save_dir / f"{plant}_distribution.png"
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
    elif show:
        plt.show()
    else:
        plt.close(fig)

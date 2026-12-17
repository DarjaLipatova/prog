import threading

from queue import Queue

import matplotlib.pyplot as plt


# ==========================================
# GTSRB LIVE TRAINING
# Raivo Nerets
# ==========================================

messages = Queue()


# ==========================================
# 1. TRENINS FONA
# ==========================================

def worker():

    try:

        import train as t

        tr, va = t.split_train_val(
            t.get_gtsrb_data()[0],
            seed=42
        )

        # Katrs astotais trenina attels

        tr = tr.iloc[::8]

        va = va.sample(
            frac=1,
            random_state=42
        )

        print("Live trenina atteli:", len(tr))

        print("Validacijas atteli:", len(va))

        X, y = t.images(va)

        def show(net, history, prob):

            messages.put((
                history.copy(),
                X[:9],
                y[:9],
                prob[:9]
            ))

        t.fit(
            1,
            t.images(tr),
            (X, y),
            5,
            show
        )

        print("Live trenins pabeigts!")

    except Exception as exc:

        messages.put(str(exc))


# ==========================================
# 2. GRAFISKAIS LOGS
# ==========================================

def main():

    fig = plt.figure(
        figsize=(10, 7),
        layout="constrained"
    )

    fig.suptitle(
        "GTSRB • Sagatavo datus..."
    )

    grid = fig.add_gridspec(
        4,
        6,
        height_ratios=[2, 1, 1, 1]
    )

    # Divi grafiki

    axes = [
        fig.add_subplot(grid[0, :3]),
        fig.add_subplot(grid[0, 3:])
    ]

    # Devinas validacijas zimes

    tiles = [
        fig.add_subplot(
            grid[
                1 + i // 3,
                2 * (i % 3):2 * (i % 3) + 2
            ]
        )
        for i in range(9)
    ]

    # ======================================
    # 3. AUTOMATISKA ATJAUNOSANA
    # ======================================

    def refresh():

        if messages.empty():
            return

        msg = messages.get()

        if isinstance(msg, str):

            fig.suptitle(
                msg,
                color="red",
                wrap=True
            )

            print(msg)

        else:

            import train as t

            h, X, y, p = msg

            t.curves(axes, h)

            fig.suptitle(
                f"Raivo Nerets • "
                f"Epoha {len(h)}/5 • "
                f"Validācija {h[-1][3]:.1%}"
            )

            for ax, img, label, prob in zip(
                tiles,
                X,
                y,
                p
            ):

                ax.clear()

                j = int(prob.argmax())

                ax.imshow(
                    (img.permute(1, 2, 0) + 1) / 2
                )

                ax.set(
                    xticks=[],
                    yticks=[]
                )

                ax.set_title(
                    f"{t.names[j]} {prob[j]:.0%}",
                    fontsize=8
                )

                # Zals - pareizi
                # Sarkans - kluda

                for edge in ax.spines.values():

                    edge.set(
                        color=(
                            "green"
                            if j == label
                            else "red"
                        ),
                        linewidth=3
                    )

        fig.canvas.draw_idle()

    timer = fig.canvas.new_timer(
        interval=150
    )

    timer.add_callback(refresh)

    timer.start()

    threading.Thread(
        target=worker,
        daemon=True
    ).start()

    plt.show()


if __name__ == "__main__":

    main()
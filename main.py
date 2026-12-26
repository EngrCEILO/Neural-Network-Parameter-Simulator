
# ============================================================
# NEURAL NETWORK PARAMETER SIMULATOR V3
# Professional Dashboard Layout
# Weight | Bias | Learning Rate
# ============================================================

import matplotlib

matplotlib.use("TkAgg")

import numpy as np
import matplotlib.pyplot as plt

from matplotlib.widgets import Slider, Button
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import PercentFormatter


# ============================================================
# STEP 1 - MATHEMATICAL FUNCTIONS
# ============================================================

def sigmoid(z):
    z = np.clip(z, -500, 500)
    return 1 / (1 + np.exp(-z))


def binary_cross_entropy(y, z):
    return np.mean(
        np.logaddexp(0, z) - y * z
    )


# ============================================================
# STEP 2 - SYNTHETIC DATASET
# ============================================================

X = np.linspace(-5, 5, 400)

X_train = np.array([
    -4.0, -3.0, -2.0, -1.0,
    1.0, 2.0, 3.0, 4.0
])

y_train = np.array([
    0, 0, 0, 0,
    1, 1, 1, 1
])


# ============================================================
# STEP 3 - GRADIENT DESCENT
# ============================================================

def simulate_training(learning_rate, steps):

    weight = -0.70
    bias = 0.90

    loss_history = []

    for step in range(steps + 1):

        # Forward Propagation

        z = weight * X_train + bias

        probability = sigmoid(z)

        # Loss Function

        loss = binary_cross_entropy(y_train, z)

        loss_history.append(loss)

        if step == steps:
            break

        # Backpropagation

        delta = probability - y_train

        dw = np.mean(delta * X_train)

        db = np.mean(delta)

        # Gradient Descent

        weight -= learning_rate * dw

        bias -= learning_rate * db

    return np.array(loss_history)


# ============================================================
# STEP 4 - DASHBOARD THEME
# ============================================================

BG = "#0B1018"
PANEL = "#131C29"
CARD = "#101824"

WHITE = "#F8FAFC"
MUTED = "#B8C4D4"
BORDER = "#334155"

CYAN = "#22D3EE"
RED = "#FB7185"
GREEN = "#4ADE80"
PURPLE = "#A78BFA"
ORANGE = "#FBBF24"
GRAY = "#94A3B8"

plt.style.use("dark_background")

plt.rcParams.update({

    "font.family": "DejaVu Sans",

    "font.size": 11,

    "text.color": WHITE,

    "axes.labelcolor": WHITE,

    "axes.edgecolor": BORDER,

    "xtick.color": MUTED,

    "ytick.color": MUTED,

    "axes.titleweight": "bold",

    # Hide Matplotlib toolbar
    "toolbar": "None"

})


# ============================================================
# STEP 5 - MAIN DASHBOARD
# ============================================================

fig = plt.figure(
    figsize=(16, 8.5),
    facecolor=BG
)

fig.canvas.manager.set_window_title(
    "Neural Network Parameter Simulator V3"
)


# ============================================================
# STEP 6 - BACKGROUND PANELS
# ============================================================

def add_card(x, y, width, height):

    card = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle="round,pad=0.008,rounding_size=0.012",
        transform=fig.transFigure,
        facecolor=CARD,
        edgecolor=BORDER,
        linewidth=0.8,
        zorder=-10
    )

    fig.add_artist(card)


# Three equally sized graph cards

add_card(0.025, 0.365, 0.300, 0.465)

add_card(0.350, 0.365, 0.300, 0.465)

add_card(0.675, 0.365, 0.300, 0.465)

# Bottom control panels

add_card(0.025, 0.055, 0.620, 0.265)

add_card(0.675, 0.055, 0.300, 0.265)


# ============================================================
# STEP 7 - HEADER
# ============================================================

fig.text(
    0.50, 0.960,
    "NEURAL NETWORK PARAMETER SIMULATOR",
    ha="center",
    va="center",
    fontsize=22,
    fontweight="bold",
    color=WHITE
)

fig.text(
    0.50, 0.920,
    "Weight  |  Bias  |  Learning Rate",
    ha="center",
    va="center",
    fontsize=13,
    color=CYAN
)

header = fig.text(
    0.50, 0.875,
    "",
    ha="center",
    va="center",
    fontsize=11,
    color=MUTED
)


# ============================================================
# STEP 8 - GRAPH POSITIONS
# ============================================================

# Exactly equal graph width and height

GRAPH_WIDTH = 0.235
GRAPH_HEIGHT = 0.260
GRAPH_BOTTOM = 0.480

ax_weight = fig.add_axes([
    0.075,
    GRAPH_BOTTOM,
    GRAPH_WIDTH,
    GRAPH_HEIGHT
])

ax_bias = fig.add_axes([
    0.400,
    GRAPH_BOTTOM,
    GRAPH_WIDTH,
    GRAPH_HEIGHT
])

ax_learning = fig.add_axes([
    0.725,
    GRAPH_BOTTOM,
    GRAPH_WIDTH,
    GRAPH_HEIGHT
])


# ============================================================
# STEP 9 - GRAPH TITLES
# ============================================================

fig.text(
    0.175, 0.807,
    "01  |  WEIGHT EFFECT",
    ha="center",
    va="center",
    fontsize=14,
    fontweight="bold"
)

fig.text(
    0.500, 0.807,
    "02  |  BIAS EFFECT",
    ha="center",
    va="center",
    fontsize=14,
    fontweight="bold"
)

fig.text(
    0.825, 0.807,
    "03  |  LEARNING RATE",
    ha="center",
    va="center",
    fontsize=14,
    fontweight="bold"
)


# ============================================================
# STEP 10 - GRAPH DESCRIPTIONS
# ============================================================

# Separate descriptions from X-axis labels.

fig.text(
    0.175, 0.405,
    "Controls direction and steepness",
    ha="center",
    va="center",
    fontsize=10,
    color=WHITE
)

fig.text(
    0.175, 0.382,
    "Constant Bias = 0",
    ha="center",
    va="center",
    fontsize=9,
    color=MUTED
)

fig.text(
    0.500, 0.405,
    "Shifts the activation curve",
    ha="center",
    va="center",
    fontsize=10,
    color=WHITE
)

fig.text(
    0.500, 0.382,
    "Constant Weight = 1",
    ha="center",
    va="center",
    fontsize=9,
    color=MUTED
)

fig.text(
    0.825, 0.405,
    "Controls the parameter update size",
    ha="center",
    va="center",
    fontsize=10,
    color=WHITE
)

fig.text(
    0.825, 0.382,
    "Gradient Descent Optimization",
    ha="center",
    va="center",
    fontsize=9,
    color=MUTED
)


# ============================================================
# STEP 11 - GRAPH FORMATTING
# ============================================================

def style_graph(ax, xlabel, ylabel):

    ax.set_facecolor(PANEL)

    ax.set_xlabel(
        xlabel,
        fontsize=11,
        labelpad=7
    )

    ax.set_ylabel(
        ylabel,
        fontsize=11,
        labelpad=8
    )

    ax.tick_params(
        axis="both",
        labelsize=10,
        length=3
    )

    ax.grid(
        True,
        color=GRAY,
        alpha=0.14,
        linewidth=0.7
    )

    ax.set_axisbelow(True)

    for spine in ax.spines.values():

        spine.set_color(BORDER)

        spine.set_linewidth(1.0)


def probability_axis(ax):

    ax.set_xlim(-5, 5)

    ax.set_ylim(-0.03, 1.03)

    ax.set_xticks([
        -4, -2, 0, 2, 4
    ])

    ax.set_yticks(
        np.linspace(0, 1, 6)
    )

    ax.yaxis.set_major_formatter(
        PercentFormatter(xmax=1)
    )


# ============================================================
# STEP 12 - EXTERNAL GRAPH LEGENDS
# ============================================================

def style_legend(ax):

    legend = ax.legend(

        loc="lower center",

        bbox_to_anchor=(0.5, 1.025),

        ncol=3,

        fontsize=8,

        frameon=False,

        handlelength=1.7,

        columnspacing=0.9,

        handletextpad=0.4

    )

    for text in legend.get_texts():

        text.set_color(WHITE)


# ============================================================
# STEP 13 - PARAMETER CONTROLS
# ============================================================

fig.text(
    0.045, 0.295,
    "PARAMETER CONTROLS",
    ha="left",
    va="center",
    fontsize=13,
    fontweight="bold"
)


def create_slider(
        y,
        label,
        minimum,
        maximum,
        initial,
        step,
        color,
        fmt
):

    # Labels use dedicated fixed positions.

    fig.text(
        0.045,
        y + 0.010,
        label,
        ha="left",
        va="center",
        fontsize=11,
        color=WHITE
    )

    slider_axis = fig.add_axes([
        0.200,
        y,
        0.355,
        0.020
    ])

    slider = Slider(

        slider_axis,

        "",

        valmin=minimum,

        valmax=maximum,

        valinit=initial,

        valstep=step,

        valfmt=fmt,

        color=color,

        track_color=BORDER,

        handle_style={
            "facecolor": WHITE,
            "edgecolor": color,
            "size": 8
        }

    )

    slider.valtext.set_fontsize(11)

    slider.valtext.set_color(color)

    slider.valtext.set_fontweight("bold")

    slider.valtext.set_position(
        (1.045, 0.5)
    )

    return slider


weight_slider = create_slider(

    0.245,

    "Weight Magnitude",

    0, 5, 1.0, 0.05,

    CYAN,

    "%.2f"

)

bias_slider = create_slider(

    0.195,

    "Bias Magnitude",

    0, 5, 1.0, 0.05,

    PURPLE,

    "%.2f"

)

learning_slider = create_slider(

    0.145,

    "Learning Rate",

    0.001, 3.0, 0.10, 0.001,

    GREEN,

    "%.3f"

)

steps_slider = create_slider(

    0.095,

    "Training Steps",

    10, 300, 100, 10,

    ORANGE,

    "%d"

)


# ============================================================
# STEP 14 - TRAINING PERFORMANCE PANEL
# ============================================================

fig.text(
    0.825, 0.295,
    "TRAINING PERFORMANCE",
    ha="center",
    va="center",
    fontsize=13,
    fontweight="bold"
)

# Initial Loss

fig.text(
    0.750, 0.253,
    "Initial Loss",
    ha="center",
    va="center",
    fontsize=10,
    color=MUTED
)

initial_loss_text = fig.text(
    0.750, 0.222,
    "",
    ha="center",
    va="center",
    fontsize=20,
    fontweight="bold",
    color=ORANGE
)

# Final Loss

fig.text(
    0.900, 0.253,
    "Final Loss",
    ha="center",
    va="center",
    fontsize=10,
    color=MUTED
)

final_loss_text = fig.text(
    0.900, 0.222,
    "",
    ha="center",
    va="center",
    fontsize=20,
    fontweight="bold",
    color=GREEN
)

# Loss Reduction

fig.text(
    0.825, 0.175,
    "Loss Reduction",
    ha="center",
    va="center",
    fontsize=10,
    color=MUTED
)

reduction_text = fig.text(
    0.825, 0.140,
    "",
    ha="center",
    va="center",
    fontsize=24,
    fontweight="bold",
    color=GREEN
)


# ============================================================
# STEP 15 - LIVE DASHBOARD UPDATE
# ============================================================

def update(value=None):

    weight = float(weight_slider.val)

    bias = float(bias_slider.val)

    learning_rate = float(learning_slider.val)

    steps = int(steps_slider.val)


    # ========================================================
    # GRAPH 1 - WEIGHT EFFECT
    # ========================================================

    ax_weight.clear()

    positive_weight = sigmoid(weight * X)

    negative_weight = sigmoid(-weight * X)

    zero_weight = np.full_like(X, 0.5)

    ax_weight.plot(

        X,

        positive_weight,

        color=CYAN,

        linewidth=2.8,

        label=f"+{weight:.2f}"

    )

    ax_weight.plot(

        X,

        negative_weight,

        color=RED,

        linewidth=2.8,

        label=f"-{weight:.2f}"

    )

    ax_weight.plot(

        X,

        zero_weight,

        color=GRAY,

        linewidth=1.8,

        linestyle="--",

        label="Zero"

    )

    ax_weight.axvline(

        0,

        color=GRAY,

        alpha=0.3,

        linestyle=":"

    )

    ax_weight.scatter(

        0, 0.5,

        color=WHITE,

        edgecolors=CYAN,

        s=55,

        zorder=6

    )

    style_graph(

        ax_weight,

        "Input Value (X)",

        "Predicted Probability"

    )

    probability_axis(ax_weight)

    style_legend(ax_weight)


    # ========================================================
    # GRAPH 2 - BIAS EFFECT
    # ========================================================

    ax_bias.clear()

    positive_bias = sigmoid(X + bias)

    negative_bias = sigmoid(X - bias)

    zero_bias = sigmoid(X)

    ax_bias.plot(

        X,

        positive_bias,

        color=CYAN,

        linewidth=2.8,

        label=f"+{bias:.2f}"

    )

    ax_bias.plot(

        X,

        negative_bias,

        color=RED,

        linewidth=2.8,

        label=f"-{bias:.2f}"

    )

    ax_bias.plot(

        X,

        zero_bias,

        color=GRAY,

        linewidth=1.8,

        linestyle="--",

        label="Zero"

    )

    ax_bias.axhline(

        0.5,

        color=GRAY,

        alpha=0.35,

        linestyle=":"

    )

    ax_bias.axvline(

        0,

        color=GRAY,

        alpha=0.25,

        linestyle=":"

    )

    ax_bias.scatter(

        [-bias, 0, bias],

        [0.5, 0.5, 0.5],

        color=[CYAN, GRAY, RED],

        edgecolors=WHITE,

        s=60,

        zorder=6

    )

    style_graph(

        ax_bias,

        "Input Value (X)",

        "Predicted Probability"

    )

    probability_axis(ax_bias)

    style_legend(ax_bias)


    # ========================================================
    # GRAPH 3 - LEARNING RATE EFFECT
    # ========================================================

    ax_learning.clear()

    low_lr = 0.001

    high_lr = 3.0

    low_loss = simulate_training(

        low_lr,

        steps

    )

    selected_loss = simulate_training(

        learning_rate,

        steps

    )

    high_loss = simulate_training(

        high_lr,

        steps

    )

    iterations = np.arange(steps + 1)

    # Low Learning Rate

    ax_learning.plot(

        iterations,

        low_loss,

        color=CYAN,

        linewidth=2.5,

        label=f"Low: {low_lr:.3f}"

    )

    # Selected Learning Rate

    ax_learning.plot(

        iterations,

        selected_loss,

        color=GREEN,

        linewidth=2.8,

        label=f"Selected: {learning_rate:.3f}",

        zorder=5

    )

    # High Learning Rate

    ax_learning.plot(

        iterations,

        high_loss,

        color=RED,

        linewidth=2.5,

        linestyle="--",

        label=f"High: {high_lr:.1f}"

    )

    ax_learning.scatter(

        steps,

        selected_loss[-1],

        color=GREEN,

        edgecolors=WHITE,

        s=60,

        zorder=6,

        clip_on=False

    )

    style_graph(

        ax_learning,

        "Training Steps",

        "Binary Cross-Entropy Loss"

    )

    ax_learning.set_xlim(0, steps)

    max_loss = max(

        float(np.max(low_loss)),

        float(np.max(selected_loss)),

        float(np.max(high_loss)),

        0.000001

    )

    ax_learning.set_ylim(

        0,

        max_loss * 1.10

    )

    style_legend(ax_learning)


    # ========================================================
    # STEP 16 - PERFORMANCE METRICS
    # ========================================================

    initial_loss = float(selected_loss[0])

    final_loss = float(selected_loss[-1])

    loss_reduction = (

        (initial_loss - final_loss)

        / initial_loss * 100

        if initial_loss > 0

        else 0

    )

    initial_loss_text.set_text(

        f"{initial_loss:.4f}"

    )

    final_loss_text.set_text(

        f"{final_loss:.4f}"

    )

    reduction_text.set_text(

        f"{loss_reduction:.2f}%"

    )

    performance_color = (

        GREEN

        if loss_reduction >= 0

        else RED

    )

    final_loss_text.set_color(

        performance_color

    )

    reduction_text.set_color(

        performance_color

    )


    # ========================================================
    # STEP 17 - LIVE HEADER
    # ========================================================

    header.set_text(

        f"Weight: ±{weight:.2f}     |     "

        f"Bias: ±{bias:.2f}     |     "

        f"Learning Rate: {learning_rate:.3f}     |     "

        f"Training Steps: {steps}"

    )

    fig.canvas.draw_idle()


# ============================================================
# STEP 18 - RESET BUTTON
# ============================================================

reset_axis = fig.add_axes([

    0.745,

    0.075,

    0.160,

    0.035

])

reset_button = Button(

    reset_axis,

    "RESET PARAMETERS",

    color="#263449",

    hovercolor="#40536C"

)

reset_button.label.set_fontsize(10)

reset_button.label.set_fontweight("bold")

reset_button.label.set_color(WHITE)

for spine in reset_axis.spines.values():

    spine.set_color(BORDER)


def reset(event):

    sliders = [

        weight_slider,

        bias_slider,

        learning_slider,

        steps_slider

    ]

    for slider in sliders:

        slider.eventson = False

    for slider in sliders:

        slider.reset()

    for slider in sliders:

        slider.eventson = True

    update()


reset_button.on_clicked(reset)


# ============================================================
# STEP 19 - CONNECT INTERACTIVE CONTROLS
# ============================================================

weight_slider.on_changed(update)

bias_slider.on_changed(update)

learning_slider.on_changed(update)

steps_slider.on_changed(update)


# ============================================================
# STEP 20 - FOOTER
# ============================================================

fig.text(

    0.50,

    0.022,

    "Sigmoid Activation  |  "

    "Binary Cross-Entropy  |  "

    "Gradient Descent  |  "

    "Single Artificial Neuron",

    ha="center",

    va="center",

    fontsize=9,

    color=MUTED

)


# ============================================================
# STEP 21 - LAUNCH SIMULATOR
# ============================================================

update()

# Automatically maximize the window

try:

    fig.canvas.manager.window.state("zoomed")

except Exception:

    pass

plt.show()

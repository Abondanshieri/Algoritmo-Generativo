import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
from matplotlib import animation
import random

CHROM_LENGTH = 4
POP_SIZE = 2
CROSSOVER_PROB = 0.7
MUTATION_PROB = 0.3
GENERATIONS = 8

BG_COLOR = '#0d1117'
PANEL_COLOR = '#161b22'
ACCENT1 = '#58a6ff'
ACCENT2 = '#f78166'
ACCENT3 = '#7ee787'
ACCENT4 = '#d2a8ff'
TEXT_COLOR = '#c9d1d9'
DIM_TEXT = '#8b949e'
HIGHLIGHT = '#ffa657'
CHART_BG = '#161b22'


def setup_style():
    plt.rcParams.update({
        'figure.facecolor': BG_COLOR,
        'axes.facecolor': PANEL_COLOR,
        'text.color': TEXT_COLOR,
        'axes.labelcolor': TEXT_COLOR,
        'xtick.color': DIM_TEXT,
        'ytick.color': DIM_TEXT,
        'font.family': 'monospace',
        'font.size': 9,
    })


def generate_binary_chromosome():
    chrom = []
    for _ in range(CHROM_LENGTH):
        r = random.random()
        if r < 0.5:
            chrom.append(0)
        else:
            chrom.append(1)
    return chrom


def decode_chromosome(chrom):
    decimal_val = 0
    for i, bit in enumerate(chrom):
        decimal_val += bit * (2 ** (CHROM_LENGTH - 1 - i))
    max_val = 2 ** CHROM_LENGTH - 1
    return round(decimal_val / max_val, 4)


def fitness(decoded_val, data):
    target = np.mean(data)
    return round(1 / (1 + abs(target - decoded_val)), 6)


def crossover(p1, p2):
    if random.random() < CROSSOVER_PROB:
        point = random.randint(1, CHROM_LENGTH - 1)
        c1 = p1[:point] + p2[point:]
        c2 = p2[:point] + p1[point:]
        return c1, c2, point
    return p1[:], p2[:], -1


def mutate(chrom):
    mutated = chrom[:]
    mutated_positions = []
    for i in range(len(mutated)):
        if random.random() < MUTATION_PROB:
            mutated[i] = 1 - mutated[i]
            mutated_positions.append(i)
    return mutated, mutated_positions


class GASimulation:
    def __init__(self, data):
        self.data = data
        self.frames = []
        self.fitness_history_best = []
        self.fitness_history_avg = []
        self.fitness_history_worst = []
        self.gen_labels = []
        self.run_simulation()

    def run_simulation(self):
        self.frames.append({
            'type': 'data',
            'data': self.data,
            'num_data': len(self.data),
            'mean': round(np.mean(self.data), 2)
        })

        population = []
        for _ in range(POP_SIZE):
            population.append(generate_binary_chromosome())

        decoded = [decode_chromosome(c) for c in population]
        fit_vals = [fitness(d, self.data) for d in decoded]

        self.frames.append({
            'type': 'init_population',
            'population': [c[:] for c in population],
            'decoded': decoded[:],
            'fitness': fit_vals[:]
        })

        self.gen_labels.append('G0')
        self.fitness_history_best.append(max(fit_vals))
        self.fitness_history_avg.append(np.mean(fit_vals))
        self.fitness_history_worst.append(min(fit_vals))

        for gen in range(GENERATIONS):
            p1, p2 = population[0], population[1]
            c1, c2, cross_point = crossover(p1, p2)

            self.frames.append({
                'type': 'crossover',
                'gen': gen + 1,
                'parents': [p1[:], p2[:]],
                'children': [c1[:], c2[:]],
                'cross_point': cross_point
            })

            m1, mpos1 = mutate(c1)
            m2, mpos2 = mutate(c2)

            self.frames.append({
                'type': 'mutation',
                'gen': gen + 1,
                'before': [c1[:], c2[:]],
                'after': [m1[:], m2[:]],
                'positions': [mpos1, mpos2]
            })

            all_chroms = [p1[:], p2[:], m1[:], m2[:]]
            all_decoded = [decode_chromosome(c) for c in all_chroms]
            all_fit = [fitness(d, self.data) for d in all_decoded]

            sorted_indices = sorted(range(len(all_fit)), key=lambda i: all_fit[i], reverse=True)
            population = [all_chroms[sorted_indices[0]][:], all_chroms[sorted_indices[1]][:]]
            decoded = [all_decoded[sorted_indices[0]], all_decoded[sorted_indices[1]]]
            fit_vals = [all_fit[sorted_indices[0]], all_fit[sorted_indices[1]]]

            self.frames.append({
                'type': 'selection',
                'gen': gen + 1,
                'all_chroms': all_chroms,
                'all_decoded': all_decoded,
                'all_fitness': all_fit,
                'selected': [sorted_indices[0], sorted_indices[1]],
                'new_pop': [c[:] for c in population],
                'new_decoded': decoded[:],
                'new_fitness': fit_vals[:]
            })

            self.gen_labels.append(f'G{gen + 1}')
            self.fitness_history_best.append(max(fit_vals))
            self.fitness_history_avg.append(np.mean(fit_vals))
            self.fitness_history_worst.append(min(fit_vals))

            self.frames.append({
                'type': 'fitness_chart',
                'gen': gen + 1,
                'best_history': self.fitness_history_best[:],
                'avg_history': self.fitness_history_avg[:],
                'worst_history': self.fitness_history_worst[:],
                'labels': self.gen_labels[:],
                'current_best': max(fit_vals),
                'current_avg': np.mean(fit_vals),
                'target_mean': round(np.mean(self.data), 2)
            })

        best_idx = 0 if fit_vals[0] > fit_vals[1] else 1
        self.frames.append({
            'type': 'result',
            'best_chrom': population[best_idx],
            'best_decoded': decoded[best_idx],
            'best_fitness': fit_vals[best_idx],
            'target_mean': round(np.mean(self.data), 2),
            'best_history': self.fitness_history_best[:],
            'avg_history': self.fitness_history_avg[:],
            'worst_history': self.fitness_history_worst[:],
            'labels': self.gen_labels[:]
        })


def draw_chromosome_box(ax, x, y, chrom, color=ACCENT1, label=None, highlight_pos=None, hl_color=ACCENT2):
    box_w = 0.18
    box_h = 0.08
    for i, bit in enumerate(chrom):
        c = hl_color if highlight_pos and i in highlight_pos else color
        rect = mpatches.FancyBboxPatch(
            (x + i * (box_w + 0.02), y), box_w, box_h,
            boxstyle="round,pad=0.01",
            facecolor=c, edgecolor='white', linewidth=0.8, alpha=0.85
        )
        ax.add_patch(rect)
        ax.text(x + i * (box_w + 0.02) + box_w / 2, y + box_h / 2,
                str(bit), ha='center', va='center', fontsize=11,
                fontweight='bold', color='white')
    if label:
        ax.text(x - 0.05, y + box_h / 2, label, ha='right', va='center',
                fontsize=9, color=DIM_TEXT)


def draw_header(fig, frame_idx, total_frames):
    fig.text(0.5, 0.96, 'ALGORITMO GENETICO -- VISUALIZACION PASO A PASO',
             ha='center', va='center', fontsize=14, fontweight='bold',
             color=ACCENT1, family='monospace')
    fig.text(0.5, 0.925,
             f'Cromosoma: {CHROM_LENGTH} bits  |  Poblacion: {POP_SIZE}  |  '
             f'P(cruce): {CROSSOVER_PROB}  |  P(mutacion): {MUTATION_PROB}',
             ha='center', va='center', fontsize=8, color=DIM_TEXT)

    progress = (frame_idx + 1) / total_frames
    bar_y = 0.905
    fig.patches.append(mpatches.FancyBboxPatch(
        (0.05, bar_y - 0.003), 0.9, 0.006,
        transform=fig.transFigure, facecolor='#21262d',
        boxstyle="round,pad=0.002", clip_on=False
    ))
    fig.patches.append(mpatches.FancyBboxPatch(
        (0.05, bar_y - 0.003), 0.9 * progress, 0.006,
        transform=fig.transFigure, facecolor=ACCENT3,
        boxstyle="round,pad=0.002", clip_on=False, alpha=0.8
    ))


def render_frame(fig, frame_data, frame_idx, total_frames):
    fig.clear()
    fig.set_facecolor(BG_COLOR)
    draw_header(fig, frame_idx, total_frames)

    ftype = frame_data['type']

    if ftype == 'fitness_chart':
        render_fitness_chart(fig, frame_data)
    elif ftype == 'result':
        render_result_with_chart(fig, frame_data)
    else:
        gs = GridSpec(1, 1, figure=fig, left=0.05, right=0.95, top=0.88, bottom=0.05)
        ax = fig.add_subplot(gs[0])
        ax.set_xlim(-0.5, 5)
        ax.set_ylim(-0.5, 4.5)
        ax.set_facecolor(BG_COLOR)
        ax.axis('off')
        render_standard_frame(ax, frame_data)


def render_fitness_chart(fig, frame_data):
    gs = GridSpec(2, 1, figure=fig, left=0.1, right=0.92, top=0.87, bottom=0.08,
                  height_ratios=[1, 2.5], hspace=0.35)

    ax_title = fig.add_subplot(gs[0])
    ax_title.set_facecolor(BG_COLOR)
    ax_title.axis('off')
    gen = frame_data['gen']
    ax_title.text(0.5, 0.7, f'[7] EVOLUCION DEL FITNESS -- Generacion {gen}',
                  ha='center', va='center', fontsize=13,
                  fontweight='bold', color=ACCENT3, transform=ax_title.transAxes)
    ax_title.text(0.5, 0.25,
                  f'Mejor: {frame_data["current_best"]:.6f}  |  '
                  f'Promedio: {frame_data["current_avg"]:.6f}  |  '
                  f'Media objetivo: {frame_data["target_mean"]}',
                  ha='center', va='center', fontsize=9,
                  color=HIGHLIGHT, transform=ax_title.transAxes)

    ax_chart = fig.add_subplot(gs[1])
    ax_chart.set_facecolor(CHART_BG)

    labels = frame_data['labels']
    x = np.arange(len(labels))
    best = frame_data['best_history']
    avg = frame_data['avg_history']
    worst = frame_data['worst_history']

    ax_chart.fill_between(x, worst, best, alpha=0.15, color=ACCENT1)

    ax_chart.plot(x, best, color=ACCENT3, linewidth=2.5, marker='o',
                  markersize=8, markerfacecolor=ACCENT3, markeredgecolor='white',
                  markeredgewidth=1.5, zorder=5, label='Mejor')
    ax_chart.plot(x, avg, color=HIGHLIGHT, linewidth=2, marker='s',
                  markersize=6, markerfacecolor=HIGHLIGHT, markeredgecolor='white',
                  markeredgewidth=1, zorder=4, linestyle='--', label='Promedio')
    ax_chart.plot(x, worst, color=ACCENT2, linewidth=1.5, marker='D',
                  markersize=5, markerfacecolor=ACCENT2, markeredgecolor='white',
                  markeredgewidth=1, zorder=3, linestyle=':', label='Peor')

    for i, val in enumerate(best):
        ax_chart.annotate(f'{val:.4f}', (x[i], val),
                          textcoords="offset points", xytext=(0, 12),
                          ha='center', fontsize=7, color=ACCENT3, fontweight='bold')

    ax_chart.set_xticks(x)
    ax_chart.set_xticklabels(labels, fontsize=9, color=TEXT_COLOR)
    ax_chart.set_ylabel('Fitness', fontsize=10, color=TEXT_COLOR)
    ax_chart.set_xlabel('Generacion', fontsize=10, color=TEXT_COLOR)

    ax_chart.spines['top'].set_visible(False)
    ax_chart.spines['right'].set_visible(False)
    ax_chart.spines['bottom'].set_color(DIM_TEXT)
    ax_chart.spines['left'].set_color(DIM_TEXT)
    ax_chart.tick_params(colors=DIM_TEXT)
    ax_chart.grid(True, alpha=0.15, color=DIM_TEXT, linestyle='--')

    legend = ax_chart.legend(loc='upper left', fontsize=8,
                              facecolor=CHART_BG, edgecolor=DIM_TEXT,
                              labelcolor=TEXT_COLOR)
    legend.get_frame().set_alpha(0.8)

    y_min = min(worst) * 0.9
    y_max = max(best) * 1.15
    if y_min == y_max:
        y_min -= 0.001
        y_max += 0.001
    ax_chart.set_ylim(y_min, y_max)


def render_result_with_chart(fig, frame_data):
    gs = GridSpec(1, 2, figure=fig, left=0.06, right=0.95, top=0.87, bottom=0.08,
                  width_ratios=[1.2, 1], wspace=0.3)

    ax_left = fig.add_subplot(gs[0])
    ax_left.set_xlim(-0.5, 5)
    ax_left.set_ylim(-0.5, 4.5)
    ax_left.set_facecolor(BG_COLOR)
    ax_left.axis('off')

    ax_left.text(2.25, 4.0, '[6] RESULTADO FINAL', ha='center', fontsize=14,
                 fontweight='bold', color=ACCENT3)

    rect = mpatches.FancyBboxPatch(
        (0.3, 1.2), 3.9, 2.5,
        boxstyle="round,pad=0.1",
        facecolor='#21262d', edgecolor=ACCENT3, linewidth=2, alpha=0.9
    )
    ax_left.add_patch(rect)

    ax_left.text(2.25, 3.4, 'MEJOR CROMOSOMA', ha='center', fontsize=11,
                 fontweight='bold', color=ACCENT3)
    draw_chromosome_box(ax_left, 1.2, 2.8, frame_data['best_chrom'], color=ACCENT3)

    ax_left.text(2.25, 2.5, f'Valor decimal: {frame_data["best_decoded"]}',
                 ha='center', fontsize=10, color=HIGHLIGHT)
    ax_left.text(2.25, 2.1, f'Fitness: {frame_data["best_fitness"]}',
                 ha='center', fontsize=10, color=ACCENT1)
    ax_left.text(2.25, 1.7, f'Media objetivo: {frame_data["target_mean"]}',
                 ha='center', fontsize=9, color=DIM_TEXT)

    ax_chart = fig.add_subplot(gs[1])
    ax_chart.set_facecolor(CHART_BG)

    labels = frame_data['labels']
    x = np.arange(len(labels))
    best = frame_data['best_history']
    avg = frame_data['avg_history']
    worst = frame_data['worst_history']

    ax_chart.fill_between(x, worst, best, alpha=0.15, color=ACCENT1)
    ax_chart.plot(x, best, color=ACCENT3, linewidth=2.5, marker='o',
                  markersize=7, markerfacecolor=ACCENT3, markeredgecolor='white',
                  markeredgewidth=1.5, zorder=5, label='Mejor')
    ax_chart.plot(x, avg, color=HIGHLIGHT, linewidth=2, marker='s',
                  markersize=5, markerfacecolor=HIGHLIGHT, markeredgecolor='white',
                  markeredgewidth=1, zorder=4, linestyle='--', label='Promedio')
    ax_chart.plot(x, worst, color=ACCENT2, linewidth=1.5, marker='D',
                  markersize=4, markerfacecolor=ACCENT2, markeredgecolor='white',
                  markeredgewidth=1, zorder=3, linestyle=':', label='Peor')

    ax_chart.set_xticks(x)
    ax_chart.set_xticklabels(labels, fontsize=7, color=TEXT_COLOR, rotation=45)
    ax_chart.set_ylabel('Fitness', fontsize=9, color=TEXT_COLOR)
    ax_chart.set_title('Evolucion del Fitness', fontsize=10, color=ACCENT1, pad=10)

    ax_chart.spines['top'].set_visible(False)
    ax_chart.spines['right'].set_visible(False)
    ax_chart.spines['bottom'].set_color(DIM_TEXT)
    ax_chart.spines['left'].set_color(DIM_TEXT)
    ax_chart.tick_params(colors=DIM_TEXT)
    ax_chart.grid(True, alpha=0.15, color=DIM_TEXT, linestyle='--')

    legend = ax_chart.legend(loc='upper left', fontsize=7,
                              facecolor=CHART_BG, edgecolor=DIM_TEXT,
                              labelcolor=TEXT_COLOR)
    legend.get_frame().set_alpha(0.8)

    y_min = min(worst) * 0.9
    y_max = max(best) * 1.15
    if y_min == y_max:
        y_min -= 0.001
        y_max += 0.001
    ax_chart.set_ylim(y_min, y_max)


def render_standard_frame(ax, frame_data):
    ftype = frame_data['type']

    if ftype == 'data':
        ax.text(2.25, 4.2, '[1] DATOS INICIALES', ha='center', fontsize=13,
                fontweight='bold', color=ACCENT3)
        ax.text(2.25, 3.8, f'Cantidad de datos generados: {frame_data["num_data"]}',
                ha='center', fontsize=10, color=TEXT_COLOR)
        ax.text(2.25, 3.5, f'Media objetivo: {frame_data["mean"]}',
                ha='center', fontsize=10, color=HIGHLIGHT)

        data = frame_data['data']
        cols = 6
        for i, val in enumerate(data):
            r = i // cols
            c = i % cols
            px = 0.2 + c * 0.8
            py = 3.0 - r * 0.35
            rect = mpatches.FancyBboxPatch(
                (px, py), 0.65, 0.25,
                boxstyle="round,pad=0.02",
                facecolor='#21262d', edgecolor=ACCENT1, linewidth=0.6, alpha=0.9
            )
            ax.add_patch(rect)
            ax.text(px + 0.325, py + 0.125, f'{val}', ha='center', va='center',
                    fontsize=8, color=TEXT_COLOR)

    elif ftype == 'init_population':
        ax.text(2.25, 4.2, '[2] POBLACION INICIAL', ha='center', fontsize=13,
                fontweight='bold', color=ACCENT3)
        ax.text(2.25, 3.8, 'Generacion de cromosomas binarios aleatorios',
                ha='center', fontsize=9, color=DIM_TEXT)

        for i in range(POP_SIZE):
            y_pos = 3.0 - i * 1.2
            label = f'Ind {i + 1}'
            draw_chromosome_box(ax, 0.8, y_pos, frame_data['population'][i],
                                color=ACCENT1, label=label)

            dec = frame_data['decoded'][i]
            fit = frame_data['fitness'][i]
            ax.text(1.8, y_pos - 0.2,
                    f'Decimal: {dec}   |   Fitness: {fit}',
                    fontsize=9, color=HIGHLIGHT, ha='left')

    elif ftype == 'crossover':
        gen = frame_data['gen']
        ax.text(2.25, 4.2, f'[3] CRUCE -- Generacion {gen}', ha='center',
                fontsize=13, fontweight='bold', color=ACCENT3)

        cp = frame_data['cross_point']
        if cp >= 0:
            ax.text(2.25, 3.8, f'Punto de cruce en posicion {cp}',
                    ha='center', fontsize=9, color=HIGHLIGHT)
        else:
            ax.text(2.25, 3.8, 'Sin cruce (prob. no alcanzada)',
                    ha='center', fontsize=9, color=ACCENT2)

        ax.text(0.3, 3.2, 'PADRES', fontsize=10, fontweight='bold', color=ACCENT4)
        for i in range(2):
            y_pos = 2.7 - i * 0.5
            draw_chromosome_box(ax, 0.8, y_pos, frame_data['parents'][i],
                                color=ACCENT4, label=f'P{i + 1}')

        ax.annotate('', xy=(2.5, 1.9), xytext=(2.5, 1.5),
                    arrowprops=dict(arrowstyle='->', color=ACCENT3, lw=2))

        ax.text(0.3, 1.2, 'HIJOS', fontsize=10, fontweight='bold', color=ACCENT3)
        for i in range(2):
            y_pos = 0.7 - i * 0.5
            hl = list(range(cp, CHROM_LENGTH)) if cp >= 0 else None
            draw_chromosome_box(ax, 0.8, y_pos, frame_data['children'][i],
                                color=ACCENT3, label=f'H{i + 1}',
                                highlight_pos=hl, hl_color=ACCENT2)

    elif ftype == 'mutation':
        gen = frame_data['gen']
        ax.text(2.25, 4.2, f'[4] MUTACION -- Generacion {gen}', ha='center',
                fontsize=13, fontweight='bold', color=ACCENT3)
        ax.text(2.25, 3.8, f'Probabilidad de mutacion: {MUTATION_PROB}',
                ha='center', fontsize=9, color=DIM_TEXT)

        ax.text(0.3, 3.2, 'ANTES', fontsize=10, fontweight='bold', color=ACCENT1)
        for i in range(2):
            y_pos = 2.7 - i * 0.5
            draw_chromosome_box(ax, 0.8, y_pos, frame_data['before'][i],
                                color=ACCENT1, label=f'H{i + 1}')

        ax.annotate('', xy=(2.5, 1.9), xytext=(2.5, 1.5),
                    arrowprops=dict(arrowstyle='->', color=ACCENT2, lw=2))

        ax.text(0.3, 1.2, 'DESPUES', fontsize=10, fontweight='bold', color=ACCENT2)
        for i in range(2):
            y_pos = 0.7 - i * 0.5
            positions = frame_data['positions'][i]
            draw_chromosome_box(ax, 0.8, y_pos, frame_data['after'][i],
                                color=ACCENT1, label=f'M{i + 1}',
                                highlight_pos=positions, hl_color=ACCENT2)
            if positions:
                ax.text(3.5, y_pos + 0.04,
                        f'Muto en: {positions}', fontsize=8, color=ACCENT2)
            else:
                ax.text(3.5, y_pos + 0.04,
                        'Sin mutacion', fontsize=8, color=DIM_TEXT)

    elif ftype == 'selection':
        gen = frame_data['gen']
        ax.text(2.25, 4.2, f'[5] SELECCION -- Generacion {gen}', ha='center',
                fontsize=13, fontweight='bold', color=ACCENT3)
        ax.text(2.25, 3.8, 'Seleccion de los 2 mejores por fitness',
                ha='center', fontsize=9, color=DIM_TEXT)

        labels_pool = ['P1', 'P2', 'H1', 'H2']
        selected = frame_data['selected']

        for i in range(4):
            y_pos = 3.0 - i * 0.55
            is_sel = i in selected
            color = ACCENT3 if is_sel else '#21262d'
            draw_chromosome_box(ax, 0.8, y_pos, frame_data['all_chroms'][i],
                                color=color, label=labels_pool[i])

            dec = frame_data['all_decoded'][i]
            fit = frame_data['all_fitness'][i]
            tag = ' <<' if is_sel else ''
            tc = ACCENT3 if is_sel else DIM_TEXT
            ax.text(3.2, y_pos + 0.04,
                    f'Dec: {dec}  Fit: {fit}{tag}',
                    fontsize=8, color=tc)

        ax.text(0.3, 0.5, 'NUEVA POBLACION', fontsize=10, fontweight='bold', color=HIGHLIGHT)
        for i in range(POP_SIZE):
            y_pos = 0.0 - i * 0.4
            draw_chromosome_box(ax, 0.8, y_pos, frame_data['new_pop'][i],
                                color=HIGHLIGHT, label=f'N{i + 1}')
            ax.text(3.2, y_pos + 0.04,
                    f'Dec: {frame_data["new_decoded"][i]}  Fit: {frame_data["new_fitness"][i]}',
                    fontsize=8, color=HIGHLIGHT)


class InteractiveGA:
    def __init__(self, sim, fig):
        self.sim = sim
        self.fig = fig
        self.total = len(sim.frames)
        self.current = 0
        self.playing = False
        self.timer = None

        btn_color = '#21262d'
        btn_hover = '#30363d'
        btn_text = TEXT_COLOR

        self.ax_prev = fig.add_axes([0.15, 0.01, 0.12, 0.04])
        self.ax_next = fig.add_axes([0.29, 0.01, 0.12, 0.04])
        self.ax_play = fig.add_axes([0.43, 0.01, 0.14, 0.04])
        self.ax_reset = fig.add_axes([0.59, 0.01, 0.12, 0.04])
        self.ax_end = fig.add_axes([0.73, 0.01, 0.12, 0.04])

        from matplotlib.widgets import Button

        self.btn_prev = Button(self.ax_prev, '<< Anterior', color=btn_color, hovercolor=btn_hover)
        self.btn_next = Button(self.ax_next, 'Siguiente >>', color=btn_color, hovercolor=btn_hover)
        self.btn_play = Button(self.ax_play, 'Auto Play', color=btn_color, hovercolor=btn_hover)
        self.btn_reset = Button(self.ax_reset, 'Reiniciar', color=btn_color, hovercolor=btn_hover)
        self.btn_end = Button(self.ax_end, 'Ir al Final', color=btn_color, hovercolor=btn_hover)

        for btn in [self.btn_prev, self.btn_next, self.btn_play, self.btn_reset, self.btn_end]:
            btn.label.set_color(btn_text)
            btn.label.set_fontsize(8)
            btn.label.set_fontfamily('monospace')

        self.btn_prev.on_clicked(self.prev_frame)
        self.btn_next.on_clicked(self.next_frame)
        self.btn_play.on_clicked(self.toggle_play)
        self.btn_reset.on_clicked(self.reset)
        self.btn_end.on_clicked(self.go_to_end)

        self.fig.canvas.mpl_connect('key_press_event', self.on_key)

        self.render_current()

    def render_current(self):
        for ax_btn in [self.ax_prev, self.ax_next, self.ax_play, self.ax_reset, self.ax_end]:
            ax_btn.set_visible(False)

        render_frame(self.fig, self.sim.frames[self.current], self.current, self.total)

        self.ax_prev = self.fig.add_axes([0.15, 0.01, 0.12, 0.04])
        self.ax_next = self.fig.add_axes([0.29, 0.01, 0.12, 0.04])
        self.ax_play = self.fig.add_axes([0.43, 0.01, 0.14, 0.04])
        self.ax_reset = self.fig.add_axes([0.59, 0.01, 0.12, 0.04])
        self.ax_end = self.fig.add_axes([0.73, 0.01, 0.12, 0.04])

        btn_color = '#21262d'
        btn_hover = '#30363d'

        from matplotlib.widgets import Button

        self.btn_prev = Button(self.ax_prev, '<< Anterior', color=btn_color, hovercolor=btn_hover)
        self.btn_next = Button(self.ax_next, 'Siguiente >>', color=btn_color, hovercolor=btn_hover)
        play_label = 'Pausar' if self.playing else 'Auto Play'
        self.btn_play = Button(self.ax_play, play_label, color=btn_color, hovercolor=btn_hover)
        self.btn_reset = Button(self.ax_reset, 'Reiniciar', color=btn_color, hovercolor=btn_hover)
        self.btn_end = Button(self.ax_end, 'Ir al Final', color=btn_color, hovercolor=btn_hover)

        for btn in [self.btn_prev, self.btn_next, self.btn_play, self.btn_reset, self.btn_end]:
            btn.label.set_color(TEXT_COLOR)
            btn.label.set_fontsize(8)
            btn.label.set_fontfamily('monospace')

        self.btn_prev.on_clicked(self.prev_frame)
        self.btn_next.on_clicked(self.next_frame)
        self.btn_play.on_clicked(self.toggle_play)
        self.btn_reset.on_clicked(self.reset)
        self.btn_end.on_clicked(self.go_to_end)

        step_type = self.sim.frames[self.current]['type']
        self.fig.text(0.5, 0.058, f'Paso {self.current + 1}/{self.total}  |  {step_type.upper()}',
                      ha='center', va='center', fontsize=8, color=DIM_TEXT, family='monospace')

        self.fig.canvas.draw_idle()

    def next_frame(self, event=None):
        if self.current < self.total - 1:
            self.current += 1
            self.render_current()

    def prev_frame(self, event=None):
        if self.current > 0:
            self.current -= 1
            self.render_current()

    def reset(self, event=None):
        self.playing = False
        if self.timer:
            self.timer.stop()
            self.timer = None
        self.current = 0
        self.render_current()

    def go_to_end(self, event=None):
        self.playing = False
        if self.timer:
            self.timer.stop()
            self.timer = None
        self.current = self.total - 1
        self.render_current()

    def toggle_play(self, event=None):
        if self.playing:
            self.playing = False
            if self.timer:
                self.timer.stop()
                self.timer = None
            self.render_current()
        else:
            self.playing = True
            self.render_current()
            self.timer = self.fig.canvas.new_timer(interval=2500)
            self.timer.add_callback(self.auto_step)
            self.timer.start()

    def auto_step(self):
        if self.playing and self.current < self.total - 1:
            self.current += 1
            self.render_current()
        elif self.current >= self.total - 1:
            self.playing = False
            if self.timer:
                self.timer.stop()
                self.timer = None
            self.render_current()

    def on_key(self, event):
        if event.key == 'right':
            self.next_frame()
        elif event.key == 'left':
            self.prev_frame()
        elif event.key == ' ':
            self.toggle_play()
        elif event.key == 'home':
            self.reset()
        elif event.key == 'end':
            self.go_to_end()


def main():
    random.seed(42)
    np.random.seed(42)

    num_data = random.randint(1, 30)
    data = [round(random.uniform(0, 1), 4) for _ in range(num_data)]

    setup_style()
    sim = GASimulation(data)

    fig = plt.figure(figsize=(12, 7))
    app = InteractiveGA(sim, fig)

    plt.show()


if __name__ == '__main__':
    main()
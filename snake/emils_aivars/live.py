"""Animēta Q-learning demonstrācija."""
import random
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, RadioButtons
import numpy as np
from common import MAPS, environment, learn_step


def main():
    plt.ion()
    fig, (board, graph) = plt.subplots(1, 2, figsize=(11,6))
    fig.subplots_adjust(bottom=.24, left=.08, right=.95)
    speed = Slider(fig.add_axes([.32,.08,.54,.035]), 'Soļi kadrā', 1, 400, valinit=100, valstep=1)
    choice = RadioButtons(fig.add_axes([.04,.02,.20,.18]), MAPS)
    rng = random.Random(42)
    table, scores = {}, []
    name = choice.value_selected
    env = environment(name, 1042)
    def reset_map(label):
        nonlocal name, env, table, scores, rng
        name = label
        env = environment(name,1042)
        table, scores = {}, []
        rng = random.Random(42)
    choice.on_clicked(reset_map)
    while plt.fignum_exists(fig.number):
        if len(scores) < 1000:
            for _ in range(int(speed.val)):
                epsilon = max(.04, .8 * .993**len(scores))
                if learn_step(env,table,rng,epsilon):
                    scores.append(env.score)
                    env = environment(name,1042+len(scores))
                    if len(scores) == 1000:
                        break
        view = env.view()
        image = np.zeros((view.height,view.width))
        for cell in view.walls: image[cell] = 1
        for cell in view.snake: image[cell] = 2
        image[view.snake[0]] = 3
        if view.food is not None: image[view.food] = 4
        board.clear(); board.imshow(image,vmin=0,vmax=4,cmap='viridis'); board.set_axis_off()
        board.set_title(f'Spēle {min(len(scores)+1,1000)} | ε={max(.04,.8*.993**len(scores)):.2f}\nLabākais: {max(scores,default=0)} | Āboli: {env.score}')
        graph.clear(); graph.plot(scores,alpha=.35,label='Āboli')
        if len(scores)>=20: graph.plot(np.arange(19,len(scores)),np.convolve(scores,np.ones(20)/20,'valid'),label='Vidējais (20)')
        graph.set(xlabel='Spēle',ylabel='Āboli',title='Mācīšanās līkne'); graph.legend(loc='upper left')
        fig.canvas.draw_idle(); plt.pause(.04)


if __name__ == '__main__':
    main()

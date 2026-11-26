"""
Dino NEAT — нейроэволюция для Chrome Dino (t-rex-runner).

Вместо табличного Q-обучения здесь эволюционирует **нейронная сеть** по
алгоритму NEAT (NeuroEvolution of Augmenting Topologies): генетика меняет И
веса, И топологию. Популяция динозавров оценивается ОДНОВРЕМЕННО через
asyncio + Playwright async — каждый в своей вкладке браузера.

Что делает программа:
    1. Создаёт популяцию нейросетей (7 входов -> 3 выхода, старт без скрытых
       узлов; NEAT сам наращивает топологию).
    2. Каждое поколение: все сети играют параллельно. Фитнес = средняя реальная
       дистанция (runner.distanceRan) за несколько эпизодов МИНУС небольшой
       штраф за бессмысленные прыжки. Мульти-оценка убирает «шум удачи» —
       раньше лучший геном выбирался по одному случайному заезду.
    3. Лучшие особи (элитизм=2) переходят в следующее поколение без изменений.
    4. Лучшая сеть за весь прогон сохраняется в best_genome.pkl.
    5. --play: грузит лучшую сеть и играет одним динозавром, печатает
       распределение действий (для диагностики — не «всегда прыгает ли»).
    6. --cat: перескинивает динозавра в кота (патчит отрисовку, хитбокс цел).

Входы сети (8):
    1) gap          — просвет в пикселях от носа динозавра до БЛИЖАЙШЕГО
                      ПРЕПЯТСТВИЯ ВПЕРЕДИ (не obstacles[0], который может быть
                      уже пройденным!). /600, 1.0 = далеко / нет
    2) rel_y        — (yPos препятствия - yPos динозавра)/75, [-1..1].
                      <0 — препятствие выше головы (высокая птица),
                      ~0 — на уровне корпуса (средняя птица),
                      >0 — у земли (кактус, низкая птица)
    3) obs_width    — ширина препятствия /80
    4) speed        — скорость игры /15
    5) dino_h       — высота динозавра над землёй /75 (0 = на земле, 1 = пик)
    6) is_bird      — 1.0 если птеродактель, иначе 0.0
    7) delta_gap    — скорость сближения (prev-gap)/30, [-1..1]
    8) jumping      — 1.0, пока динозавр в воздухе
Выходы (argmax): 0 = ничего, 1 = прыжок, 2 = пригнуть.

Высоты птеродактиля в игре (index.js, Obstacle.types): yPos 100 — низкая
(нужен ПРЫЖОК, присед не спасает), 75 — средняя (нужен ПРИСЕД), 50 — высокая
(пролетает над динозавром, делать ничего не нужно). Три высоты равновероятны.

ВАЖНО про птиц и скорость: в самой игре птеродактили спавнятся только при
currentSpeed >= 8.5 (Obstacle.types[2].minSpeed), а игра стартует со скоростью
6 и разгоняется +0.001/кадр — то есть птицы появлялись лишь через ~42 секунды
непрерывного выживания. Поэтому по умолчанию используется --start-speed 8.6:
после каждого старта скорость поднимается до 8.6 и птицы идут с первых
препятствий. Иначе сеть физически не видит птиц и учиться ей не на чем.

Зависимости: neat-python (pip install neat-python), playwright, numpy.
Запуск:
    python dino_neat.py                       # эволюция, 50 поколений, 3 оценки/особь
    python dino_neat.py --evals 1             # быстро (одна оценка — больше шума)
    python dino_neat.py --headless            # без окна браузера
    python dino_neat.py --play                # играть лучшей сетью
    python dino_neat.py --play --cat          # играть котом
    python dino_neat.py --play --start-speed 8.6   # сразу с птицами
"""

import argparse #CLI
import asyncio #
import copy #
import os #с операционной системой
import pickle #сохраняет геномы
import signal #сохраняет лучшую сеть
import sys #
import time #

import numpy as np #из трёх выходов сети выбрать действие.
import neat #Реализация NEAT: Config (парсит config_neat.txt), 
#Population, DefaultGenome (гены узлов/связей), FeedForwardNetwork (фенотип с activate), reporters, reproduction/species/stagnation.
from playwright.async_api import async_playwright, Error as PlaywrightError

GAME_URL = "https://wayou.github.io/t-rex-runner/"

# Стартовая скорость игры. В самой игре птеродактили доступны только при
# currentSpeed >= 8.5, а старт идёт с 6 -> без подъёма скорости сеть не видит
# птиц первые ~42 секунды выживания (и почти никогда не учится на них).
START_SPEED = 8.6

# Бонус к фитнесу за каждого пройденного птеродактиля (см. evolve_async).
BIRD_BONUS = 250.0
# Минимальное удержание приседа: чтобы одно решение «пригнуться» реально
# накрывало пролетающую птицу, а не мигало каждый шаг.
DUCK_MIN_HOLD = 0.12

# Конфиг NEAT лежит рядом со скриптом; если нет — в текущей папке.
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.path.join(_SCRIPT_DIR, "config_neat.txt")
if not os.path.exists(CONFIG_PATH):
    CONFIG_PATH = "config_neat.txt"
MODEL_PATH = os.path.join(_SCRIPT_DIR, "best_genome.pkl")
if not os.path.exists(MODEL_PATH):
    MODEL_PATH = "best_genome.pkl"


# ---------------------------------------------------------------------------
# Рескин динозавра в кота
# ---------------------------------------------------------------------------
# Игра рисует динозавра в Trex.prototype.draw через canvasCtx.drawImage из
# спрайта (index.js:1721). Хитбокс считается ОТДЕЛЬНО (tRexCollisionBoxes,
# index.js:1166) по xPos/yPos/config — он не зависит от того, что мы рисуем.
# Поэтому можно безопасно подменить draw на свою функцию: коллизии и физика
# прыжка останутся прежними, поменяется только картинка.
#
# Патчим инстанс (а не прототип), потому что класс Trex скрыт в IIFE исходника
# и недоступен снаружи. window.Runner.instance_.tRex — глобально доступен
# всегда. Флаг __catPatched защищает от повторного патча.
#
# ВСЁ тело draw обёрнуто в try/catch: ошибка отрисовки никогда не должна рвать
# игровой цикл (RAF) — иначе игра зависнет и динозавр застынет.
CAT_RESKIN_JS = r"""
(() => {
  function __patchCatRunner() {
    var r = window.Runner && window.Runner.instance_;
    if (!r || !r.tRex) return false;
    if (r.tRex.__catPatched) return true;
    r.tRex.__catPatched = true;

    r.tRex.draw = function(x, y) {
      try {
        var ctx = this.canvasCtx;
        var X = this.xPos, Y = this.yPos;
        var W = this.config.WIDTH, H = this.config.HEIGHT;
        var duck = this.ducking;
        var onGround = (this.groundYPos - this.yPos) < 2;
        var frame = this.currentFrame || 0;
        var crashed = window.Runner && window.Runner.instance_ &&
                      window.Runner.instance_.crashed;

        var fur = '#F4A23C', furDark = '#C9761A', belly = '#FCE7C8',
            pink = '#E5899B', black = '#2E2218';

        function ear(cx, cy, s) {
          ctx.beginPath();
          ctx.moveTo(cx - s*0.6, cy); ctx.lineTo(cx, cy - s*1.3);
          ctx.lineTo(cx + s*0.6, cy); ctx.closePath();
          ctx.fillStyle = fur; ctx.fill();
          ctx.beginPath();
          ctx.moveTo(cx - s*0.3, cy - s*0.1); ctx.lineTo(cx, cy - s*0.85);
          ctx.lineTo(cx + s*0.3, cy - s*0.1); ctx.closePath();
          ctx.fillStyle = pink; ctx.fill();
        }
        function leg(lx, ly, len) {
          ctx.fillStyle = furDark; ctx.fillRect(lx - 2, ly, 4, len);
        }
        function eye(ex, ey, rad) {
          if (crashed) {
            ctx.strokeStyle = black; ctx.lineWidth = 2;
            ctx.beginPath();
            ctx.moveTo(ex - rad, ey - rad); ctx.lineTo(ex + rad, ey + rad);
            ctx.moveTo(ex + rad, ey - rad); ctx.lineTo(ex - rad, ey + rad);
            ctx.stroke();
          } else {
            ctx.fillStyle = black;
            ctx.beginPath(); ctx.arc(ex, ey, rad, 0, Math.PI*2); ctx.fill();
            ctx.fillStyle = '#fff';
            ctx.beginPath(); ctx.arc(ex + rad*0.35, ey - rad*0.35, rad*0.4, 0, Math.PI*2); ctx.fill();
          }
        }
        function whiskers(hx, hy) {
          ctx.strokeStyle = '#fff'; ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.moveTo(hx, hy); ctx.lineTo(hx + 9, hy - 1);
          ctx.moveTo(hx, hy + 2); ctx.lineTo(hx + 9, hy + 3);
          ctx.stroke();
        }
        function nose(hx, hy) {
          ctx.fillStyle = pink;
          ctx.beginPath();
          ctx.moveTo(hx, hy); ctx.lineTo(hx + 5, hy + 3); ctx.lineTo(hx, hy + 5);
          ctx.closePath(); ctx.fill();
        }

        ctx.save();
        ctx.lineCap = 'round';

        if (duck) {
          var by = Y + H * 0.55;
          ctx.fillStyle = fur;
          ctx.beginPath(); ctx.ellipse(X + W*0.45, by, W*0.46, H*0.20, 0, 0, Math.PI*2); ctx.fill();
          ctx.fillStyle = belly;
          ctx.beginPath(); ctx.ellipse(X + W*0.50, by + H*0.06, W*0.32, H*0.10, 0, 0, Math.PI*2); ctx.fill();
          var hx = X + W*0.82, hy = by - H*0.02;
          ctx.fillStyle = fur;
          ctx.beginPath(); ctx.arc(hx, hy, H*0.17, 0, Math.PI*2); ctx.fill();
          ear(hx - H*0.10, hy - H*0.13, H*0.12);
          ear(hx + H*0.08, hy - H*0.13, H*0.12);
          leg(X + W*0.20, by, H*0.16);
          leg(X + W*0.34, by, H*0.14);
          leg(X + W*0.58, by, H*0.16);
          leg(X + W*0.72, by, H*0.14);
          ctx.strokeStyle = fur; ctx.lineWidth = 5;
          ctx.beginPath(); ctx.moveTo(X + W*0.06, by);
          ctx.quadraticCurveTo(X - W*0.04, by - H*0.04, X - W*0.01, by - H*0.16); ctx.stroke();
          eye(hx + H*0.05, hy - H*0.01, 2.0);
          nose(hx + H*0.13, hy + H*0.01);
          whiskers(hx + H*0.10, hy + H*0.04);
        } else {
          var bcx = X + W*0.42, bcy = Y + H*0.58;
          var wag = (frame % 2 === 0) ? 1 : -1;
          ctx.strokeStyle = fur; ctx.lineWidth = 5;
          ctx.beginPath(); ctx.moveTo(X + W*0.08, bcy);
          ctx.quadraticCurveTo(X - W*0.03, bcy - H*0.14, X + W*0.02, bcy - H*0.30 - wag*3);
          ctx.stroke();
          ctx.fillStyle = fur;
          ctx.beginPath(); ctx.ellipse(bcx, bcy, W*0.36, H*0.26, 0, 0, Math.PI*2); ctx.fill();
          ctx.strokeStyle = furDark; ctx.lineWidth = 2;
          for (var i = -1; i <= 1; i++) {
            ctx.beginPath(); ctx.moveTo(bcx + i*6, bcy - H*0.18);
            ctx.lineTo(bcx + i*6, bcy + H*0.18); ctx.stroke();
          }
          ctx.fillStyle = belly;
          ctx.beginPath(); ctx.ellipse(bcx + W*0.05, bcy + H*0.08, W*0.22, H*0.13, 0, 0, Math.PI*2); ctx.fill();
          var hx = X + W*0.78, hy = Y + H*0.34;
          ctx.fillStyle = fur;
          ctx.beginPath(); ctx.arc(hx, hy, H*0.22, 0, Math.PI*2); ctx.fill();
          ear(hx - H*0.14, hy - H*0.16, H*0.13);
          ear(hx + H*0.10, hy - H*0.16, H*0.13);
          var legY = bcy + H*0.16;
          var ph = (frame % 2 === 0);
          if (onGround) {
            leg(X + W*0.18, legY, ph ? H*0.26 : H*0.18);
            leg(X + W*0.30, legY, ph ? H*0.18 : H*0.26);
            leg(X + W*0.55, legY, ph ? H*0.18 : H*0.26);
            leg(X + W*0.66, legY, ph ? H*0.26 : H*0.18);
          } else {
            leg(X + W*0.22, legY, H*0.10);
            leg(X + W*0.34, legY, H*0.08);
            leg(X + W*0.55, legY, H*0.08);
            leg(X + W*0.66, legY, H*0.10);
          }
          eye(hx + H*0.06, hy - H*0.02, 2.3);
          nose(hx + H*0.15, hy + H*0.02);
          whiskers(hx + H*0.10, hy + H*0.06);
        }
        ctx.restore();
      } catch (e) { /* never break the game loop over a draw error */ }
    };
    return true;
  }
  function __tryPatch() {
    if (!__patchCatRunner()) setTimeout(__tryPatch, 60);
  }
  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', __tryPatch);
  } else {
    __tryPatch();
  }
  window.addEventListener('load', __tryPatch);
})();
"""


# ---------------------------------------------------------------------------
# Безопасная остановка (флаг по сигналу, как в dino.py)
# ---------------------------------------------------------------------------
_stop_requested = False


def _request_stop(signum, frame):
    global _stop_requested
    _stop_requested = True
    print(f"\n[сигнал {signum}] останавливаемся, сохраняем лучшую сеть...")


# ---------------------------------------------------------------------------
# Чтение состояния игры (JavaScript выполняется в браузере)
# ---------------------------------------------------------------------------
# window.Runner.instance_ — глобальный объект игры. distanceRan — реальная
# дистанция (счёт).
#
# ВАЖНО про выбор препятствия: в игре препятствие живёт в horizon.obstacles,
# пока его правый край не уедет за x=0 (isVisible: xPos+width>0, index.js:1442).
# Динозавр стоит на xPos~50, поэтому obstacles[0] (самый левый = самый старый)
# ПОСЛЕ того как динозавр его прошёл, ещё долго висит в массиве с xPos<0 — и
# distance = o.xPos-dino.xPos уходила в минус (clamped 0). Сеть видела
# «препятствие вплотную», когда его уже не было. Фикс: берём ПЕРВОЕ
# препятствие, чей правый край ещё впереди динозавра.
#
# Каждому препятствию при первом наблюдении проставляется __id (метка на
# объекте, игра её не читает) — по нему Python считает уникальных пройденных
# птеродактилей и запоминает, о какое препятствие разбился динозавр.
_READ_STATE_JS = """
() => {
    const runner = window.Runner && window.Runner.instance_;
    if (!runner) return { status: 'NO_RUNNER' };
    const dino = runner.tRex;
    const obstacles = (runner.horizon && runner.horizon.obstacles) || [];

    // Метки для подсчёта уникальных препятствий. Живут на самих объектах.
    if (!runner.__idSeq) runner.__idSeq = 1;
    for (let i = 0; i < obstacles.length; i++) {
        const o = obstacles[i];
        if (o && o.__id === undefined) o.__id = runner.__idSeq++;
    }
    const typeOf = (o) => (o && o.typeConfig && o.typeConfig.type) || null;

    if (runner.crashed) {
        // checkForCollision смотрит только obstacles[0] — оно и убило.
        const killer = obstacles.length ? obstacles[0] : null;
        return {
            status: 'DEAD',
            distanceRan: runner.distanceRan || 0,
            death: killer ? { id: killer.__id, type: typeOf(killer),
                              xPos: killer.xPos, yPos: killer.yPos,
                              width: killer.width } : null
        };
    }
    if (!runner.playing) {
        return { status: 'NOT_PLAYING', distanceRan: runner.distanceRan || 0 };
    }

    const dinoX = dino.xPos, dinoY = dino.yPos;
    const dinoW = (dino.config && dino.config.WIDTH) || 44;
    // Ближайшее препятствие ВПЕРЕДИ динозавра (правый край ещё не прошёл dino).
    const ahead = obstacles.find(o => o.xPos + o.width > dinoX);

    // Птеродактили, которые уже позади динозавра (для статистики).
    const passedBirds = [];
    for (let i = 0; i < obstacles.length; i++) {
        const o = obstacles[i];
        if (typeOf(o) === 'PTERODACTYL' && o.xPos + o.width < dinoX) {
            passedBirds.push(o.__id);
        }
    }

    return {
        status: 'OK',
        speed: runner.currentSpeed || 0,
        distanceRan: runner.distanceRan || 0,
        dinoX: dinoX,
        dinoY: dinoY,
        dinoW: dinoW,
        groundY: dino.groundYPos || 93,
        jumping: !!dino.jumping,
        ducking: !!dino.ducking,
        passedBirds: passedBirds,
        obs: ahead ? {
            id: ahead.__id,
            type: typeOf(ahead),
            xPos: ahead.xPos,
            yPos: ahead.yPos,
            width: ahead.width,
            gap: ahead.xPos - (dinoX + dinoW)
        } : null
    };
}
"""

# Поднять скорость игры до START_SPEED, чтобы птеродактили спавнились сразу.
# Скорость сбрасывается в Runner.restart(), поэтому инжектим после каждого
# старта/рестарта (start_game_async).
_INJECT_SPEED_JS = """
(spd) => {
    const runner = window.Runner && window.Runner.instance_;
    if (!runner || !runner.playing) return false;
    runner.currentSpeed = Math.max(runner.currentSpeed || 0, spd);
    return runner.currentSpeed;
}
"""


def normalize_inputs(res, prev_gap=None):
    """8 нормализованных входов (см. заголовок модуля).

    prev_gap — просвет на предыдущем шаге, для delta_gap (скорость сближения).
    delta > 0 => приближается (пора реагировать); < 0 => удаляется/прошло.
    """
    obs = res.get("obs") or {}
    speed = float(res.get("speed", 0) or 0)
    dino_y = float(res.get("dinoY", 93) or 93)
    ground_y = float(res.get("groundY", 93) or 93)
    dino_h = ground_y - dino_y  # 0 на земле, растёт в прыжке

    if obs:
        gap = float(obs.get("gap", 1000) or 1000)
        obs_y = float(obs.get("yPos", 0) or 0)
        obs_w = float(obs.get("width", 0) or 0)
        type_name = str(obs.get("type") or "")
        rel_y = (obs_y - dino_y) / 75.0
    else:
        gap, obs_w, rel_y, type_name = 1000.0, 0.0, 0.0, ""

    is_bird = 1.0 if "PTERODACTYL" in type_name.upper() else 0.0
    if prev_gap is None or not obs:
        # Когда впереди ничего нет, «скорость сближения» смысла не имеет:
        # после прохода препятствия просвет прыгает в 1000 и давал бы -1.
        delta = 0.0
    else:
        delta = (prev_gap - gap) / 30.0

    def clip(v, lo, hi):
        return min(max(v, lo), hi)

    return [
        clip(gap, 0.0, 600.0) / 600.0,      # 1) просвет до препятствия
        clip(rel_y, -1.0, 1.0),             # 2) высота препятствия относительно dino
        clip(obs_w, 0.0, 80.0) / 80.0,      # 3) ширина препятствия
        clip(speed, 0.0, 15.0) / 15.0,      # 4) скорость игры
        clip(dino_h, 0.0, 75.0) / 75.0,     # 5) высота динозавра над землёй
        is_bird,                            # 6) птеродактель?
        clip(delta, -1.0, 1.0),             # 7) скорость сближения
        1.0 if res.get("jumping") else 0.0,  # 8) в воздухе?
    ]


# ---------------------------------------------------------------------------
# Взаимодействие с игрой (async)
# ---------------------------------------------------------------------------
async def start_game_async(page, max_attempts=6, start_speed=START_SPEED):
    """Стартуем/перезапускаем игру нажатием Space, с повторными попытками.

    После старта поднимаем текущую скорость до start_speed: иначе
    птеродактили (minSpeed 8.5 в самой игре) не спавнятся первые ~42 секунды.
    """
    for _ in range(max_attempts):
        if _stop_requested:
            return False
        await page.keyboard.press("Space")
        await asyncio.sleep(0.5)
        res = await page.evaluate(_READ_STATE_JS)
        if res.get("status") == "OK":
            if start_speed:
                try:
                    await page.evaluate(_INJECT_SPEED_JS, float(start_speed))
                except Exception:
                    pass
            return True
    return False


async def run_game_async(page, net, max_steps, step_delay,
                         start_speed=START_SPEED):
    """Один динозавр играет до краха или лимита шагов.

    Возвращает словарь статистики:
      distance_ran  — реальная дистанция игры (основа фитнеса);
      steps         — число шагов;
      idle/jumps/ducks — счётчики действий;
      useless_jumps — прыжки, когда ближайшее препятствие далеко (>400px);
      useless_ducks — приседания, когда птицы рядом нет;
      birds_met     — сколько РАЗНЫХ птеродактилей попало в поле зрения;
      birds_passed  — сколько РАЗНЫХ птеродактилей прошло мимо;
      death_type    — тип препятствия, о которое разбился (или None);
      death_y       — yPos этого препятствия (высота птицы).
    """
    empty = {"distance_ran": 0.0, "steps": 0, "idle": 0, "jumps": 0,
             "ducks": 0, "useless_jumps": 0, "useless_ducks": 0,
             "birds_met": 0, "birds_passed": 0, "death_type": None,
             "death_y": None}
    if not await start_game_async(page, start_speed=start_speed):
        return empty

    steps = 0
    prev_gap = None
    last_distance_ran = 0.0
    idle = jumps = ducks = useless_jumps = useless_ducks = 0
    death_type = death_y = None
    met_birds, passed_birds = set(), set()
    duck_down = False
    duck_hold_until = 0.0

    async def release_duck():
        nonlocal duck_down
        if duck_down:
            try:
                await page.keyboard.up("ArrowDown")
            except Exception:
                pass
            duck_down = False

    for _ in range(max_steps):
        if _stop_requested:
            break
        res = await page.evaluate(_READ_STATE_JS)
        status = res.get("status")
        if status == "DEAD":
            death = res.get("death") or {}
            death_type = death.get("type")
            death_y = death.get("yPos")
            last_distance_ran = float(res.get("distanceRan", 0) or 0)
            break
        if status != "OK":
            await asyncio.sleep(0.05)
            continue

        obs = res.get("obs") or {}
        gap = float(obs.get("gap", 1000) or 1000) if obs else 1000.0
        type_name = str(obs.get("type") or "").upper()
        is_bird = "PTERODACTYL" in type_name
        # Высокая птица (yPos ~50) пролетает над динозавром — присед не нужен.
        bird_threat = is_bird and float(obs.get("yPos", 0) or 0) >= 60.0
        if is_bird and obs.get("id") is not None:
            met_birds.add(obs["id"])
        for bid in (res.get("passedBirds") or []):
            passed_birds.add(bid)

        last_distance_ran = float(res.get("distanceRan", 0) or 0)
        inputs = normalize_inputs(res, prev_gap)
        action = int(np.argmax(net.activate(inputs)))
        now = time.monotonic()

        if action == 1:  # прыжок
            # Игра игнорирует Space, пока зажата стрелка вниз: отпускаем присед.
            await release_duck()
            await page.keyboard.press("Space")
            jumps += 1
            # Прыжок, когда ничего рядом нет (>400px) — бессмысленный.
            if gap > 400:
                useless_jumps += 1
        elif action == 2:  # пригнуться
            if not duck_down:
                await page.keyboard.down("ArrowDown")
                duck_down = True
                duck_hold_until = now + DUCK_MIN_HOLD
            ducks += 1
            if not bird_threat:
                useless_ducks += 1
        else:  # ничего
            idle += 1
            if duck_down and now >= duck_hold_until:
                await release_duck()

        await asyncio.sleep(step_delay)
        prev_gap = gap
        steps += 1

    await release_duck()

    # Точная финальная дистанция на момент краха/останова.
    try:
        final = await page.evaluate(
            "() => (window.Runner && window.Runner.instance_) ? "
            "(window.Runner.instance_.distanceRan || 0) : 0")
        last_distance_ran = max(last_distance_ran, float(final))
    except Exception:
        pass

    return {"distance_ran": last_distance_ran, "steps": steps, "idle": idle,
            "jumps": jumps, "ducks": ducks, "useless_jumps": useless_jumps,
            "useless_ducks": useless_ducks, "birds_met": len(met_birds),
            "birds_passed": len(passed_birds), "death_type": death_type,
            "death_y": death_y}


# ---------------------------------------------------------------------------
# Сохранение / загрузка лучшей сети
# ---------------------------------------------------------------------------
def save_genome(genome, path):
    with open(path, "wb") as f:
        pickle.dump(genome, f)
    print(f"Лучшая сеть сохранена: {path}")


def load_genome(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def genome_input_count(genome):
    """Сколько входных узлов реально в геноме.

    В этой версии neat-python входные узлы не хранятся в genome.nodes (там
    только скрытые и выходные), поэтому считаем по связям: ключи входов
    отрицательные (-1..-num_inputs). len(net.input_nodes) не годится: он
    строится из ТЕКУЩЕГО конфига и всегда равен num_inputs.
    """
    neg = [k[0] for k in genome.connections if k[0] < 0]
    return -min(neg) if neg else 0


def migrate_model(model_path, cfg):
    """Отложить сохранённую сеть, если она не совместима с текущим конфигом.

    После перехода с 7 входов на 8 старый best_genome.pkl бесполезен.
    Переименовываем в *.old, чтобы обучение началось с чистого листа, а старый
    файл не потерялся.
    """
    if not os.path.exists(model_path):
        return
    try:
        n_in = genome_input_count(load_genome(model_path))
    except Exception:
        n_in = -1
    want = cfg.genome_config.num_inputs
    if n_in <= 0 or n_in == want:
        return
    backup = model_path + ".old"
    try:
        os.replace(model_path, backup)
        print(f"Старая сеть ({n_in} входов) несовместима с конфигом "
              f"({want} входов) — отложена в {backup}")
    except OSError as e:
        print(f"Не удалось отложить старую сеть {model_path}: {e}")


# ---------------------------------------------------------------------------
# Эволюция (ручной async-цикл, реплика neat.Population.run)
# ---------------------------------------------------------------------------
def _print_bird_stats(met, passed, deaths):
    """Диагностика по птеродактилям за поколение (по всем эпизодам).

    met/passed — списки чисел (по эпизодам), deaths — список (type, yPos).
    Без этой строки невозможно понять, учится ли сеть вообще на птицах.
    """
    total_met = sum(met)
    total_passed = sum(passed)
    low = mid = high = cactus = none = 0
    for item in deaths:
        kind, y = item if isinstance(item, tuple) else (item, None)
        if not kind:
            none += 1  # эпизод закончился по лимиту шагов, а не крахом
            continue
        if "PTERODACTYL" not in str(kind).upper():
            cactus += 1
            continue
        if y is None:
            mid += 1
        elif y >= 90:
            low += 1
        elif y >= 65:
            mid += 1
        else:
            high += 1
    print(f"  птиц: встречено {total_met}, пройдено {total_passed} | "
          f"смертей: кактусы {cactus}, птицы {low + mid + high} "
          f"(низкая {low}, средняя {mid}, высокая {high}), "
          f"не разбились {none} из {len(deaths)} эпизодов")


async def evolve_async(cfg, n_generations, n_workers, headless,
                       max_steps, step_delay, model_path, cat=False, evals=3,
                       start_speed=START_SPEED):
    migrate_model(model_path, cfg)
    pop = neat.Population(cfg)
    pop.add_reporter(neat.StdOutReporter(True))
    pop.add_reporter(neat.StatisticsReporter())

    best_overall = None
    best_fit_overall = 0.0
    async with async_playwright() as p:
        try:
            browser = await p.chromium.launch(
                headless=headless,
                args=["--disable-gpu", "--disable-extensions", "--no-sandbox"],
            )
        except PlaywrightError as e:
            print(f"Не удалось запустить браузер: {e}")
            return None

        pages = []
        for i in range(n_workers):
            pg = await browser.new_page(viewport={"width": 800, "height": 600})
            if cat:
                await pg.add_init_script(CAT_RESKIN_JS)
            await pg.goto(GAME_URL, wait_until="domcontentloaded")
            await asyncio.sleep(1.0)
            pages.append(pg)
            print(f"  страница {i + 1}/{n_workers} готова")
        page_queue = asyncio.Queue()
        for pg in pages:
            page_queue.put_nowait(pg)

        for gen in range(n_generations):
            if _stop_requested:
                print("\nОстановка по сигналу — выходим из эволюции.")
                break

            pop.reporters.start_generation(pop.generation)
            items = list(pop.population.items())
            nets = {gid: neat.nn.FeedForwardNetwork.create(g, cfg)
                    for gid, g in items}

            async def _eval(gid, genome):
                pg = await page_queue.get()
                try:
                    try:
                        # Мульти-оценка: каждый геном играет evals эпизодов.
                        # fitness = средняя дистанция + бонус за пройденных
                        # птеродактилей - штраф за прыжки без причины.
                        dists, unns, passed = [], [], []
                        for _ in range(evals):
                            st = await run_game_async(
                                pg, nets[gid], max_steps, step_delay,
                                start_speed)
                            dists.append(st["distance_ran"])
                            unns.append(st["useless_jumps"])
                            passed.append(st["birds_passed"])
                            gen_birds_met.append(st["birds_met"])
                            gen_birds_passed.append(st["birds_passed"])
                            gen_deaths.append(
                                (st["death_type"], st["death_y"]))
                        mean_dist = sum(dists) / len(dists)
                        mean_unn = sum(unns) / len(unns)
                        mean_passed = sum(passed) / len(passed)
                        genome.fitness = float(mean_dist
                                               + BIRD_BONUS * mean_passed
                                               - 1.0 * mean_unn)
                    except Exception as e:
                        genome.fitness = 0.0
                        print(f"  genome {gid}: ошибка оценки {e} -> fitness=0")
                finally:
                    page_queue.put_nowait(pg)

            gen_birds_met, gen_birds_passed, gen_deaths = [], [], []
            await asyncio.gather(*[_eval(gid, g) for gid, g in items])

            best = max(
                (g for _, g in items),
                key=lambda g: g.fitness if g.fitness is not None else -1e18)
            # ВАЖНО: neat-python переносит элиту в новое поколение ТЕМ ЖЕ
            # объектом, и на следующей оценке его .fitness перезаписывается.
            # Поэтому «рекорд» храним копией + отдельным числом, иначе рекорд
            # мог «уменьшаться», а в best_genome.pkl попадал не лучший геном.
            best_fit = best.fitness or 0.0
            if best_overall is None or best_fit > best_fit_overall:
                best_overall = copy.deepcopy(best)
                best_fit_overall = best_fit
                save_genome(best_overall, model_path)
            if (pop.best_genome is None
                    or best_fit > (pop.best_genome.fitness or 0)):
                pop.best_genome = copy.deepcopy(best)
            pop.reporters.post_evaluate(cfg, pop.population, pop.species, best)

            print(f"  === поколение {pop.generation}: "
                  f"лучший фитнес={best_fit:.0f}, "
                  f"рекорд={best_fit_overall:.0f} "
                  f"(оценок/особь={evals}) ===")
            _print_bird_stats(gen_birds_met, gen_birds_passed, gen_deaths)

            try:
                pop.population = pop.reproduction.reproduce(
                    cfg, pop.species, cfg.pop_size, pop.generation)
            except Exception as e:
                print(f"Ошибка воспроизводства: {e}")
                break
            if not pop.species.species:
                print("Полное вымирание — останавливаемся.")
                break
            pop.species.speciate(cfg, pop.population, pop.generation)
            pop.reporters.end_generation(cfg, pop.population, pop.species)
            pop.generation += 1

        for pg in pages:
            try:
                await pg.close()
            except Exception:
                pass
        await browser.close()
        print("Браузер закрыт.")

    return best_overall


# ---------------------------------------------------------------------------
# Игра лучшей сетью (--play) с диагностикой
# ---------------------------------------------------------------------------
async def play_async(cfg, model_path, headless, max_steps, step_delay,
                     cat=False, start_speed=START_SPEED):
    if not os.path.exists(model_path):
        print(f"Нет сохранённой сети {model_path} — сначала обучите (без --play).")
        return
    genome = load_genome(model_path)
    n_in = genome_input_count(genome)
    if n_in != cfg.genome_config.num_inputs:
        print(f"Несовместимость: сеть обучена на {n_in} входах, "
              f"а конфиг требует {cfg.genome_config.num_inputs}. "
              f"Удали {model_path} и переобучи заново.")
        return
    net = neat.nn.FeedForwardNetwork.create(genome, cfg)

    print(f"Загружена лучшая сеть: узлов={len(genome.nodes)}, "
          f"связей={len(genome.connections)}, fitness={genome.fitness}, "
          f"входов={n_in}")

    async with async_playwright() as p:
        browser = await p.chromium.launch(
            headless=headless,
            args=["--disable-gpu", "--disable-extensions", "--no-sandbox"])
        page = await browser.new_page(viewport={"width": 800, "height": 600})
        if cat:
            await page.add_init_script(CAT_RESKIN_JS)
        await page.goto(GAME_URL, wait_until="domcontentloaded")
        await asyncio.sleep(1.0)
        st = await run_game_async(page, net, max_steps, step_delay, start_speed)
        total = st["idle"] + st["jumps"] + st["ducks"]
        print(f"\nСыграно: дистанция={st['distance_ran']:.0f}, шагов={st['steps']}")
        print(f"Действия: прыжков={st['jumps']} "
              f"({100*st['jumps']/max(total,1):.0f}%), "
              f"пригиваний={st['ducks']} "
              f"({100*st['ducks']/max(total,1):.0f}%), "
              f"простоев={st['idle']} "
              f"({100*st['idle']/max(total,1):.0f}%)")
        print(f"Птицы: встречено {st['birds_met']}, "
              f"пройдено {st['birds_passed']}")
        if st["death_type"]:
            print(f"Погиб о препятствие: {st['death_type']} "
                  f"(yPos={st['death_y']})")
            if "PTERODACTYL" in str(st["death_type"]).upper():
                y = st["death_y"]
                if y is not None and y >= 90:
                    print("  >>> Это НИЗКАЯ птица (yPos~100) — нужен прыжок.")
                elif y is not None and y >= 65:
                    print("  >>> Это СРЕДНЯЯ птица (yPos~75) — нужен присед.")
                else:
                    print("  >>> Это ВЫСОКАЯ птица (yPos~50) — её надо "
                          "пропускать, не прыгая в неё.")
        else:
            print("Эпизод закончился по лимиту шагов (не разбился).")
        if st["useless_jumps"]:
            print(f"Бессмысленных прыжков (без препятствия рядом): "
                  f"{st['useless_jumps']}")
        if st["ducks"] and st["useless_ducks"]:
            print(f"Приседаний без птицы рядом: {st['useless_ducks']}")
        if st["jumps"] > 0 and st["jumps"] / max(total, 1) > 0.6:
            print("  >>> Сеть прыгает >60% шагов — похоже на «всегда прыгает».")
        if not headless and not _stop_requested:
            try:
                input("\nНажми Enter, чтобы закрыть браузер...")
            except EOFError:
                pass
        await browser.close()
        print("Браузер закрыт.")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args():
    ap = argparse.ArgumentParser(
        description="Dino NEAT — нейроэволюция для Chrome Dino (async).")
    ap.add_argument("--play", action="store_true",
                    help="играть лучшей сохранённой сетью (без эволюции)")
    ap.add_argument("--headless", action="store_true",
                    help="запустить браузер без окна")
    ap.add_argument("--generations", type=int, default=50,
                    help="число поколений эволюции (по умолчанию 50)")
    ap.add_argument("--evals", type=int, default=3,
                    help="число оценок (эпизодов) на особь за поколение. "
                         "Больше -> меньше шума удачи, но дольше. По умолчанию 3.")
    ap.add_argument("--max-steps", type=int, default=1800,
                    help="лимит шагов в одной игре (по умолчанию 1800)")
    ap.add_argument("--step-delay", type=float, default=0.03,
                    help="пауза между шагами, секунды (частота решений). "
                         "По умолчанию 0.03 — при скорости 8.6 это точнее "
                         "для тайминга прыжка через низкую птицу.")
    ap.add_argument("--start-speed", type=float, default=START_SPEED,
                    help="скорость игры сразу после старта (по умолчанию 8.6). "
                         "Птеродактили в игре спавнятся только при speed>=8.5; "
                         "0 — не трогать скорость (птицы появятся через ~42 с).")
    ap.add_argument("--workers", type=int, default=None,
                    help="число одновременных вкладок (по умолчанию = min(pop_size, 16))")
    ap.add_argument("--cat", action="store_true",
                    help="перескинивать динозавра в кота")
    ap.add_argument("--config", type=str, default=CONFIG_PATH,
                    help="путь к конфигу NEAT")
    ap.add_argument("--model", type=str, default=MODEL_PATH,
                    help="путь к файлу лучшей сети (.pkl)")
    return ap.parse_args()


def main():
    args = parse_args()

    try:
        sys.stdout.reconfigure(line_buffering=True)
    except Exception:
        pass

    if not os.path.exists(args.config):
        print(f"Конфиг не найден: {args.config}")
        return

    cfg = neat.Config(neat.DefaultGenome, neat.DefaultReproduction,
                      neat.DefaultSpeciesSet, neat.DefaultStagnation, args.config)

    n_workers = args.workers if args.workers else min(cfg.pop_size, 16)
    print(f"Режим: {'ИГРА лучшей сетью' if args.play else 'ЭВОЛЮЦИЯ'}, "
          f"pop_size={cfg.pop_size}, workers={n_workers}, "
          f"generations={args.generations}, evals={args.evals}, "
          f"start_speed={args.start_speed}, step_delay={args.step_delay}, "
          f"max_steps={args.max_steps}, "
          f"headless={args.headless}, cat={args.cat}")
    if not args.play:
        print("Остановить: Ctrl+C — лучшая сеть сохранится автоматически.")

    global _stop_requested
    _stop_requested = False
    prev_int = signal.signal(signal.SIGINT, _request_stop)
    prev_term = signal.signal(signal.SIGTERM, _request_stop)
    try:
        if args.play:
            asyncio.run(play_async(cfg, args.model, args.headless,
                                   args.max_steps, args.step_delay, args.cat,
                                   args.start_speed))
        else:
            best = asyncio.run(evolve_async(
                cfg, args.generations, n_workers, args.headless,
                args.max_steps, args.step_delay, args.model, args.cat,
                args.evals, args.start_speed))
            if best is not None:
                print(f"\nГотово. Рекорд фитнеса "
                      f"(дистанция + бонус за птиц - штраф): {best.fitness:.0f}")
                print(f"Лучшая сеть: {args.model}")
            else:
                print("\nЭволюция не дала результата.")
    finally:
        signal.signal(signal.SIGINT, prev_int)
        signal.signal(signal.SIGTERM, prev_term)


if __name__ == "__main__":
    main()

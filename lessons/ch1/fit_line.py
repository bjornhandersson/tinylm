# Lesson 1.4: gradient descent, nudging numbers to make a loss go down.
#
# The map, before anything else:
# - A model has knobs: numbers we are free to set. Here there are two, w and b, in the line y = w·x + b. A
#   language model has millions. They are called parameters.
# - The loss L is how wrong the model is, as one number. Lower is better (lesson 0.4).
# - A knob's gradient is its sensitivity: how much L moves per nudge of that knob. Lessons 1.1 and 1.3 computed
#   it, by nudging and by backprop.
# - Training turns the knobs: each one a little against its gradient, so L goes down. Then again, many times.
#   That is gradient descent, and this lesson is where the knobs finally get turned.
#
# Think of it as a controller: each step's correction is the learning rate (the gain) times the gradient (the
# error signal). Too little gain and it crawls; too much and it overshoots, or goes unstable. (Strictly, w adds
# up those corrections step after step, so a control engineer would call the knob an integrator of the
# gradient. The analogy here is about the gain.)
import math

from tinylm.value import Value

# Five points, exactly on the line y = 2x + 1, so we know the answer the training should find: w = 2, b = 1.
POINTS = [(-1.0, -1.0), (0.0, 1.0), (1.0, 3.0), (2.0, 5.0), (3.0, 7.0)]


def loss_of(w, b, points):
    # The mean squared error: for every point, how far the line misses it (d), squared, then averaged.
    # Squared, so a miss above and a miss below both count, and a big miss costs much more than a small one.
    # (It is not lesson 0.4's surprise: that one scores probabilities, and comes back in chapter 2.)
    # d * d and × (1 / n), because Value has no ** or / yet. d is used twice, so backprop gives it 2d, as h = a + a
    # got 2 in lesson 1.3.
    total = 0
    for x, y in points:
        d = w * x + b - y
        total = total + d * d
    return total * (1 / len(points))


def train(points, lr, steps, w0=0.0, b0=0.0, zero_grad=True):
    # Gradient descent on the line. Returns one row per step, taken before that step's knob turn:
    # (step, w, b, w's gradient, b's gradient, loss), plus a last row with the knobs after the final turn.
    # Stops early if the loss blows up (a learning rate too high for these points), so nothing turns into inf.
    w, b = Value(w0, label="w"), Value(b0, label="b")  # the knobs: the same two Values for the whole training
    history = []
    for step in range(steps + 1):
        L = loss_of(w, b, points)  # a fresh graph every step, built on the same w and b
        if not math.isfinite(L.data) or (history and L.data > history[0][5] * 1e12):
            break
        # Zero the gradients first. In lesson 1.3 every expression was built from fresh Values, so their grads
        # started at 0. Here w and b live for the whole training, and backward() adds into grad (+=), so
        # without this line every step's gradient would pile on top of all the earlier ones.
        if zero_grad:
            w.grad = b.grad = 0.0
        L.backward()
        history.append((step, w.data, b.data, w.grad, b.grad, L.data))
        if step == steps:
            break
        # Turn each knob a little against its gradient. On .data, the plain number: w = w - lr * w.grad would
        # make w a new computed Value instead of a knob, and the graph would grow with every step.
        w.data -= lr * w.grad
        b.data -= lr * b.grad
    return history


def show_rows(history, steps_to_show):
    print(f"   {'step':>4}  {'w':>9}  {'b':>9}  {'w grad':>10}  {'b grad':>10}  {'loss':>10}")
    for step, w, b, gw, gb, L in history:
        if step in steps_to_show:
            print(f"   {step:4d}  {w:9.5g}  {b:9.5g}  {gw:10.4g}  {gb:10.4g}  {L:10.4g}")


if __name__ == "__main__":
    # 1. One step, by hand. Start with both knobs at 0: the line is flat, y = 0, and misses every point.
    print("1. One step, by hand. Points on y = 2x + 1; the line y = w·x + b starts at w = 0, b = 0.")
    (_, w, b, gw, gb, L0), (_, w1, b1, _, _, L1) = train(POINTS, 0.1, 1)
    print(f"   loss {L0:g}; w's gradient {gw:g}, b's gradient {gb:g}")
    print(f"   Both gradients are negative: raising w or b lowers the loss. So turn both up, by 0.1 × the gradient:")
    print(f"   w = {w:g} - 0.1 × ({gw:g}) = {w1:g},   b = {b:g} - 0.1 × ({gb:g}) = {b1:g}")
    print(f"   loss {L0:g} -> {L1:g}")
    assert L0 == 17 and abs(gw + 14) < 1e-9 and abs(gb + 6) < 1e-9 and abs(L1 - 1.72) < 1e-9

    # 2. The loop: the same step, 50 times. w heads for 2, b for 1, and the loss for 0.
    print("\n2. The loop: 50 steps, learning rate 0.1")
    history = train(POINTS, 0.1, 50)
    show_rows(history, {0, 1, 2, 3, 5, 10, 20, 30, 50})
    _, w, b, _, _, L = history[-1]
    assert abs(w - 2) < 1e-3 and abs(b - 1) < 1e-3 and L < 1e-6

    #    Without zeroing, each step's correction is the sum of every gradient so far, not just this step's: one
    #    more integrator in the loop. It keeps pushing after it has passed the answer, swings back and forth, and
    #    never settles (at step 200 the loss is still swinging between near 0 and about 20).
    print("\n   The same, without zeroing the gradients first: they pile up, and the loss swings.")
    show_rows(train(POINTS, 0.1, 10, zero_grad=False), {0, 1, 2, 3, 4, 10})

    # 3. The learning rate is the gain. Why there is a limit: hold b at 1 and look at w alone. How fast w's
    #    gradient changes per unit of w (lesson 1.1's "how fast the slope itself changes", the curvature of the
    #    loss bowl along w) is 2 × mean(x²) = 6 for these points. So w's gradient is 6 × its distance from the
    #    answer, a step moves w by lr × 6 × that distance, and the distance left is (1 - 6·lr) times what it
    #    was. Below lr = 1/6 that factor is between 0 and 1: w closes in without passing the answer. Between
    #    1/6 and 2/6 it is between -1 and 0: w jumps past the answer every step, by less each time. Above 2/6 it
    #    is below -1: every jump is bigger than the last, and w runs away. So the limit is 2 / curvature.
    #    With b moving too, the bowl has two directions instead of one: a steep one (curvature 6.83, a mix of w
    #    and b) and a gentle one (1.17). The steep one sets the limit, 2 / 6.83 = 0.29, and starts the zig-zag
    #    at 1 / 6.83 = 0.15. The gentle one sets the slow tail: the bend in the loss curve after step 4 at
    #    lr 0.1, and w's small overshoot there (2.026 at step 5) while b is still catching up.
    print("\n3. The learning rate is the gain: loss after 5, 20 and 50 steps")
    print(f"   {'lr':>5}  {'like a controller':<20}  {'step 5':>9}  {'step 20':>9}  {'step 50':>9}  {'w at 50':>9}")
    final = {}
    for lr, word in [(0.01, "crawls"), (0.1, "good"), (0.28, "overshoots"), (0.32, "unstable")]:
        h = train(POINTS, lr, 50)
        final[lr] = h[-1][5]
        print(f"   {lr:5g}  {word:<20}  {h[5][5]:9.3g}  {h[20][5]:9.3g}  {h[50][5]:9.3g}  {h[50][1]:9.3g}")
    # The check, from the real run: 0.28 still converges, 0.32 runs away.
    assert final[0.28] < 0.01 < 17 < final[0.32]
    path = [row[1] for row in train(POINTS, 0.28, 6)]
    print(f"\n   w at lr 0.28, step by step: {', '.join(f'{w:.2f}' for w in path)}: jumping past 2 every step, "
          "by less each time")
    # The check: the distance from 2 changes sign every step, and shrinks.
    gaps = [w - 2 for w in path]
    assert all(g1 * g2 < 0 and abs(g2) < abs(g1) for g1, g2 in zip(gaps, gaps[1:]))

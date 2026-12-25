# Lesson 1.1: the derivative by nudging, which way is downhill.
#
# Chapter 0 counted. From here on, models learn: they have numbers inside them (soon thousands, later millions),
# and training changes those numbers a little at a time until the loss from lesson 0.4 goes down. To know which
# way to change a number, we need one fact about it: if I nudge this number up a tiny bit, does the loss go up or
# down, and by how much? That fact is the derivative, or slope. This lesson estimates it the simplest way there
# is: nudge the number and watch what happens.


def f(x):
    # A small function to practise on. Its graph is a bowl: it falls, reaches one lowest point, and rises again.
    # The loss of a real model is also a function of its numbers, but of millions of them instead of one x.
    return 3 * x**2 - 4 * x + 5


def slope(f, x, h=0.001):
    # The derivative by nudging: move x by a tiny h and see how far f moves, per unit of nudge.
    # Rise over run, like the slope of a hill: if f goes up by 0.014 when x goes up by 0.001, the slope is 14.
    # Positive slope: f grows as x grows. Negative: f shrinks as x grows. Zero: f is flat right there.
    return (f(x + h) - f(x)) / h


def exact_slope(x):
    # Calculus gives the exact slope of this f: 6x - 4. It is here only to check that nudging gets it right:
    # only the checks below use it, and nothing else in this project will. Nudging works for any function, even
    # one we can't do calculus on by hand.
    return 6 * x - 4


def g(a, b, c):
    # A function of three inputs, a first taste of a model, whose loss depends on many numbers at once.
    return a * b + c


if __name__ == "__main__":
    # 1. The slope at a few points of the bowl.
    #    The nudged slope is a little off the exact one: it measures the average slope over the step from x to x + h,
    #    not the slope right at x. The slope of this bowl keeps rising as x grows (-10 at x = -1, +14 at
    #    x = 3), so the average over the step is a bit higher than the slope at its start: every nudged slope
    #    here is 3h = 0.003 too high. That is why the bottom, x = 2/3, prints 0.003 and not 0.
    print("1. The slope of f(x) = 3x² - 4x + 5, by nudging x by h = 0.001")
    print(f"   {'x':>6}  {'f(x)':>7}  {'slope':>8}  {'exact':>8}")
    for x in [-1, 0, 2 / 3, 2, 3]:
        s = slope(f, x)
        # The check: nudging must agree with calculus, within 0.01, a margin over the 0.003 explained above.
        assert abs(s - exact_slope(x)) < 0.01, (x, s)
        print(f"   {x:6.3f}  {f(x):7.3f}  {s:8.3f}  {exact_slope(x):8.3f}")

    # 2. Which way is downhill. At x = 3 the slope is +14: f rises as x grows. So to make f smaller, move x the
    #    other way. Here is one nudge each way to see it. (Doing this over and over is lesson 1.4.)
    x, step = 3, 0.01
    print(f"\n2. Which way is downhill, at x = {x} (slope {slope(f, x):+.3f})")
    print(f"   f({x})        = {f(x):.4f}")
    print(f"   f({x} + {step}) = {f(x + step):.4f}   nudged up, along the slope: f went up")
    print(f"   f({x} - {step}) = {f(x - step):.4f}   nudged down, against the slope: f went down")
    # The rule: to make f smaller, change x by a small amount in the opposite direction of its slope.
    down = x - step if slope(f, x) > 0 else x + step
    assert f(down) < f(x)

    # 3. How small should h be? The slope is the limit as h gets smaller and smaller, so smaller is better ...
    #    up to a point. A computer stores about 16 significant digits. When h is tiny, f(x + h) and f(x) agree in
    #    almost all of those digits, and subtracting them leaves only the last few, which are rounding noise.
    #    Dividing that noise by a tiny h makes it big. So the estimate gets better as h shrinks, then worse.
    #    h = 0.001 is far from the noise and close enough for us (off by 0.003); the most accurate h for this f
    #    is near 1e-8.
    print(f"\n3. How small should h be? The slope at x = 3 is exactly {exact_slope(3)}")
    print(f"   {'h':>7}  {'slope':>20}")
    for h in [1, 0.1, 0.001, 1e-6, 1e-8, 1e-10, 1e-13, 1e-15]:
        print(f"   {h:7.0e}  {slope(f, 3, h):20.15f}")

    # 4. Several inputs: nudge one at a time. g = a·b + c has three inputs, so it has three slopes, one per input,
    #    each found by nudging that input and holding the others still. Each says how much g moves per nudge of
    #    that one input. A model's loss has a slope like this for every one of its numbers, and training uses all
    #    of them. Nudging means one extra run of the model per number, which is far too slow for millions;
    #    lesson 1.3 gets all the slopes in one go, and checks itself against these.
    a, b, c = 2.0, -3.0, 10.0
    print(f"\n4. Several inputs: g = a·b + c at a = {a}, b = {b}, c = {c}, g = {g(a, b, c)}")
    da = slope(lambda a: g(a, b, c), a)
    db = slope(lambda b: g(a, b, c), b)
    dc = slope(lambda c: g(a, b, c), c)
    print(f"   slope with respect to a = {da:7.3f}   (nudge a, g moves by b per unit: b = {b})")
    print(f"   slope with respect to b = {db:7.3f}   (nudge b, g moves by a per unit: a = {a})")
    print(f"   slope with respect to c = {dc:7.3f}   (nudge c, g moves by exactly as much)")
    # The check: a nudge of a is multiplied by b, a nudge of c passes straight through.
    assert abs(da - b) < 1e-6 and abs(db - a) < 1e-6 and abs(dc - 1) < 1e-6

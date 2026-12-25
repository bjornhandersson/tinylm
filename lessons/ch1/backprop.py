# Lesson 1.3: backpropagation, the chain rule backwards through the graph.
#
# Lesson 1.1 found each input's slope by nudging it and running the whole function again: one extra run per
# input. Lesson 1.2 made every Value remember how it was made. This lesson uses that memory to get the slope of
# the result with respect to every Value in the graph, all at once, in one walk backwards from the result.
# The rules it needs (grad, SLOPES, order, backward) are in value.py.
#
# The chain rule, in one line: if L moves 2 per nudge of g, and g moves 3 per nudge of e, then L moves 2 × 3 = 6
# per nudge of e. Slopes multiply along a path. Backpropagation applies that from the result backwards, one
# operation at a time, so each Value's slope is built from the slope of the Value it feeds.
from tinylm.derivative import slope
from tinylm.value import Value, example, show, walk


def build_L(a, b, c, k):
    # Lesson 1.2's L = (a·b + c)·k, built from plain numbers into fresh Values. Fresh every time: backward()
    # adds into grad (+=), so running it twice on the same Values would add the slopes up twice.
    a, b, c, k = Value(a, label="a"), Value(b, label="b"), Value(c, label="c"), Value(k, label="k")
    e = a * b
    e.label = "e"
    g = e + c
    g.label = "g"
    L = g * k
    L.label = "L"
    return L


def build_h(a):
    # Lesson 1.2's h = a + a: one Value used twice by the same operation.
    a = Value(a, label="a")
    h = a + a
    h.label = "h"
    return h


def build_shared(a, b, c):
    # A computed Value used twice: f = a·b feeds both the + and the ×. In a network every neuron's output feeds
    # every neuron of the next layer (lesson 1.5), so this is the usual case there.
    a, b, c = Value(a, label="a"), Value(b, label="b"), Value(c, label="c")
    f = a * b
    f.label = "f"
    s = f + c
    s.label = "s"
    L = f * s
    L.label = "L"
    return L


def compare(build, numbers, h=1e-6):
    # Every input's slope two ways: by backpropagation, and by lesson 1.1's nudging. Prints a table and returns
    # the result Value (with its grads filled in) and the largest difference between the two ways.
    # build(**numbers) must build the expression from plain numbers into fresh Values, and is called once for
    # backward() and twice more per input for nudging.
    # h = 1e-6, not 1.1's 0.001: nudging is off by about h/2 times how fast the slope itself changes (lesson 1.1
    # part 1); with h = 1e-6 that shows only in the last digits of the nudging column.
    root = build(**numbers)
    root.backward()
    leaves = {v.label: v for v in walk(root)[0] if not v.inputs}
    print(f"   {'input':>6}  {'value':>8}  {'backprop':>10}  {'nudging':>12}  {'difference':>10}")
    worst = 0.0
    for name, x in numbers.items():
        grad = leaves[name].grad if name in leaves else 0.0  # an input the expression never uses has slope 0
        nudged = slope(lambda t: build(**{**numbers, name: t}).data, x, h)
        worst = max(worst, abs(grad - nudged))
        print(f"   {name:>6}  {x:8g}  {grad:10.4f}  {nudged:12.6f}  {abs(grad - nudged):10.1e}")
    return root, worst


if __name__ == "__main__":
    # 1. The chain rule by hand, on L = (a·b + c)·k. Start at L and walk back one operation at a time. Each
    #    Value's grad is its local slope (how much the one operation it feeds moves per nudge of it) times the
    #    grad of the Value it feeds (how much L moves per nudge of that one).
    L = example()
    g, k = L.inputs
    e, c = g.inputs
    a, b = e.inputs
    print(f"1. The chain rule by hand, on L = (a·b + c)·k = {L.data}, with a = {a.data}, b = {b.data}, "
          f"c = {c.data}, k = {k.data}")
    print(f"   {'Value':>5}  {'feeds':>5}  {'local slope':>22}  {'× grad of what it feeds':>24}  {'= grad':>7}")
    by_hand = {"L": 1.0}  # L moves 1 per nudge of L
    steps = [
        # (Value, the Value it feeds, why the local slope is what it is, the local slope)
        ("g", "L", "L = g·k, so k", k.data),
        ("k", "L", "L = g·k, so g", g.data),
        ("e", "g", "g = e + c, so 1", 1.0),
        ("c", "g", "g = e + c, so 1", 1.0),
        ("a", "e", "e = a·b, so b", b.data),
        ("b", "e", "e = a·b, so a", a.data),
    ]
    for name, feeds, why, local in steps:
        by_hand[name] = local * by_hand[feeds]
        print(f"   {name:>5}  {feeds:>5}  {why:>15} = {local:4g}  {by_hand[feeds]:24g}  {by_hand[name]:7g}")

    # backward() does exactly this, for every Value, in one walk. The check: it gets the same numbers.
    L.backward()
    for v in walk(L)[0]:
        assert v.grad == by_hand[v.label], (v.label, v.grad, by_hand[v.label])
    print("   L.backward() gets the same grad for all 7 Values.")

    # 2. Checked against nudging: every input's slope, by backprop (one walk) and by nudging (lesson 1.1).
    print("\n2. Backprop against nudging, for L = (a·b + c)·k")
    _, worst = compare(build_L, {"a": 2.0, "b": -3.0, "c": 10.0, "k": -2.0})
    assert worst < 1e-4

    # 3. A Value used in two places collects a share from each: that is why backward() adds (+=) and doesn't
    #    just set (=).
    #    h = a + a: each of the two edges from a hands it 1 × h.grad = 1. With = the second would overwrite the
    #    first and a.grad would be 1. With += it is 1 + 1 = 2, and nudging agrees: nudge a by 0.001 and h moves
    #    by 0.002.
    print("\n3. A Value used twice collects from both uses. h = a + a:")
    h, worst = compare(build_h, {"a": 2.0})
    assert worst < 1e-4 and h.inputs[0].grad == 2.0
    print("   With = instead of +=, the second edge would overwrite the first: a.grad = 1, not 2.")

    #    The same happens for a computed Value. In L = f·(f + c), with f = a·b, f feeds both the + and the ×,
    #    and its grad is the sum of what each hands it. backward() only hands f's grad on to a and b once both
    #    shares are in, because order() lists every Value before its inputs when read backwards.
    print("\n   A computed Value used twice. L = f·s, with f = a·b and s = f + c:")
    L, worst = compare(build_shared, {"a": 2.0, "b": -3.0, "c": 10.0})
    f, s = L.inputs
    print(f"   f.grad = {f.grad:g}: {s.data:g} from the × (the other side, s = {s.data:g}, times L.grad = 1)")
    print(f"                + {f.data:g} from the + (1 times s.grad, and s.grad = f = {f.data:g})")
    assert worst < 1e-4 and f.grad == s.data + f.data
    show(L, grads=True)

    # 4. The cost. Nudging needed one extra run of the whole expression per input (four for L); a model with a
    #    million numbers would need a million extra runs for every step of training. backward() visits each
    #    Value once, whatever the number of inputs: about the cost of one more run.
    print("\n4. Nudging: one extra run per input. Backprop: one walk back, for all inputs at once.")

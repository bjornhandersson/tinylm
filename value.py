# Lesson 1.2: a Value that remembers how it was made, the computation graph.
#
# Lesson 1.1 found slopes by nudging: run the function again for every input. A model has millions of numbers,
# so that is far too slow. The way out (lesson 1.3) needs one thing first: when we compute a result, keep a
# record of how it was computed. Which numbers went in, and which operation combined them. That record is the
# computation graph, and this lesson builds it.
#
# A plain Python number forgets: after e = a * b, e is just -6.0, with no trace of a or b. A Value is a number
# that remembers its inputs and the operation that made it, so from the final result we can walk back to
# every number it depends on.


class Value:
    def __init__(self, data, inputs=(), op="", label=""):
        self.data = data  # the number itself
        # The Values this one was made from: none for a number we typed in (a "leaf"), two for a + or a ×.
        # A tuple, not a set, so that a + a keeps both of its inputs, even though they are the same Value.
        self.inputs = inputs
        self.op = op  # the operation that made it: "+", "×", or "" for a leaf
        self.label = label  # a name, only for printing and drawing

    def __add__(self, other):
        # self + other: compute the number as usual, and also record where it came from.
        return Value(self.data + other.data, (self, other), "+")

    def __mul__(self, other):
        # self * other: the same, for ×.
        return Value(self.data * other.data, (self, other), "×")

    def __repr__(self):
        return f"Value({self.label}={self.data})"


def walk(root):
    # Every Value the result depends on, and every edge (input -> the Value made from it), found by following
    # the records back from the result. That is all the graph is: the Values, and who was made from whom.
    values, edges = [], []
    seen = set()

    def visit(v):
        # A Value can be used more than once (part 2 below), so it is reached more than once. The `seen` set
        # makes sure it is counted, and its inputs followed, only the first time.
        if v in seen:
            return
        seen.add(v)
        values.append(v)
        for x in v.inputs:
            edges.append((x, v))
            visit(x)

    visit(root)
    return values, edges


def show(v, indent=0):
    # Print the graph as an indented tree, from the result back to the numbers we typed in. Each Value is
    # followed by what it was made from, one step further in.
    op = f"  (made by {v.op})" if v.op else ""
    print("   " + "    " * indent + f"{v.label} = {v.data}{op}")
    for x in v.inputs:
        show(x, indent + 1)


def example():
    # Lesson 1.1's g = a·b + c, at the same numbers, then one more step: L = g·k.
    # L stands for "loss": like the loss from lesson 0.4, it is one number at the end of a chain of computation.
    # (A real loss is never negative, since surprise is never below 0; this L is just the number at the end.)
    a = Value(2.0, label="a")
    b = Value(-3.0, label="b")
    c = Value(10.0, label="c")
    e = a * b
    e.label = "e"
    g = e + c
    g.label = "g"
    k = Value(-2.0, label="k")
    L = g * k
    L.label = "L"
    return L


if __name__ == "__main__":
    # 1. An expression, and the graph it remembers.
    L = example()
    g, k = L.inputs
    e, c = g.inputs
    a, b = e.inputs
    print(f"1. L = (a·b + c)·k, with a = {a.data}, b = {b.data}, c = {c.data}, k = {k.data}:  L = {L.data}")
    print("\n   The graph, from L back to the numbers we typed in:")
    show(L)
    values, edges = walk(L)
    print(f"\n   {len(values)} Values: {', '.join(v.label for v in values)}")
    print(f"   {len(edges)} edges:  {', '.join(f'{x.label}->{v.label}' for x, v in edges)}")
    # The check: the same number as ordinary arithmetic, and every Value, edge and operation of the graph found.
    assert L.data == (2.0 * -3.0 + 10.0) * -2.0 == -8.0
    assert [f"{x.label}->{v.label}" for x, v in edges] == ["g->L", "e->g", "a->e", "b->e", "c->g", "k->L"]
    assert [v.op for v in values] == ["×", "+", "×", "", "", "", ""]

    # 2. A Value used twice. In h = a + a, a goes into h twice. The tree prints a twice, because it follows
    #    each input in turn. But there is only one a: walk finds 2 Values (a and h) and 2 edges, both from a to
    #    h. So a graph is not a tree: one Value can feed several others, or the same one twice. One Value
    #    feeding several others is the usual case in a network, where every input feeds every neuron (lesson
    #    1.5); a + a is just the smallest graph where one Value is reached twice.
    a = Value(2.0, label="a")
    h = a + a
    h.label = "h"
    print(f"\n2. A Value used twice: h = a + a = {h.data}")
    show(h)
    values, edges = walk(h)
    print(f"\n   {len(values)} Values: {', '.join(v.label for v in values)}")
    print(f"   {len(edges)} edges:  {', '.join(f'{x.label}->{v.label}' for x, v in edges)}")
    assert len(values) == 2 and len(edges) == 2

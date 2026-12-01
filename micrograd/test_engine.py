from engine import Value

a = Value(2.0) 
b = Value(5.0)
c = Value(10.0)
d = a * b + c

print("Test Series One")
print(f"Value pair: a : {a}, b : {b}")
print(f"Sum: {a + b}")
print(f"Product: {a * b}")

print(d)          # Value(data=20.0)
print(d._op)      # +
print(d._prev)    # two Values: one is 10.0, the other is 10.0 (the a*b result)
for x in d._prev:
    print(f"node: {x.data}, op: {x._op}, prev: {x._prev}")


h = 0.0001

d1 = (a*b + c).data # original output
d2 = (Value(2.0 + h)*b + c).data # nudged "a"
d3 = (a*Value(5.0 + h) + c).data # nudged "b"
d4 = (a*b + Value(10.0 + h)).data # nudged "c"

print("dd/da = ", (d2 - d1)/h) # result dd/da =  5.000000000023874
print("dd/db = ", (d3 - d1)/h) # result dd/db =  1.9999999999953388
print("dd/dc = ", (d4 - d1)/h) # result dd/dc =  0.9999999999976694


print("Test Series Two")
e = a * b
d = e + c

d.grad = 1.0
d._backward()
e._backward()
print(f"Gradient of a: {a.grad}") # 5.0
print(f"Gradient of b: {b.grad}") # 2.0 
print(f"Gradient of c: {c.grad}") # 1.0
print(f"Gradient of e: {d.grad}") # 1.0

print("Test Series Three")
a = Value(2.0)
b = Value(5.0)
c = Value(10.0)
d = a * b + c
d.backward()
print(f"a: {a.grad}, b: {b.grad}, c: {c.grad}")

print("Test Series Four")
a = Value(2.0)
print (f"1 + a : {1 + a}")
print (f"a + 1 : {a + 1}")
print (f"2 * a : {2 * a}")

f = 3 * a + 1
f.backward()
print(f"Gradient of a: {a.grad}") # 3.0

print ("Test Series Five")
x = Value(0.8814)
y = x.tanh()
y.backward()
print(f"y : {y.data}")
print(f"x.grad : {x.grad}") # 

h = .0001
print(f"numerical check: {((Value(0.8814) + h).tanh().data -Value(0.8814).tanh().data) / h}")

print ("Test Series Six")
x1, x2 = Value(2.0), Value(0.0)
w1, w2 = Value(-3.0), Value(1.0)
b = Value(6.8814)
n = x1*w1 + x2*w2 + b
o = n.tanh()
o.backward()
print(f"o : {o.data}, w1.grad : {w1.grad},  w2.grad : {w2.grad}")
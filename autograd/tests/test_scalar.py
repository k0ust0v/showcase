from engine import Scalar

print("=" * 50)
print("Scalar Class Test Case")
print("=" * 50)

# Create scalar values
a = Scalar(2.0)
b = Scalar(3.0)

print(f"\nInitial values:")
print(f"a = {a.data}")
print(f"b = {b.data}")

# Forward pass: c = a * b + a - 2
c = a * b + a - 2

print(f"\nForward pass: c = a * b + a - 2")
print(f"c = {c.data}")
print(f"Expected: 2.0 * 3.0 + 2.0 - 2.0 = 6.0")

print(f"\nGradients before backward pass:")
print(f"a.grad = {a.grad}")
print(f"b.grad = {b.grad}")
print(f"c.grad = {c.grad}")

# Backward pass
print(f"\nCalling c.backward()...")
c.backward()

print(f"\nGradients after backward pass:")
print(f"a.grad = {a.grad}")
print(f"b.grad = {b.grad}")
print(f"c.grad = {c.grad}")

# Expected gradients:
# c = a*b + a - 2
# dc/da = b +1 = 3 + 1 = 4
# dc/db = a = 2
print(f"\nExpected gradients:")
print(f"dc/da = b + 1 = 3.0 + 1.0 = 4.0")
print(f"dc/db = a = 2.0")

print(f"\nTest passed: {a.grad == 4.0 and b.grad == 2.0}")

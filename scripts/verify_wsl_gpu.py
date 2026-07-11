import jax

print("JAX version:", jax.__version__)
print("Default backend:", jax.default_backend())
print("Devices:", jax.devices())

x = jax.numpy.ones((2048, 2048))
y = jax.numpy.dot(x, x).block_until_ready()
print("GPU matmul ok, sum=", float(y.sum()))

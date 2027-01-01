import jax
import jax.numpy as jnp

def weighted_histogram(counts: jax.Array, indices: jax.Array, weights: jax.Array) -> jax.Array:
    
    bins = counts.shape[0]
    valid = (indices >= 0) & (indices < bins)
    safe = jnp.where(valid, indices, bins)
    return counts.at[safe].add(weights.astype(counts.dtype), mode="drop")

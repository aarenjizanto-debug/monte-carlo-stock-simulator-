import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# -----------------------------
# 1. MONTE CARLO PARAMETERS
# -----------------------------
np.random.seed(42)

AS0 = 100        # initial price
mu = 0.08       # drift
sigma = 0.25    # volatility
T = 1           # 1 year
steps = 250
paths = 50

dt = T / steps

# -----------------------------
# 2. MONTE CARLO 
# -----------------------------
prices = np.zeros((steps, paths))
prices[0] = AS0

for t in range(1, steps):
    Z = np.random.normal(size=paths)
    prices[t] = prices[t-1] * np.exp(
        (mu - 0.5*sigma**2)*dt + sigma*np.sqrt(dt)*Z
    )

# -----------------------------
# 3. CREATE PROBABILITY SURFACE
# -----------------------------
x = np.linspace(-3, 3, 120)
y = np.linspace(-3, 3, 120)
X, Y = np.meshgrid(x, y)

# Gaussian-like density surface
Z = np.exp(-(X**2 + Y**2)/2)

# -----------------------------
# 4. FIGURE LAYOUT
# -----------------------------
fig = plt.figure(figsize=(12,10), facecolor="black")

# ---- 3D SURFACE (TOP) ----
ax = fig.add_subplot(2,1,1, projection='3d', facecolor="black")

surf = ax.plot_surface(
    X, Y, Z,
    cmap="cool",
    edgecolor="none",
    alpha=0.9
)

# random Monte Carlo nodes
pts = np.random.uniform(-2,2,(8,2))
pz = np.exp(-(pts[:,0]**2 + pts[:,1]**2)/2)
ax.scatter(pts[:,0], pts[:,1], pz,
           color="lime", s=60)

ax.set_title("Monte Carlo Probability Surface",
             color="white", fontsize=14)

ax.set_xlabel("X", color="white")
ax.set_ylabel("Y", color="white")
ax.set_zlabel("Density", color="white")

ax.tick_params(colors='white')

# math formula overlay
fig.text(
    0.15, 0.92,
    r"$\Xi_t(x,y)=Norm_{[0,100]}[V(r)+F(x)+C(x,y)+Q(r,\Sigma)]$",
    color="white",
    fontsize=16
)

# ---- PRICE PATHS (BOTTOM) ----
ax2 = fig.add_subplot(2,1,2, facecolor="black")

for i in range(paths):
    ax2.plot(prices[:,i], linewidth=1)

ax2.set_title("Monte Carlo Simulation Paths",
              color="white")

ax2.set_xlabel("Time Steps", color="white")
ax2.set_ylabel("Price", color="white")

ax2.tick_params(colors='white')
ax2.grid(alpha=0.2)

plt.tight_layout()
plt.show()


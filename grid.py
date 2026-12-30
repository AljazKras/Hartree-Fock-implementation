import numpy as np
from pyscf.dft import radi, gen_grid
import matplotlib.pyplot as plt
from systems import systems

# https://en.wikipedia.org/wiki/Gaussian_quadrature

# Build an integration grid in which the points are arranged smartly around the
# individual atoms. We want most of the points close to the nuclei, where the
# density is large and changes quickly, and then gradually fewer points further
# away, where the density decays smoothly to zero.


# heavier atoms get more integration points since their electronic denisty is more tighly packed at the nucleii
def R_atom(Z):
    r_bs = radi.BRAGG_RADII[Z]
    # Becke rule apperently, half the radii if not hydrogen
    return r_bs if Z == 1 else 0.5 * r_bs


def n_point(n, Z):
    # randomly chosen :9

    if Z <= 2:
        return round(n * 0.2)
    if Z <= 10:
        return round(n * 0.7)
    if Z <= 20:
        return round(n * 0.8)
    return 100


# radial part


# uniformly distributed points
def radial_uniform(n, r_min=1e-5, r_max=20, R=1):
    dr = (r_max - r_min) / n
    r = (np.arange(n) + 0.5) * dr + r_min
    return r, r**2 * dr


# log distributed points
def radial_log(n, r_min=1e-5, r_max=20, R=1):
    t_min, t_max = np.log(r_min), np.log(r_max)
    dt = (t_max - t_min) / n
    r = np.exp(t_min + (np.arange(n) + 0.5) * dt)
    return r, r**3 * dt


# https://en.wikipedia.org/wiki/Chebyshev–Gauss_quadrature
def radial_cheb(n, R=1, **kw):
    i = np.arange(1, n + 1)
    a = i * np.pi / (n + 1)
    x = np.cos(a)
    r = R * (1 + x) / (1 - x)
    return r, np.pi / (n + 1) * np.sin(a) * r**2 * 2 * R / (1 - x) ** 2


# angular part
def angular(n, n_theta, n_phi, R, radial=radial_cheb):

    dtheta = np.pi * 2 / n_theta
    theta = (np.arange(n_theta) + 0.5) * dtheta

    spacex, w_rad = radial(n, R=R)

    # direction and weight
    cos_phi, w_cos = np.polynomial.legendre.leggauss(n_phi)

    phi = np.arccos(cos_phi)

    # all possible combinations
    r_, th_, ph_ = np.meshgrid(spacex, theta, phi, indexing="ij")
    wr_, _, wc_ = np.meshgrid(w_rad, theta, w_cos, indexing="ij")
    r_, th_, ph_ = r_.ravel(), th_.ravel(), ph_.ravel()

    # moving to the 3d coordinates
    x = r_ * np.sin(ph_) * np.cos(th_)
    y = r_ * np.sin(ph_) * np.sin(th_)
    z = r_ * np.cos(ph_)

    points = np.stack([x, y, z], axis=1)  # (n,3)

    weights = (wr_ * wc_ * dtheta).ravel()
    return points, weights


# montecarlo random assigment of points, if evenly distributed then equal w
def angular_mc(n_points, R, n_iter=20):
    point = np.full((n_points, 3), np.nan)

    for it in range(n_iter):
        while np.isnan(point).any():
            new = np.random.uniform(-R, R, size=(n_points, 3))
            point = np.where(np.isnan(point), new, point)
            point = np.where(
                (np.linalg.norm(point, axis=1) <= R)[:, None], point, np.nan
            )

        if it == n_iter - 1:
            break

        d = np.linalg.norm(point[:, None, :] - point[None, :, :], axis=-1)
        np.fill_diagonal(d, np.inf)
        nn = np.argmin(d, axis=-1)
        value, number = np.unique(nn, return_counts=True)
        most_common = value[np.argsort(number)[::-1]]
        point[most_common[: n_points // 10]] = np.nan

    w = np.full(n_points, 4 / 3 * np.pi * R**3 / n_points)
    return point, w


def atomic_grid(center, n, n_theta, n_phi, R):

    pts, w = angular(n, n_theta, n_phi, R)
    pts = pts + np.tile(np.asarray(center, float), (len(pts), 1))
    return pts, w


# https://arxiv.org/pdf/2101.08678
def becke_weights(points, centers):

    centers = np.asarray(centers, float)
    d = np.linalg.norm(points[None, :, :] - centers[:, None, :], axis=-1)
    P = np.ones_like(d)

    for a in range(len(centers)):
        for b in range(len(centers)):
            if a == b:
                continue
            R_ab = np.linalg.norm(
                centers[a] - centers[b]
            )  # distance from all the centers
            mu = (d[a] - d[b]) / R_ab
            for _ in range(3):
                mu = 1.5 * mu - 0.5 * mu**3
            P[a] *= 0.5 * (1 - mu)
    return P / P.sum(axis=0)


def molecular_grid(mol, n_r, n_theta, n_phi, R):

    Z = mol.atom_charges()
    centers = np.asarray(mol.atom_coords(), float)
    pts_all, w_all = [], []
    for a, (z, A) in enumerate(zip(Z, centers)):

        n = n_point(n_r, z)

        pts, w = atomic_grid(A, n, n_phi * 2, n_phi, R_atom(z))
        w = w * becke_weights(pts, centers)[a]
        pts_all.append(pts)
        w_all.append(w)

    return np.concatenate(pts_all), np.concatenate(w_all)


# from pyscf
def lebedev_grid(n, n_ang, R):
    r, w_rad = radial_cheb(n, R=R)

    ang = gen_grid.MakeAngularGrid(n_ang)
    xyz, w_ang = ang[:, :3], ang[:, 3] * 4 * np.pi

    points = (r[:, None, None] * xyz[None, :, :]).reshape(-1, 3)
    weights = (w_rad[:, None] * w_ang[None, :]).ravel()
    return points, weights


def grid_3d(radial, n, n_phi, R=1, **kw):
    r, w_r = radial(n, R=R, **kw)
    n_theta = 2 * n_phi
    theta = (np.arange(n_theta) + 0.5) * 2 * np.pi / n_theta
    cos_phi, w_cos = np.polynomial.legendre.leggauss(n_phi)
    phi = np.arccos(cos_phi)
    r_, th_, ph_ = np.meshgrid(r, theta, phi, indexing="ij")
    wr_, _, wc_ = np.meshgrid(w_r, theta, w_cos, indexing="ij")
    pts = np.stack(
        [
            (r_ * np.sin(ph_) * np.cos(th_)).ravel(),
            (r_ * np.sin(ph_) * np.sin(th_)).ravel(),
            (r_ * np.cos(ph_)).ravel(),
        ],
        axis=1,
    )
    w = (wr_ * wc_ * 2 * np.pi / n_theta).ravel()
    return pts, w, r


# lebdev grid


def draw_grids():
    n, n_phi, r_show = 15, 8, 4.0
    grids = {
        "uniform": grid_3d(radial_uniform, n, n_phi, r_max=r_show),
        "log": grid_3d(radial_log, n, n_phi, r_min=1e-2, r_max=r_show),
        "Gauss–Chebyshev": grid_3d(radial_cheb, n, n_phi, R=1.0),
        # 110 directions closest to 128
        "Chebyshev + Lebedev": (
            *lebedev_grid(n, 110, R=1.0),
            radial_cheb(n, R=1.0)[0],
        ),
    }

    fig = plt.figure(figsize=(18, 6))
    for k, (name, (pts, w, r)) in enumerate(grids.items()):
        ax = fig.add_subplot(1, len(grids), k + 1, projection="3d")
        d = np.linalg.norm(pts, axis=1)
        m = d < r_show
        ax.scatter(*pts[m].T, c=d[m], cmap="viridis", s=3)
        ax.set_title(f"{name}\n{m.sum()} of {len(w)} points with r < {r_show}")
        ax.set_xlim(-r_show, r_show)
        ax.set_ylim(-r_show, r_show)
        ax.set_zlim(-r_show, r_show)
        ax.set_box_aspect((1, 1, 1))
    plt.tight_layout()
    plt.show()

    fig, ax = plt.subplots(figsize=(7, 3))
    for k, (name, (pts, w, r)) in enumerate(grids.items()):
        ax.plot(r, np.full_like(r, k), "o", label=name)
    ax.set_xlim(0, r_show)
    ax.set_yticks(range(len(grids)), list(grids))
    ax.set_xlabel("r (bohr)")
    plt.tight_layout()
    plt.show()


def plot_molecular_grid(mol, n_r=300, n_phi=50, margin=3.0, w_min=1e-6, show=True):
    Z = mol.atom_charges()
    centers = np.asarray(mol.atom_coords(), float)
    # n_theta and R are ignored by molecular_grid
    pts, w = molecular_grid(mol, n_r, 2 * n_phi, n_phi, None)
    owner = np.repeat(np.arange(len(Z)), [n_point(n_r, z) * 2 * n_phi**2 for z in Z])
    d = np.linalg.norm(pts - centers[owner], axis=1)  # distance to own nucleus

    low, high = centers.min(axis=0) - margin, centers.max(axis=0) + margin
    visible = np.all((pts > low) & (pts < high), axis=1) & (w > w_min)

    # project onto the two axes along which the molecule is the largest
    i, j = np.sort(np.argsort(low - high, kind="stable")[:2])
    order = np.flatnonzero(visible)
    order = order[np.argsort(-d[order])]  # points close to the nuclei on top

    fig, ax = plt.subplots(figsize=(8, 7))

    ax.scatter(
        pts[order, i], pts[order, j], c=d[order], cmap="viridis", vmin=0, vmax=4, s=3
    )
    ax.scatter(centers[:, i], centers[:, j], color="red", s=30)

    ax.set(xlim=(low[i], high[i]), ylim=(low[j], high[j]), aspect="equal")
    ax.set(xlabel=f"{'xyz'[i]} (bohr)", ylabel=f"{'xyz'[j]} (bohr)")
    ax.set_title(f"{visible.sum()} of {len(w)} points shown")
    if show:
        plt.show()
    return fig, ax


if __name__ == "__main__":
    # draw_grids()

    plot_molecular_grid(systems(1))

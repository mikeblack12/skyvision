"""Spectral material classifier (the optical sorter's "spectral fingerprint").

A rice sorter rejects a grain when its colour (often including NIR) falls
outside the fingerprint of good rice. Here each depth return gets a material
label from what the cameras see at that pixel, and the label sets how much
room the drone leaves:

    features  x = [R, G, NIR, dT]
        R, G, NIR : reflectance in 0..1 (after illumination and haze correction)
        dT        : apparent LWIR temperature minus air temperature, K

Physics that makes the classes separable:
  * living vegetation reflects strongly in NIR and weakly in red (NDVI ~ 0.8);
  * people and animals are 5-15 K warmer than air in LWIR, day or night;
  * bare metal has low thermal emissivity, so it shows the cold sky and reads
    several K BELOW air; painted metal does not, and then looks like concrete
    (a real confusion that the cost-based decision below has to absorb);
  * soil, bark and concrete are spectrally flat and differ mainly in level.

Each material has a Gaussian mixture per time of day (thermal contrast flips
between day and night). Missing channels are marginalised (night: no visible
light, only active NIR and thermal). Per-pixel measurement noise is added to
the class covariance, so a far or fogged pixel is automatically less certain.

Decision: expected cost, not most-probable class. Calling a person "foliage"
costs far more than the reverse, so `hazard_cost` is the sorter's sensitivity
knob (the operating point). A pixel whose best posterior is below
`confirm_prob` is "unsure": it takes the LARGEST clearance of any material it
could plausibly be (posterior >= `plausible_prob`) until a later, closer look
resolves it (the sorter's two-stage re-sort).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

FEATURES = ("R", "G", "NIR", "dT")

from .thermal_physics import apparent_dT, random_geometry, sample_thermal  # noqa: E402


@dataclass(frozen=True)
class Material:
    name: str
    extra_clearance: float      # m, added to the normal safety clearance
    hazard: bool                # missing it is expensive
    ttl_s: float                # how long a sighting is kept without re-seeing it
    obstacle: bool = True       # soil/ground is not an obstacle (the ground has its own handling)


MATERIALS: tuple[Material, ...] = (
    Material("foliage", 0.0, False, 30.0),
    Material("wood", 0.0, False, 30.0),
    Material("soil", 0.0, False, 30.0, obstacle=False),
    Material("concrete", 0.0, False, 30.0),
    Material("metal", 0.6, True, 60.0),        # poles, masts, wires: thin and under-sampled by depth
    Material("warm_body", 2.0, True, 5.0),     # people and animals: they move, keep well clear
)
NAMES = tuple(m.name for m in MATERIALS)
INDEX = {m.name: i for i, m in enumerate(MATERIALS)}
EXTRA = np.array([m.extra_clearance for m in MATERIALS])
HAZARD = np.array([m.hazard for m in MATERIALS])


# --------------------------------------------------------------------------
# Haze / illumination correction (front end)
# --------------------------------------------------------------------------
@dataclass
class Conditions:
    time_of_day: str = "day"            # "day" | "night"
    fog_beta_vis: float = 0.0           # 1/m extinction, visible
    fog_beta_nir: float = 0.0           # 1/m, NIR (slightly lower than visible)
    fog_beta_lwir: float = 0.0          # 1/m, thermal (much lower)
    airlight_vis: float = 0.8
    airlight_nir: float = 0.7
    nir_illuminator_range: float = 12.0  # m, active NIR useful range at night
    # thermal scene (perception.thermal_physics)
    clear_sky: bool = True
    sun_elev_deg: float = 45.0
    sun_az_deg: float = 135.0           # from +x toward +y
    sun_strength: float = 1.0           # weak at dawn / dusk
    sky_zenith_dT: float = -35.0        # true zenith sky temperature minus air (clear sky)
    site: str = "default"               # "red_clay": local soil and brick look unlike the training data

    @property
    def sun_dir(self) -> np.ndarray:
        e, a = np.deg2rad(self.sun_elev_deg), np.deg2rad(self.sun_az_deg)
        return np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])

    @staticmethod
    def preset(name: str) -> "Conditions":
        if name == "day":
            return Conditions("day")
        if name == "overcast":
            return Conditions("day", clear_sky=False)
        if name == "dusk":     # low, weak sun: thermal contrast between materials nearly gone
            return Conditions("day", sun_elev_deg=6.0, sun_strength=0.25)
        if name == "night":
            return Conditions("night")
        if name == "fog":
            return Conditions("day", fog_beta_vis=0.12, fog_beta_nir=0.09, fog_beta_lwir=0.015, clear_sky=False)
        raise ValueError(name)


SENSOR_SIGMA = np.array([0.02, 0.02, 0.02, 0.4])     # R, G, NIR reflectance; dT in K


def correct(raw: np.ndarray, rng_m: np.ndarray, cond: Conditions) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Invert the haze model I = rho*t + A*(1-t) (t = exp(-beta*range)) using
    the depth of each pixel, and propagate noise (sigma/t).

    raw: (N,4) measured [R,G,NIR,dT]; NaN where a channel has no signal.
    Returns (features, sigma, valid) all (N,4)."""
    raw = np.asarray(raw, float)
    d = np.asarray(rng_m, float)[:, None]
    x = raw.copy()
    sig = np.tile(SENSOR_SIGMA, (len(raw), 1))
    t_vis = np.exp(-cond.fog_beta_vis * d)
    t_nir = np.exp(-cond.fog_beta_nir * d)
    t_lw = np.exp(-cond.fog_beta_lwir * d)
    x[:, 0:2] = (raw[:, 0:2] - cond.airlight_vis * (1 - t_vis)) / t_vis
    x[:, 2:3] = (raw[:, 2:3] - cond.airlight_nir * (1 - t_nir)) / t_nir
    x[:, 3:4] = raw[:, 3:4] / t_lw
    sig[:, 0:2] /= t_vis
    sig[:, 2:3] /= t_nir
    sig[:, 3:4] /= t_lw
    if cond.time_of_day == "night":     # active NIR falls off with range squared
        sig[:, 2] = SENSOR_SIGMA[2] * np.maximum(1.0, (d[:, 0] / (0.5 * cond.nir_illuminator_range)) ** 2)
    valid = np.isfinite(x) & (sig < 0.5 * np.array([1, 1, 1, 20]))
    x[~valid] = 0.0
    return x, sig, valid


# --------------------------------------------------------------------------
# Class models
# --------------------------------------------------------------------------
@dataclass
class GaussianMixture:
    weights: np.ndarray     # (K,)
    means: np.ndarray       # (K,4)
    covs: np.ndarray        # (K,4,4)

    @staticmethod
    def fit(X: np.ndarray, k: int = 2, iters: int = 60, reg: np.ndarray | None = None,
            seed: int = 0) -> "GaussianMixture":
        X = np.asarray(X, float)
        reg = np.diag((0.5 * SENSOR_SIGMA) ** 2) if reg is None else reg
        rng = np.random.default_rng(seed)
        k = max(1, min(k, len(X) // 10))
        mu = X[rng.choice(len(X), k, replace=False)]
        cov = np.array([np.cov(X.T) + reg] * k)
        w = np.full(k, 1.0 / k)
        for _ in range(iters):
            ll = np.stack([np.log(w[j]) + _gauss_logpdf(X, mu[j], cov[j]) for j in range(k)], 1)
            ll -= ll.max(1, keepdims=True)
            r = np.exp(ll)
            r /= r.sum(1, keepdims=True)
            nk = r.sum(0) + 1e-9
            w = nk / nk.sum()
            mu = (r.T @ X) / nk[:, None]
            for j in range(k):
                D = X - mu[j]
                cov[j] = (r[:, j, None] * D).T @ D / nk[j] + reg
        return GaussianMixture(w, mu, cov)

    def logpdf(self, X: np.ndarray, sig: np.ndarray, valid: np.ndarray) -> np.ndarray:
        """Log-likelihood of each row, marginalising invalid channels and
        adding each row's measurement variance to the class covariance."""
        out = np.full(len(X), -np.inf)
        patterns, inv = np.unique(valid, axis=0, return_inverse=True)
        for pi, pat in enumerate(patterns):
            rows = np.flatnonzero(inv.ravel() == pi)
            dims = np.flatnonzero(pat)
            if not len(dims):
                out[rows] = 0.0          # nothing measured: likelihood is flat
                continue
            Xs, Ss = X[np.ix_(rows, dims)], sig[np.ix_(rows, dims)]
            comp = []
            for w, m, C in zip(self.weights, self.means, self.covs):
                Cs = C[np.ix_(dims, dims)][None] + np.einsum("ni,ij->nij", Ss ** 2, np.eye(len(dims)))
                D = Xs - m[dims]
                sol = np.linalg.solve(Cs, D[..., None])[..., 0]
                _, logdet = np.linalg.slogdet(Cs)
                comp.append(np.log(w) - 0.5 * (np.einsum("ni,ni->n", D, sol) + logdet + len(dims) * np.log(2 * np.pi)))
            out[rows] = np.logaddexp.reduce(np.stack(comp, 1), axis=1)
        return out


def _gauss_logpdf(X, m, C):
    D = X - m
    sol = np.linalg.solve(C, D.T).T
    _, logdet = np.linalg.slogdet(C)
    return -0.5 * (np.einsum("ni,ni->n", D, sol) + logdet + X.shape[1] * np.log(2 * np.pi))


@dataclass
class Labels:
    cls: np.ndarray            # (N,) decided class index, or -1 = unsure
    posterior: np.ndarray      # (N,C)
    extra_clearance: np.ndarray  # (N,) metres to add for this return
    hazard: np.ndarray         # (N,) bool: treated as a hazard material


@dataclass
class MaterialClassifier:
    models: dict = field(default_factory=dict)        # time_of_day -> list[GaussianMixture] (per class)
    priors: np.ndarray = field(default_factory=lambda: np.array([0.30, 0.30, 0.25, 0.08, 0.04, 0.03]))
    hazard_cost: float = 20.0      # cost of missing a hazard vs a false alarm (operating point)
    confirm_prob: float = 0.8      # below this the label is "unsure"
    plausible_prob: float = 0.05   # unsure: take the largest clearance among classes at least this likely

    # ---------------------------------------------------------------- learning
    def fit(self, time_of_day: str, X: np.ndarray, y: np.ndarray, k: int = 2) -> "MaterialClassifier":
        self.models[time_of_day] = [GaussianMixture.fit(X[y == c], k=k, seed=c) for c in range(len(MATERIALS))]
        return self

    def save(self, path: str) -> None:
        d = {}
        for tod, gms in self.models.items():
            for c, g in enumerate(gms):
                d[f"{tod}/{c}/w"], d[f"{tod}/{c}/m"], d[f"{tod}/{c}/C"] = g.weights, g.means, g.covs
        np.savez_compressed(path, priors=self.priors, **d)

    @staticmethod
    def load(path: str) -> "MaterialClassifier":
        z = np.load(path)
        mc = MaterialClassifier(priors=z["priors"])
        tods = sorted({k.split("/")[0] for k in z.files if "/" in k})
        for tod in tods:
            mc.models[tod] = [GaussianMixture(z[f"{tod}/{c}/w"], z[f"{tod}/{c}/m"], z[f"{tod}/{c}/C"])
                              for c in range(len(MATERIALS))]
        return mc

    # ----------------------------------------------------------------- decide
    def cost_matrix(self) -> np.ndarray:
        """C[true, decided]. Under-protecting a hazard costs `hazard_cost`
        scaled by how much clearance was given away; over-protecting costs 1
        (a detour)."""
        n = len(MATERIALS)
        C = np.zeros((n, n))
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                short = max(0.0, EXTRA[i] - EXTRA[j])
                C[i, j] = self.hazard_cost * (1.0 + short) if HAZARD[i] and short > 0 else 1.0
        return C

    def posterior(self, X: np.ndarray, sig: np.ndarray, valid: np.ndarray, time_of_day: str) -> np.ndarray:
        gms = self.models[time_of_day if time_of_day in self.models else "day"]
        ll = np.stack([g.logpdf(X, sig, valid) for g in gms], 1) + np.log(self.priors)[None]
        ll -= ll.max(1, keepdims=True)
        p = np.exp(ll)
        return p / p.sum(1, keepdims=True)

    def classify(self, X: np.ndarray, sig: np.ndarray, valid: np.ndarray, time_of_day: str = "day") -> Labels:
        if len(X) == 0:
            z = np.zeros(0)
            return Labels(z.astype(int), np.zeros((0, len(MATERIALS))), z, z.astype(bool))
        P = self.posterior(X, sig, valid, time_of_day)
        risk = P @ self.cost_matrix()               # expected cost of each decision
        cls = np.argmin(risk, 1)
        extra = EXTRA[cls].copy()
        unsure = P.max(1) < self.confirm_prob
        if unsure.any():
            plaus = P[unsure] >= self.plausible_prob
            extra[unsure] = np.max(np.where(plaus, EXTRA[None], 0.0), 1)
            cls = cls.copy()
            cls[unsure] = -1
        hazard = extra > 0
        return Labels(cls, P, extra, hazard)


# --------------------------------------------------------------------------
# Reference spectra (used by the simulator to GENERATE pixels and to train the
# default classifier). Values are typical published reflectances; each object
# draws its own variation so a class is a spread, not a point.
# --------------------------------------------------------------------------
def sample_material_object(name: str, time_of_day: str, rng: np.random.Generator, site: str = "default") -> tuple:
    """One physical object: (mean features, within-object std, ThermalParams).
    The thermal channel (index 3) is produced by thermal_physics from the
    object's parameters and the pixel's sunlight / reflection geometry."""
    u = rng.uniform
    painted = None
    if name == "foliage":
        r, g, nir = u(0.03, 0.08), u(0.07, 0.15), u(0.35, 0.55)
    elif name == "wood":
        r = u(0.10, 0.25)
        g, nir = r * u(0.8, 0.95), r * u(1.3, 1.9) + u(0.0, 0.05)
    elif name == "soil":
        r = u(0.12, 0.30)
        g, nir = r * u(0.75, 0.9), r * u(1.1, 1.4)
    elif name == "concrete":
        r = u(0.25, 0.45)
        g, nir = r * u(0.95, 1.05), r * u(1.0, 1.15)
    elif name == "metal":
        painted = bool(rng.random() < 0.5)
        if painted:
            r = u(0.1, 0.6)
            g, nir = r * u(0.7, 1.3), r * u(0.9, 1.2)
        else:   # bare / galvanised
            r = u(0.35, 0.6)
            g, nir = r * u(0.97, 1.03), r * u(0.95, 1.05)
    elif name == "warm_body":
        r, g = u(0.05, 0.7), u(0.05, 0.7)        # any clothing colour
        nir = u(0.25, 0.65)                       # fabrics and skin are NIR-bright
    else:
        raise ValueError(name)
    if site == "red_clay" and name in ("soil", "concrete"):
        # red laterite soil and terracotta brick: far redder and brighter than the training data
        r = u(0.38, 0.55)
        g, nir = r * u(0.45, 0.6), r * u(1.0, 1.2)
    within = np.array([0.02, 0.02, 0.03, 0.5])
    return np.array([r, g, nir, 0.0]), within, sample_thermal(name, rng, painted)


def render_pixels(name: str, n: int, ranges: np.ndarray, cond: Conditions, rng: np.random.Generator,
                  obj: tuple | None = None, I: np.ndarray | None = None,
                  env: np.ndarray | None = None) -> np.ndarray:
    """Raw camera measurements [R,G,NIR,dT] (NaN = no signal) for `n` pixels of
    one object of material `name` seen at `ranges` metres under `cond`.
    `I` (absorbed sunlight) and `env` (reflected sky/ground temperature) per
    pixel come from the scene; without them a plausible random geometry is used."""
    obj = obj if obj is not None else sample_material_object(name, cond.time_of_day, rng)
    mean, within = obj[0], obj[1]
    rho = mean[None] + rng.normal(0, 1, (n, 4)) * within[None]
    if len(obj) > 2:                         # physics-based thermal channel
        if I is None or env is None:
            I, env = random_geometry(n, rng, cond.time_of_day, cond.clear_sky, cond.sun_strength)
        rho[:, 3] = apparent_dT(obj[2], I, env, cond.time_of_day, cond.clear_sky) + rng.normal(0, 1, n) * within[3]
    rho[:, :3] = np.clip(rho[:, :3], 0.005, 0.95)
    d = np.asarray(ranges, float)[:, None]
    t_vis, t_nir, t_lw = (np.exp(-b * d) for b in (cond.fog_beta_vis, cond.fog_beta_nir, cond.fog_beta_lwir))
    raw = np.empty_like(rho)
    raw[:, 0:2] = rho[:, 0:2] * t_vis + cond.airlight_vis * (1 - t_vis)
    raw[:, 2:3] = rho[:, 2:3] * t_nir + cond.airlight_nir * (1 - t_nir)
    raw[:, 3:4] = rho[:, 3:4] * t_lw
    raw += rng.normal(0, 1, raw.shape) * SENSOR_SIGMA[None]
    if cond.time_of_day == "night":
        raw[:, 0:2] = np.nan                        # no visible light
        nir_sig = SENSOR_SIGMA[2] * np.maximum(1.0, (d[:, 0] / (0.5 * cond.nir_illuminator_range)) ** 2)
        raw[:, 2] = rho[:, 2] + rng.normal(0, 1, n) * nir_sig
    return raw


def training_set(time_of_day: str, n_objects: int = 60, px_per_object: int = 40, seed: int = 0,
                 max_range: float = 15.0) -> tuple[np.ndarray, np.ndarray]:
    """Labelled CORRECTED features for fitting (clear air, mixed ranges,
    day mixes clear and overcast skies)."""
    rng = np.random.default_rng(seed)
    cond = Conditions(time_of_day)
    Xs, ys = [], []
    for c, m in enumerate(MATERIALS):
        for _ in range(n_objects):
            r = rng.uniform(1.0, max_range, px_per_object)
            cond.clear_sky = bool(time_of_day != "day" or rng.random() < 0.7)
            raw = render_pixels(m.name, px_per_object, r, cond, rng)
            x, s, v = correct(raw, r, cond)
            if time_of_day == "night":     # fit only on channels that exist at night; others filled with day-like values
                x[:, 0:2] = rng.uniform(0.05, 0.4, (len(x), 2))
            Xs.append(x)
            ys.append(np.full(len(x), c))
    return np.vstack(Xs), np.concatenate(ys)


def default_classifier(seed: int = 0) -> MaterialClassifier:
    mc = MaterialClassifier()
    for tod in ("day", "night"):
        X, y = training_set(tod, seed=seed + (0 if tod == "day" else 1))
        mc.fit(tod, X, y)
    return mc

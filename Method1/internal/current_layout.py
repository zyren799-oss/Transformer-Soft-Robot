from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PHYSICS = {"pcs": "energy_elastic_pcs", "six_strain": "six_strain_cosserat", "mujoco": "mujoco"}
NETWORKS = {
    "timer": ("timer", ()),
    "itransformer": ("itransformer", ()),
    "mlp_5layer_128_64_128_32_16": ("mlp", (128, 64, 128, 32, 16)),
    "mlp_5layer_w32": ("mlp", (32,) * 5),
}


def simulation_data(source):
    return ROOT / "simulation_datasets" / PHYSICS[source] / "scans.npz"

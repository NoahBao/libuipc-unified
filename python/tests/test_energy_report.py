"""Check the energies of a falling particle and the CSV file they go to."""

import csv

import numpy as np
import pytest

from conftest import skip_cuda_on_macos, skip_cuda_on_macos_reason


@pytest.mark.skipif(skip_cuda_on_macos, reason=skip_cuda_on_macos_reason)
def test_energy_report(tmp_path):
    from uipc import Engine, Scene, World
    from uipc.constitution import Particle
    from uipc.core import EnergyRecorder, EnergyReportFeature
    from uipc.geometry import label_surface, pointcloud

    config = Scene.default_config()
    config['dt'] = 0.01
    config['gravity'] = [[0.0], [-9.8], [0.0]]
    config['contact']['enable'] = 0
    config['integrator']['type'] = 'newmark'
    scene = Scene(config)
    particle = pointcloud(np.array([[0.0, 1.0, 0.0]]))
    label_surface(particle)
    Particle().apply_to(particle, 1e3, 0.01)
    scene.objects().create('particle').geometries().create(particle)

    engine = Engine('cuda', str(tmp_path))
    world = World(engine)
    world.init(scene)
    path = tmp_path / 'output' / 'energy.csv'
    recorder = EnergyRecorder(world, scene, str(path))
    recorder.record()
    for _ in range(5):
        world.advance()
        recorder.record()

    energy = world.features().find(EnergyReportFeature).energy()
    with path.open() as file:
        rows = [{k: float(v) for k, v in row.items()} for row in csv.DictReader(file)]
    assert [row['frame'] for row in rows] == list(range(6))
    assert rows[-1]['time'] == pytest.approx(0.05)
    assert rows[0]['kinetic'] == 0.0
    assert rows[0]['gravity'] > 0.0
    assert rows[-1]['kinetic'] == energy.kinetic > 0.0
    assert rows[-1]['total'] == energy.total()
    for row in rows[1:]:  # the first step of newmark is bdf1
        assert row['total'] == pytest.approx(rows[1]['total'], rel=1e-9)

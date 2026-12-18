"""Contrôles mécaniques, chimiques et spatiaux du tapis mobile."""

import unittest
from dataclasses import replace

import numpy as np

from analyse.propagation import Fronts
from motilite import Migration, compensate, contacts, density, sensing
from simuler_vagues_camp_2d import TAPIS, TAPIS_MOBILE, initiations, mapping, simulate


class MigrationTests(unittest.TestCase):
    def test_contacts_periodiques_reciproques(self):
        for d, sign in [(7., 1), (10., 0), (11., -1), (13., 0)]:
            pos = np.array([[1., 10.], [101.-d, 10.]])
            v = contacts(pos, 100)
            self.assertEqual(np.sign(v[0, 0]), sign)
            np.testing.assert_allclose(v.sum(axis=0), 0, atol=1e-14)
            np.testing.assert_allclose(v[:, 1], 0)

    def test_occupation_et_conservation(self):
        p = replace(TAPIS_MOBILE, size=100, cells=100)
        pos = np.indices((10, 10)).reshape(2, -1).T * 10 + 5.
        read = mapping(pos, p)
        np.testing.assert_allclose(density(read, p), 1)
        pos[:20] += 18
        read = mapping(pos, p)
        rho = density(read, p)
        self.assertAlmostEqual(rho.mean(), 1)
        self.assertGreater(rho.std(), .01)
        source = (read.T @ np.arange(100.)).reshape(10, 10)
        self.assertAlmostEqual(compensate(source, rho).sum(), source.sum())
        self.assertFalse(compensate(source*0, rho).any())
        self.assertAlmostEqual(source.sum(), np.arange(100.).sum())
        self.assertFalse(np.allclose(source.ravel(), np.arange(100.)))

    def test_gradient_et_memoire(self):
        p = replace(TAPIS_MOBILE, size=100, cells=100, walk_speed=0)
        pos = np.indices((10, 10)).reshape(2, -1).T * 10 + 5.
        read = mapping(pos, p)
        gamma = np.broadcast_to(np.linspace(0, .6, 10)[:, None], (10, 10))
        _, grad = sensing(gamma, read, p)
        self.assertTrue(np.all(grad[10:-10, 0] > 0))
        self.assertFalse(grad[:, 1].any())
        self.assertFalse(sensing(np.ones_like(gamma), read, p)[1].any())
        migration = Migration(p)
        migration.advance(pos, gamma, read)
        first = migration.drift[55, 0]
        self.assertGreater(first, 0)
        # La pente spatiale s'inverse pendant la décrue.
        migration.advance(pos, gamma[::-1] * .5, mapping(pos, p))
        self.assertTrue(0 < migration.drift[55, 0] < first)

    def test_retour_au_tapis_fixe(self):
        p = replace(TAPIS, size=300, cells=900, duration=6, starters=1)
        mobile = replace(TAPIS_MOBILE, size=300, cells=900, duration=6, starters=1,
                         walk_speed=0, chem_speed=0)
        for fixed, moving in zip(simulate(p), simulate(mobile), strict=True):
            for first, second in zip(fixed, moving):
                np.testing.assert_allclose(first, second, atol=1e-15)

    def test_migration_vers_une_source(self):
        for speed in [0, 4]:
            p = replace(TAPIS_MOBILE, duration=5, starters=1, chem_speed=speed)
            migration = Migration(p)
            source_id = initiations(p)[0][1]
            for i, pos, g, b, r in simulate(p, migration=migration):
                if i == 0:
                    start = pos
                if i == 20:
                    at_start = pos[source_id]
                self.assertTrue(np.all((pos >= 0) & (pos < p.size)))
            self.assertEqual(migration.starts[0][:2], (1., source_id))
            np.testing.assert_allclose(migration.starts[0][2:], at_start)
            direction = start[source_id] - start
            distance = np.linalg.norm(direction, axis=1)
            mask = (distance > 100) & (distance < 400)
            inward = (migration.displacement[mask] * direction[mask]).sum(axis=1) / distance[mask]
            if speed:
                self.assertGreater(inward.mean(), 1.)
                self.assertGreater(migration.summary()["projection_front_um_min"], 1.)
            else:
                self.assertLess(abs(inward.mean()), .2)
                self.assertLess(abs(migration.summary()["projection_front_um_min"]), .1)

    def test_relais_sur_tapis_mobile(self):
        p = replace(TAPIS_MOBILE, duration=75)
        self.assertEqual(initiations(p), initiations(replace(TAPIS, duration=75)))
        tracker = Fronts(p)
        motion = Migration(p)
        for i, _, g, _, _ in simulate(p, migration=motion):
            tracker.add(i * p.dt, g)
        summary = tracker.summary()
        self.assertGreaterEqual(summary["reponses_etendues"], 4)
        self.assertGreaterEqual(summary["fronts"], 1)
        self.assertLess(abs(summary["periode_min"] - 15), 2)
        self.assertTrue(0 < motion.summary()["cv_densite_moyen"] < .2)
        self.assertEqual(len(motion.starts), len(initiations(p)))

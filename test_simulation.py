"""Contrôles numériques et biologiques. Lancer python -m unittest."""

import unittest
from dataclasses import asdict, replace

import numpy as np

from analyse.ondes import measure
from analyse.propagation import Fronts
from biochimie import K_R, R0, cell_step, synthesis
from biochimie_0d import CANDIDATE, REFERENCE, compartment, perfusion, trace
from calibrer import evaluate
from simuler_vagues_camp_2d import TAPIS, Params, forces, geometry, initiations, mapping, simulate


class BiochemistryTests(unittest.TestCase):
    def test_loi_de_reference(self):
        # Solution analytique des récepteurs à champ constant, cinétique 2D initiale.
        gamma = np.array([0., .1, 1., 10., 100.])
        for rate in (.036, .09):
            p = replace(REFERENCE, k1=rate)
            off = rate * (1 + 18.5 * gamma) / (1 + gamma)
            on = rate * (10 + .925 * gamma) / (1 + 10 * gamma)
            eq = on / (on + off)
            expected = eq + (R0 - eq) * np.exp(-5 * (on + off))
            r, _ = cell_step(R0, 0., gamma, p, 5, p.sigma)
            np.testing.assert_allclose(r, expected, atol=1e-14)

    def test_lavage_et_degradation(self):
        p = CANDIDATE
        times = np.arange(201) * p.dt
        basal = synthesis(p.sigma, 0.) / (p.k_i + p.k_t)
        r, b = cell_step(.1, 5., 0., p, times, p.sigma)
        np.testing.assert_allclose(r, R0 + (.1 - R0) * np.exp(-11 * p.k1 * times))
        np.testing.assert_allclose(b, basal + (5 - basal) * np.exp(-(p.k_i+p.k_t) * times))
        passive = trace(replace(p, k_t=0), (R0, 0., .2), 2)
        np.testing.assert_allclose(passive[:, 2], .2 * np.exp(-p.k_e * times))
        self.assertGreater(passive[:, 1].max(), 0)

    def test_milieu_identique_au_tapis_uniforme(self):
        p = Params(size=40, cells=16, radius=0, duration=12, sample=.05)
        pred = trace(p, (R0, 0., 0.), p.duration)
        for i, _, g, b, r in simulate(p):
            np.testing.assert_allclose(r, pred[i, 0], rtol=1e-9)
            np.testing.assert_allclose(b / K_R, pred[i, 1], rtol=1e-9)
            np.testing.assert_allclose(g / K_R, pred[i, 2], rtol=1e-9)

    def test_adaptation_et_recuperation(self):
        reference, _ = perfusion(REFERENCE)
        adjusted, data = perfusion(CANDIDATE)
        self.assertGreater(reference["secretion_residuelle_fraction"], .7)
        self.assertLess(adjusted["secretion_residuelle_fraction"], .1)
        self.assertGreater(adjusted["export_5min_uM"], 0)
        pulse = data["perfusion"]["impulsion_1min_intra_uM"]
        self.assertGreater(pulse.max(), 10 * pulse[0])
        self.assertLess(abs(pulse[-1] - pulse[0]), 1e-4)
        for dose, recovery in adjusted["recuperation"].items():
            ratio = data["lavage"][f"Q2_Q1_{dose}"]
            self.assertTrue(np.all(np.diff(ratio) > 0))
            self.assertTrue(0 < recovery["fraction_apres_30s"] < .2)
            self.assertTrue(3 <= recovery["t50_min"] <= 4)
            self.assertGreater(ratio[-1], .99)

    def test_relais_et_convergence_0d(self):
        coarse, data = compartment(CANDIDATE)
        fine, _ = compartment(replace(CANDIDATE, dt=CANDIDATE.dt / 2))
        bath = data["milieu"]
        self.assertTrue(np.all((bath["r"] >= 0) & (bath["r"] <= 1)))
        self.assertGreater(coarse["pic_externe_nM"], 5 * max(bath["sans_relais_nM"]))
        self.assertLess(abs(coarse["fin_nM"] - coarse["repos_nM"]), 1e-3)
        self.assertLess(coarse["recuperation"]["5_min"], .01)
        self.assertGreater(coarse["recuperation"]["20_min"], .8)
        for metric in ("pic_externe_nM", "pic_intra_uM"):
            self.assertLess(abs(coarse[metric] / fine[metric] - 1), .001)
        for gap, value in coarse["recuperation"].items():
            self.assertAlmostEqual(value, fine["recuperation"][gap], delta=.001)


class FixedLayerTests(unittest.TestCase):
    def test_tirage_spontane(self):
        events = initiations(TAPIS)
        self.assertEqual(events, initiations(TAPIS))
        self.assertNotEqual(events, initiations(replace(TAPIS, seed=3)))
        self.assertEqual(initiations(replace(TAPIS, rate=0)), [])
        fine = initiations(replace(TAPIS, dt=.025))
        self.assertEqual([(i // 2, j) for i, j in fine], events)
        self.assertEqual(initiations(replace(TAPIS, starters=3)), [(20, 5050), (23, 5049), (26, 4950)])
        with self.assertRaises(ValueError):
            replace(TAPIS, mobile=True)
        with self.assertRaises(ValueError):
            replace(TAPIS, cells=9999)

    def test_recuperation_apres_changement_affinite(self):
        result, _ = perfusion(replace(TAPIS, dt=.01))
        for value in result["recuperation"].values():
            self.assertTrue(3 <= value["t50_min"] <= 4)
        self.assertLess(result["secretion_residuelle_fraction"], .12)

    def test_depart_unique(self):
        p = replace(TAPIS, starters=1, duration=35)
        for count in (1, 2, 3):
            result = evaluate(replace(p, starters=count))
            self.assertEqual(result["fronts"], 1)
            self.assertEqual(result["reponses_etendues"], 1)
            self.assertNotIn("periode_min", result)
        for control in (replace(p, starters=0), replace(p, relay=False),
                        replace(p, **dict(asdict(CANDIDATE), dt=p.dt), starters=3)):
            self.assertEqual(evaluate(control)["reponses_etendues"], 0)

    def test_relais_et_oscillations(self):
        result = evaluate(TAPIS)
        self.assertGreaterEqual(result["fronts"], 3)
        self.assertGreaterEqual(result["reponses_etendues"], 7)
        self.assertLess(abs(result["periode_min"] - 15), 1)
        control = evaluate(replace(TAPIS, relay=False))
        self.assertEqual(control["reponses_etendues"], 0)
        self.assertLess(control["pic_moyen_nM"], .01 * result["pic_moyen_nM"])

    def test_front_decentre_et_synchronicite(self):
        # Source près du bord, distances mesurées à travers les limites périodiques.
        xy = (np.indices((100, 100)) - np.array([1, 97])[:, None, None] + 50) % 100 - 50
        distance = np.hypot(*xy) * 10
        for speed in (200, np.inf):
            tracker = Fronts(TAPIS)
            for t in np.arange(0, 7, .1):
                dt = t - distance / speed
                field = np.maximum(0, 1 - abs(dt - 1)) * 40e-9
                tracker.add(t, field)
            summary = tracker.summary()
            self.assertEqual(summary["reponses_etendues"], 1)
            if np.isfinite(speed):
                self.assertAlmostEqual(summary["vitesse_um_min"], speed)
            else:
                self.assertEqual(summary["fronts"], 0)


class SimulationTests(unittest.TestCase):
    def test_tapis_confluent(self):
        self.assertEqual(geometry(1000, None, True), (1000, 10000))
        self.assertEqual(geometry(None, 4624, True), (680, 4624))
        with self.assertRaises(ValueError):
            geometry(1000, 4600, True)
        p = Params(size=400, cells=1600, duration=5, radius=80)
        for _, pos, camp, _, _ in simulate(p):
            self.assertLess(np.ptp(camp), 1e-16)
        self.assertEqual(len(np.unique(pos, axis=0)), 1600)
        self.assertGreater(camp.mean(), 0)

    def test_foyer_sans_variation_de_densite(self):
        p = Params(cells=10000, occupancy=1, sigma=0.2365, sigma_center=0.44, duration=90)
        result = evaluate(p)
        self.assertGreaterEqual(result["fronts"], 3)
        self.assertLess(abs(result["periode_centre_min"] - 15), 1)

    def test_depot_periodique_et_conservation(self):
        pos = np.array([[0., 0.], [1., 999.], [200.2, 827.5]])
        for dx in (10, 5, 2):
            read = mapping(pos, Params(dx=dx))
            np.testing.assert_allclose(read @ np.ones(read.shape[1]), 1.)
            self.assertAlmostEqual((read.T @ [2., 3., 4.]).sum(), 9.)
            corner = (read.T @ [1., 0., 0.]).reshape(1000//dx, -1)
            self.assertAlmostEqual(corner[:5, -5:].sum(), 0.25)

    def test_forces_aux_bords(self):
        f = forces(np.array([[2., 10.], [998., 10.], [500., 200.]]), 1000)
        self.assertGreater(f[0, 0], 0)
        np.testing.assert_allclose(f.sum(axis=0), 0)
        np.testing.assert_allclose(f[2], 0)

    def test_absence_de_synthese(self):
        p = Params(size=200, cells=120, radius=0, sigma=0, duration=2, mobile=True)
        for _, pos, camp, beta, r in simulate(p):
            self.assertTrue(((0 <= pos) & (pos < p.size)).all())
            self.assertFalse(camp.any() or beta.any())
            np.testing.assert_allclose(r, 10/11)

    def test_signal_synchrone_et_onde_connue(self):
        times = np.arange(0, 100, 0.1)
        radii = np.arange(20, 480, 40)
        # Période de 11 min pour contrôler l'indépendance vis-à-vis de la cible.
        for delay in (0, 1/200):
            signal = 20 * (1 - np.cos(2*np.pi*(times[:, None] - delay*radii)/11))
            result = measure(times, signal, radii, 160)
            self.assertAlmostEqual(result["periode_centre_min"], 11)
            if delay:
                self.assertAlmostEqual(result["vitesse_um_min"], 200)
            else:
                self.assertEqual(result["fronts"], 0)

    def test_relais_et_raffinement(self):
        p = Params(duration=100)
        control = evaluate(replace(p, relay=False))
        reference = evaluate(p)
        fine = evaluate(replace(p, dt=0.025, dx=5))
        self.assertGreater(reference["fronts"], 2)
        self.assertLess(abs(reference["periode_centre_min"] - 15), 1)
        self.assertGreater(reference["pic_bord_nM"], 10 * control["pic_bord_nM"])
        self.assertLess(abs(reference["periode_centre_min"] - fine["periode_centre_min"]), 0.1)
        self.assertLess(abs(reference["vitesse_um_min"] / fine["vitesse_um_min"] - 1), 0.03)


"""Unit tests for SciAgentDSL v2 core modules."""

from __future__ import annotations

import random
import unittest

from sci_agent_dsl.benchmarks.fault_suite import (
    make_valid_aidd_workflow,
    make_valid_dental_workflow,
)
from sci_agent_dsl.parser import parse_workflow
from sci_agent_dsl.runtime.cache import HCMPLCache
from sci_agent_dsl.verifier import StaticVerifier


class TestSciAgentDSL(unittest.TestCase):
    def setUp(self) -> None:
        self.verifier = StaticVerifier()
        self.rng = random.Random(7)

    def test_valid_aidd_workflow_passes(self) -> None:
        wf = parse_workflow(make_valid_aidd_workflow(0, self.rng))
        rep = self.verifier.verify(wf)
        self.assertTrue(rep.is_valid, rep.to_dict())

    def test_valid_dental_workflow_passes(self) -> None:
        wf = parse_workflow(make_valid_dental_workflow(0, self.rng))
        rep = self.verifier.verify(wf)
        self.assertTrue(rep.is_valid, rep.to_dict())

    def test_aidd_contig_oob_blocked(self) -> None:
        spec = make_valid_aidd_workflow(0, self.rng)
        spec["steps"][1]["inputs"]["contig"] = "50-120, /0, A17-500"
        rep = self.verifier.verify(parse_workflow(spec))
        self.assertFalse(rep.is_valid)
        self.assertIn("aidd_chemistry_or_contig", rep.error_categories)

    def test_dental_collision_blocked(self) -> None:
        spec = make_valid_dental_workflow(0, self.rng)
        spec["steps"][3]["inputs"]["teeth_poses"][1]["center"] = [4.0, 0.0, 0.0]
        rep = self.verifier.verify(parse_workflow(spec))
        self.assertFalse(rep.is_valid)
        self.assertIn("dental_geometry_or_kinematics", rep.error_categories)

    def test_hcmpl_cache_l1_l2_and_eviction(self) -> None:
        cache = HCMPLCache(l1_capacity=8, l2_capacity=8)
        for i in range(12):
            cache.put("rfd4_binder", {"seed": i}, {"val": i}, prompt_prefix="AIDD_TARGET::5O45_PDL1::CHAIN_A")
        self.assertLessEqual(len(cache._l1), 8)
        hit_l1 = cache.lookup("rfd4_binder", {"seed": 11})
        self.assertTrue(hit_l1.hit)
        self.assertEqual(hit_l1.tier, "L1_EXACT")
        hit_l2 = cache.lookup("rfd4_binder", {"seed": 999}, prompt_prefix="AIDD_TARGET::5O45_PDL1::CHAIN_A::RFD4")
        self.assertTrue(hit_l2.hit)
        self.assertEqual(hit_l2.tier, "L2_PREFIX")

    def test_real_rdkit_and_trimesh_tools(self) -> None:
        from sci_agent_dsl.tools.real_science import (
            HAS_RDKIT,
            HAS_TRIMESH,
            rdkit_screen_molecule,
            trimesh_verify_dental_occlusion,
        )
        if HAS_RDKIT:
            res = rdkit_screen_molecule("CC(=O)Oc1ccccc1C(=O)O")
            self.assertTrue(res["valid"])
            self.assertGreater(res["qed"], 0.4)
        if HAS_TRIMESH:
            occ = trimesh_verify_dental_occlusion([
                {"fdi": 11, "center": [0.0, 0.0, 0.0], "radius_mm": 3.5},
                {"fdi": 12, "center": [8.5, 0.0, 0.0], "radius_mm": 3.5},
            ])
            self.assertEqual(occ["collision_pairs"], 0)
            self.assertGreater(occ["total_vertices"], 100)


if __name__ == "__main__":
    unittest.main()

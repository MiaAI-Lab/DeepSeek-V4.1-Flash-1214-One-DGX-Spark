"""Offline regression tests for the long-prefill AOT fallback."""
import unittest

from prefill_dtopk import add_prefill_variants


class PrefillDtopkTest(unittest.TestCase):
    def setUp(self):
        self.sigs = {"kernels": {
            name: [{"function": "test." + name, "params": [{"name": "NK"}]}]
            for name in ("_dtopk", "_dtopk_b")
        }}

    def test_fill_only_missing_alignments(self):
        # The failing prefill launch had NK = s_stride = 131018.
        def spec(name, aligned):
            return dict(fn=name, function="test." + name, consts={"RATIO": 2, "K": 512},
                        runtime={key: {"type": "i32", "div16": aligned} for key in ("NK", "s_stride")},
                        launches=1)

        existing = [spec("_dtopk", True), spec("_dtopk_b", True), spec("_dtopk_b", False)]
        plan = {"kernels": existing.copy()}
        add_prefill_variants(plan, self.sigs)
        add_prefill_variants(plan, self.sigs)
        self.assertEqual(plan["kernels"], existing + [dict(spec("_dtopk", False), launches=0)])

    def test_no_bounded_decode(self):
        plan = {"kernels": [{"fn": "_dtopk"}]}
        add_prefill_variants(plan, {})
        self.assertEqual(plan["kernels"], [{"fn": "_dtopk"}])

    def test_refuse_different_signatures(self):
        self.sigs["kernels"]["_dtopk"][0]["params"] = []
        with self.assertRaisesRegex(ValueError, "Incompatible"):
            add_prefill_variants({"kernels": [{"fn": "_dtopk_b"}]}, self.sigs)


if __name__ == "__main__":
    unittest.main()
